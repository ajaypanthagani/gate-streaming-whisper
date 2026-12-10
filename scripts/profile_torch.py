"""Where does GATE's recogniser time go on PyTorch Whisper (openai-whisper)?

    .venv-torch/Scripts/python scripts/profile_torch.py [n_streams]

Runs GATE (greedy, fp32, as configs/torch_final_gate_greedy.toml) on the
first n test-clean streams with component timers inside openai-whisper:
mel, encoder passes (split into decoding vs word-timestamp alignment),
decoding passes (fallbacks counted), word-timestamp alignment. Then replays
the exact windows GATE decoded with one setting changed at a time, to show
what each costs. Run with the GPU otherwise idle. Writes
results/profile-torch.txt.
"""
from __future__ import annotations

import collections
import sys
import time
from pathlib import Path

import numpy as np
import torch
import whisper
import whisper.transcribe  # noqa: F401

wt = sys.modules["whisper.transcribe"]  # the package re-exports a function of the same name

from sasr.asr import OpenAIWhisperRecognizer
from sasr.data import build_streams, list_utterances, load_alignments
from sasr.policies import make_policy
from sasr.simulator import simulate

T = collections.defaultdict(float)
N = collections.Counter()
CTX = {"in_align": False}


def timed(name, fn):
    def wrap(*a, **k):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn(*a, **k)
        torch.cuda.synchronize()
        T[name] += time.perf_counter() - t
        N[name] += 1
        return out
    return wrap


def main():
    n_streams = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    ali = load_alignments(Path("data/alignments/test-clean.json"))
    streams = list(build_streams(list_utterances(Path("data"), "test-clean"), ali, max_stream_s=120,
                                 max_streams=n_streams))
    asr = OpenAIWhisperRecognizer("small.en", "cuda", fp16=False, beam_size=1, best_of=5)
    asr.warmup()
    m = asr.model

    # component timers
    enc_fwd = m.encoder.forward

    def enc(*a, **k):
        name = "encoder (alignment pass)" if CTX["in_align"] else "encoder (decoding)"
        return timed(name, enc_fwd)(*a, **k)
    m.encoder.forward = enc
    m.decode = timed("decode (incl. its encoder)", m.decode)
    wt.log_mel_spectrogram = timed("mel", wt.log_mel_spectrogram)
    awt = wt.add_word_timestamps

    def align(*a, **k):
        CTX["in_align"] = True
        try:
            return timed("word timestamps (incl. its encoder)", awt)(*a, **k)
        finally:
            CTX["in_align"] = False
    wt.add_word_timestamps = align

    # record the windows GATE asks for
    calls = []
    orig = asr.transcribe

    def rec(audio, *, start_time=0.0, prompt=None):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = orig(audio, start_time=start_time, prompt=prompt)
        torch.cuda.synchronize()
        calls.append((np.array(audio, copy=True), prompt, time.perf_counter() - t))
        return out
    asr.transcribe = rec

    dur = 0.0
    for s in streams:
        simulate(s.audio, make_policy("gate"), asr, block_s=0.02)
        dur += len(s.audio) / 16000
    asr.transcribe = orig
    total = sum(c[2] for c in calls)
    seg = N["decode (incl. its encoder)"]
    lines = [f"{len(streams)} streams, {dur:.0f} s audio, {len(calls)} transcribe calls, "
             f"mean window {np.mean([len(c[0]) for c in calls]) / 16000:.2f} s",
             f"recogniser time {total:.1f} s  -> load {total / dur:.3f}",
             f"decode passes {seg} ({seg / len(calls):.2f} per call; >1 means fallback or >1 segment)", ""]
    for k in sorted(T, key=T.get, reverse=True):
        lines.append(f"  {k:38s} {T[k]:7.1f} s  {100 * T[k] / total:5.1f}%  calls {N[k]}")

    # replay the same windows with one change at a time
    wt.log_mel_spectrogram = whisper.audio.log_mel_spectrogram
    del m.decode  # back to the class's bound method
    m.encoder.forward = enc_fwd
    wt.add_word_timestamps = awt

    def replay(**over):
        kw = dict(language="en", beam_size=None, best_of=5, temperature=asr.temperature, word_timestamps=True,
                  condition_on_previous_text=False, fp16=False, verbose=None)
        kw.update(over)
        torch.manual_seed(0)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for a, p, _ in calls:
            if len(a) >= asr.min_samples:
                m.transcribe(a.astype(np.float32), initial_prompt=p or None, **kw)
        torch.cuda.synchronize()
        return time.perf_counter() - t
    lines.append("\nreplay of the same windows (load = time / audio):")
    variants = [("as run (greedy, fp32, word timestamps, fallback)", {}),
                ("no word timestamps", {"word_timestamps": False}),
                ("no temperature fallback", {"temperature": 0.0}),
                ("fp16", {"fp16": True}),
                ("fp16, no word timestamps, no fallback", {"fp16": True, "word_timestamps": False, "temperature": 0.0})]
    for name, over in variants:
        t = replay(**over)
        lines.append(f"  {name:52s} {t:7.1f} s  load {t / dur:.3f}")
    text = "\n".join(lines)
    print(text)
    Path("results/profile-torch.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
