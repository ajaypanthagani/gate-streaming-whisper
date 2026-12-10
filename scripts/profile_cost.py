"""Where does a Whisper call's time go? Encoder (fixed: input padded to 30 s)
vs decoder (grows with the words in the window, the beam and fallbacks).

    uv run --no-sync python scripts/profile_cost.py [model] [compute_type]

Prints one row per window length: encoder-only time, and full transcribe
time at beam 5 (+fallback) and greedy. Run it with the GPU otherwise idle."""
import sys
import time
from pathlib import Path

import numpy as np

from sasr.asr import FasterWhisperRecognizer
from sasr.data import build_streams, list_utterances, load_alignments


def best_of(fn, k=5):
    ts = []
    for _ in range(k):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "small.en"
    ctype = sys.argv[2] if len(sys.argv) > 2 else "int8_float32"
    ali = load_alignments(Path("data/alignments/test-clean.json"))
    stream = next(iter(build_streams(list_utterances(Path("data"), "test-clean"), ali, max_stream_s=60, max_streams=1)))
    beam5 = FasterWhisperRecognizer(model, "cuda", ctype, beam_size=5)
    greedy = FasterWhisperRecognizer(model, "cuda", ctype, beam_size=1)
    greedy.model = beam5.model                      # share weights
    beam5.warmup()
    fe = beam5.model.feature_extractor
    from faster_whisper.audio import pad_or_trim
    print(f"model {model} {ctype}; stream {stream.id}")
    print(f"{'window':>7} {'words':>5} {'encoder':>8} {'beam5':>7} {'greedy':>7}  (seconds, median of 5)")
    for L in [1, 2, 4, 8, 15, 28]:
        audio = stream.audio[: L * 16000]
        feats = pad_or_trim(fe(audio))
        enc = best_of(lambda: beam5.model.encode(feats))
        n = len(beam5.transcribe(audio))
        b5 = best_of(lambda: beam5.transcribe(audio))
        g = best_of(lambda: greedy.transcribe(audio))
        print(f"{L:>6}s {n:>5} {enc:>8.3f} {b5:>7.3f} {g:>7.3f}")


if __name__ == "__main__":
    main()
