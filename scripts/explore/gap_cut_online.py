"""Is Whisper's last word more reliable when the window ends where GATE decodes?

Decode 4 s windows that end (a) at a random time, (b) where GATE's online
GapDetector would schedule a gap decode (gap start + 150 ms). Report how often
the last hypothesis word is one of the last two reference words before the
window end. Same 20 test-clean streams as the pilot (development data).

    uv run --no-sync python scripts/explore/gap_cut_online.py
"""
import tomllib
from pathlib import Path

import numpy as np

from sasr.asr import make_recognizer
from sasr.data import build_streams, list_utterances, load_alignments
from sasr.metrics import get_normalizer
from sasr.vad import GapDetector

SR, WIN, G, PER_STREAM = 16000, 4.0, 0.15, 15
cfg = tomllib.load(open("configs/final_test.toml", "rb"))
asr = make_recognizer(dict(cfg["asr"]))
asr.warmup()
asr.reset(0)
norm = get_normalizer("whisper")
ali = load_alignments(Path("data/alignments/test-clean.json"))
streams = list(build_streams(list_utterances(Path("data"), "test-clean"), ali, max_stream_s=120, max_streams=20))
rng = np.random.default_rng(1)


def toks(s):
    return norm(s).split()


def online_ends(st):
    det = GapDetector(gap_s=G)
    ends = []
    for i in range(0, len(st.audio), 320):            # 20 ms blocks, as in the simulator
        ends += [g + G for g in det.process(st.audio[i:i + 320])]
    return [t for t in ends if t > WIN + 0.5 and t < len(st.audio) / SR]


def last_ok(st, t):
    hyp = asr.transcribe(st.audio[int((t - WIN) * SR):int(t * SR)], start_time=t - WIN)
    ref = [w for w in st.words if w.start >= t - WIN + 0.15 and w.start < t - 0.03]
    rt, ht = toks(" ".join(w.text for w in ref)), toks(" ".join(w.text for w in hyp))
    return bool(ht) and ht[-1] in rt[-2:]


for name, pick in [("random", lambda st: list(rng.uniform(WIN + 0.5, len(st.audio) / SR - 0.5, PER_STREAM))
                    if len(st.audio) / SR > WIN + 1.5 else []),
                   ("online gap 150 ms", online_ends)]:
    ok = n = 0
    for st in streams:
        ts = pick(st)
        if len(ts) > PER_STREAM:
            ts = list(rng.choice(ts, PER_STREAM, replace=False))
        for t in ts:
            ok += last_ok(st, t)
            n += 1
    p = ok / n
    se = (p * (1 - p) / n) ** 0.5
    print(f"{name:18s} n={n:3d}  last word correct {100 * p:5.1f}%  (95% CI {100 * (p - 1.96 * se):.1f}-{100 * (p + 1.96 * se):.1f})", flush=True)
