"""Does decoding at an energy gap make Whisper's last word more reliable?
Decode 4 s windows that end (a) in the middle of a short gap, (b) at a random time.
Score the window WER and whether the last hypothesis word is a real reference word."""
import re, tomllib, numpy as np
from pathlib import Path
from sasr.data import list_utterances, load_alignments, build_streams
from sasr.asr import make_recognizer
from sasr.metrics import word_errors, get_normalizer

SR, HOP, WIN = 16000, 0.01, 4.0
cfg = tomllib.load(open("configs/pilot.toml", "rb"))
asr = make_recognizer(dict(cfg["asr"])); asr.warmup(); asr.reset(0)
norm = get_normalizer("whisper")
ali = load_alignments(Path("data/alignments/test-clean.json"))
streams = list(build_streams(list_utterances(Path("data"), "test-clean"), ali, max_stream_s=120, max_streams=20))
rng = np.random.default_rng(1)
toks = lambda s: norm(s).split()

def frame_db(x):
    n = int(HOP * SR); w = int(0.025 * SR); m = (len(x) - w) // n
    idx = np.arange(w)[None, :] + n * np.arange(m)[:, None]
    return 10 * np.log10(((x[idx] * np.hanning(w)) ** 2).mean(1) + 1e-10)

def gaps(st, L, maxlen=0.4):
    db = frame_db(st.audio.astype(np.float32)); floor, top = np.percentile(db, 10), np.percentile(db, 95)
    low = np.r_[0, (db < floor + 0.3 * (top - floor)).astype(int), 0]; d = np.diff(low)
    out = []
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        g0, g1 = a * HOP, b * HOP
        if L <= g1 - g0 <= maxlen and g0 > WIN + 0.5:   # short gaps inside speech, not long pauses
            out.append((g0 + g1) / 2)
    return out

def score(st, t):
    a = st.audio[int((t - WIN) * SR):int(t * SR)]
    hyp = asr.transcribe(a, start_time=t - WIN)
    ref = [w for w in st.words if w.start >= t - WIN + 0.15 and w.start < t - 0.03]
    rt, ht = toks(" ".join(w.text for w in ref)), toks(" ".join(w.text for w in hyp))
    e = word_errors(" ".join(w.text for w in ref), " ".join(w.text for w in hyp), norm)
    last_ok = bool(ht) and ht[-1] in rt[-2:]
    return e.sub + e.dele + e.ins, e.ref, last_ok

res = {}
for name, pick in [("gap>=80ms", lambda st: gaps(st, 0.08)), ("gap>=150ms", lambda st: gaps(st, 0.15)),
                   ("random", lambda st: list(rng.uniform(WIN + 0.5, len(st.audio) / SR - 0.5, 15)) if len(st.audio) / SR > WIN + 1.5 else [])]:
    errs = refs = ok = n = 0
    for st in streams:
        ts = pick(st)
        if len(ts) > 15: ts = list(rng.choice(ts, 15, replace=False))
        for t in ts:
            E, R, L = score(st, t); errs += E; refs += R; ok += L; n += 1
    res[name] = (n, 100 * errs / refs, 100 * ok / n)
    print(f"{name:11s} n={n:3d}  window WER {100*errs/refs:5.2f}%   last word correct {100*ok/n:5.1f}%", flush=True)
