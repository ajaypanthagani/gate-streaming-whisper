"""How often does the speaker leave a short gap, and is it between words?"""
import numpy as np
from pathlib import Path
from sasr.data import list_utterances, load_alignments, build_streams

SR, HOP = 16000, 0.01
ali = load_alignments(Path("data/alignments/test-clean.json"))
streams = list(build_streams(list_utterances(Path("data"), "test-clean"), ali, max_stream_s=120, max_streams=20))
rng = np.random.default_rng(0)

def frame_db(x):
    n = int(HOP * SR); w = int(0.025 * SR)
    m = (len(x) - w) // n
    idx = np.arange(w)[None, :] + n * np.arange(m)[:, None]
    f = x[idx] * np.hanning(w)
    return 10 * np.log10((f ** 2).mean(1) + 1e-10)

def runs_of(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0]); s = np.flatnonzero(d == 1); e = np.flatnonzero(d == -1)
    return list(zip(s, e))

dur = sum(len(s.audio) for s in streams) / SR
print(f"{len(streams)} streams, {dur/60:.1f} min")
for frac in [0.2, 0.3]:          # threshold: floor + frac * (speech level - floor)
  for L in [0.05, 0.08, 0.10, 0.15, 0.20]:
    n_gap = n_between = n_rand_between = 0
    for st in streams:
        db = frame_db(st.audio.astype(np.float32))
        floor, top = np.percentile(db, 10), np.percentile(db, 95)
        low = db < floor + frac * (top - floor)
        starts = np.array(sorted(w.start for w in st.words))
        T = len(db) * HOP
        for a, b in runs_of(low):
            g0, g1 = a * HOP, b * HOP
            if g1 - g0 < L or g0 < 0.3 or g1 > T - 0.3: continue
            # skip long pauses: we want short gaps inside speech, plus count them separately
            n_gap += 1
            near = lambda x0, x1: np.any((starts >= x0 - 0.05) & (starts <= x1 + 0.12))
            n_between += near(g0, g1)
            r0 = rng.uniform(0.3, T - 0.3 - (g1 - g0)); n_rand_between += near(r0, r0 + (g1 - g0))
    print(f"thr {frac:.1f} gap>={L*1000:3.0f} ms: {n_gap:5d} gaps, one every {dur/max(n_gap,1):4.2f} s; "
          f"next to a word start {100*n_between/max(n_gap,1):3.0f}% (random spans of same length: {100*n_rand_between/max(n_gap,1):3.0f}%)")
