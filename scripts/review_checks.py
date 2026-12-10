"""Latency and gap-metric checks on existing logs (no decoding).

    uv run --no-sync python scripts/review_checks.py > results/review-checks.txt


1. Latency over words recognised correctly by BOTH policies (paired word sets),
   vs the paper's per-policy pooled latency (review points 7, 8).
2. Gap-window metric variants from results/gap-cut-noise.jsonl, clean condition
   (review point 3): exact last word, last-two (paper's metric), anywhere in window.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from sasr.data import build_streams, list_utterances, load_alignments  # noqa: E402
from sasr.metrics import basic_normalize, edit_ops, get_normalizer  # noqa: E402

ali = load_alignments(ROOT / "data/alignments/test-clean.json")
utts = list_utterances(ROOT / "data", "test-clean")

# ---------------------------------------------------------------- 1. paired words
runs = defaultdict(dict)
NAMES = {"gate": "GATE", "fixed": "Offline"}
for line in open(ROOT / "results/final-small-testclean/runs.jsonl", encoding="utf-8"):
    r = json.loads(line)
    p = r["params"] if isinstance(r["params"], dict) else json.loads(r["params"])
    fam = r["family"]
    if fam == "local_agreement":
        name = f"LA {p['min_chunk_s']:g} s"
    elif fam == "pause_agreement":
        name = "Edge+pause"
    else:
        name = NAMES.get(fam, fam)
    runs[r["stream"]][name] = (r["hyp"], r["latencies"])

MISMATCH = [0, 0]
def lat_by_ref(ref_words, run):
    hyp_text, lats = run
    reft = [t for w in ref_words for t in basic_normalize(w.text).split()]
    hyp = basic_normalize(hyp_text).split()
    idx = [i for op, i, j in edit_ops(reft, hyp) if op == "C"]
    MISMATCH[1] += 1
    if len(idx) != len(lats):
        MISMATCH[0] += 1
        return {}
    return dict(zip(idx, lats))                     # latencies are stored in reference order

pairs = [("GATE", "LA 1 s"), ("GATE", "LA 2 s"), ("GATE", "Edge+pause")]
acc = {pr: [] for pr in pairs}
per_policy = defaultdict(list)
spk_of = {}
n_tok = 0
for st in build_streams(utts, ali, max_stream_s=120):
    if st.id not in runs:
        continue
    lats = {k: lat_by_ref(st.words, em) for k, em in runs[st.id].items()}
    n_tok += sum(len(basic_normalize(w.text).split()) for w in st.words)
    for k, d in lats.items():
        per_policy[k] += list(d.values())
    for a, b in pairs:
        common = lats[a].keys() & lats[b].keys()
        acc[(a, b)].append((st.id.split("-")[0], np.array([lats[a][i] - lats[b][i] for i in common])))

print(f"reference tokens {n_tok}; alignment count mismatches {MISMATCH[0]} of {MISMATCH[1]}")
for k, v in per_policy.items():
    print(f"  {k:11s} correct-word coverage {len(v) / n_tok:.4f}  mean lat {np.mean(v):.3f}")
rng = np.random.default_rng(0)
for (a, b), rows in acc.items():
    spk = sorted({s for s, _ in rows})
    by = {s: np.concatenate([d for t, d in rows if t == s]) for s in spk}
    est = np.mean(np.concatenate(list(by.values())))
    boots = []
    for _ in range(10000):
        pick = rng.choice(spk, len(spk))
        boots.append(np.mean(np.concatenate([by[s] for s in pick])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    n = sum(len(d) for d in by.values())
    print(f"{a} - {b}: paired-word mean latency diff {est:+.3f} s [{lo:+.3f}, {hi:+.3f}] over {n} common words")

# ---------------------------------------------------------------- 2. gap-window metric
norm = get_normalizer("whisper")
toks = lambda s: norm(s).split()  # noqa: E731
first_chap, keep = {}, []
for u in utts:
    if u.chapter == first_chap.setdefault(u.speaker, u.chapter):
        keep.append(u)
streams = {}
for st in build_streams(keep, ali, max_stream_s=120):
    streams.setdefault(st.id.split("-")[0], st)
streams = {s.id: s for s in streams.values()}
WIN = 4.0
cnt = defaultdict(lambda: defaultdict(int))
for line in open(ROOT / "results/gap-cut-noise.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if r["cond"] != "clean" or r["kind"] == "detector":
        continue
    st = streams[r["stream"]]
    t = r["t"]
    ref = [w for w in st.words if w.start >= t - WIN + 0.15 and w.start < t - 0.03]
    rt = toks(" ".join(w.text for w in ref))
    last = r["last"]
    c = cnt[r["kind"]]
    c["n"] += 1
    c["empty"] += not last
    c["exact"] += bool(last) and bool(rt) and last == rt[-1]
    c["last2"] += bool(last) and last in rt[-2:]
    c["anywhere"] += bool(last) and last in rt
for k, c in cnt.items():
    n = c["n"]
    print(f"{k:7s} n={n}  exact last word {c['exact'] / n:.3f}  in last two {c['last2'] / n:.3f}  "
          f"in window at all {c['anywhere'] / n:.3f}  empty {c['empty'] / n:.3f}")
