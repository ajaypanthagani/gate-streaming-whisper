"""Paired bootstrap (2000 resamples over streams) of GATE vs the baselines in
results/final-small-testclean (configs/final_test.toml)."""
import json, collections, numpy as np
rng = np.random.default_rng(0)
by = collections.defaultdict(dict)
for l in open("results/final-small-testclean/runs.jsonl"):
    r = json.loads(l); by[r["policy"]][r["stream"]] = r
S = sorted(set.intersection(*(set(v) for v in by.values()))); n = len(S)
B = [rng.integers(0, n, n) for _ in range(2000)]
def W(R, ix, k=("sub","del","ins")): return 100*sum(sum(R[i][x] for x in k) for i in ix)/sum(R[i]["ref_words"] for i in ix)
def La(R, ix): return float(np.mean(np.concatenate([R[i]["latencies"] for i in ix])))
def Ld(R, ix): return sum(R[i]["compute_s"] for i in ix)/sum(R[i]["duration_s"] for i in ix)
R = {p: [by[p][s] for s in S] for p in by}; A = range(n)
G = [p for p in by if p.startswith("gate")][0]
names = {G:"GATE"}
for p in by:
    if "min_chunk_s=1.0" in p and p.startswith("local"): names[p]="LA 1 s"
    elif p.startswith("local"): names[p]="LA 2 s"
    elif p.startswith("pause"): names[p]="edge"
    elif p.startswith("fixed"): names[p]="offline"
print(f"{n} complete streams of 213, {sum(r['ref_words'] for r in R[G])} words")
for p in by:
    print(f"{names[p]:8s} WER {W(R[p],A):5.2f}  ins {W(R[p],A,('ins',)):4.2f}  lat {La(R[p],A):5.2f}  load {Ld(R[p],A):.2f}")
def ci(f,a,b):
    d=[f(a,i)-f(b,i) for i in B]; return f"{f(a,A)-f(b,A):+.2f} [{np.percentile(d,2.5):+.2f},{np.percentile(d,97.5):+.2f}]"
for p in by:
    if p==G or names[p]=="offline": continue
    print(f"GATE - {names[p]:6s}: dWER {ci(W,R[G],R[p])}  dLat {ci(La,R[G],R[p])}  dLoad {ci(Ld,R[G],R[p])}")
