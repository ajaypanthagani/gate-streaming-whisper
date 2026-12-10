"""Apply the pre-registered selection rule (configs/dev_tune.toml) and compare
the chosen GATE setting with the baselines, paired over dev streams."""
import json, collections, numpy as np
rng = np.random.default_rng(0)
by = collections.defaultdict(dict)
for l in open("results/dev-small-tune/runs.jsonl"):
    r = json.loads(l); by[r["policy"]][r["stream"]] = r
S = sorted(set.intersection(*(set(v) for v in by.values()))); n = len(S)
B = [rng.integers(0, n, n) for _ in range(2000)]
def W(R, ix, k=("sub", "del", "ins")): return 100 * sum(sum(R[i][x] for x in k) for i in ix) / sum(R[i]["ref_words"] for i in ix)
def La(R, ix): return float(np.mean(np.concatenate([R[i]["latencies"] for i in ix])))
def Ld(R, ix): return sum(R[i]["compute_s"] for i in ix) / sum(R[i]["duration_s"] for i in ix)
EDGE = "pause_agreement(conf=0.5,conf_edge_s=0.5,keep_s=2.0,min_chunk_s=2.0,pause_s=0.4,use_prompt=False)"
LA1 = "local_agreement(dedup=overlap,min_chunk_s=1.0,n=2,use_prompt=False)"
LA2 = "local_agreement(dedup=overlap,min_chunk_s=2.0,n=2,use_prompt=False)"
R = {p: [by[p][s] for s in S] for p in by}
A = range(n)
print(f"{n} dev streams, {sum(r['ref_words'] for r in R[EDGE])} words")
print(f"{'policy':40s}  WER   sub  del  ins   lat   p90  load")
for p in by:
    L = np.concatenate([r["latencies"] for r in R[p]])
    print(f"{p[:40]:40s} {W(R[p],A):5.2f} {W(R[p],A,('sub',)):4.2f} {W(R[p],A,('del',)):4.2f} {W(R[p],A,('ins',)):4.2f}  {L.mean():4.2f} {np.percentile(L,90):5.2f}  {Ld(R[p],A):.2f}")
e_lat, e_load = La(R[EDGE], A), Ld(R[EDGE], A)
ok = [p for p in by if p.startswith("gate") and La(R[p], A) <= e_lat and Ld(R[p], A) <= e_load]
print(f"\nedge on dev: latency {e_lat:.2f} s, load {e_load:.2f}; GATE settings passing the filter: {ok}")
best = min(ok, key=lambda p: W(R[p], A))
ties = [p for p in ok if W(R[p], A) - W(R[best], A) <= 0.05]
chosen = min(ties, key=lambda p: Ld(R[p], A))
print(f"lowest WER: {best}; within 0.05: {ties}; CHOSEN: {chosen}")
def ci(f, a, b):
    d = [f(a, i) - f(b, i) for i in B]
    return f"{f(a,A)-f(b,A):+.2f} [{np.percentile(d,2.5):+.2f},{np.percentile(d,97.5):+.2f}]"
ins = lambda X, i: W(X, i, ("ins",))
for name, base in [("edge", EDGE), ("LA 2 s", LA2), ("LA 1 s", LA1)]:
    g, b = R[chosen], R[base]
    print(f"{chosen} - {name}: dWER {ci(W,g,b)}  dIns {ci(ins,g,b)}  dLat {ci(La,g,b)}  dLoad {ci(Ld,g,b)}")
