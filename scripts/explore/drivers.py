"""What drives GPU load and latency? Pooled over every streaming run so far."""
import json, glob, numpy as np, collections
rows = []
for f in glob.glob("results/pilot-small*/runs.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r["n_decodes"] and not r["policy"].startswith("fixed(chunk_s=10000"):
            rows.append(r)
# GPU: compute per stream = a * calls + b * decoded audio  (per run, least squares)
X = np.array([[r["n_decodes"], r["decoded_audio_s"]] for r in rows]); y = np.array([r["compute_s"] for r in rows])
(a, b), *_ = np.linalg.lstsq(X, y, rcond=None)
pred = X @ [a, b]; r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
print(f"compute ~ {a:.3f} s per call + {b:.4f} s per second of audio decoded   (R2 {r2:.2f}, {len(rows)} runs)")
by = collections.defaultdict(list)
for r in rows: by[r["policy"]].append(r)
print(f"\n{'policy':92s} calls/min  s/call  avg_buf  load  lat")
for p, rs in sorted(by.items(), key=lambda kv: -np.mean([r['compute_s']/r['duration_s'] for r in kv[1]])):
    dur = sum(r["duration_s"] for r in rs); n = sum(r["n_decodes"] for r in rs)
    lat = np.concatenate([r["latencies"] for r in rs]) if any(len(r["latencies"]) for r in rs) else np.array([np.nan])
    if "no_prompt" in p: continue
    if not ("local_agreement" in p or "use_prompt=False" in p or "gap_agreement" in p): continue
    print(f"{p[:92]:92s} {60*n/dur:6.1f}  {sum(r['compute_s'] for r in rs)/n:5.2f}  {sum(r['decoded_audio_s'] for r in rs)/n:5.1f}  {sum(r['compute_s'] for r in rs)/dur:4.2f}  {np.mean(lat):4.2f}")
