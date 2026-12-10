"""SimulStreaming comparison on test-clean (PLAN.md, pre-registration 8 Dec 2026).

    uv run --no-sync python scripts/simul_numbers.py

Pre-registered tests:
  primary   GATE (faster-whisper, beam 5)  vs SimulStreaming (PyTorch, greedy)   system level
  secondary GATE (PyTorch, beam 5)         vs SimulStreaming (PyTorch, greedy)
  secondary GATE (PyTorch, beam 5)         vs LA 1 s (PyTorch, beam 5)           same engine
Post-hoc:
            GATE (PyTorch, greedy)         vs SimulStreaming (PyTorch, greedy)   same engine and decoding

Paired speaker bootstrap (10,000 resamples, seed 0), Holm over the four WER
tests. Writes paper/simul_numbers.json and results/simul-numbers.txt.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from paper_numbers import FINAL, METRICS, NAMES, load, speaker  # noqa: E402
from ablation_numbers import holm  # noqa: E402

RUNS = {
    "fw": FINAL,
    "pt": Path("results/final-torch-policies/runs.jsonl"),
    "pt-greedy": Path("results/final-torch-gate-greedy/runs.jsonl"),
    "simul": Path("results/final-torch-simul-beam1-fix/runs.jsonl"),
}
ROWS = [("GATE fw", "fw", "GATE"), ("LA 1 s fw", "fw", "LA 1 s"), ("LA 2 s fw", "fw", "LA 2 s"),
        ("GATE pt", "pt", "GATE"), ("LA 1 s pt", "pt", "LA 1 s"), ("GATE pt greedy", "pt-greedy", "GATE"),
        ("Simul pt greedy", "simul", None)]
TESTS = [("GATE fw", "Simul pt greedy", "primary"), ("GATE pt", "Simul pt greedy", "secondary"),
         ("GATE pt", "LA 1 s pt", "secondary"), ("GATE pt greedy", "Simul pt greedy", "post-hoc")]


def _lats(rs):
    return np.concatenate([r["latencies"] for r in rs])


M = dict(METRICS)
M["med"] = lambda rs: float(np.median(_lats(rs)))
M["p90"] = lambda rs: float(np.percentile(_lats(rs), 90))
M["p99"] = lambda rs: float(np.percentile(_lats(rs), 99))
PAIRED = ("wer", "sub", "del", "ins", "lat", "med", "p90", "load")


def paired(A, B, streams, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    groups = collections.defaultdict(list)
    for i, s in enumerate(streams):
        groups[speaker(s)].append(i)
    G = list(groups.values())
    idx = [[i for g in rng.integers(0, len(G), len(G)) for i in G[g]] for _ in range(n_boot)]
    out = {}
    for m in PAIRED:
        f = M[m]
        d = np.array([f([A[i] for i in ix]) - f([B[i] for i in ix]) for ix in idx])
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        out[m] = [f(A) - f(B), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(p)]
    tot = lambda r: r["sub"] + r["del"] + r["ins"]  # noqa: E731
    out["streams_better_worse"] = [sum(tot(x) < tot(y) for x, y in zip(A, B)),
                                   sum(tot(x) > tot(y) for x, y in zip(A, B))]
    return out


def main() -> None:
    src = {k: load(p) for k, p in RUNS.items()}
    by = {}
    for name, run, pol in ROWS:
        d = src[run]
        by[name] = d[pol] if pol else next(iter(d.values()))
    streams = sorted(set.intersection(*(set(v) for v in by.values())))
    lines = [f"{len(streams)} streams"]
    res = {"n_streams": len(streams), "table": {}, "paired": {}}
    lines.append(f"{'':16s}   WER  sub  del  ins   mean   med   p90   p99  load dec/min")
    for name in by:
        rs = [by[name][s] for s in streams]
        r = {m: f(rs) for m, f in M.items()}
        r["collapsed_streams"] = sorted(s for s in streams if np.mean(by[name][s]["latencies"] or [0]) > 10)
        res["table"][name] = r
        lines.append(f"{name:16s} {r['wer']:5.2f} {r['sub']:4.2f} {r['del']:4.2f} {r['ins']:4.2f} {r['lat']:6.2f} "
                     f"{r['med']:5.2f} {r['p90']:5.2f} {r['p99']:5.1f} {r['load']:5.2f} {r['dec_per_min']:6.1f}"
                     f"  mean>10s: {len(r['collapsed_streams'])}")
    pr = {}
    for a, b, kind in TESTS:
        pr[f"{a} - {b}"] = d = paired([by[a][s] for s in streams], [by[b][s] for s in streams], streams)
        d["kind"] = kind
    for (k, d), h in zip(pr.items(), holm([d["wer"][3] for d in pr.values()])):
        d["wer_holm_p"] = h
        lines.append(f"\n{k}  ({d['kind']})  better/worse streams {d['streams_better_worse']}  WER holm p={h:.4f}")
        for m in PAIRED:
            v = d[m]
            lines.append(f"   {m:5s} {v[0]:+7.3f} [{v[1]:+7.3f}, {v[2]:+7.3f}]  p={v[3]:.4f}")
    res["paired"] = pr
    text = "\n".join(lines)
    print(text)
    Path("results/simul-numbers.txt").write_text(text + "\n")
    Path("paper/simul_numbers.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
