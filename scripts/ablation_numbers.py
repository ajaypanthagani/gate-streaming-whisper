"""Ablations on test-clean (configs/ablation_test.toml) against the final run.

    uv run --no-sync python scripts/ablation_numbers.py

Pairs results/ablation-small-testclean with results/final-small-testclean on
the streams both have, prints the table for all and for held-out streams, and
paired speaker bootstraps (10,000 resamples, seed 0) with Holm over the WER
tests. Writes paper/ablation_numbers.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from paper_numbers import FINAL, NAMES, PILOT, load, paired, table  # noqa: E402

import paper_numbers  # noqa: E402

ABL = Path("results/ablation-small-testclean/runs.jsonl")
ABL_NAMES = {
    "pause_agreement(conf=0.5,conf_edge_s=0.5,keep_s=2.0,min_chunk_s=2.0,pause_s=inf,use_prompt=False)": "Edge",
    "gap_agreement(conf=0.5,edge_s=0.5,max_buffer_s=5.0,max_wait_s=2.0,use_gaps=False,use_prompt=False)": "NoGap 2s",
    "gap_agreement(conf=0.5,edge_s=0.5,max_buffer_s=15.0,max_wait_s=3.0,use_gaps=False,use_prompt=False)": "NoGap 3s",
}
ORDER = ["Offline", "LA 2 s", "LA 1 s", "Edge+pause", "Edge", "NoGap 2s", "NoGap 3s", "GATE"]
TESTS = [("GATE", "Edge"), ("GATE", "NoGap 2s"), ("GATE", "NoGap 3s"), ("Edge", "Edge+pause"),
         ("Edge", "LA 1 s"), ("Edge", "LA 2 s")]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def main() -> None:
    NAMES.update(ABL_NAMES)
    paper_numbers.ORDER = ORDER
    by = load(FINAL)
    for p, d in load(ABL).items():
        by[p] = d
    allS = sorted(set.intersection(*(set(by[p]) for p in ORDER)))
    pilot = {json.loads(l)["stream"] for l in PILOT.open()}
    held = [s for s in allS if s not in pilot]
    res = {"n_streams": len(allS), "n_heldout": len(held)}
    print(f"{len(allS)} streams, {len(held)} held-out")
    for part, ss in (("all", allS), ("heldout", held)):
        t = table(by, ss)
        res[part] = t
        print(f"\n[{part}] policy      WER  sub  del  ins   lat   p90  load dec/min audio")
        for p, r in t.items():
            print(f"{p:11s} {r['wer']:5.2f} {r['sub']:4.2f} {r['del']:4.2f} {r['ins']:4.2f} {r['lat']:5.2f} "
                  f"{r['p90']:5.2f} {r['load']:5.2f} {r['dec_per_min']:5.1f} {r['dec_ratio']:5.2f}")
        pr = {f"{a} - {b}": paired(by, ss, a, b) for a, b in TESTS}
        adj = holm([d["wer"][3] for d in pr.values()])
        for (k, d), h in zip(pr.items(), adj):
            d["wer_holm_p"] = h
            print(f"  {k:20s}", "  ".join(f"{m} {v[0]:+.2f} [{v[1]:+.2f},{v[2]:+.2f}] p={v[3]:.3f}"
                                         for m, v in d.items() if m in ("wer", "del", "ins", "lat", "load")),
                  f"holm={h:.3f}")
        res["paired_" + part] = pr
    Path("paper/ablation_numbers.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
