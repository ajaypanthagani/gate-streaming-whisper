"""AMI out-of-domain check (PLAN.md, "AMI protocol", 9 Dec 2026).

    uv run --no-sync python scripts/ami_numbers.py

Per microphone (ihm: own headset, sdm: one distant array microphone, mix: sum
of all headsets): table of GATE, LA 1 s, LA 2 s, Offline, then GATE - LA 1 s and
GATE - LA 2 s with a paired speaker bootstrap (10,000 resamples, seed 0) and Holm
over all six WER tests. ihm WER counts the other speakers' crosstalk as
insertions (PLAN.md, 9 Dec): read its sub and del, not its WER. For reference, the same rows from the LibriSpeech test-clean run.
Writes results/ami-numbers.txt and results/ami_numbers.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ablation_numbers import holm  # noqa: E402
from paper_numbers import FINAL, load  # noqa: E402
from simul_numbers import M, PAIRED, paired  # noqa: E402

RUNS = {"ihm": Path("results/ami-ihm/runs.jsonl"), "sdm": Path("results/ami-sdm/runs.jsonl"),
        "mix": Path("results/ami-mix/runs.jsonl"), "LibriSpeech": FINAL}
POLICIES = ("GATE", "LA 1 s", "LA 2 s", "Offline")
TESTS = (("GATE", "LA 1 s"), ("GATE", "LA 2 s"))
COLS = ("wer", "sub", "del", "ins", "lat", "med", "p90", "load", "dec_per_min")


def main() -> None:
    lines, res, tests = [], {}, []
    for corpus, path in RUNS.items():
        if not path.exists():
            lines.append(f"{corpus}: no runs yet ({path})")
            continue
        by = load(path)
        streams = sorted(set.intersection(*(set(by[p]) for p in POLICIES if p in by)))
        res[corpus] = {"n_streams": len(streams), "table": {}, "paired": {}}
        lines.append(f"\n{corpus}: {len(streams)} streams, {sum(by['GATE'][s]['duration_s'] for s in streams) / 3600:.2f} h")
        lines.append(f"{'':10s}" + "".join(f"{c:>8s}" for c in COLS))
        for p in POLICIES:
            if p not in by:
                continue
            rs = [by[p][s] for s in streams]
            row = {c: M[c](rs) for c in COLS}
            res[corpus]["table"][p] = row
            lines.append(f"{p:10s}" + "".join(f"{row[c]:8.2f}" for c in COLS))
        if corpus == "LibriSpeech":
            continue                                   # reported in the paper; shown for comparison only
        for a, b in TESTS:
            d = paired([by[a][s] for s in streams], [by[b][s] for s in streams], streams)
            res[corpus]["paired"][f"{a} - {b}"] = d
            tests.append((corpus, f"{a} - {b}", d))
    for (corpus, name, d), h in zip(tests, holm([d["wer"][3] for _, _, d in tests])):
        d["wer_holm_p"] = h
        lines.append(f"\n{corpus}  {name}  better/worse streams {d['streams_better_worse']}  WER Holm p={h:.4f}")
        for m in PAIRED:
            v = d[m]
            lines.append(f"   {m:5s} {v[0]:+7.3f} [{v[1]:+7.3f}, {v[2]:+7.3f}]  p={v[3]:.4f}")
    text = "\n".join(lines)
    print(text)
    Path("results/ami-numbers.txt").write_text(text + "\n")
    Path("results/ami_numbers.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
