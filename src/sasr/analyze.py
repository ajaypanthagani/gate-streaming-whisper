"""Plot the WER-latency trade-off and list the Pareto-optimal policies.

    sasr-analyze results/pilot                    # x = mean latency
    sasr-analyze results/pilot --x lat_p90
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


def load_summary(run_dir: Path) -> list[dict]:
    with (run_dir / "summary.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k not in ("policy", "family"):
                r[k] = float(v)
    return rows


def pareto_front(rows: list[dict], x: str, y: str = "wer") -> list[dict]:
    """Rows not beaten on both x and y by any other row (lower is better for both)."""
    pts = sorted((r for r in rows if not (math.isnan(r[x]) or math.isnan(r[y]))), key=lambda r: (r[x], r[y]))
    front, best = [], math.inf
    for r in pts:
        if r[y] < best:
            front.append(r)
            best = r[y]
    return front


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="sasr-analyze")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--x", default="lat_mean", help="latency column: lat_mean, lat_p50, lat_p90, lat_p99")
    args = p.parse_args(argv)

    rows = load_summary(args.run_dir)
    front = pareto_front(rows, args.x)
    print(f"Pareto front ({args.x} vs WER):")
    print(f"| policy | WER | {args.x} (s) | RTF |\n|---|---|---|---|")
    for r in front:
        print(f"| `{r['policy']}` | {r['wer']:.2%} | {r[args.x]:.2f} | {r['rtf']:.2f} |")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(install the 'plot' extra for the figure)")
        return
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    families = sorted({r["family"] for r in rows})
    markers = dict(zip(families, "osD^v<>"))
    for fam in families:
        fr = [r for r in rows if r["family"] == fam]
        ax.scatter([r[args.x] for r in fr], [100 * r["wer"] for r in fr], label=fam,
                   marker=markers[fam], s=22, alpha=0.8)
    ax.plot([r[args.x] for r in front], [100 * r["wer"] for r in front], color="0.3", lw=1, ls="--",
            label="Pareto front", zorder=0)
    ax.set_xlabel(f"{args.x.replace('lat_', 'latency ')} (s)")
    ax.set_ylabel("WER (%)")
    # log axes: broken configs (WER > 100%, latency of minutes) would squash the rest
    ax.set_xscale("log")
    ax.set_yscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    nice = [0.5, 1, 2, 3, 5, 10, 20, 30, 50, 100, 200]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator(nice))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out = args.run_dir / f"pareto_{args.x}.png"
    fig.savefig(out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
