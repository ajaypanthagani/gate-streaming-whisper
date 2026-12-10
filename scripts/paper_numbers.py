"""Numbers and figures for the paper (paper/main.tex).

    uv run --no-sync python scripts/paper_numbers.py

Reads results/final-small-testclean (all of test-clean) and the 20-stream
control run, writes paper/numbers.json and paper/figs/*.pdf, and prints the
tables. Paired bootstrap over speakers, 10,000 resamples, seed 0. The trade-off
figure also shows the ablations if paper/ablation_numbers.json exists.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FINAL = Path("results/final-small-testclean/runs.jsonl")
PILOT = Path("results/pilot-small-gapedge/runs.jsonl")   # the 20 streams used during design
OUT = Path("paper")
NAMES = {
    "gate()": "GATE",
    "local_agreement(dedup=overlap,min_chunk_s=1.0,n=2,use_prompt=False)": "LA 1 s",
    "local_agreement(dedup=overlap,min_chunk_s=2.0,n=2,use_prompt=False)": "LA 2 s",
    "pause_agreement(conf=0.5,conf_edge_s=0.5,keep_s=2.0,min_chunk_s=2.0,pause_s=0.4,use_prompt=False)": "Edge+pause",
    "fixed(chunk_s=10000.0)": "Offline",
}
ORDER = ["Offline", "LA 2 s", "LA 1 s", "Edge+pause", "GATE"]


def load(path: Path) -> dict[str, dict[str, dict]]:
    by: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    for line in path.open():
        r = json.loads(line)
        by[NAMES.get(r["policy"], r["policy"])][r["stream"]] = r
    return by


def wer(rs, k=("sub", "del", "ins")):
    return 100 * sum(sum(r[x] for x in k) for r in rs) / sum(r["ref_words"] for r in rs)


def lat(rs):
    return float(np.mean(np.concatenate([r["latencies"] for r in rs])))


def p90(rs):
    return float(np.percentile(np.concatenate([r["latencies"] for r in rs]), 90))


def load_(rs):
    return sum(r["compute_s"] for r in rs) / sum(r["duration_s"] for r in rs)


def per_min(rs):
    return 60 * sum(r["n_decodes"] for r in rs) / sum(r["duration_s"] for r in rs)


def dec_ratio(rs):
    return sum(r["decoded_audio_s"] for r in rs) / sum(r["duration_s"] for r in rs)


METRICS = {"wer": wer, "sub": lambda r: wer(r, ("sub",)), "del": lambda r: wer(r, ("del",)),
           "ins": lambda r: wer(r, ("ins",)), "lat": lat, "p90": p90, "load": load_,
           "dec_per_min": per_min, "dec_ratio": dec_ratio}


def table(by, streams):
    return {p: {m: f([by[p][s] for s in streams]) for m, f in METRICS.items()} for p in ORDER if p in by}


def speaker(stream_id):
    return stream_id.split("-")[0]


def paired(by, streams, a, b, n_boot=10000, seed=0):
    """Paired bootstrap that resamples whole speakers (streams of one speaker
    are correlated). Returns [point, lo, hi, two-sided p] per metric."""
    rng = np.random.default_rng(seed)
    A = [by[a][s] for s in streams]
    B = [by[b][s] for s in streams]
    groups = collections.defaultdict(list)
    for i, s in enumerate(streams):
        groups[speaker(s)].append(i)
    G = list(groups.values())
    out = {}
    idx = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(G), len(G))
        idx.append([i for g in pick for i in G[g]])
    for m in ("wer", "sub", "del", "ins", "lat", "load"):
        f = METRICS[m]
        d = np.array([f([A[i] for i in ix]) - f([B[i] for i in ix]) for ix in idx])
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        out[m] = [f(A) - f(B), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(p)]
    tot = lambda r: r["sub"] + r["del"] + r["ins"]  # noqa: E731
    out["streams_better_worse"] = [sum(tot(x) < tot(y) for x, y in zip(A, B)), sum(tot(x) > tot(y) for x, y in zip(A, B))]
    return out


def fig_tradeoff(t, path, extra=None):
    """WER vs latency; marker area proportional to load. ``extra``: ablation
    policies (scripts/ablation_numbers.py), drawn hollow."""
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    style = {"LA 2 s": ("#4C72B0", "s"), "LA 1 s": ("#4C72B0", "D"), "Edge+pause": ("#8C8C8C", "^"), "GATE": ("#C44E52", "o")}
    # label offsets (dx, dy, ha)
    place = {"LA 2 s": (0.17, 0.0, "left"), "LA 1 s": (-0.22, -0.02, "right"),
             "Edge+pause": (-0.16, 0.0, "right"), "GATE": (-0.17, 0.0, "right"),
             "Edge": (0.05, 0.085, "center"), "NoGap 2s": (0.18, 0.0, "left"), "NoGap 3s": (0.0, -0.085, "center")}
    pts = [(p, t[p], c, mk, True) for p, (c, mk) in style.items()]
    xstyle = {"Edge": ("#8C8C8C", "v"), "NoGap 2s": ("#C44E52", "p"), "NoGap 3s": ("#C44E52", "h")}
    pts += [(p, extra[p], c, mk, False) for p, (c, mk) in xstyle.items() if extra and p in extra]
    for p, r, c, mk, filled in pts:
        ax.scatter(r["lat"], r["wer"], s=550 * r["load"], marker=mk, linewidth=0.8, zorder=3,
                   **({"color": c, "alpha": 0.75, "edgecolor": "black"} if filled else {"facecolor": "none", "edgecolor": c}))
        dx, dy, ha = place[p]
        name = {"NoGap 2s": "no gaps, 2 s", "NoGap 3s": "no gaps, 3 s", "Edge": "Edge (no pause)"}.get(p, p)
        ax.annotate(f"{name}\nload {r['load']:.2f}", (r["lat"] + dx, r["wer"] + dy), fontsize=6, ha=ha, va="center",
                    zorder=4, bbox={"fc": "white", "ec": "none", "pad": 0.4, "alpha": 0.85})
    ax.axhline(t["Offline"]["wer"], color="black", lw=0.7, ls="--")
    ax.text(5.1, t["Offline"]["wer"] + 0.01, "offline", fontsize=6.5, ha="right", va="bottom")
    ax.set_xlabel("mean word latency (s), compute included")
    ax.set_ylabel("WER (%)")
    ax.set_xlim(1.45, 5.2)
    ax.set_ylim(2.68, 3.32)
    ax.tick_params(labelsize=7)
    ax.xaxis.label.set_size(7.5)
    ax.yaxis.label.set_size(7.5)
    ax.grid(alpha=0.3, lw=0.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(path)
    fig.savefig(Path(path).with_suffix(".png"), dpi=200)
    plt.close(fig)


def fig_cdf(by, streams, path):
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    style = {"LA 2 s": ("#4C72B0", "-"), "LA 1 s": ("#4C72B0", "--"), "Edge+pause": ("#8C8C8C", "-"), "GATE": ("#C44E52", "-")}
    for p, (c, ls) in style.items():
        L = np.sort(np.concatenate([by[p][s]["latencies"] for s in streams]))
        ax.plot(L, np.arange(1, len(L) + 1) / len(L), color=c, ls=ls, lw=1.2, label=p)
    ax.set_xlim(0, 8)
    ax.set_xlabel("word latency (s)")
    ax.set_ylabel("fraction of words")
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    ax.tick_params(labelsize=7)
    ax.xaxis.label.set_size(7.5)
    ax.yaxis.label.set_size(7.5)
    ax.grid(alpha=0.3, lw=0.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    by = load(FINAL)
    allS = sorted(set.intersection(*(set(v) for v in by.values())))
    pilot = {json.loads(l)["stream"] for l in PILOT.open()}
    held = [s for s in allS if s not in pilot]
    res = {"n_streams": len(allS), "n_heldout": len(held),
           "words": sum(by["GATE"][s]["ref_words"] for s in allS),
           "hours": sum(by["GATE"][s]["duration_s"] for s in allS) / 3600,
           "coverage": {p: sum(len(by[p][s]["latencies"]) for s in allS) / sum(by[p][s]["ref_words"] for s in allS) for p in ORDER},
           "all": table(by, allS), "heldout": table(by, held), "paired_all": {}, "paired_heldout": {}}
    for b in ("Edge+pause", "LA 1 s", "LA 2 s", "Offline"):
        res["paired_all"][b] = paired(by, allS, "GATE", b)
        res["paired_heldout"][b] = paired(by, held, "GATE", b)
    res["paired_all"]["LA 2 s vs Offline"] = paired(by, allS, "LA 2 s", "Offline")
    (OUT / "figs").mkdir(parents=True, exist_ok=True)
    (OUT / "numbers.json").write_text(json.dumps(res, indent=1))
    abl = OUT / "ablation_numbers.json"     # written by scripts/ablation_numbers.py
    fig_tradeoff(res["all"], OUT / "figs" / "tradeoff.pdf", json.loads(abl.read_text())["all"] if abl.exists() else None)
    fig_cdf(by, allS, OUT / "figs" / "latency_cdf.pdf")
    print(f"{res['n_streams']} streams ({res['hours']:.2f} h, {res['words']} words); held-out {res['n_heldout']}")
    for part in ("all", "heldout"):
        print(f"\n[{part}] policy    WER  sub  del  ins   lat   p90  load dec/min dec_ratio")
        for p, r in res[part].items():
            print(f"{p:9s} {r['wer']:5.2f} {r['sub']:4.2f} {r['del']:4.2f} {r['ins']:4.2f} {r['lat']:5.2f} {r['p90']:5.2f} {r['load']:5.2f} {r['dec_per_min']:5.1f} {r['dec_ratio']:5.2f}")
        for b, d in res["paired_" + part].items():
            print(f"  GATE - {b:16s}" if " vs " not in b else f"  {b:23s}",
                  "  ".join(f"{m} {v[0]:+.2f} [{v[1]:+.2f},{v[2]:+.2f}] p={v[3]:.3f}" for m, v in d.items() if m != "streams_better_worse"),
                  "better/worse", d["streams_better_worse"])
    print("coverage", {k: round(v, 3) for k, v in res["coverage"].items()})


if __name__ == "__main__":
    main()
