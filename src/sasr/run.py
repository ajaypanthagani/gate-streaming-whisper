"""Run a policy sweep from a TOML config.

    sasr-run configs/demo.toml          # synthetic audio + oracle recogniser, no downloads
    sasr-run configs/pilot.toml         # LibriSpeech + faster-whisper

Each [[policy]] table names a policy family; any parameter given as a list is
swept, and the grid is the product of all lists. Results go to
``<output_dir>/<name>/``:

    runs.jsonl    one line per (stream, policy config); re-running resumes
    summary.csv   one row per policy config, pooled over streams
    config.toml   copy of the config used
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
import tomllib
from itertools import product
from pathlib import Path

import numpy as np

from .metrics import ErrorCounts, get_normalizer, latency_stats, word_errors, word_latencies
from .policies import make_policy
from .simulator import ComputeModel, simulate


def expand_grid(policy_cfgs: list[dict]) -> list[tuple[str, str, dict]]:
    """[[policy]] tables -> list of (policy_id, family, params)."""
    out, seen = [], set()
    for cfg in policy_cfgs:
        cfg = dict(cfg)
        family = cfg.pop("name")
        keys = sorted(cfg)
        grids = [cfg[k] if isinstance(cfg[k], list) else [cfg[k]] for k in keys]
        for combo in product(*grids):
            params = dict(zip(keys, combo))
            pid = policy_id(family, params)
            if pid not in seen:
                seen.add(pid)
                out.append((pid, family, params))
    return out


def policy_id(family: str, params: dict) -> str:
    def fmt(v):
        return json.dumps(v, sort_keys=True, separators=(",", ":")) if isinstance(v, dict) else str(v)

    return f"{family}(" + ",".join(f"{k}={fmt(params[k])}" for k in sorted(params)) + ")"


def iter_streams(cfg: dict):
    data = cfg["data"]
    source = data.get("source", "librispeech")
    if source == "synthetic":
        for seed in range(int(data.get("n_streams", 5))):
            yield synthetic(seed, data)
        return
    if source == "ami":
        from .ami import build_ami_streams
        yield from build_ami_streams(Path(data.get("root", "data/ami")), data["mic"],
                                     win_s=data.get("max_stream_s", 120.0),
                                     min_words=int(data.get("min_words", 60)),
                                     seed=int(data.get("seed", 0)), max_streams=data.get("max_streams"))
        return
    from .data import build_streams, list_utterances, load_alignments

    root = Path(data.get("root", "data"))
    utts = list_utterances(root, data["split"])
    align_path = data.get("alignments")
    alignments = load_alignments(Path(align_path)) if align_path and Path(align_path).exists() else None
    if alignments is None:
        print(f"warning: no alignments at {align_path!r}; latency will be NaN (WER still computed).\n"
              "  make them with `sasr-data pseudo-align` or `sasr-data import-alignments`.", file=sys.stderr)
    yield from build_streams(utts, alignments, max_stream_s=data.get("max_stream_s", 120.0),
                             gap_s=data.get("gap_s", 0.0), max_streams=data.get("max_streams"))


def synthetic(seed: int, data: dict):
    from .data import synthetic_stream

    return synthetic_stream(seed=seed, n_words=int(data.get("n_words", 80)))


def summarize(rows: list[dict]) -> list[dict]:
    by_policy: dict[str, list[dict]] = {}
    for r in rows:
        by_policy.setdefault(r["policy"], []).append(r)
    out = []
    for pid, rs in by_policy.items():
        err = sum((ErrorCounts(r["sub"], r["del"], r["ins"], r["ref_words"]) for r in rs), ErrorCounts())
        lat = np.concatenate([np.asarray(r["latencies"], dtype=float) for r in rs])
        dur = sum(r["duration_s"] for r in rs)
        n_timed = sum(r["timed_ref_words"] for r in rs)
        out.append({
            "policy": pid, "family": rs[0]["family"], "streams": len(rs),
            "wer": err.wer, "sub": err.sub, "del": err.dele, "ins": err.ins, "ref_words": err.ref,
            **latency_stats(lat),
            "lat_coverage": len(lat) / n_timed if n_timed else float("nan"),
            "rtf": sum(r["compute_s"] for r in rs) / dur,              # compute / audio
            "decode_ratio": sum(r["decoded_audio_s"] for r in rs) / dur,  # audio decoded / audio
            "decodes_per_min": 60 * sum(r["n_decodes"] for r in rs) / dur,
            "audio_s": dur,
        })
    return sorted(out, key=lambda r: (r["family"], r["wer"]))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="sasr-run", description="Run a streaming-ASR policy sweep.")
    p.add_argument("config", type=Path)
    p.add_argument("--max-streams", type=int, default=None, help="override data.max_streams")
    p.add_argument("--fresh", action="store_true", help="ignore existing runs.jsonl instead of resuming")
    args = p.parse_args(argv)

    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    if args.max_streams is not None:
        cfg["data"]["max_streams"] = cfg["data"]["n_streams"] = args.max_streams
    run_cfg, sim_cfg = cfg.get("run", {}), cfg.get("sim", {})
    out_dir = Path(run_cfg.get("output_dir", "results")) / run_cfg.get("name", args.config.stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, out_dir / "config.toml")
    runs_path = out_dir / "runs.jsonl"
    if args.fresh and runs_path.exists():
        runs_path.unlink()

    grid = expand_grid(cfg["policy"])
    normalize = get_normalizer(sim_cfg.get("normalizer", "basic"))
    compute = ComputeModel.parse(sim_cfg.get("compute", "measured"))
    block_s = float(sim_cfg.get("block_s", 0.02))

    asr_cfg = dict(cfg.get("asr", {"backend": "oracle"}))
    shared_asr = None
    if asr_cfg.get("backend", "faster-whisper") != "oracle":
        from .asr import make_recognizer

        print(f"loading {asr_cfg}", file=sys.stderr)
        shared_asr = make_recognizer(asr_cfg)
        shared_asr.warmup()

    done = set()
    rows = []
    if runs_path.exists():
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["stream"], r["policy"]))
            rows.append(r)

    print(f"{len(grid)} policy configs -> {out_dir}", file=sys.stderr)
    with runs_path.open("a", encoding="utf-8") as fout:
        for stream in iter_streams(cfg):
            if shared_asr is None:
                from .data import oracle_for
                asr = oracle_for(stream)
            else:
                asr = shared_asr
            for pid, family, params in grid:
                if (stream.id, pid) in done:
                    continue
                t_start = time.perf_counter()
                res = simulate(stream.audio, make_policy(family, **params), asr,
                               block_s=block_s, compute=compute)
                err = word_errors(stream.text, res.text, normalize)
                lat = (word_latencies(stream.words, [(e.text, e.emit_time) for e in res.emitted])
                       if stream.words else np.zeros(0))
                row = {
                    "stream": stream.id, "policy": pid, "family": family, "params": params,
                    "duration_s": round(res.duration_s, 3),
                    "sub": err.sub, "del": err.dele, "ins": err.ins, "ref_words": err.ref,
                    "timed_ref_words": len(stream.words) if stream.words else 0,
                    "latencies": [round(x, 3) for x in lat.tolist()],
                    "n_decodes": res.n_decodes, "decoded_audio_s": round(res.decoded_audio_s, 3),
                    "compute_s": round(res.compute_s, 4), "wall_s": round(res.wall_s, 4),
                    "elapsed_s": round(time.perf_counter() - t_start, 3),
                }
                if hasattr(asr, "other_s"):
                    # engine time outside Whisper (SimulStreaming: Silero VAD and
                    # wrapper), not charged to the clock; reset per stream
                    row["uncharged_engine_s"] = round(asr.other_s, 4)
                if run_cfg.get("save_text", True):
                    row["hyp"] = res.text
                if run_cfg.get("save_emitted", False):
                    row["emitted"] = [[e.text, round(e.emit_time, 3)] for e in res.emitted]
                fout.write(json.dumps(row) + "\n")
                fout.flush()
                rows.append(row)
                print(f"{time.strftime('%H:%M:%S')} {stream.id:>18}  {pid:<70} WER {err.wer:6.2%}  "
                      f"lat {np.mean(lat) if len(lat) else float('nan'):5.2f}s  "
                      f"[{row['elapsed_s']:.0f}s run, {res.wall_s:.0f}s asr]", file=sys.stderr, flush=True)

    summary = summarize(rows)
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"\n{'policy':<72}{'WER':>8}{'lat_mean':>10}{'lat_p90':>9}{'RTF':>7}")
    for s in summary:
        print(f"{s['policy']:<72}{s['wer']:8.2%}{s['lat_mean']:10.2f}{s['lat_p90']:9.2f}{s['rtf']:7.2f}")
    print(f"\nwrote {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
