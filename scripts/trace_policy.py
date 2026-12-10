"""Log every decode of one policy on chosen streams: what Whisper returned, what
matched committed text, what was committed and why (agreement, edge, pause).

    uv run --no-sync python scripts/trace_policy.py configs/pilot.toml OUT_DIR \
        pause_agreement '{"min_chunk_s": 2.0, "conf": 0.0, ...}' STREAM_ID [STREAM_ID ...]

Writes OUT_DIR/<stream>.txt and prints the final transcript per stream.
"""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

from sasr.asr import make_recognizer
from sasr.policies import make_policy
from sasr.run import iter_streams
from sasr.simulator import ComputeModel, simulate


def fmt(ws):
    return " ".join(f"{w.text}[{w.start:.2f}-{w.end:.2f}|{w.prob:.2f}]" for w in ws)


def main() -> None:
    cfg_path, out_dir, family, params_json, *ids = sys.argv[1:]
    cfg = tomllib.loads(Path(cfg_path).read_text(encoding="utf-8"))
    params = json.loads(params_json)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    oracle = cfg.get("asr", {}).get("backend") == "oracle"
    if not oracle:
        asr = make_recognizer(dict(cfg["asr"]))
        asr.warmup()
    for stream in iter_streams(cfg):
        if stream.id not in ids:
            continue
        if oracle:
            from sasr.data import oracle_for
            asr = oracle_for(stream)
        pol = make_policy(family, **params)
        log: list[str] = []
        orig_decode, orig_new, orig_extend, orig_commit = pol._decode, pol._new_part, pol._extend, pol._commit
        state: dict = {}

        def _decode(asr_, audio, t0, t1):
            ws = orig_decode(asr_, audio, t0, t1)
            log.append(f"\n@{t1:7.2f} decode [{t0:.2f}, {t1:.2f}]  hyps_pending={[len(h) for h in pol.hyps]}")
            log.append(f"  raw : {fmt(ws)}")
            return ws

        def _new_part(ws):
            tail = [w for w in pol.committed[-8:]]
            new = orig_new(ws)
            log.append(f"  tail: {fmt(tail[-6:])}")
            log.append(f"  new : {fmt(new)}  (dropped {len(ws) - len(new)})")
            return new

        def _extend(hyp, k, now):
            k2 = orig_extend(hyp, k, now)
            state["agreed"], state["edge"] = k, k2 - k
            return k2

        def _commit(ws):
            if ws:
                why = f"agreed={state.get('agreed', '?')} edge={state.get('edge', 0)}" if state else "final/pause/forced"
                log.append(f"  COMMIT ({why}): {fmt(ws)}")
            state.clear()
            return orig_commit(ws)

        pol._decode, pol._new_part, pol._extend, pol._commit = _decode, _new_part, _extend, _commit
        res = simulate(stream.audio, pol, asr, compute=ComputeModel.parse("measured"))
        (out / f"{stream.id}.txt").write_text(
            f"policy {family} {params}\nREF: {stream.text}\nHYP: {res.text}\n" + "\n".join(log), encoding="utf-8")
        print(stream.id, "|", res.text[:200], flush=True)


if __name__ == "__main__":
    main()
