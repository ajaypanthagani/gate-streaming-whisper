"""Holm correction over the ten WER tests reported for faster-whisper
(Tables 1-2): GATE vs Edge+pause, LA 1 s, LA 2 s, Offline (paper/numbers.json)
and the six ablation tests (paper/ablation_numbers.json). The family was
assembled after the ablations ran. Reads stored bootstrap p-values; no
resampling.

    uv run --no-sync python scripts/holm_family.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ablation_numbers import holm  # noqa: E402


def main():
    main_ = json.loads(Path("paper/numbers.json").read_text())["paired_all"]
    abl = json.loads(Path("paper/ablation_numbers.json").read_text())["paired_all"]
    tests = {f"GATE - {b}": main_[b] for b in ("Edge+pause", "LA 1 s", "LA 2 s", "Offline")}
    tests.update(abl)
    ps = [d["wer"][3] for d in tests.values()]
    out = {}
    for (k, d), h in zip(tests.items(), holm(ps)):
        out[k] = {"wer": d["wer"][0], "p": d["wer"][3], "holm_p": h}
        print(f"{k:20s} dWER {d['wer'][0]:+.3f}  p={d['wer'][3]:.4f}  holm10={h:.4f}")
    Path("paper/holm10.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
