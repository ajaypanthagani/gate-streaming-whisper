"""CPU cost of GATE's gap detector (not charged by the simulator).

    uv run --no-sync python scripts/detector_cost.py > results/detector-cost.txt

Runs GapDetector over the first 40 test-clean streams in 20 ms blocks, as the
simulator feeds it, and reports detector time per second of audio.
"""
import time
from pathlib import Path

from sasr.data import build_streams, list_utterances, load_alignments
from sasr.vad import GapDetector

streams = list(build_streams(list_utterances(Path("data"), "test-clean"),
                             load_alignments(Path("data/alignments/test-clean.json")),
                             max_stream_s=120, max_streams=40))
audio_s = sum(len(s.audio) for s in streams) / 16000
best = None
for rep in range(3):                                   # best of 3 runs (least interference)
    t0 = time.perf_counter()
    gaps = 0
    for s in streams:
        det = GapDetector(gap_s=0.15)
        for i in range(0, len(s.audio), 320):
            gaps += len(det.process(s.audio[i:i + 320]))
    dt = time.perf_counter() - t0
    best = dt if best is None else min(best, dt)
print(f"{len(streams)} streams, {audio_s / 3600:.2f} h audio, {gaps} gaps")
print(f"detector time {best:.2f} s = {100 * best / audio_s:.3f}% of real time (best of 3, one CPU thread)")
