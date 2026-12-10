"""Streaming voice-activity detection.

Every VAD here works on fixed, non-overlapping frames (20 ms by default) and is
fed audio in arbitrary-sized blocks, as it would be from a microphone. Raw
per-frame decisions are smoothed with hysteresis:

* onset: ``onset_frames`` loud frames in a row are needed to enter speech,
  so a click does not open a segment;
* hangover: speech continues for ``hangover_frames`` after the last loud frame,
  so the short dips between syllables do not close it.

Both add latency, which is part of what the benchmark measures.
"""

from __future__ import annotations

import numpy as np

from .dsp import SAMPLE_RATE


class FrameVAD:
    """Base class: framing, energies and hysteresis. Subclasses decide loudness."""

    def __init__(self, sr: int = SAMPLE_RATE, frame_ms: int = 20, onset_frames: int = 2,
                 hangover_frames: int = 8):
        self.sr = sr
        self.frame_len = int(sr * frame_ms / 1000)
        self.onset_frames = onset_frames
        self.hangover_frames = hangover_frames
        self.reset()

    @property
    def frame_s(self) -> float:
        return self.frame_len / self.sr

    def reset(self) -> None:
        self._pending = np.zeros(0, dtype=np.float32)
        self._in_speech = False
        self._onset = 0
        self._hang = 0
        self.energies_db: list[float] = []   # one per processed frame, whole stream
        self.decisions: list[bool] = []      # smoothed speech flag per frame

    def _raw(self, frames: np.ndarray, energies_db: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def process(self, block: np.ndarray) -> np.ndarray:
        """Consume new samples; return smoothed decisions for each completed frame."""
        x = np.concatenate([self._pending, np.asarray(block, dtype=np.float32)])
        n = len(x) // self.frame_len
        frames = x[: n * self.frame_len].reshape(n, self.frame_len)
        self._pending = x[n * self.frame_len:]
        if n == 0:
            return np.zeros(0, dtype=bool)
        energies = 10.0 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
        raw = self._raw(frames, energies)
        out = np.empty(n, dtype=bool)
        for i, loud in enumerate(raw):
            if self._in_speech:
                if loud:
                    self._hang = self.hangover_frames
                else:
                    self._hang -= 1
                    if self._hang <= 0:
                        self._in_speech = False
                        self._onset = 0
            else:
                self._onset = self._onset + 1 if loud else 0
                if self._onset >= self.onset_frames:
                    self._in_speech = True
                    self._hang = self.hangover_frames
            out[i] = self._in_speech
        self.energies_db.extend(energies.tolist())
        self.decisions.extend(out.tolist())
        return out


class EnergyVAD(FrameVAD):
    """Loud = frame energy above an adaptive noise floor by ``threshold_db``.

    The floor follows the quietest recent frame: it drops instantly to any
    quieter frame and otherwise creeps up at ``floor_rise_db_per_s``, so it
    tracks slowly changing background noise but not speech."""

    def __init__(self, sr: int = SAMPLE_RATE, frame_ms: int = 20, threshold_db: float = 9.0,
                 abs_floor_db: float = -55.0, floor_rise_db_per_s: float = 3.0, **kw):
        self.threshold_db = threshold_db
        self.abs_floor_db = abs_floor_db
        self.floor_rise_db_per_s = floor_rise_db_per_s
        super().__init__(sr, frame_ms, **kw)

    def reset(self) -> None:
        super().reset()
        self.floor_db: float | None = None

    def _raw(self, frames: np.ndarray, energies_db: np.ndarray) -> np.ndarray:
        rise = self.floor_rise_db_per_s * self.frame_s
        loud = np.empty(len(energies_db), dtype=bool)
        for i, e in enumerate(energies_db):
            self.floor_db = e if self.floor_db is None else min(e, self.floor_db + rise)
            loud[i] = e > max(self.floor_db + self.threshold_db, self.abs_floor_db)
        return loud


class WebRTCVAD(FrameVAD):
    """Google's WebRTC GMM VAD (``pip install webrtcvad-wheels``).
    ``mode`` 0-3: higher is more aggressive at calling frames non-speech."""

    def __init__(self, sr: int = SAMPLE_RATE, frame_ms: int = 20, mode: int = 2, **kw):
        try:
            import webrtcvad
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError("vad='webrtc' needs the 'webrtc' extra: pip install webrtcvad-wheels") from e
        if frame_ms not in (10, 20, 30):
            raise ValueError("WebRTC VAD frames must be 10, 20 or 30 ms")
        self._vad = webrtcvad.Vad(mode)
        super().__init__(sr, frame_ms, **kw)

    def _raw(self, frames: np.ndarray, energies_db: np.ndarray) -> np.ndarray:
        pcm = (np.clip(frames, -1.0, 1.0) * 32767).astype("<i2")
        return np.array([self._vad.is_speech(f.tobytes(), self.sr) for f in pcm], dtype=bool)


class GapDetector:
    """Online detector of short gaps between words (not just pauses).

    10 ms frames. A frame is quiet if its energy is below
    ``floor + frac * (level - floor)``: ``floor`` follows the quietest recent
    frame (drops at once, rises slowly), ``level`` the loudest (rises at once,
    decays slowly). Short dips are kept, not smoothed away as in ``FrameVAD``.
    A gap is reported once a quiet run reaches ``gap_s`` after at least
    ``min_loud_s`` of loud frames since the previous gap, so one pause gives
    one gap and silence alone gives none.

    Measured on 20 LibriSpeech test-clean streams with small.en: a 4 s window
    ending 150 ms into such a gap ends with a correct word 89.7% of the time,
    against 67.0% for a window ending at a random time
    (scripts/explore/gap_cut_online.py, results/gap-cut-online.log)."""

    def __init__(self, sr: int = SAMPLE_RATE, frame_ms: int = 10, gap_s: float = 0.15,
                 frac: float = 0.3, min_loud_s: float = 0.1, min_range_db: float = 10.0,
                 floor_rise_db_per_s: float = 3.0, level_decay_db_per_s: float = 3.0):
        self.sr = sr
        self.frame_len = int(sr * frame_ms / 1000)
        self.gap_s, self.frac, self.min_loud_s, self.min_range_db = gap_s, frac, min_loud_s, min_range_db
        self.rise, self.decay = floor_rise_db_per_s, level_decay_db_per_s
        self.reset()

    @property
    def frame_s(self) -> float:
        return self.frame_len / self.sr

    def reset(self) -> None:
        self._pending = np.zeros(0, dtype=np.float32)
        self.floor_db: float | None = None
        self.level_db: float | None = None
        self.loud: list[bool] = []      # per frame, whole stream
        self.quiet_run = 0              # frames
        self.loud_since_gap = 0         # frames

    @property
    def quiet_now(self) -> bool:
        return self.quiet_run > 0

    def loud_s(self, t0: float, t1: float) -> float:
        fs = self.frame_s
        return sum(self.loud[max(int(t0 / fs), 0): int(np.ceil(t1 / fs))]) * fs

    def process(self, block: np.ndarray) -> list[float]:
        """Consume new samples; return the start times of gaps completed in them."""
        x = np.concatenate([self._pending, np.asarray(block, dtype=np.float32)])
        n = len(x) // self.frame_len
        frames = x[: n * self.frame_len].reshape(n, self.frame_len)
        self._pending = x[n * self.frame_len:]
        energies = 10.0 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
        fs, gaps = self.frame_s, []
        need_quiet, need_loud = int(round(self.gap_s / fs)), int(round(self.min_loud_s / fs))
        for e in energies:
            if self.floor_db is None:
                self.floor_db = self.level_db = e
            self.floor_db = min(e, self.floor_db + self.rise * fs)
            self.level_db = max(e, self.level_db - self.decay * fs)
            rng = self.level_db - self.floor_db
            loud = rng >= self.min_range_db and e > self.floor_db + self.frac * rng
            self.loud.append(bool(loud))
            if loud:
                self.quiet_run = 0
                self.loud_since_gap += 1
                continue
            self.quiet_run += 1
            if self.quiet_run == need_quiet and self.loud_since_gap >= need_loud:
                gaps.append((len(self.loud) - need_quiet) * fs)
                self.loud_since_gap = 0
        return gaps


def make_vad(name: str = "energy", **kw) -> FrameVAD:
    if name == "energy":
        return EnergyVAD(**kw)
    if name == "webrtc":
        return WebRTCVAD(**kw)
    raise ValueError(f"unknown vad {name!r} (expected 'energy' or 'webrtc')")
