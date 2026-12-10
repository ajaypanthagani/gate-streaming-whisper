"""Real-time streaming simulation with an explicit clock.

Audio arrives in blocks of ``block_s`` (20 ms, like a microphone callback). The
policy is called only when the engine is free. If a call decodes audio, the
engine is busy for the decode's compute time, and the words it commits are
emitted when the decode finishes. Audio that arrives meanwhile waits, so a slow
model gets larger chunks and its latency grows: queueing is modelled, not ignored.

    word latency = emit time - end of the word in the reference audio
                 = buffering (policy) + waiting for the engine + compute

Compute time can be measured on the real hardware, scaled to imitate other
hardware, set to zero (isolates algorithmic latency), or replaced by a linear
model ``a * calls + b * decoded_audio_s`` (deterministic and hardware-free).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .asr import Recognizer, Word
from .metrics import basic_normalize
from .policies import Policy


CONTINUES = "⁠"   # word-text prefix: this piece continues the previous word


@dataclass
class ComputeModel:
    kind: str = "measured"          # measured | zero | linear
    scale: float = 1.0              # measured * scale
    per_call_s: float = 0.0         # linear: a
    per_audio_s: float = 0.0        # linear: b (seconds of compute per second of audio)

    @classmethod
    def parse(cls, spec: str) -> "ComputeModel":
        """'measured', 'measured*2.5', 'zero', or 'linear:a,b'."""
        spec = spec.strip()
        if spec == "zero":
            return cls("zero")
        if spec.startswith("measured"):
            return cls("measured", scale=float(spec.split("*", 1)[1]) if "*" in spec else 1.0)
        if spec.startswith("linear:"):
            a, b = (float(v) for v in spec[len("linear:"):].split(","))
            return cls("linear", per_call_s=a, per_audio_s=b)
        raise ValueError(f"bad compute spec {spec!r}")

    def cost(self, measured_s: float, calls: int, audio_s: float) -> float:
        if self.kind == "zero" or calls == 0:
            return 0.0
        if self.kind == "measured":
            return measured_s * self.scale
        return calls * self.per_call_s + audio_s * self.per_audio_s


class _Meter:
    """Recogniser proxy that counts calls, decoded audio and wall-clock time."""

    def __init__(self, asr: Recognizer, sr: int):
        self.asr, self.sr = asr, sr
        self.calls, self.audio_s, self.wall_s = 0, 0.0, 0.0

    def transcribe(self, audio, *, start_time=0.0, prompt=None):
        t = time.perf_counter()
        words = self.asr.transcribe(audio, start_time=start_time, prompt=prompt)
        self.wall_s += time.perf_counter() - t
        self.calls += 1
        self.audio_s += len(audio) / self.sr
        return words

    def feed(self, chunk, final):
        """Stateful engines (SimulStreamingEngine) time their own recogniser
        work, so VAD and bookkeeping inside them are not charged."""
        words, rec_s, calls, audio_s = self.asr.feed(chunk, final)
        self.wall_s += rec_s
        self.calls += calls
        self.audio_s += audio_s
        return words

    @property
    def chunk_s(self):
        return self.asr.chunk_s


@dataclass
class Emitted:
    text: str
    start: float        # hypothesis timestamps (stream time), for debugging only
    end: float
    emit_time: float    # when the word became final


@dataclass
class SimResult:
    emitted: list[Emitted] = field(default_factory=list)
    duration_s: float = 0.0
    n_decodes: int = 0
    decoded_audio_s: float = 0.0
    compute_s: float = 0.0      # modelled compute charged to the clock
    wall_s: float = 0.0         # measured wall-clock inside the recogniser

    @property
    def text(self) -> str:
        return " ".join(e.text for e in self.emitted)


def simulate(audio: np.ndarray, policy: Policy, asr: Recognizer, *, sr: int = 16_000,
             block_s: float = 0.02, compute: ComputeModel | None = None, seed: int = 0) -> SimResult:
    compute = compute or ComputeModel()
    meter = _Meter(asr, sr)
    if hasattr(asr, "reset"):
        asr.reset(seed)
    policy.reset(sr)
    res = SimResult(duration_s=len(audio) / sr)

    def run(fn, now: float) -> float:
        calls0, audio0, wall0 = meter.calls, meter.audio_s, meter.wall_s
        words: list[Word] = fn(now)
        cost = compute.cost(meter.wall_s - wall0, meter.calls - calls0, meter.audio_s - audio0)
        res.compute_s += cost
        done = now + cost
        for w in words:
            if w.text.startswith(CONTINUES) and res.emitted:
                # the rest of the last emitted word (SimulStreaming can stop
                # mid-word: " Quil" now, "ter" next time); the word is complete,
                # so emitted, only when its last piece arrives. A piece that
                # does not change the scored word (punctuation: "Mr" then ".")
                # keeps the earlier emit time: the word was already shown.
                prev = res.emitted[-1]
                before = basic_normalize(prev.text)
                prev.text += w.text[len(CONTINUES):]
                prev.end = w.end
                if basic_normalize(prev.text) != before:
                    prev.emit_time = done
            else:
                res.emitted.append(Emitted(w.text.removeprefix(CONTINUES), w.start, w.end, done))
        return done

    t = block_s
    free_at = 0.0
    while t < res.duration_s:
        n = int(round(t * sr))
        free_at = run(lambda now, n=n: policy.step(audio[:n], now, meter), t)
        t = max(t + block_s, free_at)
    run(lambda now: policy.finish(audio, now, meter), max(res.duration_s, free_at))

    res.n_decodes, res.decoded_audio_s, res.wall_s = meter.calls, meter.audio_s, meter.wall_s
    return res
