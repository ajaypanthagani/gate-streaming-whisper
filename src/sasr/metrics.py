"""Word error rate and word-level latency.

WER is computed on whole normalised strings. With normalizer='whisper' this is
the same normalisation the Whisper paper reports (spelled-out numbers, British
spellings, "mr" / "mister" and so on are made equal on both sides).

Latency is computed per word. Reference words carry their end time in the audio
(from a forced alignment); emitted words carry the time they became final. The
two sequences are aligned by edit distance, and every *correct* match gives
one latency sample: emit_time - reference_end. Substituted words are left out
because their pairing is ambiguous; the share of reference words that produced a
sample is reported as ``lat_coverage``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .asr import Word

_PUNCT = re.compile(r"[^a-z0-9' ]+")
_EDGE_APOS = re.compile(r"(^|\s)'+|'+(\s|$)")


def basic_normalize(text: str) -> str:
    """Lower-case, hyphens to spaces, strip punctuation, keep inner apostrophes."""
    t = _PUNCT.sub(" ", text.lower().replace("-", " "))
    t = _EDGE_APOS.sub(" ", t)
    return " ".join(t.split())


def get_normalizer(name: str) -> Callable[[str], str]:
    if name == "basic":
        return basic_normalize
    if name == "whisper":
        try:
            from whisper_normalizer.english import EnglishTextNormalizer
        except ImportError as e:
            raise RuntimeError("normalizer='whisper' needs the 'norm' extra: pip install whisper-normalizer") from e
        n = EnglishTextNormalizer()
        return lambda s: " ".join(n(s).split())
    raise ValueError(f"unknown normalizer {name!r}")


# ----------------------------------------------------------------------------- alignment

def edit_ops(ref: Sequence[str], hyp: Sequence[str]) -> list[tuple[str, int | None, int | None]]:
    """Levenshtein alignment. Returns (op, ref_index, hyp_index) with op in C/S/D/I.

    Each DP row is vectorised: substitutions and deletions come from the row
    above; insertions chain along the row, which is a running minimum of
    (cand[k] + j - k), i.e. minimum.accumulate(cand - j) + j."""
    vocab: dict[str, int] = {}
    r = np.array([vocab.setdefault(w, len(vocab)) for w in ref], dtype=np.int64)
    h = np.array([vocab.setdefault(w, len(vocab)) for w in hyp], dtype=np.int64)
    n, m = len(r), len(h)
    cols = np.arange(m + 1)
    D = np.empty((n + 1, m + 1), dtype=np.int32)
    D[0] = cols
    for i in range(1, n + 1):
        cand = np.empty(m + 1, dtype=np.int64)
        cand[0] = i
        cand[1:] = np.minimum(D[i - 1, :-1] + (h != r[i - 1]), D[i - 1, 1:] + 1)
        D[i] = np.minimum.accumulate(cand - cols) + cols
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (r[i - 1] != h[j - 1]):
            ops.append(("C" if r[i - 1] == h[j - 1] else "S", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            ops.append(("D", i - 1, None))
            i -= 1
        else:
            ops.append(("I", None, j - 1))
            j -= 1
    ops.reverse()
    return ops


@dataclass
class ErrorCounts:
    sub: int = 0
    dele: int = 0
    ins: int = 0
    ref: int = 0

    @property
    def errors(self) -> int:
        return self.sub + self.dele + self.ins

    @property
    def wer(self) -> float:
        return self.errors / self.ref if self.ref else float("nan")

    def __add__(self, o: "ErrorCounts") -> "ErrorCounts":
        return ErrorCounts(self.sub + o.sub, self.dele + o.dele, self.ins + o.ins, self.ref + o.ref)


def word_errors(ref_text: str, hyp_text: str, normalize: Callable[[str], str] = basic_normalize) -> ErrorCounts:
    ref, hyp = normalize(ref_text).split(), normalize(hyp_text).split()
    c = ErrorCounts(ref=len(ref))
    for op, _, _ in edit_ops(ref, hyp):
        if op == "S":
            c.sub += 1
        elif op == "D":
            c.dele += 1
        elif op == "I":
            c.ins += 1
    return c


# ----------------------------------------------------------------------------- latency

def word_latencies(ref_words: Sequence[Word], emitted: Sequence[tuple[str, float]]) -> np.ndarray:
    """Latency of each correctly recognised reference word.

    ``emitted`` is (text, emit_time) pairs. Tokens are normalised one by one with
    basic_normalize, so a token that splits ("twenty-one") keeps its time."""
    ref = [(t, w.end) for w in ref_words for t in basic_normalize(w.text).split()]
    hyp = [(t, et) for text, et in emitted for t in basic_normalize(text).split()]
    ops = edit_ops([t for t, _ in ref], [t for t, _ in hyp])
    return np.array([hyp[j][1] - ref[i][1] for op, i, j in ops if op == "C"], dtype=np.float64)


def latency_stats(lat: np.ndarray, prefix: str = "lat_") -> dict[str, float]:
    if len(lat) == 0:
        return {f"{prefix}{k}": float("nan") for k in ("mean", "p50", "p90", "p99", "max")}
    return {
        f"{prefix}mean": float(np.mean(lat)),
        f"{prefix}p50": float(np.percentile(lat, 50)),
        f"{prefix}p90": float(np.percentile(lat, 90)),
        f"{prefix}p99": float(np.percentile(lat, 99)),
        f"{prefix}max": float(np.max(lat)),
    }
