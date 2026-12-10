"""Chunking policies: when to call the recogniser, on which audio, and which
words to commit.

A policy is driven by the simulator. At each call it sees all audio that has
arrived so far (``audio``, of length ``now`` seconds) and returns the words it
commits at that moment, in stream time. A committed word is final: it is never
revised, so its latency is fixed when it is returned.

Families:

* ``fixed``          cut every ``chunk_s`` seconds. ``left_ctx_s`` re-decodes some
                     already-committed audio as context (overlap); ``right_ctx_s``
                     waits for lookahead audio before decoding (adds latency).
                     Words are kept if their midpoint falls inside the chunk.
* ``vad``            cut in pauses found by a VAD; force a cut after
                     ``max_segment_s``, either right there (``force_cut='hard'``)
                     or at the quietest frame in the last ``search_s``
                     (``force_cut='min_energy'``). Short ``max_segment_s`` with
                     min_energy is an adaptive-chunking candidate.
* ``local_agreement`` re-decode a growing buffer every ``min_chunk_s`` and commit
                     the prefix that the last ``n`` hypotheses agree on
                     (Liu et al. 2020; used by Whisper-Streaming).
* ``pause_agreement`` LocalAgreement plus commits at VAD pauses, no decoding in
                     silence, and optional confidence commits.
* ``gap_agreement``  LocalAgreement whose decodes are timed to short gaps between
                     words, so the buffer never ends inside a word; words before
                     a gap can then be committed from one decode.
* ``gate``           GATE (Gap-Aligned decoding with confidence-gated Edge
                     commits): ``gap_agreement`` with edge commits, trimming at
                     committed gaps and the settings chosen on the pilot
                     (proposed here).
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections import deque

import numpy as np

from .asr import Recognizer, Word
from .vad import GapDetector, make_vad

EPS = 1e-6
_NORM_RE = re.compile(r"[^a-z0-9']+")


def _norm(text: str) -> str:
    return _NORM_RE.sub("", text.lower())


def _prefix_match_len(tail: list[str], hyp: list[str], consumed=None) -> int:
    """Length of the prefix of ``hyp`` that best matches all of ``tail``.

    Semi-global edit distance: every tail word must be matched, substituted or
    deleted; hyp words after the matched prefix are free. Among equally good
    prefixes, take the longest one whose last word ``consumed(j - 1)`` says
    belongs to already-committed audio; if there is none, the shortest."""
    m, n = len(tail), len(hyp)
    prev = np.arange(n + 1)                       # row 0: insertions before the tail
    for i in range(1, m + 1):
        cur = np.empty(n + 1, dtype=np.int64)
        cur[0] = i
        for j in range(1, n + 1):
            cur[j] = min(prev[j - 1] + (tail[i - 1] != hyp[j - 1]), prev[j] + 1, cur[j - 1] + 1)
        prev = cur
    ties = np.flatnonzero(prev == prev.min())
    if consumed is not None:
        for j in ties[::-1]:
            if j > 0 and consumed(int(j) - 1):
                return int(j)
    return int(ties[0])


class Policy(ABC):
    name = "policy"

    def __init__(self, use_prompt: bool = False, prompt_chars: int = 200):
        self.use_prompt = use_prompt
        self.prompt_chars = prompt_chars
        self.sr = 16_000
        self.committed: list[Word] = []

    def reset(self, sr: int) -> None:
        self.sr = sr
        self.committed = []

    @abstractmethod
    def step(self, audio: np.ndarray, now: float, asr: Recognizer) -> list[Word]:
        """Called whenever the engine is free; ``audio`` is everything up to ``now``."""

    @abstractmethod
    def finish(self, audio: np.ndarray, now: float, asr: Recognizer) -> list[Word]:
        """End of stream: flush whatever is left."""

    # helpers ---------------------------------------------------------------
    def _prompt(self, t0: float) -> str | None:
        """Previous text for Whisper's prompt: only committed words whose audio
        ends before the window starts. If the prompt also covers audio inside the
        window, Whisper treats that audio as already transcribed and skips it."""
        if not self.use_prompt:
            return None
        words = [w.text for w in self.committed if w.end <= t0 + 0.05]
        return " ".join(words)[-self.prompt_chars:] or None

    def _decode(self, asr: Recognizer, audio: np.ndarray, t0: float, t1: float) -> list[Word]:
        """Decode stream span [t0, t1) and return words in stream time."""
        i0, i1 = int(round(t0 * self.sr)), int(round(t1 * self.sr))
        i1 = min(i1, len(audio))
        if i1 <= i0:
            return []
        start = i0 / self.sr
        words = asr.transcribe(audio[i0:i1], start_time=start, prompt=self._prompt(start))
        return [w.shifted(start) for w in words]

    def _commit(self, words: list[Word]) -> list[Word]:
        self.committed.extend(words)
        return words


class FixedChunk(Policy):
    name = "fixed"

    def __init__(self, chunk_s: float = 1.0, left_ctx_s: float = 0.0, right_ctx_s: float = 0.0, **kw):
        super().__init__(**kw)
        if chunk_s <= 0:
            raise ValueError("chunk_s must be positive")
        self.chunk_s, self.left_ctx_s, self.right_ctx_s = chunk_s, left_ctx_s, right_ctx_s

    def reset(self, sr: int) -> None:
        super().reset(sr)
        self.next_start = 0.0

    def _emit(self, audio: np.ndarray, asr: Recognizer, a: float, b: float, last: bool) -> list[Word]:
        total = len(audio) / self.sr
        words = self._decode(asr, audio, max(0.0, a - self.left_ctx_s), min(total, b + self.right_ctx_s))
        lo = -np.inf if a <= EPS else a
        hi = np.inf if last else b
        return self._commit([w for w in words if lo <= w.mid < hi])

    def step(self, audio, now, asr):
        out = []
        while self.next_start + self.chunk_s + self.right_ctx_s <= now + EPS:
            a = self.next_start
            out += self._emit(audio, asr, a, a + self.chunk_s, last=False)
            self.next_start = a + self.chunk_s
        return out

    def finish(self, audio, now, asr):
        total = len(audio) / self.sr
        out = []
        while self.next_start < total - EPS:
            a = self.next_start
            b = min(a + self.chunk_s, total)
            out += self._emit(audio, asr, a, b, last=b >= total - EPS)
            self.next_start = b
        return out


class VADChunk(Policy):
    name = "vad"

    def __init__(self, vad: str = "energy", min_silence_s: float = 0.3, max_segment_s: float = 15.0,
                 pad_s: float = 0.2, min_speech_s: float = 0.1, force_cut: str = "hard",
                 search_s: float = 1.0, vad_kwargs: dict | None = None, **kw):
        super().__init__(**kw)
        if force_cut not in ("hard", "min_energy"):
            raise ValueError("force_cut must be 'hard' or 'min_energy'")
        if force_cut == "min_energy" and search_s >= max_segment_s:
            raise ValueError("search_s must be shorter than max_segment_s")
        self.vad_name, self.vad_kwargs = vad, dict(vad_kwargs or {})
        self.min_silence_s, self.max_segment_s = min_silence_s, max_segment_s
        self.pad_s, self.min_speech_s = pad_s, min_speech_s
        self.force_cut, self.search_s = force_cut, search_s

    def reset(self, sr: int) -> None:
        super().reset(sr)
        self.vad = make_vad(self.vad_name, sr=sr, **self.vad_kwargs)
        self.fed = 0
        self.seg_start = 0.0
        self.has_speech = False
        self.silence_run = 0.0
        self.last_speech_end = 0.0

    def _speech_s(self, t0: float, t1: float) -> float:
        fs = self.vad.frame_s
        d = self.vad.decisions[int(t0 / fs): int(np.ceil(t1 / fs))]
        return sum(d) * fs

    def _emit(self, audio, asr, a: float, b: float) -> list[Word]:
        if self._speech_s(a, b) < self.min_speech_s:
            return []
        return self._commit(self._decode(asr, audio, a, b))

    def _force_cut_point(self, t_end: float) -> float:
        if self.force_cut == "hard":
            return t_end
        fs = self.vad.frame_s
        i1 = int(round(t_end / fs))
        i0 = max(int(round((t_end - self.search_s) / fs)), int(np.ceil(self.seg_start / fs)) + 1)
        energies = np.asarray(self.vad.energies_db[i0:i1])
        return (i0 + int(np.argmin(energies)) + 0.5) * fs if len(energies) else t_end

    def step(self, audio, now, asr):
        decisions = self.vad.process(audio[self.fed:])
        self.fed = len(audio)
        fs = self.vad.frame_s
        first = len(self.vad.decisions) - len(decisions)
        out: list[Word] = []
        for k, speech in enumerate(decisions):
            t_end = (first + k + 1) * fs
            if speech:
                self.has_speech, self.silence_run, self.last_speech_end = True, 0.0, t_end
            else:
                self.silence_run += fs
            if self.has_speech and self.silence_run >= self.min_silence_s - EPS:
                cut = self.last_speech_end + min(self.pad_s, self.silence_run / 2)
                out += self._emit(audio, asr, self.seg_start, cut)
                self.seg_start, self.has_speech = cut, False
            elif not self.has_speech:
                self.seg_start = max(self.seg_start, t_end - self.pad_s)  # drop leading silence
            elif t_end - self.seg_start >= self.max_segment_s - EPS:
                cut = self._force_cut_point(t_end)
                out += self._emit(audio, asr, self.seg_start, cut)
                self.seg_start = cut
                tail = np.asarray(self.vad.decisions[int(round(cut / fs)): first + k + 1], dtype=bool)
                self.has_speech = bool(tail.any())
                if self.has_speech:
                    last = int(round(cut / fs)) + int(np.nonzero(tail)[0][-1])
                    self.last_speech_end = (last + 1) * fs
                    self.silence_run = t_end - self.last_speech_end
        return out

    def finish(self, audio, now, asr):
        out = self.step(audio, now, asr)  # consume the final partial block first
        total = len(audio) / self.sr
        if self.has_speech and total - self.seg_start > EPS:
            out += self._emit(audio, asr, self.seg_start, total)
            self.has_speech = False
        return out


class LocalAgreement(Policy):
    name = "local_agreement"
    TRIM_MARGIN_S = 0.3   # trim this far before the last committed word (start times jitter too)

    def __init__(self, min_chunk_s: float = 1.0, n: int = 2, max_buffer_s: float = 15.0,
                 hard_max_s: float = 28.0, use_prompt: bool = True, dedup: str = "tail5", **kw):
        super().__init__(use_prompt=use_prompt, **kw)
        if n < 2:
            raise ValueError("n must be >= 2 (n=1 would commit every hypothesis)")
        if dedup not in ("tail5", "overlap"):
            raise ValueError("dedup must be 'tail5' or 'overlap'")
        self.dedup = dedup
        self.min_chunk_s, self.n = min_chunk_s, n
        self.max_buffer_s, self.hard_max_s = max_buffer_s, hard_max_s

    def reset(self, sr: int) -> None:
        super().reset(sr)
        self.buf_start = 0.0
        self.last_decode = 0.0
        self.hyps: deque[list[Word]] = deque(maxlen=self.n - 1)

    def _new_part(self, words: list[Word]) -> list[Word]:
        """Drop the part of a hypothesis that repeats already-committed words.

        Matched by text, not time. Whisper stretches the end time of a word near
        a window edge, so on the next decode the following word can appear to
        start before the last committed word ended. A time filter (as in
        Whisper-Streaming) then silently deletes it: on LibriSpeech with
        small.en that cost ~13 points of WER."""
        if not self.committed:
            return words
        if self.dedup == "overlap":
            # only committed words whose audio overlaps the buffer can be repeated by it
            tail = [w for w in self.committed[-64:] if w.end > self.buf_start + 0.05]
            if not tail:
                return words
        else:
            # pilot baseline: at least the last 5 committed words, even if some lie
            # before the buffer; with repetitive text they can swallow new words
            in_buffer = sum(1 for w in self.committed if w.end > self.buf_start - 0.5)
            tail = self.committed[-max(in_buffer, 5):]
        # time only breaks ties: a word starting before the middle of the last
        # committed word is a re-decoding of it (e.g. a fragment after a trim)
        last_mid = tail[-1].mid
        j = _prefix_match_len([_norm(w.text) for w in tail], [_norm(w.text) for w in words],
                              consumed=lambda k: words[k].start < last_mid)
        return words[j:]

    def _update(self, audio, now, asr, final: bool) -> list[Word]:
        hyp = self._new_part(self._decode(asr, audio, self.buf_start, now))
        # buffer about to exceed Whisper's 30 s window: commit everything and restart
        forced = not final and now - self.buf_start >= self.hard_max_s
        if final or forced:
            k = len(hyp)
        elif len(self.hyps) == self.n - 1:
            k = 0
            while k < len(hyp) and all(k < len(h) and _norm(h[k].text) == _norm(hyp[k].text) for h in self.hyps):
                k += 1
        else:
            k = 0
        if not (final or forced):
            k = self._extend(hyp, k, now)
        new = self._commit(hyp[:k])
        self.hyps = deque((h[k:] for h in self.hyps), maxlen=self.n - 1)
        self.hyps.append(hyp[k:])
        # Trim at the *start* of the last committed word, not its end: Whisper
        # stretches end times, so cutting there can slice into the next word.
        # The re-decoded last word is removed again by _new_part's text match.
        if forced:
            self.buf_start = max(self.buf_start, self.committed[-1].start - self.TRIM_MARGIN_S if hyp else now)
            self.hyps.clear()
        elif self.committed and now - self.buf_start > self.max_buffer_s:
            self.buf_start = max(self.buf_start, self.committed[-1].start - self.TRIM_MARGIN_S)
        return new

    def _extend(self, hyp: list[Word], k: int, now: float) -> int:
        """Hook: how many words of ``hyp`` to commit, given ``k`` agreed ones."""
        return k

    def step(self, audio, now, asr):
        if now - self.last_decode < self.min_chunk_s - EPS:
            return []
        self.last_decode = now
        return self._update(audio, now, asr, final=False)

    def finish(self, audio, now, asr):
        return self._update(audio, len(audio) / self.sr, asr, final=True)


class PauseAgreement(LocalAgreement):
    """LocalAgreement with shortcuts that cut its compute and latency.

    LocalAgreement re-decodes the whole uncommitted buffer every ``min_chunk_s``
    and keeps doing so for up to ``max_buffer_s`` of audio. On a GTX 1650 Ti
    with small.en the encoder costs 0.16 s per call whatever the window, while
    beam-5 decoding grows with the words in it (1 s window 0.29 s per call,
    15 s window 1.19 s), so most of its compute re-writes words that were
    already committed. Here:

    * **pause commit**: when a VAD sees ``pause_s`` of silence after speech, the
      buffer up to the pause is decoded once more and committed in full. The
      buffer then restarts ``keep_s`` before the pause: 0 drops all old audio
      (short, cheap windows, but Whisper sees only the text prompt as context);
      a few seconds keeps audio context, which Whisper uses far better than a
      prompt on short windows.
    * **silence skip** (``skip_silence``): no decode unless new speech arrived
      since the last one; with ``keep_s=0`` leading silence is also dropped.
    * **speech guard** (``min_speech_s``): never decode a buffer with less
      speech than this. Whisper invents text ("Thank you.", "We'll be right
      back.") for windows that are nearly all silence.
    * **confidence / edge commit** (``conf``): after the agreed prefix, also
      commit words with probability >= ``conf`` that end at least
      ``conf_edge_s`` before the buffer end, from a single decode. Whisper's
      word times come from cross-attention, so with ``conf=0`` this is
      AlignAtt's criterion applied after decoding.

    With pause_s=inf, skip_silence=False, min_speech_s=0 and conf=None it is
    LocalAgreement."""

    name = "pause_agreement"

    def __init__(self, min_chunk_s: float = 1.0, n: int = 2, pause_s: float = 0.3, keep_s: float = 0.0,
                 skip_silence: bool = True, min_speech_s: float = 0.3,
                 conf: float | None = None, conf_edge_s: float = 0.5,
                 pad_s: float = 0.1, vad: str = "energy", vad_kwargs: dict | None = None,
                 dedup: str = "overlap", **kw):
        # dedup='overlap': after a pause commit the buffer may hold no committed
        # audio, and matching new words against the last 5 committed ones deleted
        # genuine words that repeated them ("...luxuriant beauty." then "a beauty
        # that's" lost "a beauty"; first GPU run: deletions 0.3% -> 3.3%).
        super().__init__(min_chunk_s=min_chunk_s, n=n, dedup=dedup, **kw)
        self.pause_s, self.keep_s = pause_s, keep_s
        self.skip_silence, self.min_speech_s = skip_silence, min_speech_s
        self.conf, self.conf_edge_s, self.pad_s = conf, conf_edge_s, pad_s
        self.vad_name, self.vad_kwargs = vad, dict(vad_kwargs or {})

    def reset(self, sr: int) -> None:
        super().reset(sr)
        self.vad = make_vad(self.vad_name, sr=sr, **self.vad_kwargs)
        self.fed = 0
        self.buf_has_speech = False      # speech since the last pause commit
        self.new_speech = False          # speech since the last decode
        self.silence_run = 0.0
        self.last_speech_end = 0.0

    def _speech_s(self, t0: float, t1: float) -> float:
        fs = self.vad.frame_s
        return sum(self.vad.decisions[int(t0 / fs): int(np.ceil(t1 / fs))]) * fs

    def _extend(self, hyp, k, now):
        if self.conf is None or self.conf is False:     # off (TOML: conf = false)
            return k
        while k < len(hyp) and hyp[k].prob >= self.conf and hyp[k].end <= now - self.conf_edge_s:
            k += 1
        return k

    def _feed_vad(self, audio) -> float | None:
        """Run the VAD on the new audio; return the latest pause cut point, if any."""
        decisions = self.vad.process(audio[self.fed:])
        self.fed = len(audio)
        fs = self.vad.frame_s
        first = len(self.vad.decisions) - len(decisions)
        cut = None
        for k, speech in enumerate(decisions):
            t_end = (first + k + 1) * fs
            if speech:
                self.buf_has_speech = self.new_speech = True
                self.silence_run, self.last_speech_end = 0.0, t_end
                continue
            self.silence_run += fs
            if self.buf_has_speech and self.silence_run >= self.pause_s - EPS:
                cut = self.last_speech_end + min(self.pad_s, self.silence_run / 2)
                self.buf_has_speech = self.new_speech = False
        return cut

    def _pending(self) -> bool:
        return any(self.hyps)

    def step(self, audio, now, asr):
        cut = self._feed_vad(audio)
        if cut is not None and cut > self.buf_start + EPS:
            out = []
            if self._pending() or self._speech_s(self.buf_start, cut) >= self.min_speech_s:
                out = self._update(audio, cut, asr, final=True)   # commit everything up to the pause
            self.hyps.clear()
            self.buf_start = max(self.buf_start, cut - self.keep_s)
            self.last_decode = now
            return out
        if not self.buf_has_speech and not self._pending():
            if self.skip_silence and self.keep_s <= 0:
                self.buf_start = max(self.buf_start, now - self.pad_s)   # nothing pending: drop silence
            if self.skip_silence:
                return []
        if now - self.last_decode < self.min_chunk_s - EPS:
            return []
        if self.skip_silence and not self.new_speech:
            return []
        if not self._pending() and self._speech_s(self.buf_start, now) < self.min_speech_s:
            return []
        self.last_decode, self.new_speech = now, False
        return self._update(audio, now, asr, final=False)

    def finish(self, audio, now, asr):
        self._feed_vad(audio)
        total = len(audio) / self.sr
        if not self._pending() and (not self.buf_has_speech
                                    or self._speech_s(self.buf_start, total) < self.min_speech_s):
            return []
        return super().finish(audio, now, asr)


class GapAgreement(LocalAgreement):
    """LocalAgreement with decodes timed to gaps between words.

    A fixed-interval decode usually ends inside a word, and Whisper then
    guesses the cut word ("hats" -> "cats"); LocalAgreement waits for a second
    decode to catch such guesses. Here an online energy detector
    (``GapDetector``) finds short dips (``gap_s``, 150 ms by default) and the
    buffer is decoded up to ``gap_s`` into the dip, so its last word is whole.
    Words that started before the gap and have probability >= ``conf`` are
    committed from that one decode; the rest wait for agreement as usual.

    * ``max_wait_s``: if no gap comes, decode anyway (plain LocalAgreement).
    * ``min_interval_s``: at most one decode per this interval.
    * no decode unless there was speech since the last one, and none on a
      buffer with less than ``min_speech_s`` of speech (Whisper invents text
      for near-silent windows).
    * ``trim_keep_s``: after a gap decode that leaves nothing pending, drop the
      buffer up to ``trim_keep_s`` before the gap (shorter, cheaper decodes);
      ``None`` keeps LocalAgreement's own trimming.

    * ``edge_s``: also commit, at every decode, words with probability >=
      ``conf`` that end ``edge_s`` before the decode end (edge commits), so
      words far from any gap need not wait for agreement. ``None``: off.

    With ``conf=None`` it commits by agreement only, which isolates the effect
    of decode timing. With ``use_gaps=False`` gaps are ignored: decodes come
    every ``max_wait_s`` and only agreement and edge commits remain (the
    control for what gap timing adds); ``max_buffer_s`` then bounds the buffer.

    Unlike ``pause_agreement`` there are no pause commits (decode the buffer
    up to a pause and commit all of it): on 20 streams those were where the
    extra insertions came from (0.57% of words vs 0.34% for LocalAgreement),
    while gap commits gated by ``conf`` stayed at 0.32%."""

    name = "gap_agreement"

    def __init__(self, gap_s: float = 0.15, max_wait_s: float = 2.0, min_interval_s: float = 0.5,
                 conf: float | None = 0.5, min_speech_s: float = 0.3, trim_keep_s: float | None = None,
                 edge_s: float | None = None, use_gaps: bool = True, gap_frac: float = 0.3,
                 dedup: str = "overlap", **kw):
        super().__init__(dedup=dedup, **kw)
        self.use_gaps = use_gaps
        self.gap_s, self.max_wait_s, self.min_interval_s = gap_s, max_wait_s, min_interval_s
        self.conf, self.min_speech_s, self.trim_keep_s, self.gap_frac = conf, min_speech_s, trim_keep_s, gap_frac
        self.edge_s = edge_s

    def reset(self, sr: int) -> None:
        super().reset(sr)
        # with use_gaps=False the detector only tracks speech (loud frames)
        self.gaps = GapDetector(sr=sr, gap_s=self.gap_s if self.use_gaps else 1e9, frac=self.gap_frac)
        self.fed = 0
        self.loud_seen = 0          # loud frames seen so far
        self.loud_at_decode = 0     # ... at the last decode
        self.gap_start: float | None = None   # latest gap not yet decoded at
        self._commit_before: float | None = None
        self.n_gap_decodes = self.n_wait_decodes = 0

    def _extend(self, hyp, k, now):
        if self.conf is None or self.conf is False:
            return k
        edge = None if self.edge_s is None else now - self.edge_s
        while k < len(hyp) and hyp[k].prob >= self.conf and (
                (self._commit_before is not None and hyp[k].start < self._commit_before)
                or (edge is not None and hyp[k].end <= edge)):
            k += 1
        return k

    def _pending(self) -> bool:
        return any(self.hyps)

    def _feed(self, audio) -> None:
        for g in self.gaps.process(audio[self.fed:]):
            self.gap_start = g
        self.fed = len(audio)
        self.loud_seen = sum(self.gaps.loud)

    def _decode_to(self, audio, t1, asr, gap: float | None) -> list[Word]:
        if not self._pending() and self.gaps.loud_s(self.buf_start, t1) < self.min_speech_s:
            return []
        self._commit_before = None if gap is None else gap - 0.02
        try:
            out = self._update(audio, t1, asr, final=False)
        finally:
            self._commit_before = None
        if gap is not None and self.trim_keep_s is not None and not self._pending():
            self.buf_start = max(self.buf_start, gap - self.trim_keep_s)
        return out

    def step(self, audio, now, asr):
        self._feed(audio)
        new_speech = self.loud_seen > self.loud_at_decode
        if not new_speech or now - self.last_decode < self.min_interval_s - EPS:
            return []
        if self.gap_start is not None:
            gap, self.gap_start = self.gap_start, None
            t1 = min(now, gap + self.gap_s)        # the decode ends inside the gap
            if t1 > self.buf_start + EPS:
                self.last_decode, self.loud_at_decode = now, self.loud_seen
                self.n_gap_decodes += 1
                return self._decode_to(audio, t1, asr, gap)
        if now - self.last_decode >= self.max_wait_s - EPS:
            self.last_decode, self.loud_at_decode = now, self.loud_seen
            self.n_wait_decodes += 1
            return self._decode_to(audio, now, asr, None)
        return []

    def finish(self, audio, now, asr):
        self._feed(audio)
        total = len(audio) / self.sr
        if not self._pending() and self.gaps.loud_s(self.buf_start, total) < self.min_speech_s:
            return []
        return super().finish(audio, now, asr)


class Gate(GapAgreement):
    """GATE: Gap-Aligned decoding with confidence-gated Edge commits.

    ``gap_agreement`` with the settings chosen on the 20 pilot streams
    (small.en, LibriSpeech test-clean): decode 150 ms into each word gap, or
    after 3 s without one; commit by agreement, or a word with probability
    >= 0.5 that ends 0.5 s before the decode end (edge) or started before the
    gap (gap decodes); trim the buffer to 2 s before a fully committed gap;
    no pause commits and no text prompt. Pilot result: WER 2.27%, mean
    latency 2.35 s, GPU load 0.27, vs LocalAgreement every 2 s 2.23% / 4.28 s
    / 0.38. Every setting can still be overridden."""

    name = "gate"

    def __init__(self, gap_s: float = 0.15, max_wait_s: float = 3.0, conf: float | None = 0.5,
                 edge_s: float | None = 0.5, trim_keep_s: float | None = 2.0, use_prompt: bool = False, **kw):
        super().__init__(gap_s=gap_s, max_wait_s=max_wait_s, conf=conf, edge_s=edge_s,
                         trim_keep_s=trim_keep_s, use_prompt=use_prompt, **kw)


class SimulStreaming(Policy):
    """SimulStreaming (Macháček & Polák, IWSLT 2025) driven by our clock.

    The policy itself lives in the engine (``backend = "simulstreaming"``,
    ``SimulStreamingEngine``): AlignAtt decoding with the committed text as
    forced context, Silero VAD, its own buffer. This class only reproduces its
    simultaneous loop: whenever the engine is free and at least ``chunk_s``
    (0.04 s with its VAD) of new audio has arrived, insert all new audio and
    run one iteration; what it outputs is committed when that iteration ends."""

    name = "simulstreaming"

    def reset(self, sr: int) -> None:
        super().reset(sr)
        self.fed = 0
        self.last = 0.0

    def step(self, audio, now, asr):
        if now - self.last < asr.chunk_s - EPS:
            return []
        chunk, self.fed, self.last = audio[self.fed:], len(audio), now
        return self._commit(asr.feed(chunk, final=False))

    def finish(self, audio, now, asr):
        chunk, self.fed = audio[self.fed:], len(audio)
        return self._commit(asr.feed(chunk, final=True))


POLICIES = {cls.name: cls for cls in (FixedChunk, VADChunk, LocalAgreement, PauseAgreement, GapAgreement, Gate,
                                      SimulStreaming)}


def make_policy(name: str, **params) -> Policy:
    try:
        return POLICIES[name](**params)
    except KeyError:
        raise ValueError(f"unknown policy {name!r}; choose from {sorted(POLICIES)}") from None
