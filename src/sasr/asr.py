"""Recogniser backends: turn an audio window into timed words.

Times come back relative to the start of the window; policies shift them into
stream time. ``start_time`` is passed only so the oracle backend (used for tests
and the --demo run) knows which part of the stream it is looking at. Real models
ignore it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from .dsp import SAMPLE_RATE


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float
    prob: float = 1.0   # recogniser confidence (Whisper word probability); 1.0 if unknown

    @property
    def mid(self) -> float:
        return 0.5 * (self.start + self.end)

    def shifted(self, dt: float) -> "Word":
        return Word(self.text, self.start + dt, self.end + dt, self.prob)


def _add_pip_cuda_dlls() -> None:
    """On Windows, let CTranslate2 find cuBLAS/cuDNN installed from PyPI
    (the 'cuda' extra: nvidia-cublas-cu12, nvidia-cudnn-cu12)."""
    import os
    import sys

    if sys.platform != "win32":
        return
    try:
        import nvidia
    except ImportError:
        return
    from pathlib import Path

    for root in nvidia.__path__:
        for bin_dir in Path(root).glob("*/bin"):
            os.add_dll_directory(str(bin_dir))
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


class Recognizer(Protocol):
    def transcribe(self, audio: np.ndarray, *, start_time: float = 0.0,
                   prompt: str | None = None) -> list[Word]: ...


class FasterWhisperRecognizer:
    """Whisper through CTranslate2 (faster-whisper), with word timestamps.

    On a 4 GB GPU: tiny/base/small run in float16; medium and large-v3-turbo
    need compute_type='int8_float16'. On CPU use compute_type='int8'.
    Temperature fallback is on by default, as in stock Whisper: when the output
    repeats itself (compression ratio > 2.4) or is low-confidence, it is
    re-decoded at a higher temperature. Without it, short windows sometimes
    loop ("and for ever he was impaled... and for ever he was impaled...")
    and one chunk can add 150+ inserted words."""

    def __init__(self, model: str = "small.en", device: str = "cuda",
                 compute_type: str = "float16", beam_size: int = 5, language: str = "en",
                 temperature_fallback: bool = True, min_audio_s: float = 0.1):
        _add_pip_cuda_dlls()
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError("backend 'faster-whisper' needs the 'asr' extra: pip install faster-whisper") from e
        self.model = WhisperModel(model, device=device, compute_type=compute_type)
        self.beam_size = beam_size
        self.language = language
        self.temperature = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0) if temperature_fallback else 0.0
        self.min_samples = int(min_audio_s * SAMPLE_RATE)

    def transcribe(self, audio: np.ndarray, *, start_time: float = 0.0,
                   prompt: str | None = None) -> list[Word]:
        if len(audio) < self.min_samples:
            return []
        segments, _info = self.model.transcribe(
            np.asarray(audio, dtype=np.float32),
            language=self.language,
            beam_size=self.beam_size,
            temperature=self.temperature,
            word_timestamps=True,
            initial_prompt=prompt or None,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        words: list[Word] = []
        for seg in segments:  # a generator: decoding happens while iterating
            for w in seg.words or []:
                text = w.word.strip()
                if text:
                    words.append(Word(text, float(w.start), float(w.end), float(w.probability)))
        return words

    def reset(self, seed: int = 0) -> None:
        """Re-seed sampling. Fallback decodes sample at temperature > 0, so
        without this the same run gives different transcripts each time."""
        import ctranslate2

        ctranslate2.set_random_seed(seed)

    def warmup(self) -> None:
        """First call pays for CUDA initialisation; keep it out of the timings."""
        self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))


class OpenAIWhisperRecognizer:
    """Whisper through OpenAI's PyTorch package (``openai-whisper``), with the
    same decoding settings as ``FasterWhisperRecognizer``: beam 5, best-of 5
    at temperature > 0, temperature fallback, word timestamps, no conditioning
    on previous text. Needs a separate environment with PyTorch (see
    configs/torch_*.toml). Used to run the policies on a second engine."""

    def __init__(self, model: str = "small.en", device: str = "cuda", fp16: bool = False,
                 beam_size: int = 5, best_of: int = 5, language: str = "en",
                 temperature_fallback: bool = True, min_audio_s: float = 0.1,
                 download_root: str | None = "models/whisper"):
        try:
            import whisper
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError("backend 'openai-whisper' needs: pip install openai-whisper torch") from e
        self.model = whisper.load_model(model, device=device, download_root=download_root)
        # beam_size 1 -> openai-whisper's GreedyDecoder (None), not a 1-beam search
        self.fp16, self.best_of, self.language = fp16, best_of, language
        self.beam_size = beam_size if beam_size and beam_size > 1 else None
        self.temperature = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0) if temperature_fallback else 0.0
        self.min_samples = int(min_audio_s * SAMPLE_RATE)

    def transcribe(self, audio: np.ndarray, *, start_time: float = 0.0,
                   prompt: str | None = None) -> list[Word]:
        if len(audio) < self.min_samples:
            return []
        res = self.model.transcribe(
            np.asarray(audio, dtype=np.float32), language=self.language, beam_size=self.beam_size,
            best_of=self.best_of, temperature=self.temperature, word_timestamps=True,
            initial_prompt=prompt or None, condition_on_previous_text=False, fp16=self.fp16, verbose=None)
        words: list[Word] = []
        for seg in res["segments"]:
            for w in seg.get("words", []):
                text = w["word"].strip()
                if text:
                    words.append(Word(text, float(w["start"]), float(w["end"]), float(w["probability"])))
        return words

    def reset(self, seed: int = 0) -> None:
        import torch

        torch.manual_seed(seed)

    def warmup(self) -> None:
        self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))


class SimulStreamingEngine:
    """SimulStreaming (ÚFAL, github.com/ufal/SimulStreaming, MIT) as a stateful
    engine for the ``simulstreaming`` policy.

    Built exactly as its own CLI builds it (``simul_asr_factory``, then
    ``VACOnlineASRProcessor`` when ``vac``): AlignAtt decoding with the committed
    text as forced context, its Silero voice-activity controller, and its
    defaults (min chunk 1.2 s, VAD chunk 0.04 s, frame threshold 25, 30 s
    buffer). ``feed`` inserts new audio and runs one ``process_iter`` (or
    ``finish``), as its simulation loop does. Only Whisper time (the model's
    ``infer``: mel, encoder, decoding) is returned for the clock, as for every
    other policy; VAD and wrapper time are accumulated in ``other_s``."""

    def __init__(self, repo: str = "third_party/SimulStreaming", model_path: str = "models/whisper/small.en.pt",
                 beams: int = 1, frame_threshold: int = 25, audio_max_len: float = 30.0,
                 audio_min_len: float = 0.0, min_chunk_size: float = 1.2, vac: bool = True,
                 vac_chunk_size: float = 0.04, language: str = "en", cif_ckpt_path: str | None = None,
                 never_fire: bool = False):
        import sys
        import time
        from pathlib import Path
        from types import SimpleNamespace

        import torch

        sys.path.insert(0, str(Path(repo).resolve()))
        from simulstreaming_whisper import simul_asr_factory

        args = SimpleNamespace(
            log_level="WARNING", decoder=None, beams=beams, model_path=model_path,
            cif_ckpt_path=cif_ckpt_path, frame_threshold=frame_threshold, audio_min_len=audio_min_len,
            audio_max_len=audio_max_len, task="transcribe", never_fire=never_fire, init_prompt=None,
            static_init_prompt=None, max_context_tokens=None, logdir=None, lan=language,
            min_chunk_size=min_chunk_size)
        self.asr, online = simul_asr_factory(args)
        if vac:
            from simulstreaming.whisper.whisper_streaming.vac_online_processor import VACOnlineASRProcessor
            online = VACOnlineASRProcessor(min_chunk_size, online)
        self.online = online
        self.chunk_s = vac_chunk_size if vac else min_chunk_size
        self._whisper_s, self._n_infer, self._infer_audio_s = 0.0, 0, 0.0
        model = self.asr.model
        infer = model.infer

        def timed_infer(*a, **k):
            t = time.perf_counter()
            out = infer(*a, **k)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self._whisper_s += time.perf_counter() - t
            if model.segments:
                self._n_infer += 1
                self._infer_audio_s += model.segments_len()
            return out

        model.infer = timed_infer
        self.other_s = 0.0
        self._has_prev = False

    def reset(self, seed: int = 0) -> None:
        import torch

        torch.manual_seed(seed)
        self.online.init()
        self.other_s = 0.0
        self._has_prev = False

    def warmup(self) -> None:
        self.asr.warmup(np.zeros(SAMPLE_RATE, dtype=np.float32))
        self.online.init()

    def feed(self, chunk: np.ndarray, final: bool) -> tuple[list[Word], float, int, float]:
        """Insert ``chunk`` (stream audio since the last call) and run one
        iteration. Returns (new words in stream time, Whisper seconds, number of
        Whisper calls, seconds of audio those calls decoded)."""
        import time

        w0, n0, a0 = self._whisper_s, self._n_infer, self._infer_audio_s
        t = time.perf_counter()
        if len(chunk):
            self.online.insert_audio_chunk(np.asarray(chunk, dtype=np.float32))
        out = self.online.process_iter()
        if final:
            outs = [out, self.online.finish()]
        else:
            outs = [out]
        # SimulStreaming's words are token groups: a new word starts with a
        # space; a piece without one ("ter" after " Quil", ".", "'s") belongs
        # to the previous word, possibly emitted by an earlier iteration.
        from .simulator import CONTINUES

        words = []
        for o in outs:
            for w in (o or {}).get("words", []):
                piece = w["text"]
                if not piece.strip():
                    continue
                cont = not piece[:1].isspace() and self._has_prev
                words.append(Word((CONTINUES if cont else "") + piece.strip(), float(w["start"]), float(w["end"])))
                self._has_prev = True
        dw = self._whisper_s - w0
        self.other_s += time.perf_counter() - t - dw
        return words, dw, self._n_infer - n0, self._infer_audio_s - a0


class OracleRecognizer:
    """Returns the reference words that fall inside the window.

    A word cut by a window edge comes back as ``cut_token`` if at least
    ``min_inside`` of it is inside, and is dropped otherwise. That mimics the main
    failure of naive chunking (mangled or lost words at boundaries) without a model,
    so policies and latency accounting can be tested deterministically."""

    def __init__(self, words: Sequence[Word], sr: int = SAMPLE_RATE, cut_token: str = "<cut>",
                 min_inside: float = 0.5, tol_s: float = 1e-4, cut_prob: float = 0.3):
        self.words = sorted(words, key=lambda w: w.start)
        self.sr = sr
        self.cut_token = cut_token
        self.min_inside = min_inside
        self.tol_s = tol_s
        self.cut_prob = cut_prob   # a mangled word is a low-confidence word

    def transcribe(self, audio: np.ndarray, *, start_time: float = 0.0,
                   prompt: str | None = None) -> list[Word]:
        t0, t1 = start_time, start_time + len(audio) / self.sr
        out = []
        for w in self.words:
            if w.end <= t0 or w.start >= t1:
                continue
            if w.start >= t0 - self.tol_s and w.end <= t1 + self.tol_s:
                out.append(w.shifted(-t0))
                continue
            inside = (min(w.end, t1) - max(w.start, t0)) / max(w.end - w.start, 1e-9)
            if inside >= self.min_inside:
                out.append(Word(self.cut_token, max(w.start, t0) - t0, min(w.end, t1) - t0, self.cut_prob))
        return out


def make_recognizer(cfg: dict):
    cfg = dict(cfg)
    backend = cfg.pop("backend", "faster-whisper")
    if backend == "faster-whisper":
        return FasterWhisperRecognizer(**cfg)
    if backend == "openai-whisper":
        return OpenAIWhisperRecognizer(**cfg)
    if backend == "simulstreaming":
        return SimulStreamingEngine(**cfg)
    raise ValueError(f"unknown asr backend {backend!r}")
