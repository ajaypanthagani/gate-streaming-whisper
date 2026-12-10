"""LibriSpeech loading, reference word timings, and long-form stream building.

LibriSpeech utterances average about 12 s, which is too short for chunking to
matter much. We therefore concatenate consecutive utterances of the same book
chapter (same speaker, original reading order) into long-form streams of up to
``max_stream_s`` seconds, and shift each utterance's word timings by its offset.

Reference word timings, needed for latency, come from a JSON file
``{utt_id: [[word, start, end], ...]}``. Two ways to make it:

* ``sasr-data import-alignments``: convert Montreal Forced Aligner alignments
  in the ``*.alignment.txt`` format of the public librispeech-alignments release
  (one line per utterance: id, quoted comma-separated words with "" for
  silences, quoted comma-separated word end times). Check the format on the
  copy you download before trusting the result.
* ``sasr-data pseudo-align``: run a large Whisper model offline on each whole
  utterance and transfer its word timestamps onto the reference words. Less
  accurate (Whisper timestamps are typically off by ~0.1-0.2 s), so say so in
  the paper if you use it.

CLI:
    sasr-data download test-clean
    sasr-data import-alignments --src PATH --split test-clean
    sasr-data pseudo-align --split test-clean --model large-v3-turbo
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import urllib.request
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from .asr import OracleRecognizer, Word
from .dsp import SAMPLE_RATE

LIBRISPEECH_URL = "https://www.openslr.org/resources/12/{split}.tar.gz"
SPLITS = ("test-clean", "test-other", "dev-clean", "dev-other")


@dataclass
class Utterance:
    id: str
    speaker: str
    chapter: str
    path: Path
    text: str


@dataclass
class Stream:
    id: str
    audio: np.ndarray
    text: str                               # reference transcript
    words: list[Word] | None = None         # timed reference words (None: latency not measurable)
    utterances: list[tuple[str, float, float]] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return len(self.audio) / SAMPLE_RATE


# ----------------------------------------------------------------------------- LibriSpeech

def download(split: str, root: Path) -> Path:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    root.mkdir(parents=True, exist_ok=True)
    target = root / "LibriSpeech" / split
    if target.exists():
        print(f"{target} already exists")
        return target
    url, archive = LIBRISPEECH_URL.format(split=split), root / f"{split}.tar.gz"
    if not archive.exists():
        print(f"downloading {url}")

        def hook(blocks, bs, total):
            if total > 0:
                print(f"\r  {min(blocks * bs, total) / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)

        urllib.request.urlretrieve(url, archive.with_suffix(".part"), hook)
        archive.with_suffix(".part").rename(archive)
        print()
    print(f"extracting {archive}")
    with tarfile.open(archive) as tf:
        tf.extractall(root, filter="data")
    return target


def list_utterances(root: Path, split: str) -> list[Utterance]:
    base = Path(root) / "LibriSpeech" / split
    if not base.exists():
        raise FileNotFoundError(f"{base} not found; run: sasr-data download {split} --root {root}")
    utts = []
    for trans in sorted(base.glob("*/*/*.trans.txt")):
        spk, chap = trans.parent.parent.name, trans.parent.name
        for line in trans.read_text(encoding="utf-8").splitlines():
            uid, _, text = line.partition(" ")
            utts.append(Utterance(uid, spk, chap, trans.parent / f"{uid}.flac", text.strip()))
    return utts


def load_audio(path: Path) -> np.ndarray:
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32")
    if sr != SAMPLE_RATE:
        raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz, got {sr}")
    return audio


# ----------------------------------------------------------------------------- alignments

def parse_alignment_line(line: str) -> tuple[str, list[Word]]:
    """Parse one MFA line: ``uid ",W1,W2,,W3," "0.32,0.68,0.70,1.10,1.20"``."""
    uid, words_q, ends_q = line.strip().split(" ", 2)
    tokens = words_q.strip('"').split(",")
    ends = [float(x) for x in ends_q.strip().strip('"').split(",")]
    if len(tokens) != len(ends):
        raise ValueError(f"{uid}: {len(tokens)} tokens but {len(ends)} times")
    words, prev = [], 0.0
    for tok, end in zip(tokens, ends):
        if tok:
            words.append(Word(tok, prev, end))
        prev = end
    return uid, words


def save_alignments(alignments: dict[str, list[Word]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {uid: [[w.text, round(w.start, 3), round(w.end, 3)] for w in ws] for uid, ws in alignments.items()}
    path.write_text(json.dumps(data), encoding="utf-8")


def load_alignments(path: Path) -> dict[str, list[Word]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {uid: [Word(t, s, e) for t, s, e in ws] for uid, ws in data.items()}


def import_mfa_alignments(src: Path) -> dict[str, list[Word]]:
    out = {}
    for f in sorted(Path(src).rglob("*.alignment.txt")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                uid, words = parse_alignment_line(line)
                out[uid] = words
    return out


def transfer_timings(ref_text: str, hyp: Sequence[Word]) -> list[Word]:
    """Give each reference word the timing of the hypothesis word it aligns to;
    interpolate the timings of unmatched reference words from their neighbours."""
    from .metrics import basic_normalize, edit_ops

    ref = ref_text.split()
    hyp_toks = [(t, w) for w in hyp for t in basic_normalize(w.text).split()]
    ops = edit_ops([basic_normalize(r) for r in ref], [t for t, _ in hyp_toks])
    times: list[tuple[float, float] | None] = [None] * len(ref)
    for op, i, j in ops:
        if op in ("C", "S"):
            w = hyp_toks[j][1]
            times[i] = (w.start, w.end)
    known = [i for i, t in enumerate(times) if t is not None]
    if not known:
        return []
    for i in range(len(ref)):
        if times[i] is None:
            # spread the run of unmatched words evenly over the gap between neighbours
            a = max((k for k in known if k < i), default=None)
            b = min((k for k in known if k > i), default=None)
            lo = times[a][1] if a is not None else times[b][0]
            hi = times[b][0] if b is not None else times[a][1]
            a_idx = -1 if a is None else a
            b_idx = len(ref) if b is None else b
            step = max(hi - lo, 0.0) / (b_idx - a_idx - 1)
            k = i - a_idx
            times[i] = (lo + (k - 1) * step, lo + k * step)
    return [Word(r, s, e) for r, (s, e) in zip(ref, times)]


# ----------------------------------------------------------------------------- streams

def build_streams(utts: Sequence[Utterance], alignments: dict[str, list[Word]] | None = None,
                  max_stream_s: float = 120.0, gap_s: float = 0.0,
                  max_streams: int | None = None) -> Iterator[Stream]:
    """Concatenate consecutive utterances of each chapter into streams."""
    count = 0
    gap = np.zeros(int(gap_s * SAMPLE_RATE), dtype=np.float32)
    for (spk, chap), group in groupby(utts, key=lambda u: (u.speaker, u.chapter)):
        parts, texts, words, bounds, t = [], [], [], [], 0.0
        have_align = alignments is not None
        part_idx = 0

        def flush():
            nonlocal parts, texts, words, bounds, t, part_idx, have_align
            stream = Stream(f"{spk}-{chap}-s{part_idx}", np.concatenate(parts), " ".join(texts),
                            words if have_align else None, bounds)
            parts, texts, words, bounds, t = [], [], [], [], 0.0
            part_idx += 1
            have_align = alignments is not None
            return stream

        for u in group:
            audio = load_audio(u.path)
            dur = len(audio) / SAMPLE_RATE
            if parts and t + dur > max_stream_s:
                yield flush()
                count += 1
                if max_streams is not None and count >= max_streams:
                    return
            if parts and len(gap):
                parts.append(gap)
                t += gap_s
            parts.append(audio)
            texts.append(u.text)
            bounds.append((u.id, t, t + dur))
            if have_align:
                if u.id not in alignments:
                    have_align = False
                else:
                    words.extend(w.shifted(t) for w in alignments[u.id])
            t += dur
        if parts:
            yield flush()
            count += 1
            if max_streams is not None and count >= max_streams:
                return


def synthetic_stream(seed: int = 0, n_words: int = 80, sr: int = SAMPLE_RATE,
                     words_per_sentence: tuple[int, int] = (4, 12),
                     word_dur: tuple[float, float] = (0.15, 0.6),
                     word_gap: tuple[float, float] = (0.03, 0.12),
                     sentence_gap: tuple[float, float] = (0.6, 1.0),
                     speech_db: float = -20.0, noise_db: float = -70.0) -> Stream:
    """Noise bursts standing in for words, with short gaps inside sentences and
    longer pauses between them. Paired with OracleRecognizer for tests and demos."""
    rng = np.random.default_rng(seed)
    t, words, i = 0.5, [], 0
    while i < n_words:
        for _ in range(min(int(rng.integers(*words_per_sentence, endpoint=True)), n_words - i)):
            d = rng.uniform(*word_dur)
            words.append(Word(f"w{i:04d}", t, t + d))
            t += d + rng.uniform(*word_gap)
            i += 1
        t += rng.uniform(*sentence_gap)
    audio = rng.standard_normal(int((t + 0.5) * sr)) * 10 ** (noise_db / 20)
    ramp = int(0.01 * sr)
    for w in words:
        a, b = int(w.start * sr), int(w.end * sr)
        env = np.ones(b - a)
        env[:ramp], env[-ramp:] = np.linspace(0, 1, ramp), np.linspace(1, 0, ramp)
        audio[a:b] += rng.standard_normal(b - a) * env * 10 ** (speech_db / 20)
    return Stream(f"synthetic-{seed}", audio.astype(np.float32), " ".join(w.text for w in words), words,
                  [(f"synthetic-{seed}", 0.0, t + 0.5)])


def oracle_for(stream: Stream) -> OracleRecognizer:
    if stream.words is None:
        raise ValueError("the oracle backend needs timed reference words")
    return OracleRecognizer(stream.words)


# ----------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="sasr-data", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="download and extract a LibriSpeech split from openslr.org")
    d.add_argument("split", choices=SPLITS)
    d.add_argument("--root", type=Path, default=Path("data"))

    m = sub.add_parser("import-alignments", help="convert MFA *.alignment.txt files to JSON")
    m.add_argument("--src", type=Path, required=True)
    m.add_argument("--split", choices=SPLITS, required=True)
    m.add_argument("--root", type=Path, default=Path("data"))

    a = sub.add_parser("pseudo-align", help="word timings from a large Whisper model (fallback)")
    a.add_argument("--split", choices=SPLITS, required=True)
    a.add_argument("--root", type=Path, default=Path("data"))
    a.add_argument("--model", default="large-v3-turbo")
    a.add_argument("--device", default="cuda")
    a.add_argument("--compute-type", default="int8_float16")
    a.add_argument("--limit", type=int, default=None)

    args = p.parse_args(argv)
    out_path = lambda: args.root / "alignments" / f"{args.split}.json"  # noqa: E731

    if args.cmd == "download":
        download(args.split, args.root)
    elif args.cmd == "import-alignments":
        aligns = import_mfa_alignments(args.src)
        utts = {u.id for u in list_utterances(args.root, args.split)}
        aligns = {k: v for k, v in aligns.items() if k in utts}
        save_alignments(aligns, out_path())
        print(f"wrote {len(aligns)}/{len(utts)} utterances to {out_path()}")
    elif args.cmd == "pseudo-align":
        from .asr import FasterWhisperRecognizer

        asr = FasterWhisperRecognizer(args.model, device=args.device, compute_type=args.compute_type)
        utts = list_utterances(args.root, args.split)[: args.limit]
        aligns = {}
        for k, u in enumerate(utts, 1):
            aligns[u.id] = transfer_timings(u.text, asr.transcribe(load_audio(u.path)))
            print(f"\r{k}/{len(utts)}", end="", file=sys.stderr, flush=True)
        print(file=sys.stderr)
        save_alignments(aligns, out_path())
        print(f"wrote {len(aligns)} utterances to {out_path()}")


if __name__ == "__main__":
    main()
