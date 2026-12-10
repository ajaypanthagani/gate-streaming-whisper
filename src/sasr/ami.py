"""AMI meeting corpus: 120 s streams of natural conversation with word timings.

Out-of-domain check of the policies (PLAN.md, "AMI protocol", 9 Dec 2026).
Data (official Edinburgh mirror, CC BY 4.0), fetched by data/ami/download.sh:
  data/ami/annotations/   ami_public_manual_1.6.2.zip unpacked (words/, corpusResources/)
  data/ami/audio/         {meeting}.Headset-{ch}.wav and {meeting}.Array1-01.wav
                          ({meeting}.Mix-Headset.wav: data/ami/download_mix.sh)

Windows are chosen from the annotations alone, before any audio is decoded:
each test meeting is cut into consecutive 120 s windows on a fixed grid; for
every speaker (headset), the windows where that speaker has at least
``min_words`` reference words are eligible, and one is drawn at random
(seed 0). The same windows are used for every microphone:
  ihm  the speaker's own headset; reference = that speaker's words
       (the headset also picks up the other speakers, whose words are then
       scored as insertions; see PLAN.md, 9 Dec)
  sdm  first microphone of array 1 (Array1-01); reference = all speakers'
       words in the window, ordered by start time
  mix  sum of all headsets (Mix-Headset); reference as for sdm
Reference words: AMI's forced-aligned <w> elements; punctuation and words
marked truncated (fragments) are dropped, &#39; is decoded and spelled
letters are joined (T_V_ -> TV); fillers stay (Whisper's normaliser
removes hmm/mm/uh/um on both sides). Only words entirely inside the window
count. Stream ids start with the speaker's global id (e.g. FEE013), so the
speaker bootstrap of scripts/paper_numbers.py clusters by person.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .asr import Word
from .data import SAMPLE_RATE, Stream

# Standard AMI full-corpus ASR test partition (16 meetings, 4 series).
TEST_MEETINGS = tuple(f"{s}{c}" for s in ("EN2002", "ES2004", "IS1009", "TS3003") for c in "abcd")
_W = re.compile(r'<w [^>]*?starttime="([\d.]+)" endtime="([\d.]+)"([^>]*)>([^<]*)</w>')


@dataclass(frozen=True)
class Speaker:
    agent: str          # A, B, C, D (file letter)
    channel: int        # headset channel
    global_id: str      # person, e.g. FEE013


def speakers(root: Path, meeting: str) -> list[Speaker]:
    x = (root / "annotations/corpusResources/meetings.xml").read_text(encoding="latin-1")
    blk = re.search(r'observation="' + meeting + r'".*?</meeting>', x, re.S).group(0)
    out = []
    for tag in re.findall(r"<speaker [^>]*>", blk):
        a = dict(re.findall(r'([\w:]+)="([^"]*)"', tag))
        out.append(Speaker(a["nxt_agent"], int(a["channel"]), a["global_name"]))
    return sorted(out, key=lambda s: s.agent)


def words(root: Path, meeting: str, agent: str) -> list[Word]:
    path = root / f"annotations/words/{meeting}.{agent}.words.xml"
    out = []
    for start, end, attrs, text in _W.findall(path.read_text(encoding="latin-1")):
        if 'punc="true"' in attrs or 'trunc="true"' in attrs or not text.strip():
            continue
        # &#39; -> ' ; spelled letters T_V_ -> TV (as in the standard AMI preparation)
        out.append(Word(html.unescape(text.strip()).replace("_", ""), float(start), float(end)))
    return out


def _inside(ws: list[Word], t0: float, t1: float) -> list[Word]:
    return [w for w in ws if w.start >= t0 and w.end <= t1]


def select_windows(root: Path, meetings=TEST_MEETINGS, win_s: float = 120.0,
                   min_words: int = 60, seed: int = 0) -> list[tuple[str, Speaker, float]]:
    rng = np.random.default_rng(seed)
    out = []
    for m in meetings:
        spk = speakers(root, m)
        ws = {s.agent: words(root, m, s.agent) for s in spk}
        end = max(w.end for v in ws.values() for w in v)
        grid = [k * win_s for k in range(int(end // win_s))]
        taken: set[float] = set()
        for s in spk:
            ok = [t0 for t0 in grid if len(_inside(ws[s.agent], t0, t0 + win_s)) >= min_words
                  and t0 not in taken]          # distinct windows, so sdm streams do not repeat
            if ok:
                t0 = float(rng.choice(ok))
                taken.add(t0)
                out.append((m, s, t0))
    return out


def _read(path: Path, t0: float, t1: float) -> np.ndarray:
    import soundfile as sf

    info = sf.info(str(path))
    if info.samplerate != SAMPLE_RATE:
        raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz, got {info.samplerate}")
    a, _ = sf.read(str(path), start=int(t0 * SAMPLE_RATE), stop=int(t1 * SAMPLE_RATE),
                   dtype="float32", always_2d=True)
    return a[:, 0].copy()


def build_ami_streams(root: Path, mic: str, win_s: float = 120.0, min_words: int = 60,
                      seed: int = 0, max_streams: int | None = None, meetings=TEST_MEETINGS):
    if mic not in ("ihm", "sdm", "mix"):
        raise ValueError(f"mic must be ihm, sdm or mix, got {mic!r}")
    for n, (m, s, t0) in enumerate(select_windows(root, meetings, win_s=win_s, min_words=min_words, seed=seed)):
        if max_streams is not None and n >= max_streams:
            return
        t1 = t0 + win_s
        if mic == "ihm":
            ref = _inside(words(root, m, s.agent), t0, t1)
            audio = _read(root / f"audio/{m}.Headset-{s.channel}.wav", t0, t1)
        else:
            ref = sorted((w for sp in speakers(root, m) for w in _inside(words(root, m, sp.agent), t0, t1)),
                         key=lambda w: (w.start, w.end))
            audio = _read(root / f"audio/{m}.{'Array1-01' if mic == 'sdm' else 'Mix-Headset'}.wav", t0, t1)
        ref = [w.shifted(-t0) for w in ref]
        yield Stream(f"{s.global_id}-{m}{s.agent}-{int(t0):05d}-{mic}", audio,
                     " ".join(w.text for w in ref), ref, [(f"{m}.{s.agent}", 0.0, win_s)])
