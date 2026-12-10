"""AMI parsing and window selection on a tiny fake corpus (no downloads)."""
from pathlib import Path

import numpy as np
import pytest

from sasr.ami import build_ami_streams, select_windows, speakers, words

MEETINGS_XML = """<?xml version="1.0"?>
<root>
   <meeting nite:id="m1" observation="XX0001a" duration="400">
      <speaker nite:id="a" channel="1" nxt_agent="B" global_name="P2"/>
      <speaker nite:id="b" channel="0" nxt_agent="A" global_name="P1"/>
   </meeting>
</root>
"""


def _words_xml(items):
    rows = "".join(f'<w nite:id="x{i}" starttime="{s}" endtime="{e}"{extra}>{t}</w>\n'
                   for i, (s, e, t, extra) in enumerate(items))
    return f'<?xml version="1.0"?>\n<nite:root>\n{rows}<vocalsound starttime="1" endtime="2"/>\n</nite:root>\n'


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    sf = pytest.importorskip("soundfile")
    (tmp_path / "annotations/corpusResources").mkdir(parents=True)
    (tmp_path / "annotations/words").mkdir()
    (tmp_path / "audio").mkdir()
    (tmp_path / "annotations/corpusResources/meetings.xml").write_text(MEETINGS_XML)
    # A talks in window 0 (0-120 s) and window 2; B talks only in window 1.
    a = [(t, t + 0.3, "word", "") for t in np.arange(1, 100, 0.5)] + [(5.0, 5.0, ".", ' punc="true"'),
                                                                      (6.0, 6.2, "fra", ' trunc="true"')]
    a += [(t, t + 0.3, "late", "") for t in np.arange(245, 330, 0.5)]
    a += [(99.5, 99.7, "you&#39;ve", ""), (99.8, 99.9, "T_V_s", "")]
    b = [(t, t + 0.3, "other", "") for t in np.arange(125, 230, 0.5)] + [(119.9, 120.4, "edge", "")]
    (tmp_path / "annotations/words/XX0001a.A.words.xml").write_text(_words_xml(a))
    (tmp_path / "annotations/words/XX0001a.B.words.xml").write_text(_words_xml(b))
    for name in ("Headset-0", "Headset-1", "Array1-01", "Mix-Headset"):
        sf.write(str(tmp_path / f"audio/XX0001a.{name}.wav"), np.zeros(16000 * 400, dtype=np.float32), 16000)
    return tmp_path


def test_parsing_drops_punctuation_and_fragments(corpus):
    assert [s.agent for s in speakers(corpus, "XX0001a")] == ["A", "B"]
    assert speakers(corpus, "XX0001a")[1].channel == 1
    texts = {w.text for w in words(corpus, "XX0001a", "A")}
    assert texts == {"word", "late", "you've", "TVs"}


def test_windows_distinct(corpus):
    win = select_windows(corpus, meetings=("XX0001a",))
    assert [(s.agent, t) for _, s, t in win] == [("A", 0.0), ("B", 120.0)]


def test_build_streams(corpus):
    ihm = list(build_ami_streams(corpus, "ihm", meetings=("XX0001a",)))
    sdm = list(build_ami_streams(corpus, "sdm", meetings=("XX0001a",)))
    mix = list(build_ami_streams(corpus, "mix", meetings=("XX0001a",)))
    assert [s.id.split("-")[0] for s in ihm] == ["P1", "P2"]
    for s in ihm + sdm + mix:
        assert len(s.audio) == 16000 * 120
        assert all(0 <= w.start and w.end <= 120 for w in s.words)
    b_ihm = ihm[1]
    assert set(b_ihm.text.split()) == {"other"}          # 'edge' crosses the window start: dropped
    assert len(sdm[0].words) >= len(ihm[0].words)        # sdm reference includes everyone in the window
    assert [s.text for s in mix] == [s.text for s in sdm]  # mix: same reference as sdm
    assert mix[0].id.endswith("-mix")
