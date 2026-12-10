import numpy as np

from sasr.data import synthetic_stream
from sasr.vad import EnergyVAD, GapDetector

SR = 16_000


def _speech_mask(stream, frame_s):
    n = len(stream.audio) // int(frame_s * SR)
    mask = np.zeros(n, dtype=bool)
    for w in stream.words:
        mask[int(w.start / frame_s): int(np.ceil(w.end / frame_s))] = True
    return mask


def test_energy_vad_finds_words_and_ignores_noise():
    s = synthetic_stream(seed=1, n_words=40)
    vad = EnergyVAD(hangover_frames=0, onset_frames=1)
    dec = vad.process(s.audio)
    truth = _speech_mask(s, vad.frame_s)[: len(dec)]
    assert (dec == truth).mean() > 0.95


def test_block_size_does_not_change_decisions():
    s = synthetic_stream(seed=2, n_words=30)
    a = EnergyVAD().process(s.audio)
    vad = EnergyVAD()
    rng = np.random.default_rng(0)
    i, parts = 0, []
    while i < len(s.audio):
        n = int(rng.integers(1, 2000))
        parts.append(vad.process(s.audio[i:i + n]))
        i += n
    assert np.array_equal(a, np.concatenate(parts))


def test_hangover_bridges_short_gaps():
    s = synthetic_stream(seed=3, n_words=30, word_gap=(0.03, 0.08))
    dec = EnergyVAD(hangover_frames=8).process(s.audio)
    fs = 0.02
    for a, b in zip(s.words, s.words[1:]):
        if b.start - a.end < 0.1:  # gap inside a sentence
            assert dec[int(a.end / fs) + 1: int(b.start / fs)].all()


def _gaps(det, audio, block=320):
    out = []
    for i in range(0, len(audio), block):
        out += det.process(audio[i:i + block])
    return out


def test_gap_detector_finds_word_gaps_and_pauses_once():
    st = synthetic_stream(seed=3, n_words=60)
    gaps = _gaps(GapDetector(gap_s=0.06, min_loud_s=0.1), st.audio)
    ws = st.words
    true = [b.start - a.end for a, b in zip(ws, ws[1:])]
    long_enough = sum(g >= 0.08 for g in true)           # clearly longer than gap_s
    assert len(gaps) >= 0.9 * long_enough
    assert len(gaps) <= sum(g >= 0.05 for g in true) + 1  # never more than one per real gap
    # every detected gap starts in real silence between two words (10 ms frames, ramps)
    for g in gaps:
        assert not any(w.start + 0.02 < g < w.end - 0.02 for w in ws)


def test_gap_detector_ignores_silence_and_block_size():
    rng = np.random.default_rng(0)
    assert _gaps(GapDetector(), (rng.standard_normal(16000 * 5) * 1e-3).astype(np.float32)) == []
    st = synthetic_stream(seed=4, n_words=40)
    assert _gaps(GapDetector(gap_s=0.06), st.audio, 320) == _gaps(GapDetector(gap_s=0.06), st.audio, 1234)
