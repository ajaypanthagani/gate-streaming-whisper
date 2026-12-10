import numpy as np
import pytest

from sasr import dsp

SR = 16_000


def test_periodic_hann_overlap_adds_to_constant():
    w = dsp.hann(400)
    hop = 100  # 75 % overlap
    total = np.zeros(400 * 6)
    for start in range(0, len(total) - 400 + 1, hop):
        total[start:start + 400] += w
    middle = total[400:-400]
    assert np.allclose(middle, middle[0])
    assert np.isclose(w.sum(), 200.0)


def test_symmetric_hann_ends_at_zero():
    w = dsp.hann(11, periodic=False)
    assert w[0] == pytest.approx(0) and w[-1] == pytest.approx(0) and w[5] == pytest.approx(1)


def test_frame_count_and_centering():
    x = np.arange(16000.0)
    assert dsp.frame_signal(x, 400, 160).shape == (1 + (16000 - 400) // 160, 400)
    framed = dsp.frame_signal(x, 400, 160, center=True)
    assert framed.shape[0] == 1 + 16000 // 160
    assert framed[5, 200] == 5 * 160  # frame t is centred on sample t * hop


def test_stft_peak_at_sine_frequency():
    t = np.arange(SR) / SR
    x = np.sin(2 * np.pi * 1000 * t)
    spec = dsp.power_spectrogram(x, n_fft=400, hop=160)
    assert np.argmax(spec.mean(axis=0)) == round(1000 * 400 / SR)  # bin 25


def test_parseval_on_rect_frame():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(512)
    X = np.fft.fft(x)
    assert np.isclose(np.sum(x ** 2), np.sum(np.abs(X) ** 2) / len(x))


def test_mel_round_trip_both_scales():
    f = np.array([0, 100, 999, 1000, 1001, 4000, 8000.0])
    for htk in (False, True):
        assert np.allclose(dsp.mel_to_hz(dsp.hz_to_mel(f, htk), htk), f)


def test_mel_filterbank_shape_and_order():
    fb = dsp.mel_filterbank(SR, 400, 80)
    assert fb.shape == (80, 201)
    assert (fb >= 0).all()
    peaks = fb.argmax(axis=1)
    assert (np.diff(peaks) >= 0).all()


def test_log_mel_whisper_shape():
    x = np.random.default_rng(0).standard_normal(30 * SR) * 0.1
    feats = dsp.log_mel_spectrogram(x)
    assert feats.shape == (80, 3000)
    assert feats.max() - feats.min() <= 2.0 + 1e-9  # 8 orders of magnitude / 4


def test_matches_librosa_when_installed():
    librosa = pytest.importorskip("librosa")
    ours = dsp.mel_filterbank(SR, 400, 80)
    ref = librosa.filters.mel(sr=SR, n_fft=400, n_mels=80)
    assert np.allclose(ours, ref, atol=1e-6)


def test_energy_db_full_scale_sine():
    t = np.arange(SR) / SR
    e = dsp.frame_energy_db(np.sin(2 * np.pi * 400 * t), 320)  # exactly 8 cycles per 20 ms frame
    assert np.allclose(e, -3.01, atol=0.01)
