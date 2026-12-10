"""Signal-processing building blocks, written from scratch in NumPy.

Whisper computes its own features internally, so the recogniser never calls this
module. It exists for the VAD, for analysis figures, and as a from-first-principles
copy of Whisper's front end that you can check line by line:

    16 kHz audio -> 25 ms Hann window (400 samples), 10 ms hop (160 samples)
    -> 400-point real FFT -> power spectrum -> 80 (or 128) Slaney mel bands
    -> log10, clamp to 8 (= 80 dB) below the max, scale to roughly [-1, 1].

``tests/test_dsp.py`` checks the pieces against known answers (and against
librosa when it is installed).
"""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16_000


# ----------------------------------------------------------------------------- windows

def hann(n: int, periodic: bool = True) -> np.ndarray:
    """Hann window. ``periodic=True`` is the STFT convention (torch, librosa):
    the window is one period of a cosine, so overlapped windows sum to a constant."""
    if n == 1:
        return np.ones(1)
    m = n if periodic else n - 1
    k = np.arange(n)
    return 0.5 - 0.5 * np.cos(2 * np.pi * k / m)


def hamming(n: int, periodic: bool = True) -> np.ndarray:
    """Hamming window: like Hann but does not reach zero, lower first sidelobe."""
    if n == 1:
        return np.ones(1)
    m = n if periodic else n - 1
    k = np.arange(n)
    return 0.54 - 0.46 * np.cos(2 * np.pi * k / m)


_WINDOWS = {"hann": hann, "hamming": hamming, "rect": lambda n, periodic=True: np.ones(n)}


def get_window(name: str, n: int) -> np.ndarray:
    return _WINDOWS[name](n)


# ----------------------------------------------------------------------------- framing / STFT

def frame_signal(x: np.ndarray, frame_len: int, hop: int, center: bool = False) -> np.ndarray:
    """Cut ``x`` into overlapping frames, shape (n_frames, frame_len).

    ``center=True`` reflect-pads by frame_len // 2 on both sides so frame t is
    centred on sample t * hop (torch.stft / librosa convention)."""
    x = np.asarray(x, dtype=np.float64)
    if center:
        pad = frame_len // 2
        mode = "reflect" if len(x) > pad else "constant"
        x = np.pad(x, pad, mode=mode)
    if len(x) < frame_len:
        return np.zeros((0, frame_len))
    return np.lib.stride_tricks.sliding_window_view(x, frame_len)[::hop]


def stft(x: np.ndarray, n_fft: int = 400, hop: int = 160, window: str = "hann",
         center: bool = True) -> np.ndarray:
    """Short-time Fourier transform, shape (n_frames, n_fft // 2 + 1), complex."""
    frames = frame_signal(x, n_fft, hop, center=center)
    return np.fft.rfft(frames * get_window(window, n_fft), n=n_fft, axis=-1)


def power_spectrogram(x: np.ndarray, n_fft: int = 400, hop: int = 160,
                      window: str = "hann", center: bool = True) -> np.ndarray:
    return np.abs(stft(x, n_fft, hop, window, center)) ** 2


# ----------------------------------------------------------------------------- mel scale

_F_SP = 200.0 / 3          # Slaney: 66.67 Hz per mel below 1 kHz
_MIN_LOG_HZ = 1000.0
_MIN_LOG_MEL = _MIN_LOG_HZ / _F_SP
_LOGSTEP = np.log(6.4) / 27.0


def hz_to_mel(f, htk: bool = False):
    """Hz -> mel. Slaney (default, used by Whisper/librosa) is linear below 1 kHz
    and logarithmic above; HTK is 2595 * log10(1 + f / 700) everywhere."""
    f = np.asanyarray(f, dtype=np.float64)
    if htk:
        return 2595.0 * np.log10(1.0 + f / 700.0)
    log_part = _MIN_LOG_MEL + np.log(np.maximum(f, _MIN_LOG_HZ) / _MIN_LOG_HZ) / _LOGSTEP
    return np.where(f >= _MIN_LOG_HZ, log_part, f / _F_SP)


def mel_to_hz(m, htk: bool = False):
    m = np.asanyarray(m, dtype=np.float64)
    if htk:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    log_part = _MIN_LOG_HZ * np.exp(_LOGSTEP * (m - _MIN_LOG_MEL))
    return np.where(m >= _MIN_LOG_MEL, log_part, _F_SP * m)


def mel_filterbank(sr: int = SAMPLE_RATE, n_fft: int = 400, n_mels: int = 80,
                   fmin: float = 0.0, fmax: float | None = None, htk: bool = False,
                   slaney_norm: bool = True) -> np.ndarray:
    """Triangular mel filters, shape (n_mels, n_fft // 2 + 1).

    Band i rises from mel point i to i+1 and falls to i+2, with the points evenly
    spaced on the mel axis. Slaney normalisation scales each triangle to unit area
    so wide high-frequency bands do not dominate."""
    fmax = sr / 2 if fmax is None else fmax
    fft_freqs = np.linspace(0.0, sr / 2, n_fft // 2 + 1)
    hz_pts = mel_to_hz(np.linspace(hz_to_mel(fmin, htk), hz_to_mel(fmax, htk), n_mels + 2), htk)
    widths = np.diff(hz_pts)
    ramps = hz_pts[:, None] - fft_freqs[None, :]
    rising = -ramps[:-2] / widths[:-1, None]
    falling = ramps[2:] / widths[1:, None]
    weights = np.maximum(0.0, np.minimum(rising, falling))
    if slaney_norm:
        weights *= (2.0 / (hz_pts[2:] - hz_pts[:-2]))[:, None]
    return weights


def log_mel_spectrogram(x: np.ndarray, sr: int = SAMPLE_RATE, n_fft: int = 400,
                        hop: int = 160, n_mels: int = 80) -> np.ndarray:
    """Whisper-style log-mel features, shape (n_mels, n_frames).

    30 s of audio gives exactly 3000 frames: Whisper drops the final STFT frame."""
    spec = power_spectrogram(x, n_fft, hop, center=True)[:-1]
    mel = mel_filterbank(sr, n_fft, n_mels) @ spec.T
    log = np.log10(np.maximum(mel, 1e-10))
    log = np.maximum(log, log.max() - 8.0)
    return (log + 4.0) / 4.0


# ----------------------------------------------------------------------------- energy

def frame_energy_db(x: np.ndarray, frame_len: int, hop: int | None = None) -> np.ndarray:
    """Mean power per frame in dB relative to full scale (a full-scale sine is -3 dB)."""
    frames = frame_signal(x, frame_len, hop or frame_len)
    return 10.0 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
