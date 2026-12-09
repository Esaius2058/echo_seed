"""
BPM estimation with sub-percent resolution.

librosa's default tempo estimate (hop_length=512) can only return values from a coarse grid
(..., 103.4, 112.3, 117.5, 123.0, 129.2, 136.0, 143.6, 161.5, 172.3, ...), with 4-7% between
neighbouring values. That is as large as the whole "comfortable" mixing window, so two tracks
can look 5% apart (or identical) purely because of rounding.

This module uses a 4x finer frame rate (hop_length=128) and interpolates the autocorrelation
peak, so the result is a continuous BPM.
"""

import os
import tempfile

import numpy as np

SAMPLE_RATE = 22050
HOP_LENGTH = 128  # 512 was librosa's default; 128 gives 4x finer lag resolution
MIN_BPM = 60.0
MAX_BPM = 200.0
PRIOR_BPM = 120.0  # gentle preference for tempos near this value (breaks octave ties)
PRIOR_OCTAVES = 1.0  # width of that preference, in octaves


def tempo_from_onset_envelope(
    env: np.ndarray,
    frame_rate: float,
    min_bpm: float = MIN_BPM,
    max_bpm: float = MAX_BPM,
    prior_bpm: float = PRIOR_BPM,
    prior_octaves: float = PRIOR_OCTAVES,
) -> float:
    """
    Tempo (BPM) of a signal from its onset-strength envelope.
    `frame_rate` is envelope frames per second (sample_rate / hop_length). Returns 0.0 if no
    tempo can be found.
    """
    env = np.asarray(env, dtype=float)
    n = len(env)
    if n < 16:
        return 0.0
    env = env - env.mean()
    if not np.any(env):
        return 0.0

    # Autocorrelation via FFT (zero-padded so it doesn't wrap), then undo the linear fade-out
    # that a finite signal causes, which would otherwise favour short lags (fast tempos).
    size = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(env, size)
    ac = np.fft.irfft(spec * np.conj(spec), size)[:n]
    if ac[0] <= 0:
        return 0.0
    ac = ac / ac[0]
    ac = ac * n / (n - np.arange(n))

    lag_lo = max(2, int(np.ceil(60.0 * frame_rate / max_bpm)))
    lag_hi = min(n - 2, int(np.floor(60.0 * frame_rate / min_bpm)))
    if lag_hi <= lag_lo:
        return 0.0

    lags = np.arange(lag_lo, lag_hi + 1)
    bpms = 60.0 * frame_rate / lags
    prior = np.exp(-0.5 * (np.log2(bpms / prior_bpm) / prior_octaves) ** 2)
    weighted = ac[lags] * prior
    best = int(lags[int(np.argmax(weighted))])
    if ac[best] <= 0:
        return 0.0

    # Parabolic interpolation of the peak for sub-frame accuracy.
    y0, y1, y2 = ac[best - 1], ac[best], ac[best + 1]
    denom = y0 - 2.0 * y1 + y2
    delta = 0.5 * (y0 - y2) / denom if denom < 0 else 0.0
    delta = float(np.clip(delta, -1.0, 1.0))
    return float(60.0 * frame_rate / (best + delta))


def estimate_bpm(audio_bytes: bytes) -> float:
    """Blocking: decode audio bytes (e.g. a Deezer mp3 preview) and estimate one BPM for the clip."""
    import librosa  # imported here so the numpy part above can be used and tested without it

    # A temp file is more reliable than BytesIO for mp3 decoding across librosa/soundfile versions.
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        f.write(audio_bytes)
        path = f.name
    try:
        y, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP_LENGTH)
        return round(tempo_from_onset_envelope(env, sr / HOP_LENGTH), 2)
    finally:
        os.remove(path)
