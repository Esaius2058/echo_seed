import numpy as np

from echoseed.tools.tempo_estimation import (
    HOP_LENGTH,
    SAMPLE_RATE,
    tempo_from_onset_envelope,
)

FRAME_RATE = SAMPLE_RATE / HOP_LENGTH


def envelope(
    bpm: float, seconds: int = 30, hats: float = 0.5, noise: float = 0.15, seed: int = 0
):
    """Synthetic onset envelope: a beat plus quieter off-beat hi-hats and noise."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FRAME_RATE)
    t = np.arange(n) / FRAME_RATE
    env = np.zeros(n)
    period = 60.0 / bpm
    k = 0
    while k * period < seconds:
        for offset, amp in ((0.0, 1.0), (period / 2, hats)):
            env += amp * np.exp(-0.5 * ((t - (k * period + offset)) / 0.012) ** 2)
        k += 1
    return env + noise * rng.random(n)


def test_fractional_tempos_are_accurate_to_a_fraction_of_a_percent():
    # librosa's default hop-512 grid is 4-7% apart (e.g. 123.0 -> 129.2); this should not be.
    for bpm in (81.3, 98.6, 111.4, 121.7, 126.3, 131.8, 148.5):
        est = tempo_from_onset_envelope(envelope(bpm), FRAME_RATE)
        assert abs(est / bpm - 1) < 0.002, (bpm, est)


def test_two_close_tempos_are_told_apart():
    a = tempo_from_onset_envelope(envelope(123.0), FRAME_RATE)
    b = tempo_from_onset_envelope(envelope(126.0), FRAME_RATE)
    assert 1.5 < b - a < 4.5  # the old grid would have returned the same value for both


def test_silence_and_tiny_input_return_zero():
    assert tempo_from_onset_envelope(np.zeros(5000), FRAME_RATE) == 0.0
    assert tempo_from_onset_envelope(np.ones(5), FRAME_RATE) == 0.0
