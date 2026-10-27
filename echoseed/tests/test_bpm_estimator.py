import io
import numpy as np
import soundfile as sf
from echoseed.agents.audio_analyzer import estimate_bpm  # adjust path


def click_track(bpm: float, seconds: int = 30, sr: int = 22050) -> bytes:
    y = np.zeros(sr * seconds, dtype=np.float32)
    step = int(sr * 60 / bpm)
    t = np.arange(400) / sr
    click = (np.hanning(400) * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    for i in range(0, len(y) - 400, step):
        y[i : i + 400] += click
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV")
    return buf.getvalue()


def test_estimates_click_track_tempo():
    bpm = estimate_bpm(click_track(120))
    # beat trackers often report half/double time, which the scorer already handles
    assert any(abs(bpm - target) / target < 0.03 for target in (60, 120, 240)), bpm
