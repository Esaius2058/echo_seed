"""A killed or interrupted analysis must keep the tracks it already finished."""
import asyncio
import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import echoseed.agents.analyzer as analyzer
import echoseed.tools.audio_features as af

ROW = {"tempo": 100.0, "energy": 0.5, "danceability": 0.6, "acousticness": 0.2, "valence": 0.4, "key": 9, "mode": 0}
TRACKS = ["t1", "t2", "t3", "t4"]


class _Client:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url):
        return SimpleNamespace(content=url.encode(), raise_for_status=lambda: None)


async def _catalog(client, ids):
    return {t: dict(ROW) for t in ids}


def _state():
    return {"tracks": TRACKS, "preview_urls": {t: f"http://x/{t}" for t in TRACKS}}


def test_finished_tracks_survive_an_interrupted_run_and_are_not_redone():
    analyzed = []

    def slow_on_t4(audio):
        analyzed.append(audio.decode()[-2:])
        if audio.endswith(b"t4"):
            time.sleep(1.0)                      # still busy when the run is cut off
        return {}

    with tempfile.TemporaryDirectory() as d:
        cache = Path(d) / "cache.json"
        with patch.object(af, "FEATURE_CACHE_FILE", cache), \
                patch.object(analyzer, "_make_client", lambda: _Client()), \
                patch.object(af, "fetch_recco_features", _catalog), \
                patch.object(af, "analyze_audio_bytes", slow_on_t4):
            try:
                asyncio.run(asyncio.wait_for(analyzer.analyzer_node(_state()), timeout=0.5))
            except (asyncio.TimeoutError, TimeoutError):
                pass                              # the stand-in for the process being killed

            saved = set(json.loads(cache.read_text()))
            assert saved == {"t1", "t2", "t3"}    # t4 was unfinished, the rest were kept

            analyzed.clear()
            out = asyncio.run(analyzer.analyzer_node(_state()))["features"]
            assert set(out) == set(TRACKS)
            assert analyzed == ["t4"]             # only the unfinished track was analysed again

def test_a_clean_run_still_caches_everything():
    with tempfile.TemporaryDirectory() as d:
        cache = Path(d) / "cache.json"
        with patch.object(af, "FEATURE_CACHE_FILE", cache), \
                patch.object(analyzer, "_make_client", lambda: _Client()), \
                patch.object(af, "fetch_recco_features", _catalog), \
                patch.object(af, "analyze_audio_bytes", lambda audio: {}):
            out = asyncio.run(analyzer.analyzer_node(_state()))["features"]
        assert set(out) == set(TRACKS) and set(json.loads(cache.read_text())) == set(TRACKS)

def test_progress_is_logged_as_tracks_finish():
    import logging
    records = []

    class Grab(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = Grab()
    analyzer.logger.addHandler(handler)
    analyzer.logger.setLevel(logging.INFO)
    try:
        with tempfile.TemporaryDirectory() as d, \
                patch.object(af, "FEATURE_CACHE_FILE", Path(d) / "c.json"), \
                patch.object(analyzer, "_make_client", lambda: _Client()), \
                patch.object(af, "fetch_recco_features", _catalog), \
                patch.object(af, "analyze_audio_bytes", lambda audio: {}):
            asyncio.run(analyzer.analyzer_node(_state()))
    finally:
        analyzer.logger.removeHandler(handler)
    assert [m for m in records if m.startswith("Analyzed ")] == [f"Analyzed {i}/4 tracks" for i in range(1, 5)]
