"""
Tests for: folding tempos into the mixing window, applying that in the analyzer, and the
feature-aware reorder report (key, energy, clashes). No network, audio or Spotify is touched.
"""
import asyncio
import contextlib
import io
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import echoseed.agents.analyzer as analyzer
import echoseed.api.playlist_service as svc
import echoseed.tools.audio_features as af
from echoseed.model.track import Track


# ── normalize_tempo ──────────────────────────────────────────────────────────

def test_double_time_readings_fold_to_the_slow_pulse():
    for raw, folded in ((158.9, 79.45), (171.5, 85.75), (173.9, 86.95), (192.1, 96.05)):
        assert abs(af.normalize_tempo(raw) - folded) < 1e-9

def test_slow_readings_are_doubled():
    assert abs(af.normalize_tempo(62.4) - 124.8) < 1e-9
    assert af.normalize_tempo(35.0) == 70.0

def test_window_is_70_inclusive_to_140_exclusive():
    assert af.normalize_tempo(70.0) == 70.0
    assert af.normalize_tempo(139.9) == 139.9
    assert af.normalize_tempo(140.0) == 70.0

def test_normalizing_is_idempotent_and_leaves_bad_values_alone():
    for bpm in (74.0, 102.0, 158.9, 62.4, 280.0):
        once = af.normalize_tempo(bpm)
        assert af.normalize_tempo(once) == once
        assert 70.0 <= once < 140.0
    assert af.normalize_tempo(0) == 0 and af.normalize_tempo(None) is None

def test_window_can_be_changed():
    assert abs(af.normalize_tempo(70.0, low=100.0) - 140.0) < 1e-9


# ── analyzer: fold after the cache, keep the raw reading ─────────────────────

class _DummyClient:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url):
        return SimpleNamespace(content=b"mp3", raise_for_status=lambda: None)


def _run_analyzer(tracks, catalog, cache_file):
    async def fake_catalog(client, ids):
        return {t: catalog[t] for t in ids if t in catalog}

    with patch.object(af, "FEATURE_CACHE_FILE", cache_file), \
            patch.object(analyzer, "_make_client", lambda: _DummyClient()), \
            patch.object(af, "fetch_recco_features", fake_catalog), \
            patch.object(af, "analyze_audio_bytes", lambda audio: {}):
        return asyncio.run(analyzer.analyzer_node({"tracks": tracks, "preview_urls": {}}))["features"]


CATALOG_ROW = {"tempo": 158.9, "energy": 0.5, "danceability": 0.6, "acousticness": 0.2, "valence": 0.4, "key": 9, "mode": 0}


def test_analyzer_returns_folded_bpm_and_keeps_the_raw_reading():
    with tempfile.TemporaryDirectory() as d:
        feats = _run_analyzer(["hideout"], {"hideout": CATALOG_ROW}, Path(d) / "cache.json")
        assert abs(feats["hideout"]["bpm"] - 79.45) < 1e-9
        assert feats["hideout"]["bpm_raw"] == 158.9

def test_the_cache_holds_the_raw_value_so_the_window_can_change_later():
    with tempfile.TemporaryDirectory() as d:
        cache = Path(d) / "cache.json"
        _run_analyzer(["hideout"], {"hideout": CATALOG_ROW}, cache)
        assert json.loads(cache.read_text())["hideout"]["features"]["bpm"] == 158.9

def test_cached_vectors_are_folded_too():
    with tempfile.TemporaryDirectory() as d:
        cache = Path(d) / "cache.json"
        _run_analyzer(["hideout"], {"hideout": CATALOG_ROW}, cache)
        again = _run_analyzer(["hideout"], {}, cache)              # nothing from the catalog this time: served from cache
        assert abs(again["hideout"]["bpm"] - 79.45) < 1e-9 and again["hideout"]["bpm_raw"] == 158.9


# ── Camelot clashes and order quality ────────────────────────────────────────

def test_camelot_clash_rules():
    clash = svc.camelot_clash
    assert clash("8A", "8A") is False            # same key
    assert clash("8A", "9A") is False            # one step on the wheel
    assert clash("8A", "7A") is False
    assert clash("12A", "1A") is False           # the wheel wraps around
    assert clash("8A", "8B") is False            # relative major/minor
    assert clash("8A", "9B") is False            # diagonal
    assert clash("8A", "10A") is False           # two steps: the "energy boost"
    assert clash("8A", "11A") is True            # three steps
    assert clash("8A", "2B") is True
    assert clash("8A", "10B") is True            # other ring, two steps
    assert clash("8A", None) is None and clash("", "8A") is None
    assert clash("8A", "13A") is None and clash("0B", "8A") is None     # not positions on the wheel

def test_order_quality_counts_clashes_and_energy_moves():
    feats = {
        "a": {"camelot": "8A", "energy": 0.9},
        "b": {"camelot": "9A", "energy": 0.8},      # fine, small move
        "c": {"camelot": "2B", "energy": 0.2},      # clash, big drop
    }
    q = svc.order_quality(["a", "b", "c"], feats)
    assert q["key_pairs"] == 2 and q["key_clashes"] == 1
    assert q["energy_moves"] == 2 and abs(q["avg_energy_move"] - 0.35) < 1e-9 and abs(q["max_energy_move"] - 0.6) < 1e-9

def test_order_quality_skips_tracks_without_data():
    q = svc.order_quality(["a", "x", "b"], {"a": {"camelot": "8A"}, "b": {"camelot": "8B"}})
    assert q["key_pairs"] == 1 and q["key_clashes"] == 0 and q["energy_moves"] == 0 and q["avg_energy_move"] is None


# ── the report ───────────────────────────────────────────────────────────────

def _result(features, applied=False):
    ids = ["a", "b", "c"]
    tracks = [Track(id=i, name=f"song {i}", artist="art", album="alb", preview_url=None, duration_ms=1000) for i in ids]
    return svc.ReorderResult(
        playlist_id="PL", playlist_name="Test", ordered=tracks,
        bpms={i: features[i]["bpm"] for i in ids}, unanalyzed=[],
        transitions=[
            {"from": "a", "to": "b", "score": 0.9, "status": "ok"},
            {"from": "b", "to": "c", "score": 0.5, "status": "stretch"},
        ],
        cuts_before=1, cuts_after=0, pairs=2, features=features,
        quality_before={"key_pairs": 2, "key_clashes": 2, "energy_moves": 2, "avg_energy_move": 0.5, "max_energy_move": 0.7},
        quality_after=svc.order_quality(ids, features), applied=applied,
    )


def _print(result):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        svc.print_reorder_report(result)
    return buf.getvalue()


FEATS = {
    "a": {"bpm": 79.45, "bpm_raw": 158.9, "camelot": "8A", "energy": 0.9, "danceability": 0.5, "acousticness": 0.1},
    "b": {"bpm": 82.0, "bpm_raw": 82.0, "camelot": "9A", "energy": 0.55, "danceability": 0.6, "acousticness": 0.2},
    "c": {"bpm": 85.0, "bpm_raw": 85.0, "camelot": "2B", "energy": 0.2, "danceability": 0.7, "acousticness": 0.3},
}


def test_report_shows_features_flags_and_quality_lines():
    out = _print(_result(FEATS))
    assert "Key" in out and "Nrg" in out and "Dnc" in out and "Aco" in out
    assert "79.5*" in out and "* tempo folded" in out            # the folded tempo is marked
    assert "key clash" in out                                    # b -> c: 9A to 2B
    assert "energy down 35" in out and "energy up" not in out    # a -> b: 0.9 to 0.55 is 35 points down
    assert "Key clashes (Camelot wheel):             2/2 -> 1/2" in out
    assert "Average energy change per transition:    0.50 ->" in out
    assert "Out-of-window transitions (tempo):       1/2 -> 0/2" in out

def test_report_without_features_keeps_the_plain_layout():
    plain = {i: {"bpm": b} for i, b in (("a", 80.0), ("b", 82.0), ("c", 85.0))}
    r = _result(plain)
    r.features, r.quality_before, r.quality_after = {}, {}, {}
    out = _print(r)
    assert "Nrg" not in out and "Key clashes" not in out and "Out-of-window" in out