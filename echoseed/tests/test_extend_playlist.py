"""
Tests for SpotifyPlaylistService.extend_playlist (adding songs that fit a playlist).

Everything is faked: no Spotify, Deezer, Gemini or audio is touched. Track ids encode their tempo,
so "t104" is an existing track at 104 BPM, "c106" a suggested song at 106 BPM, and "x1" a suggested
song whose BPM can't be determined.
"""
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest

import echoseed.api.playlist_service as svc
from echoseed.api.playlist_service import SpotifyPlaylistService, plan_insertions


# ── fakes ────────────────────────────────────────────────────────────────────

def entry(track_id, artist_id="A1", local=False):
    if local:
        return {"is_local": True, "track": {"id": None, "name": "local file"}}
    return {"track": {
        "id": track_id, "name": f"song {track_id}", "artists": [{"id": artist_id, "name": "art"}],
        "album": {"name": "alb"}, "preview_url": None, "duration_ms": 1000,
    }}


class FakeSpotify:
    def __init__(self, track_ids, owner="me", local=False):
        self.items = [entry(i) for i in track_ids] + ([entry(None, local=True)] if local else [])
        self.owner = owner
        self.writes = []

    def me(self):
        return {"id": "me"}

    def current_user_playlists(self, limit=50, offset=0):
        return {"items": [{"id": "PL1", "name": "Road Trip", "owner": {"id": self.owner}}], "next": None}

    def next(self, page):
        return None

    def playlist(self, pid, fields=None):
        return {"name": "Road Trip", "owner": {"id": self.owner}, "collaborative": False}

    def playlist_items(self, pid, limit=100, offset=0, additional_types=None, fields=None):
        if fields == "total":
            return {"total": len(self.items)}
        page = self.items[offset: offset + limit]
        return {"items": page, "next": "more" if offset + limit < len(self.items) else None}

    def artists(self, ids):
        return {"artists": [{"id": i, "genres": ["hip hop", "rap"]} for i in ids]}

    def playlist_replace_items(self, pid, uris):
        self.writes.append(("replace", len(uris)))
        self.items = [entry(u.split(":")[-1]) for u in uris]

    def playlist_add_items(self, pid, uris):
        self.writes.append(("add", len(uris)))
        self.items += [entry(u.split(":")[-1]) for u in uris]

    def ids(self):
        return [e["track"]["id"] for e in self.items]


@contextmanager
def environment():
    """Redirects the cache, plan and backup files to a temp dir and fakes BPM analysis."""
    analyzed = []

    def fake_analyze(tracks):
        analyzed.extend(t["id"] for t in tracks)
        return {t["id"]: float(t["id"][1:]) for t in tracks if not t["id"].startswith("x")}

    with tempfile.TemporaryDirectory() as d, \
            patch.object(svc, "BPM_CACHE_FILE", Path(d) / "bpm.json"), \
            patch.object(svc, "PLAN_DIR", Path(d) / "plans"), \
            patch.object(svc, "BACKUP_DIR", Path(d) / "backups"), \
            patch("echoseed.agents.bpm_sequencing.analyze_bpms", fake_analyze):
        yield analyzed


def agent(*rounds):
    """A fake suggest(): the n-th call returns the n-th list of candidate ids."""
    calls = []

    def suggest(tracks, ask, exclude_ids, genres):
        calls.append({"ask": ask, "exclude": set(exclude_ids), "genres": genres})
        ids = rounds[len(calls) - 1] if len(calls) <= len(rounds) else []
        return [{"id": i, "uri": f"spotify:track:{i}", "name": f"new {i}", "artist": "newart",
                 "preview_url": None} for i in ids]

    return suggest, calls


EXISTING = ["t100", "t104", "t108", "t112"]


# ── placement (pure logic) ───────────────────────────────────────────────────

def cand(i):
    return {"id": i}


def test_song_goes_between_neighbours_it_matches():
    placed, order = plan_insertions(["a", "b", "c"], {"a": 100.0, "b": 104.0, "c": 108.0, "x": 106.0}, [cand("x")], 1)
    assert [p["candidate"]["id"] for p in placed] == ["x"]
    assert order == ["a", "b", "x", "c"]

def test_song_that_fits_nowhere_is_rejected():
    placed, order = plan_insertions(["a", "b"], {"a": 100.0, "b": 104.0, "x": 160.0}, [cand("x")], 1)
    assert placed == [] and order == ["a", "b"]

def test_song_with_no_bpm_is_ignored():
    placed, _ = plan_insertions(["a", "b"], {"a": 100.0, "b": 104.0}, [cand("x")], 1)
    assert placed == []

def test_half_time_fit_needs_permission():
    bpms = {"a": 112.0, "b": 112.5, "x": 56.0}
    assert plan_insertions(["a", "b"], bpms, [cand("x")], 1)[0] == []
    assert len(plan_insertions(["a", "b"], bpms, [cand("x")], 1, allow_half_time=True)[0]) == 1

def test_interior_beats_the_start_on_a_tie():
    _, order = plan_insertions(["a", "b"], {"a": 110.0, "b": 112.0, "x": 111.0}, [cand("x")], 1)
    assert order == ["a", "x", "b"]       # the playlist's first track stays first

def test_song_that_bridges_a_gap_beats_one_that_does_not():
    bpms = {"a": 100.0, "b": 110.0, "bridge": 105.0, "same": 100.5}
    placed, order = plan_insertions(["a", "b"], bpms, [cand("same"), cand("bridge")], 1)
    assert placed[0]["candidate"]["id"] == "bridge" and order == ["a", "bridge", "b"]

def test_gap_next_to_an_unknown_bpm_is_skipped():
    _, order = plan_insertions(["a", "u", "b"], {"a": 100.0, "b": 100.0, "x": 100.5}, [cand("x")], 1)
    assert abs(order.index("x") - order.index("u")) > 1      # never placed beside the unverifiable track

def test_never_places_more_than_asked():
    bpms = {"a": 100.0, "b": 104.0, "x": 101.0, "y": 102.0, "z": 103.0}
    assert len(plan_insertions(["a", "b"], bpms, [cand("x"), cand("y"), cand("z")], 2)[0]) == 2


# ── the full flow ────────────────────────────────────────────────────────────

def test_dry_run_proposes_fitting_songs_and_changes_nothing():
    with environment():
        sp = FakeSpotify(EXISTING)
        suggest, calls = agent(["c106", "c160", "x1"])
        r = SpotifyPlaylistService(sp).extend_playlist("Road Trip", suggest, count=2)

        assert [a["id"] for a in r.added] == ["c106"]
        assert r.final_ids == ["t100", "t104", "c106", "t108", "t112"]
        assert r.stats["suggested"] == 3 and r.stats["no_bpm"] == 1 and r.stats["no_fit"] == 1
        assert r.genres == ["hip hop", "rap"] and calls[0]["genres"] == ["hip hop", "rap"]
        assert not r.applied and sp.writes == [] and sp.ids() == EXISTING
        assert list((svc.PLAN_DIR).glob("*.extend.json"))        # the proposal was saved

def test_apply_adds_exactly_what_the_dry_run_showed():
    with environment():
        sp = FakeSpotify(EXISTING)
        service = SpotifyPlaylistService(sp)
        suggest, calls = agent(["c106", "c160"], ["c999"])
        service.extend_playlist("Road Trip", suggest, count=1)
        searches_after_dry_run = len(calls)

        r = service.extend_playlist("Road Trip", suggest, count=1, apply=True)
        assert len(calls) == searches_after_dry_run                # no new search
        assert r.reused_plan and r.applied
        assert sp.ids() == ["t100", "t104", "c106", "t108", "t112"]
        assert json.loads(r.backup_path.read_text())["uris"] == [f"spotify:track:{i}" for i in EXISTING]
        assert not list(svc.PLAN_DIR.glob("*.extend.json"))        # plan cleaned up after applying

def test_existing_tracks_keep_their_order():
    with environment():
        sp = FakeSpotify(EXISTING)
        suggest, _ = agent(["c102", "c106", "c110"])
        r = SpotifyPlaylistService(sp).extend_playlist("Road Trip", suggest, count=3, apply=True)
        added = {a["id"] for a in r.added}
        assert [i for i in sp.ids() if i not in added] == EXISTING
        assert len(added) == 3

def test_different_count_searches_again():
    with environment():
        sp = FakeSpotify(EXISTING)
        service = SpotifyPlaylistService(sp)
        suggest, calls = agent(["c106"], ["c110"], ["c102"])
        service.extend_playlist("Road Trip", suggest, count=1)
        n = len(calls)
        service.extend_playlist("Road Trip", suggest, count=2, apply=True)
        assert len(calls) > n

def test_playlist_changed_since_dry_run_searches_again():
    with environment():
        sp = FakeSpotify(EXISTING)
        service = SpotifyPlaylistService(sp)
        suggest, _ = agent(["c106"], ["c106"])
        service.extend_playlist("Road Trip", suggest, count=1)
        sp.items.append(entry("t116"))                              # someone edited the playlist
        r = service.extend_playlist("Road Trip", suggest, count=1, apply=True)
        assert not r.reused_plan

def test_a_second_round_is_used_when_the_first_does_not_fit():
    with environment():
        sp = FakeSpotify(EXISTING)
        suggest, calls = agent(["c160", "c170"], ["c106"])
        r = SpotifyPlaylistService(sp).extend_playlist("Road Trip", suggest, count=1)
        assert len(calls) == 2 and [a["id"] for a in r.added] == ["c106"]
        assert {"c160", "c170"} <= calls[1]["exclude"]              # never asks for the same songs twice

def test_known_tracks_are_not_analyzed_again():
    with environment() as analyzed:
        sp = FakeSpotify(EXISTING)
        service = SpotifyPlaylistService(sp)
        suggest, _ = agent(["c106"], ["c106"])
        service.extend_playlist("Road Trip", suggest, count=1, fresh=True)
        first = len(analyzed)
        service.extend_playlist("Road Trip", suggest, count=1, fresh=True)
        assert len(analyzed) == first                               # all four tracks plus c106 were cached

def test_nothing_fits_means_nothing_is_written():
    with environment():
        sp = FakeSpotify(EXISTING)
        suggest, _ = agent(["c160", "c170"], ["c180"])
        r = SpotifyPlaylistService(sp).extend_playlist("Road Trip", suggest, count=2, apply=True)
        assert r.added == [] and not r.applied and r.backup_path is None and sp.writes == []

def test_apply_refuses_a_playlist_that_is_not_yours():
    with environment():
        sp = FakeSpotify(EXISTING, owner="someone-else")
        suggest, _ = agent(["c106"])
        with pytest.raises(PermissionError):
            SpotifyPlaylistService(sp).extend_playlist("Road Trip", suggest, count=1, apply=True)
        assert sp.writes == []

def test_apply_refuses_when_local_files_would_be_lost():
    with environment():
        sp = FakeSpotify(EXISTING, local=True)
        suggest, _ = agent(["c106"])
        service = SpotifyPlaylistService(sp)
        with pytest.raises(RuntimeError):
            service.extend_playlist("Road Trip", suggest, count=1, apply=True)
        assert sp.writes == []
        assert service.extend_playlist("Road Trip", suggest, count=1) is not None   # a dry run is still fine