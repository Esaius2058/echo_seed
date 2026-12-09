I want to add analysis feature in the playlist service where the AI model describes the playlist, it's genres,  overall vibe, the kind of person who would love it and rate it on a scale of one to ten in terms of recommendations based on the user's listening history -  the kind of songs in the playlists they have saved, also is it possible to use playlists that the user listens to the most- is this stat available in the spotify api
"""
AI playlist analysis: what the playlist is, its genres and vibe, who would love it, and a 1-10
score for how well it fits the user's own listening.

Spotify has no "most played playlists" stat. It does expose:
  - top artists and tracks (scope user-top-read)
  - the last 50 plays, each with the playlist or album it was played from (scope user-read-recently-played)
So every run adds the latest 50 plays to a local log (~/.mzooqa_play_log.json). The log is what turns
"last 50 plays" into real per-playlist play counts over time.

The score is anchored in numbers: how much of the playlist is by artists you actually play. The model
explains it and may move it by at most 2 points for fit the artist overlap cannot see (genre, mood).

    python3 -m echoseed.api.playlist_analyzer "playlist name"
"""
import argparse
import json
import logging
import math
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI
from config.logger_config import setup_logger

load_dotenv()
setup_logger()
logger = logging.getLogger("echoseed.playlist_analyzer")

MODEL = "gemini-2.5-flash"

MAX_LIBRARY_PLAYLISTS = 10      # own playlists scanned for taste
LIBRARY_FETCH_WORKERS = 4
LIBRARY_CACHE_FILE = Path.home() / ".mzooqa_taste_cache.json"
LIBRARY_CACHE_TTL = 24 * 3600

PLAY_LOG_FILE = Path.home() / ".mzooqa_play_log.json"
PLAY_LOG_MAX = 5000
RECENT_DAYS = 30                # plays newer than this count as what you listen to now

TOP_TIER_WEIGHT = 1.0           # Spotify top artists and recently played artists
LIBRARY_TIER_WEIGHT = 0.6       # the most frequent artists across your own playlists
LIBRARY_TIER_SIZE = 100
MAX_SCORE_ADJUSTMENT = 2        # how far the model may move the data-based score
MAX_TRACKS_IN_PROMPT = 80

SYSTEM_PROMPT = (
    "You are a sharp, honest music critic and playlist analyst. You only state what the "
    "tracklist and the data support, and you say so when the data is missing."
)


class PlaylistUnreadable(Exception):
    """Spotify refused to show the tracks of this playlist."""


@dataclass
class PlaylistTrack:
    id: Optional[str]
    name: str
    artists: list[str]
    year: Optional[int] = None

    @property
    def label(self) -> str:
        return f"{self.name} - {', '.join(self.artists)}" + (f" ({self.year})" if self.year else "")


@dataclass
class TasteProfile:
    top_artists: list[str] = field(default_factory=list)        # Spotify top artists
    recent_artists: list[str] = field(default_factory=list)     # from the play log, last RECENT_DAYS days
    library_artists: list[str] = field(default_factory=list)    # most frequent across own playlists
    library_track_ids: set = field(default_factory=set)         # tracks already in own playlists
    played_playlists: list[tuple[str, int]] = field(default_factory=list)   # (name, plays), most played first
    plays_logged: int = 0
    plays_from_playlists: int = 0
    notes: list[str] = field(default_factory=list)              # what was unavailable

    @property
    def has_signal(self) -> bool:
        return bool(self.top_artists or self.recent_artists or self.library_artists)


# ── Small helpers ─────────────────────────────────────────────────────────────

def _norm(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.lower())


def _load_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_json(path: Path, data: dict) -> None:
    try:
        path.write_text(json.dumps(data))
    except OSError as e:
        logger.warning("[PlaylistAnalyzer] Could not write %s: %s", path.name, e)


def _status(e: Exception) -> Optional[int]:
    return getattr(e, "http_status", None)


# ── Reading playlists ─────────────────────────────────────────────────────────

_ITEM_FIELDS = "id,name,artists(name),album(release_date)"
_PAGE_FIELDS = f"items(item({_ITEM_FIELDS}),track({_ITEM_FIELDS})),next"   # "track" was renamed "item"


def read_playlist_tracks(sp, playlist_id: str) -> list[PlaylistTrack]:
    """All tracks of a playlist, trimmed to the fields the analysis needs."""
    kwargs = {"limit": 100, "additional_types": ("track",)}
    try:
        page = sp.playlist_items(playlist_id, fields=_PAGE_FIELDS, **kwargs)
    except Exception as e:
        if _status(e) in (403, 404):
            raise PlaylistUnreadable(
                "Spotify will not let this app read that playlist's tracks. It only allows playlists "
                "you own or collaborate on."
            ) from e
        page = sp.playlist_items(playlist_id, **kwargs)     # untrimmed retry if the field filter was rejected

    tracks: list[PlaylistTrack] = []
    while page:
        for entry in page.get("items", []):
            t = entry.get("item") or entry.get("track")
            artists = [a["name"] for a in (t or {}).get("artists", []) if a.get("name")]
            if not t or not artists:          # removed tracks and podcast episodes have no artists
                continue
            year = None
            m = re.match(r"(\d{4})", (t.get("album") or {}).get("release_date") or "")
            if m:
                year = int(m.group(1))
            tracks.append(PlaylistTrack(t.get("id"), t.get("name") or "?", artists, year))
        page = sp.next(page) if page.get("next") else None
    return tracks


def find_playlist(sp, ref: str) -> tuple[str, str]:
    """Playlist id and name from a name, a Spotify id, or a playlist URL/URI."""
    ref = ref.strip()
    m = re.search(r"playlist[/:]([A-Za-z0-9]{22})", ref) or re.fullmatch(r"([A-Za-z0-9]{22})", ref)
    if m:
        pid = m.group(1)
        try:
            return pid, sp.playlist(pid, fields="name")["name"]
        except Exception:
            return pid, pid

    wanted, partial = ref.lower(), []
    page = sp.current_user_playlists(limit=50)
    while page:
        for p in page.get("items", []):
            name = (p or {}).get("name") or ""
            if name.lower() == wanted:
                return p["id"], name
            if wanted in name.lower():
                partial.append(p)
        page = sp.next(page) if page.get("next") else None
    if len(partial) == 1:
        return partial[0]["id"], partial[0]["name"]
    if partial:
        raise LookupError("More than one playlist matches '%s': %s" % (ref, ", ".join(p["name"] for p in partial[:6])))
    raise LookupError(f"No playlist found for '{ref}'.")


# ── Listening history ─────────────────────────────────────────────────────────

def _scan_library(sp, user_id: str) -> dict:
    """{playlist_id: {name, artists: {artist: count}, tracks: [ids]}} for the user's own playlists, cached."""
    entry = _load_json(LIBRARY_CACHE_FILE).get(user_id)
    if entry and time.time() - entry.get("ts", 0) < LIBRARY_CACHE_TTL:
        return entry["playlists"]

    owned, page = [], sp.current_user_playlists(limit=50)
    while page and len(owned) < MAX_LIBRARY_PLAYLISTS + 1:   # one spare, in case the analyzed playlist is among them
        for p in page.get("items", []):
            if not p:
                continue
            mine = (p.get("owner") or {}).get("id") == user_id or p.get("collaborative")
            summary = p.get("items") or p.get("tracks") or {}
            if mine and summary.get("total") != 0:
                owned.append(p)
        page = sp.next(page) if page.get("next") else None
    owned = owned[:MAX_LIBRARY_PLAYLISTS + 1]

    def scan(p):
        try:
            tracks = read_playlist_tracks(sp, p["id"])
        except Exception as e:
            logger.debug("[PlaylistAnalyzer] Skipping %s: %s", p.get("name"), e)
            return p["id"], None
        counts = Counter(a for t in tracks for a in t.artists)
        return p["id"], {"name": p.get("name"), "artists": dict(counts), "tracks": [t.id for t in tracks if t.id]}

    result = {}
    with ThreadPoolExecutor(max_workers=LIBRARY_FETCH_WORKERS) as pool:
        for pid, data in pool.map(scan, owned):
            if data:
                result[pid] = data

    cache = _load_json(LIBRARY_CACHE_FILE)
    cache[user_id] = {"ts": time.time(), "playlists": result}
    _save_json(LIBRARY_CACHE_FILE, cache)
    return result


def sync_play_log(sp) -> tuple[dict, bool]:
    """Adds the latest 50 plays to the local log. Returns (log, whether Spotify answered)."""
    log = _load_json(PLAY_LOG_FILE)
    log.setdefault("plays", [])
    log.setdefault("playlist_names", {})
    try:
        res = sp.current_user_recently_played(limit=50)
    except Exception as e:
        logger.warning("[PlaylistAnalyzer] Recent plays unavailable (needs the user-read-recently-played scope): %s", e)
        return log, False

    seen = {(p["t"], p["id"]) for p in log["plays"]}
    for item in res.get("items", []):
        track, ctx = item.get("track") or {}, item.get("context") or {}
        play = {
            "t": item.get("played_at"),
            "id": track.get("id"),
            "artists": [a["name"] for a in track.get("artists", []) if a.get("name")],
            "ctx": ctx.get("uri"),
            "ctx_type": ctx.get("type"),
        }
        if play["t"] and (play["t"], play["id"]) not in seen:
            log["plays"].append(play)
            seen.add((play["t"], play["id"]))
    log["plays"].sort(key=lambda p: p["t"], reverse=True)
    log["plays"] = log["plays"][:PLAY_LOG_MAX]
    _save_json(PLAY_LOG_FILE, log)
    return log, True


def _played_playlists(sp, log: dict, top: int = 5) -> list[tuple[str, int]]:
    """Playlists you play from most, by counting the context of each logged play."""
    counts = Counter(p["ctx"] for p in log["plays"] if p.get("ctx_type") == "playlist" and p.get("ctx"))
    out, names, changed = [], log["playlist_names"], False
    for uri, n in counts.most_common(top):
        if uri not in names:
            try:
                names[uri] = sp.playlist(uri.rsplit(":", 1)[-1], fields="name")["name"]
            except Exception:
                names[uri] = "(a playlist Spotify will not describe)"
            changed = True
        out.append((names[uri], n))
    if changed:
        _save_json(PLAY_LOG_FILE, log)
    return out


def build_taste_profile(sp, user_id: str, exclude_id: Optional[str] = None) -> TasteProfile:
    taste = TasteProfile()

    try:
        top = sp.current_user_top_artists(limit=20, time_range="medium_term")
        taste.top_artists = [a["name"] for a in top.get("items", [])]
    except Exception:
        taste.notes.append("Spotify top artists were unavailable (needs the user-top-read scope).")

    log, ok = sync_play_log(sp)
    if not ok and not log["plays"]:
        taste.notes.append("Recent plays were unavailable (needs the user-read-recently-played scope).")
    cutoff = datetime.now(timezone.utc) - timedelta(days=RECENT_DAYS)

    def recent(p) -> bool:
        try:
            return datetime.fromisoformat(p["t"].replace("Z", "+00:00")) >= cutoff
        except (ValueError, AttributeError):
            return False

    recent_counts = Counter(a for p in log["plays"] if recent(p) for a in p["artists"])
    taste.recent_artists = [a for a, _ in recent_counts.most_common(30)]
    taste.plays_logged = len(log["plays"])
    taste.plays_from_playlists = sum(1 for p in log["plays"] if p.get("ctx_type") == "playlist")
    taste.played_playlists = _played_playlists(sp, log)

    try:
        library = _scan_library(sp, user_id)
        scanned = [(pid, v) for pid, v in library.items() if pid != exclude_id][:MAX_LIBRARY_PLAYLISTS]
        counts: Counter = Counter()
        for _, v in scanned:
            counts.update(v["artists"])
            taste.library_track_ids.update(v["tracks"])
        taste.library_artists = [a for a, _ in counts.most_common(LIBRARY_TIER_SIZE)]
    except Exception as e:
        taste.notes.append("Your own playlists could not be scanned.")
        logger.warning("[PlaylistAnalyzer] Library scan failed: %s", e)
    return taste


# ── Fit score ─────────────────────────────────────────────────────────────────

def compute_fit(tracks: list[PlaylistTrack], taste: TasteProfile) -> dict:
    """Data-based numbers. 'anchor' is the 1-10 score the model is allowed to adjust by at most 2."""
    weights: dict[str, float] = {_norm(a): LIBRARY_TIER_WEIGHT for a in taste.library_artists}
    weights.update({_norm(a): TOP_TIER_WEIGHT for a in taste.top_artists + taste.recent_artists})

    per_track = [max((weights.get(_norm(a), 0.0) for a in t.artists), default=0.0) for t in tracks]
    n = len(tracks)
    in_library = sum(1 for t in tracks if t.id and t.id in taste.library_track_ids)
    return {
        "tracks": n,
        "anchor": round(1 + 9 * sum(per_track) / n, 1) if taste.has_signal and n else None,
        "artist_match_pct": round(100 * sum(1 for x in per_track if x > 0) / n) if n else 0,
        "strong_match_pct": round(100 * sum(1 for x in per_track if x >= TOP_TIER_WEIGHT) / n) if n else 0,
        "already_in_library_pct": round(100 * in_library / n) if n else 0,
    }


def audio_summary(track_ids: list[str]) -> dict:
    """Averages of whatever audio features are already cached for these tracks (empty if none)."""
    try:
        from echoseed.tools import audio_features as af
    except ImportError:
        return {}
    cached = af.load_cached_features([i for i in track_ids if i])
    if not cached:
        return {}

    def avg(name):
        vals = [v[name] for v in cached.values() if isinstance(v.get(name), (int, float))]
        return round(sum(vals) / len(vals), 2) if vals else None

    bpms = sorted(v["bpm"] for v in cached.values() if v.get("bpm"))
    out = {"tracks_with_audio_data": len(cached), "median_bpm": round(bpms[len(bpms) // 2]) if bpms else None}
    out.update({k: avg(k) for k in ("energy", "danceability", "acousticness", "valence")})
    return {k: v for k, v in out.items() if v is not None}


# ── The model ─────────────────────────────────────────────────────────────────

def make_ai_client() -> OpenAI:
    return OpenAI(
        api_key=os.getenv("GEMINI_API_KEY"),
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )


def build_prompt(name: str, tracks: list[PlaylistTrack], fit: dict, taste: TasteProfile, audio: dict) -> str:
    shown = tracks
    if len(tracks) > MAX_TRACKS_IN_PROMPT:
        step = len(tracks) / MAX_TRACKS_IN_PROMPT
        shown = [tracks[int(i * step)] for i in range(MAX_TRACKS_IN_PROMPT)]

    lines = [f'Playlist: "{name}" ({len(tracks)} tracks' + (f", {len(shown)} shown" if len(shown) < len(tracks) else "") + ")"]
    lines += [t.label for t in shown]

    lines.append("\nListening history of the person this is being rated for:")
    favourites = (taste.top_artists or taste.library_artists)[:15]
    lines.append("- Artists they play most: " + (", ".join(favourites) if favourites else "unknown"))
    if taste.recent_artists:
        lines.append("- Artists in their recent plays: " + ", ".join(taste.recent_artists[:10]))
    if taste.played_playlists:
        lines.append("- Playlists they play from most: " + "; ".join(f"{n} ({c} plays)" for n, c in taste.played_playlists))
    for note in taste.notes:
        lines.append(f"- Missing data: {note}")

    lines.append("\nMeasured facts about this playlist:")
    lines.append(f"- {fit['artist_match_pct']}% of tracks are by artists they play "
                 f"({fit['strong_match_pct']}% by their current top or recent artists)")
    lines.append(f"- {fit['already_in_library_pct']}% of the tracks are already in their own playlists")
    if audio:
        lines.append("- Average audio features of the analysed tracks: " + ", ".join(f"{k} {v}" for k, v in audio.items()))

    anchor = fit["anchor"]
    if anchor is None:
        score_rule = '"score": null, because there is no listening history to rate against; say so in "score_reason".'
    else:
        score_rule = (f'"score": an integer from 1 to 10. The data-based score is {anchor}. Stay within {MAX_SCORE_ADJUSTMENT} '
                      "points of it, and move it only for genre or mood fit that artist overlap cannot show.")
    lines.append(
        "\nReturn ONLY a JSON object with these keys:\n"
        '  "summary": 2-3 plain sentences on what this playlist is and how it plays.\n'
        '  "genres": up to 5 lowercase genres, dominant first. Use your own knowledge of the artists and songs.\n'
        '  "vibe": one short line on the overall mood and energy.\n'
        '  "listener": one sentence on the kind of person who would love it.\n'
        f"  {score_rule}\n"
        '  "score_reason": 1-2 sentences linking the score to their listening history.\n'
        "No emojis. Do not invent facts the tracklist and data do not support."
    )
    return "\n".join(lines)


def _parse_json(text: str) -> dict:
    text = re.sub(r"```(?:json)?", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in the model's reply")
    return json.loads(text[start:end + 1])


def _ask_model(client, prompt: str) -> dict:
    last_error = None
    for _ in range(2):          # one retry if the reply is not valid JSON
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        )
        try:
            return _parse_json(response.choices[0].message.content)
        except ValueError as e:
            last_error = e
    raise RuntimeError(f"The model did not return usable JSON: {last_error}")


def _clean_result(raw: dict, anchor: Optional[float]) -> dict:
    genres = [str(g).strip().lower() for g in (raw.get("genres") or []) if str(g).strip()][:5]
    score = None
    if anchor is not None:
        try:
            score = int(round(float(raw.get("score"))))
        except (TypeError, ValueError):
            score = int(round(anchor))
        low, high = max(1, math.ceil(anchor - MAX_SCORE_ADJUSTMENT)), min(10, math.floor(anchor + MAX_SCORE_ADJUSTMENT))
        score = max(low, min(high, score))      # the model cannot contradict the data by more than 2 points
    return {
        "summary": str(raw.get("summary") or "").strip(),
        "genres": genres,
        "vibe": str(raw.get("vibe") or "").strip(),
        "listener": str(raw.get("listener") or "").strip(),
        "score": score,
        "score_reason": str(raw.get("score_reason") or "").strip(),
    }


# ── Entry points ──────────────────────────────────────────────────────────────

def analyze_playlist(sp, ai_client, playlist_id: str, playlist_name: Optional[str] = None,
                     tracks: Optional[list[PlaylistTrack]] = None, use_history: bool = True) -> dict:
    """Pass `tracks` if you already have them; otherwise they are read from Spotify."""
    user_id = sp.me()["id"]
    if playlist_name is None:
        try:
            playlist_name = sp.playlist(playlist_id, fields="name")["name"]
        except Exception:
            playlist_name = playlist_id
    tracks = tracks if tracks is not None else read_playlist_tracks(sp, playlist_id)
    if not tracks:
        raise PlaylistUnreadable("That playlist has no tracks to analyse.")

    taste = build_taste_profile(sp, user_id, exclude_id=playlist_id) if use_history else TasteProfile(
        notes=["Listening history was switched off."])
    fit = compute_fit(tracks, taste)
    audio = audio_summary([t.id for t in tracks])

    result = _clean_result(_ask_model(ai_client, build_prompt(playlist_name, tracks, fit, taste, audio)), fit["anchor"])
    result.update(
        name=playlist_name,
        stats={**fit, **({"audio": audio} if audio else {})},
        most_played_playlists=taste.played_playlists,
        plays_logged=taste.plays_logged,
        plays_from_playlists=taste.plays_from_playlists,
        notes=taste.notes,
    )
    return result


def format_report(r: dict) -> str:
    s = r["stats"]
    out = [f"'{r['name']}'  ({s['tracks']} tracks)", ""]
    out += [f"Genres:   {', '.join(r['genres']) or 'unknown'}", f"Vibe:     {r['vibe']}", "", r["summary"], "",
            f"Who would love it: {r['listener']}", ""]
    if r["score"] is None:
        out.append("Fit for you: not rated (no listening history available)")
    else:
        out.append(f"Fit for you: {r['score']}/10")
    if r["score_reason"]:
        out.append(f"  {r['score_reason']}")
    out.append(f"  {s['artist_match_pct']}% of the tracks are by artists you play ({s['strong_match_pct']}% by your top or recent artists); "
               f"{s['already_in_library_pct']}% are already in your playlists.")
    if r["most_played_playlists"]:
        out += ["", f"Playlists you play from most ({r['plays_from_playlists']} of {r['plays_logged']} logged plays came from playlists):"]
        out += [f"  {i}. {name} - {n} plays" for i, (name, n) in enumerate(r["most_played_playlists"], 1)]
    for note in r["notes"]:
        out.append(f"\nNote: {note}")
    return "\n".join(out)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Mzooqa playlist analysis")
    parser.add_argument("playlist", help="Playlist name, Spotify id, or URL.")
    parser.add_argument("--no-history", action="store_true", help="Describe the playlist without rating it against your history.")
    parser.add_argument("--json", action="store_true", help="Print the raw result as JSON.")
    args = parser.parse_args(argv)

    from echoseed.api.auth import SpotifyAuthService

    auth = SpotifyAuthService()
    auth.authenticate()
    sp = auth.get_spotify_client()
    try:
        pid, name = find_playlist(sp, args.playlist)
        result = analyze_playlist(sp, make_ai_client(), pid, name, use_history=not args.no_history)
    except (LookupError, PlaylistUnreadable) as e:
        sys.exit(str(e))
    print(json.dumps(result, indent=2) if args.json else format_report(result))


if __name__ == "__main__":
    main()
