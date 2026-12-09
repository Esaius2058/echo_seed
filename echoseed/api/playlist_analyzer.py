"""
AI playlist analysis: what the playlist is, its genres and vibe, who would love it, and a 1-10
score for how well it fits the user's own listening.

Spotify has no "most played playlists" stat. It does expose:
  - top artists and tracks (scope user-top-read)
  - the last 50 plays, each with the playlist or album it was played from (scope user-read-recently-played)
So every run adds the latest 50 plays to a local log (~/.mzooqa_play_log.json). The log is what turns
"last 50 plays" into real per-playlist play counts over time.

Two different numbers are reported, because they answer different questions:
  - Familiarity (from your data): how much of the playlist is by artists you already play.
  - Fit (the model's judgment, 1-10): how well its genres, mood and energy match your listening, judged on
    sound rather than on whether you know the artists. A playlist of new artists who sound like your
    favourites can score high on fit and low on familiarity, which is what a good recommendation looks like.

    python3 -m echoseed.api.playlist_service "playlist name"
    python3 -m echoseed.api.playlist_service --personality
    python3 -m echoseed.api.playlist_service --sync      # only log recent plays (run it on a schedule)
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
from typing import Optional

from config.logger_config import setup_logger
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
setup_logger()
logger = logging.getLogger("echoseed.playlist_service")

MODEL = "gemini-2.5-flash"

MAX_LIBRARY_PLAYLISTS = 10  # own playlists scanned for taste
LIBRARY_FETCH_WORKERS = 4
LIBRARY_CACHE_FILE = Path.home() / ".mzooqa_taste_cache.json"
LIBRARY_CACHE_TTL = 24 * 3600

PLAY_LOG_FILE = Path.home() / ".mzooqa_play_log.json"
PLAY_LOG_MAX = 5000
RECENT_DAYS = 30  # plays newer than this count as what you listen to now

TOP_TIER_WEIGHT = 1.0  # Spotify top artists and recently played artists
LIBRARY_TIER_WEIGHT = 0.6  # the most frequent artists across your own playlists
LIBRARY_TIER_SIZE = 100
MAX_TRACKS_IN_PROMPT = 80

SYSTEM_PROMPT = (
    "You are a sharp, honest music critic and playlist analyst. You only state what the "
    "tracklist and the data support, and you say so when the data is missing."
)

PERSONALITY_SYSTEM_PROMPT = (
    "You are a sharp, perceptive music psychologist and cultural critic. You deduce listener "
    "personality traits, cognitive habits, and Myers-Briggs (MBTI) archetypes strictly from "
    "their music library, artist affinities, song curation, and playlist habits. Be specific, "
    "witty, and grounded in the actual tracks and artists provided—avoid generic horoscope fluff."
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
        return f"{self.name} - {', '.join(self.artists)}" + (
            f" ({self.year})" if self.year else ""
        )


@dataclass
class TasteProfile:
    top_artists: list[str] = field(default_factory=list)  # Spotify top artists
    recent_artists: list[str] = field(
        default_factory=list
    )  # from the play log, last RECENT_DAYS days
    library_artists: list[str] = field(
        default_factory=list
    )  # most frequent across own playlists
    library_tracks: list[str] = field(
        default_factory=list
    )  # sample of "Title - Artist" across own playlists
    library_track_ids: set = field(
        default_factory=set
    )  # tracks already in own playlists
    owned_playlist_names: list[str] = field(
        default_factory=list
    )  # names of saved playlists
    played_playlists: list[tuple[str, int]] = field(
        default_factory=list
    )  # (name, plays), most played first
    plays_logged: int = 0
    plays_from_playlists: int = 0
    notes: list[str] = field(default_factory=list)  # what was unavailable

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
        logger.warning("[PlaylistService] Could not write %s: %s", path.name, e)


def _status(e: Exception) -> Optional[int]:
    return getattr(e, "http_status", None)


# ── Reading playlists ─────────────────────────────────────────────────────────

_ITEM_FIELDS = "id,name,artists(name),album(release_date)"
_PAGE_FIELDS = f"items(item({_ITEM_FIELDS}),track({_ITEM_FIELDS})),next"  # "track" was renamed "item"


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
        page = sp.playlist_items(
            playlist_id, **kwargs
        )  # untrimmed retry if the field filter was rejected

    tracks: list[PlaylistTrack] = []
    while page:
        for entry in page.get("items", []):
            t = entry.get("item") or entry.get("track")
            artists = [a["name"] for a in (t or {}).get("artists", []) if a.get("name")]
            if (
                not t or not artists
            ):  # removed tracks and podcast episodes have no artists
                continue
            year = None
            m = re.match(r"(\d{4})", (t.get("album") or {}).get("release_date") or "")
            if m:
                year = int(m.group(1))
            tracks.append(
                PlaylistTrack(t.get("id"), t.get("name") or "?", artists, year)
            )
        page = sp.next(page) if page.get("next") else None
    return tracks


def find_playlist(sp, ref: str) -> tuple[str, str]:
    """Playlist id and name from a name, a Spotify id, or a playlist URL/URI."""
    ref = ref.strip()
    m = re.search(r"playlist[/:]([A-Za-z0-9]{22})", ref) or re.fullmatch(
        r"([A-Za-z0-9]{22})", ref
    )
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
        raise LookupError(
            "More than one playlist matches '%s': %s"
            % (ref, ", ".join(p["name"] for p in partial[:6]))
        )
    raise LookupError(f"No playlist found for '{ref}'.")


# ── Listening history ─────────────────────────────────────────────────────────


def _scan_library(sp, user_id: str) -> dict:
    """{playlist_id: {name, artists: {artist: count}, tracks: [ids], sample_tracks: [labels]}} for the user's own playlists, cached."""
    entry = _load_json(LIBRARY_CACHE_FILE).get(user_id)
    if entry and time.time() - entry.get("ts", 0) < LIBRARY_CACHE_TTL:
        playlists = entry.get("playlists") or {}
        # Rebuild if cached by an older version without sample_tracks
        if all("sample_tracks" in v for v in playlists.values()):
            return playlists

    owned, page = [], sp.current_user_playlists(limit=50)
    while (
        page and len(owned) < MAX_LIBRARY_PLAYLISTS + 1
    ):  # one spare, in case the analyzed playlist is among them
        for p in page.get("items", []):
            if not p:
                continue
            mine = (p.get("owner") or {}).get("id") == user_id or p.get("collaborative")
            summary = p.get("items") or p.get("tracks") or {}
            if mine and summary.get("total") != 0:
                owned.append(p)
        page = sp.next(page) if page.get("next") else None
    owned = owned[: MAX_LIBRARY_PLAYLISTS + 1]

    def scan(p):
        try:
            tracks = read_playlist_tracks(sp, p["id"])
        except Exception as e:
            logger.debug("[PlaylistService] Skipping %s: %s", p.get("name"), e)
            return p["id"], None
        counts = Counter(a for t in tracks for a in t.artists)
        return p["id"], {
            "name": p.get("name"),
            "artists": dict(counts),
            "tracks": [t.id for t in tracks if t.id],
            "sample_tracks": [t.label for t in tracks[:15]],
        }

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
        logger.warning(
            "[PlaylistService] Recent plays unavailable (needs the user-read-recently-played scope): %s",
            e,
        )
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
    counts = Counter(
        p["ctx"]
        for p in log["plays"]
        if p.get("ctx_type") == "playlist" and p.get("ctx")
    )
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


def build_taste_profile(
    sp, user_id: str, exclude_id: Optional[str] = None
) -> TasteProfile:
    taste = TasteProfile()

    try:
        top = sp.current_user_top_artists(limit=20, time_range="medium_term")
        taste.top_artists = [a["name"] for a in top.get("items", [])]
    except Exception:
        taste.notes.append(
            "Spotify top artists were unavailable (needs the user-top-read scope)."
        )

    log, ok = sync_play_log(sp)
    if not ok and not log["plays"]:
        taste.notes.append(
            "Recent plays were unavailable (needs the user-read-recently-played scope)."
        )
    cutoff = datetime.now(timezone.utc) - timedelta(days=RECENT_DAYS)

    def recent(p) -> bool:
        try:
            return datetime.fromisoformat(p["t"].replace("Z", "+00:00")) >= cutoff
        except (ValueError, AttributeError):
            return False

    recent_counts = Counter(a for p in log["plays"] if recent(p) for a in p["artists"])
    taste.recent_artists = [a for a, _ in recent_counts.most_common(30)]
    taste.plays_logged = len(log["plays"])
    taste.plays_from_playlists = sum(
        1 for p in log["plays"] if p.get("ctx_type") == "playlist"
    )
    taste.played_playlists = _played_playlists(sp, log)

    try:
        library = _scan_library(sp, user_id)
        scanned = [(pid, v) for pid, v in library.items() if pid != exclude_id][
            :MAX_LIBRARY_PLAYLISTS
        ]
        counts: Counter = Counter()
        sample_pool: list[str] = []
        for _, v in scanned:
            if v.get("name"):
                taste.owned_playlist_names.append(v["name"])
            counts.update(v["artists"])
            taste.library_track_ids.update(v["tracks"])
            sample_pool.extend(v.get("sample_tracks") or [])
        taste.library_artists = [a for a, _ in counts.most_common(LIBRARY_TIER_SIZE)]
        taste.library_tracks = list(dict.fromkeys(sample_pool))[:60]
    except Exception as e:
        taste.notes.append("Your own playlists could not be scanned.")
        logger.warning("[PlaylistService] Library scan failed: %s", e)
    return taste


# ── Fit score ─────────────────────────────────────────────────────────────────


def compute_fit(tracks: list[PlaylistTrack], taste: TasteProfile) -> dict:
    """Data-based numbers. 'familiarity' is 1-10: how much of the playlist is by artists you already play."""
    weights: dict[str, float] = {
        _norm(a): LIBRARY_TIER_WEIGHT for a in taste.library_artists
    }
    weights.update(
        {_norm(a): TOP_TIER_WEIGHT for a in taste.top_artists + taste.recent_artists}
    )

    per_track = [
        max((weights.get(_norm(a), 0.0) for a in t.artists), default=0.0)
        for t in tracks
    ]
    n = len(tracks)
    in_library = sum(1 for t in tracks if t.id and t.id in taste.library_track_ids)
    return {
        "tracks": n,
        "familiarity": (
            round(1 + 9 * sum(per_track) / n, 1) if taste.has_signal and n else None
        ),
        "artist_match_pct": (
            round(100 * sum(1 for x in per_track if x > 0) / n) if n else 0
        ),
        "strong_match_pct": (
            round(100 * sum(1 for x in per_track if x >= TOP_TIER_WEIGHT) / n)
            if n
            else 0
        ),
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
        vals = [
            v[name] for v in cached.values() if isinstance(v.get(name), (int, float))
        ]
        return round(sum(vals) / len(vals), 2) if vals else None

    fold = getattr(
        af, "normalize_tempo", lambda b: b
    )  # the cache holds raw readings, some at double time
    bpms = sorted(fold(v["bpm"]) for v in cached.values() if v.get("bpm"))
    out = {
        "tracks_with_audio_data": len(cached),
        "median_bpm": round(bpms[len(bpms) // 2]) if bpms else None,
    }
    out.update(
        {k: avg(k) for k in ("energy", "danceability", "acousticness", "valence")}
    )
    return {k: v for k, v in out.items() if v is not None}


# ── The model ─────────────────────────────────────────────────────────────────


def make_ai_client() -> OpenAI:
    return OpenAI(
        api_key=os.getenv("GEMINI_API_KEY"),
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )


def build_prompt(
    name: str, tracks: list[PlaylistTrack], fit: dict, taste: TasteProfile, audio: dict
) -> str:
    shown = tracks
    if len(tracks) > MAX_TRACKS_IN_PROMPT:
        step = len(tracks) / MAX_TRACKS_IN_PROMPT
        shown = [tracks[int(i * step)] for i in range(MAX_TRACKS_IN_PROMPT)]

    lines = [
        f'Playlist: "{name}" ({len(tracks)} tracks'
        + (f", {len(shown)} shown" if len(shown) < len(tracks) else "")
        + ")"
    ]
    lines += [t.label for t in shown]

    lines.append("\nListening history of the person this is being rated for:")
    favourites = (taste.top_artists or taste.library_artists)[:15]
    lines.append(
        "- Artists they play most: "
        + (", ".join(favourites) if favourites else "unknown")
    )
    if taste.recent_artists:
        lines.append(
            "- Artists in their recent plays: " + ", ".join(taste.recent_artists[:10])
        )
    if taste.played_playlists:
        lines.append(
            "- Playlists they play from most: "
            + "; ".join(f"{n} ({c} plays)" for n, c in taste.played_playlists)
        )
    for note in taste.notes:
        lines.append(f"- Missing data: {note}")

    lines.append("\nMeasured facts about this playlist:")
    lines.append(
        f"- {fit['artist_match_pct']}% of tracks are by artists they play "
        f"({fit['strong_match_pct']}% by their current top or recent artists)"
    )
    lines.append(
        f"- {fit['already_in_library_pct']}% of the tracks are already in their own playlists"
    )
    if audio:
        lines.append(
            "- Average audio features of the analysed tracks: "
            + ", ".join(f"{k} {v}" for k, v in audio.items())
        )

    familiarity = fit["familiarity"]
    if familiarity is None:
        score_rule = '"fit": null, because there is no listening history to rate against; say so in "fit_reason".'
    else:
        lines.append(
            f"- Familiarity score (how much is by artists they already play): {familiarity}/10"
        )
        score_rule = (
            '"fit": an integer from 1 to 10 for how well the playlist\'s genres, mood, energy and era match what they '
            "listen to. Judge sound and genre, not whether they already know the artists: new artists who sound like "
            "their favourites deserve a high fit, and their own favourite artists in a style they never play deserve a "
            "low one. Base it only on the listening history above."
        )
    lines.append(
        "\nReturn ONLY a JSON object with these keys:\n"
        '  "summary": 2-3 plain sentences on what this playlist is and how it plays.\n'
        '  "genres": up to 5 lowercase genres, dominant first. Use your own knowledge of the artists and songs.\n'
        '  "vibe": one short line on the overall mood and energy.\n'
        '  "listener": one sentence on the kind of person who would love it.\n'
        f"  {score_rule}\n"
        '  "fit_reason": 1-2 sentences linking the fit rating to their listening history.\n'
        "No emojis. Do not invent facts the tracklist and data do not support."
    )
    return "\n".join(lines)


def build_personality_prompt(taste: TasteProfile, audio: dict) -> str:
    lines = ["Listener's Music & Library Profile:"]
    if taste.top_artists:
        lines.append("- Top streamed artists: " + ", ".join(taste.top_artists[:20]))
    if taste.recent_artists:
        lines.append(
            "- Recently played artists: " + ", ".join(taste.recent_artists[:15])
        )
    if taste.library_artists:
        lines.append(
            "- Most frequent artists across saved playlists: "
            + ", ".join(taste.library_artists[:25])
        )
    if taste.played_playlists:
        lines.append(
            "- Most listened-to playlists: "
            + "; ".join(f"'{n}' ({c} plays)" for n, c in taste.played_playlists)
        )
    if taste.owned_playlist_names:
        lines.append(
            "- Saved/curated playlist titles: "
            + ", ".join(f"'{n}'" for n in taste.owned_playlist_names[:15])
        )
    if taste.library_tracks:
        lines.append(
            "\nRepresentative songs from their saved playlists:\n"
            + "\n".join(f"  * {s}" for s in taste.library_tracks[:50])
        )
    if audio:
        lines.append(
            "\nAggregate audio profile of their library: "
            + ", ".join(f"{k}: {v}" for k, v in audio.items())
        )

    lines.append(
        "\nAnalyze this listener and return ONLY a JSON object with these exact keys:\n"
        '  "mbti": 4-letter Myers-Briggs type (e.g. "INFJ - The Advocate", "ENTP - The Debater").\n'
        '  "mbti_breakdown": object with keys "E_I", "S_N", "T_F", "J_P", each a 1-sentence '
        "explanation tying that cognitive axis directly to their artists, song choices, or playlist habits.\n"
        '  "persona_title": a short, creative 2-4 word title for their musical identity.\n'
        '  "personality_summary": 3-4 sentences profiling their temperament, social energy, and emotional landscape.\n'
        '  "core_traits": list of 4-5 distinct personality traits.\n'
        '  "curation_style": 1-2 sentences on how they organize and consume music based on their playlists.\n'
        '  "roast": 1 sharp, funny, self-aware sentence roasting their music taste.\n'
        "No emojis. Reference specific artists and songs from the data to justify your conclusions."
    )
    return "\n".join(lines)


def _parse_json(text: str) -> dict:
    text = re.sub(r"```(?:json)?", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in the model's reply")
    return json.loads(text[start : end + 1])


def _ask_model(client, prompt: str, system_prompt: str = SYSTEM_PROMPT) -> dict:
    last_error = None
    for _ in range(2):  # one retry if the reply is not valid JSON
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        )
        try:
            return _parse_json(response.choices[0].message.content)
        except ValueError as e:
            last_error = e
    raise RuntimeError(f"The model did not return usable JSON: {last_error}")


def _clean_result(raw: dict, has_history: bool) -> dict:
    genres = raw.get("genres") or []
    if isinstance(genres, str):  # some replies send "hip hop, r&b" instead of a list
        genres = genres.split(",")
    genres = [str(g).strip().lower() for g in genres if str(g).strip()][:5]

    fit = None
    if has_history:
        try:
            fit = max(1, min(10, int(round(float(raw.get("fit"))))))
        except (TypeError, ValueError):
            fit = None  # the model gave no usable rating; do not invent one
    return {
        "summary": str(raw.get("summary") or "").strip(),
        "genres": genres,
        "vibe": str(raw.get("vibe") or "").strip(),
        "listener": str(raw.get("listener") or "").strip(),
        "fit": fit,
        "fit_reason": str(raw.get("fit_reason") or "").strip(),
    }


# ── Entry points ──────────────────────────────────────────────────────────────


def analyze_playlist(
    sp,
    ai_client,
    playlist_id: str,
    playlist_name: Optional[str] = None,
    tracks: Optional[list[PlaylistTrack]] = None,
    use_history: bool = True,
) -> dict:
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

    taste = (
        build_taste_profile(sp, user_id, exclude_id=playlist_id)
        if use_history
        else TasteProfile(notes=["Listening history was switched off."])
    )
    fit = compute_fit(tracks, taste)
    audio = audio_summary([t.id for t in tracks])

    result = _clean_result(
        _ask_model(ai_client, build_prompt(playlist_name, tracks, fit, taste, audio)),
        has_history=fit["familiarity"] is not None,
    )
    result.update(
        name=playlist_name,
        stats={**fit, **({"audio": audio} if audio else {})},
        most_played_playlists=taste.played_playlists,
        plays_logged=taste.plays_logged,
        plays_from_playlists=taste.plays_from_playlists,
        notes=taste.notes,
    )
    return result


def analyze_personality(sp, ai_client) -> dict:
    """Analyzes user personality and Myers-Briggs (MBTI) archetype from saved playlists and play history."""
    user_id = sp.me()["id"]
    taste = build_taste_profile(sp, user_id)
    if not taste.has_signal:
        raise RuntimeError(
            "Not enough listening history or playlist data to build a personality profile."
        )

    audio = audio_summary(list(taste.library_track_ids))
    raw = _ask_model(
        ai_client,
        build_personality_prompt(taste, audio),
        system_prompt=PERSONALITY_SYSTEM_PROMPT,
    )
    mbti_bd = raw.get("mbti_breakdown") or {}
    return {
        "persona_title": str(
            raw.get("persona_title") or "The Eclectic Listener"
        ).strip(),
        "mbti": str(raw.get("mbti") or "Unknown").strip(),
        "mbti_breakdown": {
            k: str(mbti_bd.get(k) or "").strip() for k in ("E_I", "S_N", "T_F", "J_P")
        },
        "personality_summary": str(raw.get("personality_summary") or "").strip(),
        "core_traits": [
            str(t).strip() for t in (raw.get("core_traits") or []) if str(t).strip()
        ][:5],
        "curation_style": str(raw.get("curation_style") or "").strip(),
        "roast": str(raw.get("roast") or "").strip(),
        "most_played_playlists": taste.played_playlists,
        "plays_logged": taste.plays_logged,
        "plays_from_playlists": taste.plays_from_playlists,
        "notes": taste.notes,
    }


def format_report(r: dict) -> str:
    s = r["stats"]
    out = [f"'{r['name']}'  ({s['tracks']} tracks)", ""]
    out += [
        f"Genres:   {', '.join(r['genres']) or 'unknown'}",
        f"Vibe:     {r['vibe']}",
        "",
        r["summary"],
        "",
        f"Who would love it: {r['listener']}",
        "",
    ]
    if r["fit"] is None:
        why = (
            "no listening history available"
            if s["familiarity"] is None
            else "the model gave no rating"
        )
        out.append(f"Fit for you: not rated ({why})")
    else:
        out.append(f"Fit for you: {r['fit']}/10")
    if r["fit_reason"]:
        out.append(f"  {r['fit_reason']}")
    if s["familiarity"] is not None:
        out.append(f"Familiarity: {s['familiarity']}/10")
    out.append(
        f"  {s['artist_match_pct']}% of the tracks are by artists you play ({s['strong_match_pct']}% by your top or recent artists); "
        f"{s['already_in_library_pct']}% are already in your playlists."
    )
    if r["most_played_playlists"]:
        out += [
            "",
            f"Playlists you play from most ({r['plays_from_playlists']} of {r['plays_logged']} logged plays came from playlists):",
        ]
        out += [
            f"  {i}. {name} - {n} plays"
            for i, (name, n) in enumerate(r["most_played_playlists"], 1)
        ]
    for note in r["notes"]:
        out.append(f"\nNote: {note}")
    return "\n".join(out)


def format_personality_report(r: dict) -> str:
    bd = r["mbti_breakdown"]
    out = [
        f"Musical Persona: {r['persona_title']}",
        f"MBTI Type:       {r['mbti']}",
        "",
        r["personality_summary"],
        "",
        "Core Traits:",
        *[f"  - {t}" for t in r["core_traits"]],
        "",
        "MBTI Cognitive Breakdown:",
        f"  E/I (Energy):     {bd.get('E_I', '-')}",
        f"  S/N (Perception): {bd.get('S_N', '-')}",
        f"  T/F (Judgment):   {bd.get('T_F', '-')}",
        f"  J/P (Lifestyle):  {bd.get('J_P', '-')}",
        "",
        f"Curation Style: {r['curation_style']}",
        f"The Verdict:    {r['roast']}",
    ]
    if r.get("most_played_playlists"):
        out += [
            "",
            f"Playlists you play from most ({r['plays_from_playlists']} of {r['plays_logged']} logged plays came from playlists):",
        ]
        out += [
            f"  {i}. {name} - {n} plays"
            for i, (name, n) in enumerate(r["most_played_playlists"], 1)
        ]
    for note in r.get("notes") or []:
        out.append(f"\nNote: {note}")
    return "\n".join(out)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Mzooqa playlist service & analysis")
    parser.add_argument(
        "playlist", nargs="?", help="Playlist name, Spotify id, or URL."
    )
    parser.add_argument(
        "--personality",
        action="store_true",
        help="Analyze your personality and Myers-Briggs (MBTI) type from your saved playlists and listening history.",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Only add Spotify's latest 50 plays to the local play log (no analysis). Run it on a schedule.",
    )
    parser.add_argument(
        "--no-history",
        action="store_true",
        help="Describe the playlist without rating it against your history.",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print the raw result as JSON."
    )
    args = parser.parse_args(argv)

    from echoseed.api.auth import SpotifyAuthService

    auth = SpotifyAuthService()
    auth.authenticate()
    sp = auth.get_spotify_client()
    if args.sync:
        log, answered = sync_play_log(sp)
        print(
            f"{len(log['plays'])} plays in the log"
            if answered
            else "Spotify did not return recent plays."
        )
        return
    if args.personality:
        try:
            result = analyze_personality(sp, make_ai_client())
        except RuntimeError as e:
            sys.exit(str(e))
        print(
            json.dumps(result, indent=2)
            if args.json
            else format_personality_report(result)
        )
        return
    if not args.playlist:
        parser.error("Give a playlist, or use --personality or --sync.")
    try:
        pid, name = find_playlist(sp, args.playlist)
        result = analyze_playlist(
            sp, make_ai_client(), pid, name, use_history=not args.no_history
        )
    except (LookupError, PlaylistUnreadable) as e:
        sys.exit(str(e))
    print(json.dumps(result, indent=2) if args.json else format_report(result))


if __name__ == "__main__":
    main()
```[cite: 3]

Run it with:
```bash
python3 -m echoseed.api.playlist_service --personality
