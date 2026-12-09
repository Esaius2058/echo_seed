import argparse
import html
import json
import logging
import random
import re
import textwrap
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from spotipy import Spotify
from spotipy.exceptions import SpotifyException

from echoseed.api.auth import SpotifyAuthService
from echoseed.model.playlist import Playlist
from echoseed.model.track import Track

logger = logging.getLogger(__name__)

BACKUP_DIR = Path.home() / ".mzooqa_playlist_backups"
SPOTIFY_BATCH = 100          # Spotify caps replace/add calls at 100 items
MAX_REORDER_TRACKS = 150     # BPM analysis downloads one preview per track; keep runs bounded
PLAN_DIR = Path.home() / ".mzooqa_playlist_plans"   # dry-run results, reused by --apply
MAX_EXTEND_ROUNDS = 2        # how many times the agent may be asked for more suggestions
ARC_DEFAULT_STRENGTH = 0.5   # default for --arc-strength (see agents/sequencer.py)
PLAN_VERSION = 4             # bump if the scoring rules change, so older saved plans are ignored


@dataclass
class ReorderResult:
    playlist_id: str
    playlist_name: str
    ordered: List[Track]                 # new order, duplicates included
    bpms: dict                           # {track_id: bpm} for analyzed tracks
    transitions: List[dict]              # sequencer transitions (ok / stretch / cut)
    unanalyzed: List[str]                # track ids with no BPM (placed at the end)
    cuts_before: int                     # out-of-window transitions in the original order
    cuts_after: int                      # out-of-window transitions in the new order
    pairs: int                           # transitions compared (tracks with a BPM only)
    applied: bool = False
    backup_path: Optional[Path] = None
    already_sorted: bool = False         # playlist was already in this order
    reused_plan: bool = False            # order came from a saved dry run, no re-analysis
    plan_created: Optional[float] = None # when that plan was made (epoch seconds)
    features: dict = field(default_factory=dict)         # {track_id: key / energy / danceability / acousticness ...}
    quality_before: dict = field(default_factory=dict)   # key clashes and energy movement in the original order
    quality_after: dict = field(default_factory=dict)    # ... and in the proposed order
    arc: Optional[dict] = None                           # energy arc used for this order (None = off)


@dataclass
class ExtendResult:
    playlist_id: str
    playlist_name: str
    requested: int
    added: List[dict]                    # songs to add: id, uri, name, artist, label
    genres: List[str]                    # the playlist's main Spotify genres
    stats: dict
    applied: bool = False
    reused_plan: bool = False
    plan_created: Optional[float] = None


_CAMELOT = re.compile(r"^\s*(\d{1,2})\s*([ABab])\s*$")
ENERGY_JUMP = 0.30           # an energy change this big between neighbours is flagged in the report


def camelot_clash(a: Optional[str], b: Optional[str]) -> Optional[bool]:
    """
    True if two Camelot codes are not harmonic neighbours, None if either key is unknown.
    Fine: the same key, one step around the wheel, the relative major/minor (same number, other
    letter), the diagonal, and two steps on the same ring (the "energy boost").
    """
    ma, mb = _CAMELOT.match(a or ""), _CAMELOT.match(b or "")
    if not ma or not mb:
        return None
    na, nb = int(ma.group(1)), int(mb.group(1))
    if not (1 <= na <= 12 and 1 <= nb <= 12):      # the wheel only has 12 positions
        return None
    step = min((na - nb) % 12, (nb - na) % 12)
    if ma.group(2).upper() == mb.group(2).upper():
        return step >= 3
    return step >= 2


def order_quality(order: List[str], features: dict) -> dict:
    """Key clashes and energy movement along an order. Tracks missing a value are skipped."""
    keys = [features[i]["camelot"] for i in order if (features.get(i) or {}).get("camelot")]
    key_pairs = list(zip(keys, keys[1:]))
    energies = [
        features[i]["energy"] for i in order
        if isinstance((features.get(i) or {}).get("energy"), (int, float))
    ]
    moves = [abs(b - a) for a, b in zip(energies, energies[1:])]
    return {
        "key_pairs": len(key_pairs),
        "key_clashes": sum(bool(camelot_clash(a, b)) for a, b in key_pairs),
        "energy_moves": len(moves),
        "avg_energy_move": (sum(moves) / len(moves)) if moves else None,
        "max_energy_move": max(moves) if moves else None,
    }


class SpotifyPlaylistService:
    def __init__(self, spotify_client: Spotify):
        self.spotify = spotify_client
        self.user_id = self.spotify.me()["id"]
        logger.info("Initialized SpotifyPlaylistService")

    # ── Lookup ────────────────────────────────────────────────────────────────

    def get_playlist_id(self, playlist_name: str) -> Optional[str]:
        """
        Finds a playlist by exact (case-insensitive) name across ALL pages. Playlists you
        own or collaborate on win over followed playlists that share the same name.
        """
        wanted = playlist_name.strip().lower()
        fallback = None

        results = self.spotify.current_user_playlists(limit=50)
        while results:
            for p in results.get("items", []):
                if not p or (p.get("name") or "").lower() != wanted:
                    continue
                owner_id = (p.get("owner") or {}).get("id")
                if owner_id == self.user_id or p.get("collaborative"):
                    logger.info("Found playlist '%s' (ID: %s)", playlist_name, p["id"])
                    return p["id"]
                fallback = fallback or p["id"]
            results = self.spotify.next(results) if results.get("next") else None

        if fallback:
            logger.warning("Only a followed playlist named '%s' was found; it cannot be modified.", playlist_name)
            return fallback
        logger.warning("Playlist '%s' not found.", playlist_name)
        return None

    def resolve_playlist_id(self, ref: str) -> Optional[str]:
        """Accepts a Spotify URL/URI, a bare 22-char ID, or an exact playlist name."""
        m = re.search(r"playlist[/:]([A-Za-z0-9]+)", ref)
        if m:
            return m.group(1)
        if re.fullmatch(r"[A-Za-z0-9]{22}", ref.strip()):
            return ref.strip()
        return self.get_playlist_id(ref)

    def _fetch_user_playlist_items(self) -> List[dict]:
        """Raw playlist objects from /me/playlists, all pages (owned and followed)."""
        items: List[dict] = []
        offset, limit = 0, 50

        try:
            while True:
                response = self.spotify.current_user_playlists(limit=limit, offset=offset)
                page = response.get("items", [])
                if not page:
                    break
                items.extend(p for p in page if p)
                if not response.get("next"):
                    break
                offset += limit
            return items

        except SpotifyException as e:
            logger.error("Failed to fetch playlists: %s", str(e))
            raise RuntimeError("Playlist fetch failed") from e

    def get_user_playlists(self) -> List[Playlist]:
        playlists = []
        for item in self._fetch_user_playlist_items():
            playlist = Playlist(
                id=item["id"],
                name=item["name"],
                owner_id=(item["owner"]["id"] if item.get("owner") else "unknown"),
            )
            if playlist.name:
                playlists.append(playlist)

        logger.info("Fetched %d playlists for user.", len(playlists))
        return playlists

    @staticmethod
    def _clean_description(text: Optional[str]) -> str:
        """Spotify returns descriptions with HTML entities and sometimes <a> tags."""
        return html.unescape(re.sub(r"<[^>]+>", "", text or "")).strip()

    def list_user_playlists(self) -> List[dict]:
        """
        Prints every playlist the user has (owned and followed) with its description, and
        returns [{"id", "name", "description"}, ...]. Read-only.
        """
        items = self._fetch_user_playlist_items()
        rows = [
            {
                "id": p["id"],
                "name": p.get("name") or "(untitled)",
                "description": self._clean_description(p.get("description")),
            }
            for p in items
        ]

        print()
        indent = "       "
        for i, row in enumerate(rows, 1):
            print(f"{i:>3}  {row['name']}")
            print(textwrap.fill(row["description"] or "(no description)", width=100,
                                initial_indent=indent, subsequent_indent=indent))
        print(f"\n{len(rows)} playlists")
        return rows

    # ── Reading tracks ────────────────────────────────────────────────────────

    def _fetch_entries(self, playlist_id: str, playlist_name: str = "") -> List[dict]:
        """Raw playlist entries, all pages."""
        entries: List[dict] = []
        offset, limit = 0, 100

        try:
            while True:
                response = self.spotify.playlist_items(
                    playlist_id, limit=limit, offset=offset, additional_types=("track",)
                )
                items = response.get("items", [])
                if not items:
                    break

                entries.extend(items)
                logger.info(
                    "Fetched %d tracks for playlist %s, id: %s", len(items), playlist_name, playlist_id
                )
                if not response.get("next"):
                    break
                offset += limit
                time.sleep(0.2)
            return entries

        except SpotifyException as e:
            logger.error("Failed to fetch tracks for playlist %s: %s", playlist_id, str(e))
            raise RuntimeError("Track fetch failed") from e

    @staticmethod
    def _entry_to_track(entry: Optional[dict]) -> Optional[Track]:
        """
        Converts one playlist entry to a Track. Returns None for entries that cannot be
        re-added through the API: local files, removed or unavailable tracks.
        Spotify has used both "track" and "item" as the key, so both are accepted.
        """
        if not entry or entry.get("is_local"):
            return None
        info = entry.get("item") or entry.get("track")
        if not info or not info.get("id") or info.get("is_local"):
            return None
        return Track(
            id=info["id"],
            name=info["name"],
            artist=(info.get("artists") or [{}])[0].get("name", "unknown artist"),
            album=(info.get("album") or {}).get("name", ""),
            preview_url=info.get("preview_url"),
            duration_ms=info.get("duration_ms", 0),
        )

    @staticmethod
    def _uri(track: Track) -> str:
        return f"spotify:track:{track.id}"

    def get_playlist_tracks(self, playlist_id: str, playlist_name: str = "") -> List[Track]:
        entries = self._fetch_entries(playlist_id, playlist_name)
        return [t for t in map(self._entry_to_track, entries) if t]

    def list_playlist(self, playlist: str) -> Optional[List[Track]]:
        """
        Prints the tracks in a playlist, in order, and returns them. `playlist` can be a name,
        URL, URI or ID. Read-only: nothing is analyzed or changed.
        """
        playlist_id = self.resolve_playlist_id(playlist)
        if not playlist_id:
            return None

        name = self._playlist_info(playlist_id).get("name") or playlist
        entries = self._fetch_entries(playlist_id, name)
        tracks = [t for t in map(self._entry_to_track, entries) if t]
        skipped = len(entries) - len(tracks)

        print(f"\n'{name}'\n")
        for i, t in enumerate(tracks, 1):
            minutes, seconds = divmod((t.duration_ms or 0) // 1000, 60)
            print(f"{i:>3}  {t.name} - {t.artist}  [{minutes}:{seconds:02d}]")

        total_s = sum((t.duration_ms or 0) for t in tracks) // 1000
        summary = f"\n{len(tracks)} tracks"
        if total_s:
            hours, rem = divmod(total_s, 3600)
            summary += f", {hours}h {rem // 60:02d}m" if hours else f", {rem // 60} min"
        print(summary)
        if skipped:
            print(f"({skipped} local or unavailable item(s) not shown)")
        return tracks

    # ── Writing (shared, safety-first) ────────────────────────────────────────

    def _playlist_info(self, playlist_id: str) -> dict:
        try:
            return self.spotify.playlist(playlist_id, fields="name,collaborative,owner(id)") or {}
        except Exception as e:
            logger.warning("Could not read playlist details (%s); continuing.", e)
            return {}

    def _check_can_modify(self, info: dict) -> None:
        if not info:
            return   # could not verify; Spotify rejects the write if it is not allowed
        owner = (info.get("owner") or {}).get("id")
        if owner != self.user_id and not info.get("collaborative"):
            raise PermissionError(
                f"'{info.get('name', 'This playlist')}' is not yours and not collaborative, so it cannot be reordered."
            )

    @staticmethod
    def _write_backup(playlist_id: str, playlist_name: str, uris: List[str]) -> Path:
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        path = BACKUP_DIR / f"{playlist_id}_{int(time.time())}.json"
        path.write_text(json.dumps({"playlist_id": playlist_id, "name": playlist_name, "uris": uris}))
        return path

    def _replace_all_items(self, playlist_id: str, uris: List[str]) -> None:
        """
        Swaps the playlist contents. The first batch replaces everything in a single call, so
        the playlist is never emptied first; any remainder is appended in batches of 100.
        """
        self.spotify.playlist_replace_items(playlist_id, uris[:SPOTIFY_BATCH])
        rest = uris[SPOTIFY_BATCH:]
        for i in range(0, len(rest), SPOTIFY_BATCH):
            self.spotify.playlist_add_items(playlist_id, rest[i : i + SPOTIFY_BATCH])

    def _apply_order(
        self, playlist_id: str, playlist_name: str, new_uris: List[str], original_uris: List[str]
    ) -> Path:
        """Backs up the current order, rewrites the playlist, and verifies the track count."""
        backup = self._write_backup(playlist_id, playlist_name, original_uris)
        logger.info("Saved original order to %s", backup)
        try:
            self._replace_all_items(playlist_id, new_uris)
        except Exception as e:
            raise RuntimeError(
                f"Failed while rewriting '{playlist_name}'. Your original order is saved at {backup}. "
                f"Restore it with restore_playlist_order() or --restore."
            ) from e

        try:
            total = self.spotify.playlist_items(playlist_id, limit=1, fields="total").get("total")
            if total is not None and total != len(new_uris):
                logger.error(
                    "Track count mismatch after rewrite: expected %d, found %d. Backup: %s",
                    len(new_uris), total, backup,
                )
        except Exception as e:
            logger.warning("Could not verify the rewrite: %s", e)
        return backup

    def restore_playlist_order(self, backup_path: str) -> None:
        """Puts a playlist back the way a backup file recorded it."""
        data = json.loads(Path(backup_path).read_text())
        self._replace_all_items(data["playlist_id"], data["uris"])
        logger.info("Restored '%s' (%d tracks) from %s", data.get("name"), len(data["uris"]), backup_path)

    # ── Saved plans (dry run -> apply without re-analysis) ────────────────────

    @staticmethod
    def _plan_path(playlist_id: str) -> Path:
        return PLAN_DIR / f"{playlist_id}.json"

    def _save_plan(self, playlist_id: str, name: str, source_ids: List[str], new_ids: List[str], result: dict,
                   arc: Optional[dict] = None) -> None:
        """Stores a dry-run result, tagged with the playlist order it was computed from."""
        try:
            PLAN_DIR.mkdir(parents=True, exist_ok=True)
            self._plan_path(playlist_id).write_text(
                json.dumps(
                    {
                        "version": PLAN_VERSION,
                        "created": time.time(),
                        "name": name,
                        "source_ids": source_ids,
                        "new_ids": new_ids,
                        "bpms": result["bpms"],
                        "transitions": result["transitions"],
                        "unanalyzed": result["unanalyzed"],
                        "features": result.get("features", {}),
                        "arc": arc,
                    }
                )
            )
        except OSError as e:
            logger.warning("Could not save the plan (%s); --apply will re-analyze.", e)

    def _load_plan(self, playlist_id: str) -> Optional[dict]:
        try:
            plan = json.loads(self._plan_path(playlist_id).read_text())
        except (OSError, ValueError):
            return None
        return plan if isinstance(plan, dict) and plan.get("version") == PLAN_VERSION else None

    def _delete_plan(self, playlist_id: str) -> None:
        try:
            self._plan_path(playlist_id).unlink()
        except OSError:
            pass

    # ── Randomize ─────────────────────────────────────────────────────────────

    def randomize_playlist(self, playlist_name: str, force: bool = False) -> None:
        playlist_id = self.get_playlist_id(playlist_name)
        if not playlist_id:
            logger.warning("⚠️ Playlist '%s' not found.", playlist_name)
            return

        info = self._playlist_info(playlist_id)
        self._check_can_modify(info)

        entries = self._fetch_entries(playlist_id, playlist_name)
        tracks = [t for t in map(self._entry_to_track, entries) if t]
        skipped = len(entries) - len(tracks)

        if not tracks:
            print("⚠️ No tracks found in playlist.")
            return
        if skipped and not force:
            raise RuntimeError(
                f"{skipped} item(s) (local files or unavailable tracks) cannot be re-added and would be "
                f"removed. Re-run with force=True / --force to proceed anyway."
            )

        original_uris = [self._uri(t) for t in tracks]
        shuffled = list(original_uris)
        random.shuffle(shuffled)

        print(f"Fetched {len(tracks)} tracks from playlist.")
        backup = self._apply_order(playlist_id, playlist_name, shuffled, original_uris)
        print(f"Playlist randomized successfully! (backup: {backup})")

    # ── BPM reorder ───────────────────────────────────────────────────────────

    def reorder_playlist_by_bpm(
        self,
        playlist: str,
        apply: bool = False,
        force: bool = False,
        max_tracks: int = MAX_REORDER_TRACKS,
        fresh: bool = False,
        arc: Optional[dict] = None,
    ) -> Optional[ReorderResult]:
        """
        Orders a playlist so neighbouring tracks have compatible tempos (see the scorer and
        sequencer nodes). `playlist` can be a name, URL, URI or ID.

        apply=False (default) is a dry run: nothing in Spotify changes, and the proposed order is
        saved. A later call on the same playlist adopts that saved order instead of re-analyzing,
        as long as the playlist's tracks and their order are unchanged (or fresh=True is not set).
        apply=True backs up the current order, then rewrites the playlist.
        Tracks whose BPM could not be determined are placed at the end.
        arc={"weight": 0.5} also shapes the whole set along an energy curve (warm-up, build, peak,
        cool-down). A saved plan is only reused if it was made with the same arc setting.
        """
        # Imported here so listing playlists doesn't pull in librosa and friends.
        from echoseed.agents.bpm_sequencing import sequence_tracks
        from echoseed.agents.scorer import transition_score

        playlist_id = self.resolve_playlist_id(playlist)
        if not playlist_id:
            return None

        info = self._playlist_info(playlist_id)
        name = info.get("name") or playlist
        if apply:
            self._check_can_modify(info)

        entries = self._fetch_entries(playlist_id, name)
        tracks = [t for t in map(self._entry_to_track, entries) if t]
        skipped = len(entries) - len(tracks)
        if not tracks:
            logger.warning("No usable tracks in '%s'.", name)
            return None
        if apply and skipped and not force:
            raise RuntimeError(
                f"{skipped} item(s) (local files or unavailable tracks) cannot be re-added and would be "
                f"removed. Re-run with force=True / --force to proceed anyway."
            )

        original_ids = [t.id for t in tracks]
        unique: dict = {}
        for t in tracks:
            unique.setdefault(t.id, t)

        # Adopt the saved dry-run plan if the playlist is exactly as it was when the plan was made.
        plan = None if fresh else self._load_plan(playlist_id)
        reused = bool(
            plan
            and plan.get("source_ids") == original_ids
            and plan.get("arc") == arc
            and sorted(plan.get("new_ids", [])) == sorted(original_ids)
        )

        if reused:
            new_ids = plan["new_ids"]
            bpms = plan["bpms"]
            transitions = plan["transitions"]
            unanalyzed = plan["unanalyzed"]
            features = plan.get("features", {})
            logger.info("Reusing the saved plan for '%s' (no re-analysis).", name)
        else:
            if plan:
                logger.info("'%s' changed since the saved plan was made; re-analyzing.", name)
            if len(tracks) > max_tracks:
                raise ValueError(
                    f"'{name}' has {len(tracks)} tracks (limit {max_tracks}). BPM analysis downloads a "
                    f"preview per track; raise max_tracks if you really want to run it."
                )

            # Sequence unique tracks; duplicate copies stay together where the first copy lands.
            result = sequence_tracks(
                [
                    {"id": t.id, "name": t.name, "artist": t.artist, "preview_url": t.preview_url}
                    for t in unique.values()
                ],
                arc=arc,
            )
            counts = Counter(original_ids)
            new_ids = [tid for tid in result["ordered_ids"] for _ in range(counts[tid])]
            if sorted(new_ids) != sorted(original_ids):
                raise RuntimeError("Sequenced order doesn't match the playlist's tracks; aborting before any change.")

            bpms = result["bpms"]
            transitions = result["transitions"]
            unanalyzed = result["unanalyzed"]
            features = result.get("features", {})
            if not apply:
                self._save_plan(playlist_id, name, original_ids, new_ids, result, arc)

        def cuts(order: List[str]) -> tuple:
            seq = [i for i in order if i in bpms]
            pairs = list(zip(seq, seq[1:]))
            return sum(transition_score(bpms[a], bpms[b]) == 0 for a, b in pairs), len(pairs)

        cuts_before, pairs = cuts(original_ids)
        cuts_after, _ = cuts(new_ids)
        quality_before = order_quality(original_ids, features)
        quality_after = order_quality(new_ids, features)
        if arc:
            from echoseed.agents.sequencer import arc_fit, energy_profile
            for q, order in ((quality_before, original_ids), (quality_after, new_ids)):
                uniq = list(dict.fromkeys(order))
                q["arc_fit"], q["energy_profile"] = arc_fit(uniq, features, arc), energy_profile(uniq, features)
        already_sorted = new_ids == original_ids

        applied, backup = False, None
        if apply:
            if already_sorted:
                logger.info("'%s' is already in BPM order; nothing to change.", name)
            else:
                backup = self._apply_order(
                    playlist_id,
                    name,
                    [self._uri(unique[i]) for i in new_ids],
                    [self._uri(t) for t in tracks],
                )
                applied = True
            self._delete_plan(playlist_id)   # the playlist no longer matches the plan's starting point

        return ReorderResult(
            playlist_id=playlist_id,
            playlist_name=name,
            ordered=[unique[i] for i in new_ids],
            bpms=bpms,
            transitions=transitions,
            unanalyzed=unanalyzed,
            cuts_before=cuts_before,
            cuts_after=cuts_after,
            pairs=pairs,
            applied=applied,
            backup_path=backup,
            already_sorted=already_sorted,
            reused_plan=reused,
            plan_created=plan["created"] if reused else None,
            features=features,
            quality_before=quality_before,
            quality_after=quality_after,
            arc=arc,
        )


    # ── Add songs that match the genre ────────────────────────────────────────

    def _playlist_genres(self, entries: List[dict], top: int = 8) -> List[str]:
        """The playlist's most common Spotify artist genres. Empty list if Spotify won't say."""
        weight: Counter = Counter()
        for entry in entries:
            info = (entry or {}).get("item") or (entry or {}).get("track") or {}
            artists = info.get("artists") or []
            if artists and artists[0].get("id"):
                weight[artists[0]["id"]] += 1

        ids = list(weight)
        genre_counts: Counter = Counter()
        try:
            for i in range(0, len(ids), 50):
                for artist in self.spotify.artists(ids[i : i + 50]).get("artists", []):
                    if artist:
                        for genre in artist.get("genres") or []:
                            genre_counts[genre] += weight[artist["id"]]
        except Exception as e:
            logger.warning("Could not read artist genres (%s); matching on the songs alone.", e)
            return []
        return [g for g, _ in genre_counts.most_common(top)]

    @staticmethod
    def _extend_plan_path(playlist_id: str) -> Path:
        return PLAN_DIR / f"{playlist_id}.extend.json"

    def _save_extend_plan(self, playlist_id: str, plan: dict) -> None:
        try:
            PLAN_DIR.mkdir(parents=True, exist_ok=True)
            self._extend_plan_path(playlist_id).write_text(
                json.dumps({**plan, "version": PLAN_VERSION, "created": time.time()})
            )
        except OSError as e:
            logger.warning("Could not save the plan (%s); --apply will search again.", e)

    def _load_extend_plan(self, playlist_id: str) -> Optional[dict]:
        try:
            plan = json.loads(self._extend_plan_path(playlist_id).read_text())
        except (OSError, ValueError):
            return None
        return plan if isinstance(plan, dict) and plan.get("version") == PLAN_VERSION else None

    def _delete_extend_plan(self, playlist_id: str) -> None:
        try:
            self._extend_plan_path(playlist_id).unlink()
        except OSError:
            pass

    @staticmethod
    def _collect_suggestions(tracks: List[Track], suggest, count: int, genres: List[str]):
        """Asks the agent until `count` songs that are not already in the playlist are found."""
        seen = {t.id for t in tracks}
        added: List[dict] = []
        stats = {"suggested": 0, "rounds": 0}

        for round_no in range(1, MAX_EXTEND_ROUNDS + 1):
            need = count - len(added)
            if need <= 0:
                break
            ask = min(need * 2, 40)   # a few suggestions never survive the Spotify and genre checks
            logger.info("Round %d: asking for %d suggestions to find %d song(s).", round_no, ask, need)
            stats["rounds"] = round_no

            fresh = [c for c in suggest(tracks, ask, set(seen), genres) if c["id"] not in seen]
            if not fresh:
                break
            seen.update(c["id"] for c in fresh)
            stats["suggested"] += len(fresh)
            for c in fresh[:need]:
                added.append({
                    "id": c["id"], "uri": c["uri"], "name": c["name"], "artist": c["artist"],
                    "label": f"{c['name']} - {c['artist']}",
                })
        return added, stats

    def extend_playlist(
        self,
        playlist: str,
        suggest,
        count: int = 8,
        apply: bool = False,
        fresh: bool = False,
    ) -> Optional[ExtendResult]:
        """
        Adds songs that match a playlist's genre to the END of it. Existing tracks are never
        touched or reordered; run reorder_playlist_by_bpm afterwards to fit the new songs in.

        `suggest(tracks, ask, exclude_ids, genres)` is the agent: it returns real, genre-checked
        Spotify tracks as dicts with id, uri, name, artist and preview_url (see
        PlaylistGenerator.suggest_additions). No audio is analyzed, so this is quick.

        apply=False (default) is a dry run, and the proposal is saved. A later call with the same
        count adopts it instead of asking the agent again, so --apply adds exactly the songs the
        dry run showed. fresh=True ignores a saved proposal.
        """
        playlist_id = self.resolve_playlist_id(playlist)
        if not playlist_id:
            return None

        info = self._playlist_info(playlist_id)
        name = info.get("name") or playlist
        if apply:
            self._check_can_modify(info)

        entries = self._fetch_entries(playlist_id, name)
        tracks = [t for t in map(self._entry_to_track, entries) if t]
        if not tracks:
            logger.warning("'%s' has no usable tracks to base suggestions on.", name)
            return None

        existing_ids = {t.id for t in tracks}
        settings = {"count": count}

        plan = None if fresh else self._load_extend_plan(playlist_id)
        reused = bool(
            plan
            and plan.get("settings") == settings
            and plan.get("added")
            and not ({a["id"] for a in plan["added"]} & existing_ids)   # none of them added since
        )

        if reused:
            added, genres, stats = plan["added"], plan.get("genres", []), plan.get("stats", {})
            logger.info("Reusing the saved plan for '%s' (no new search).", name)
        else:
            genres = self._playlist_genres(entries)
            if genres:
                logger.info("Playlist genres: %s", ", ".join(genres))
            added, stats = self._collect_suggestions(tracks, suggest, count, genres)
            if not apply and added:
                self._save_extend_plan(playlist_id, {
                    "name": name, "settings": settings, "added": added, "genres": genres, "stats": stats,
                })

        applied = False
        if apply:
            if added:
                uris = [a["uri"] for a in added]
                try:
                    for i in range(0, len(uris), SPOTIFY_BATCH):
                        self.spotify.playlist_add_items(playlist_id, uris[i : i + SPOTIFY_BATCH])
                except Exception as e:
                    raise RuntimeError(
                        f"Failed while adding songs to '{name}'. Songs added before the failure stay in "
                        f"the playlist, and your existing tracks were not touched."
                    ) from e
                applied = True
            self._delete_extend_plan(playlist_id)

        return ExtendResult(
            playlist_id=playlist_id,
            playlist_name=name,
            requested=count,
            added=added,
            genres=genres,
            stats=stats,
            applied=applied,
            reused_plan=reused,
            plan_created=plan["created"] if reused else None,
        )


def print_reorder_report(r: ReorderResult) -> None:
    trans = {(t["from"], t["to"]): t for t in r.transitions}
    feats = r.features or {}
    has_feats = any((f or {}).get("camelot") or (f or {}).get("energy") is not None for f in feats.values())

    def pct(v) -> str:
        return f"{round(v * 100):>3d}" if isinstance(v, (int, float)) else "  -"

    print(f"\n'{r.playlist_name}': proposed order\n")
    if r.reused_plan and r.plan_created:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(r.plan_created))
        print(f"Using the plan saved on {when}; no re-analysis was needed.\n")

    if has_feats:
        print(f"{'#':>3}  {'BPM':>7}  {'Key':>3}  {'Nrg':>3} {'Dnc':>3} {'Aco':>3}  {'Track':<44} Transition into this track")
    else:
        print(f"{'#':>3}  {'BPM':>7}  {'Track':<52} Transition into this track")

    any_folded = False
    prev = None
    for i, t in enumerate(r.ordered, 1):
        f = feats.get(t.id) or {}
        if t.id in r.bpms:
            folded = f.get("bpm_raw") and abs(f["bpm_raw"] - r.bpms[t.id]) > 0.01
            any_folded = any_folded or bool(folded)
            bpm = f"{r.bpms[t.id]:.1f}" + ("*" if folded else " ")
        else:
            bpm = "  n/a "
        note = ""
        if prev and (prev, t.id) in trans:
            x = trans[(prev, t.id)]
            note = f"{x['status']} ({x['score']:.2f})"
            pf = feats.get(prev) or {}
            if camelot_clash(pf.get("camelot"), f.get("camelot")):
                note += " | key clash"
            if (isinstance(pf.get("energy"), (int, float)) and isinstance(f.get("energy"), (int, float))
                    and abs(pf["energy"] - f["energy"]) >= ENERGY_JUMP):
                note += f" | energy {'up' if f['energy'] > pf['energy'] else 'down'} {abs(f['energy'] - pf['energy']) * 100:.0f}"
        elif prev and prev != t.id:
            note = "no BPM"
        if has_feats:
            label = f"{t.name} - {t.artist}"[:44]
            print(f"{i:>3}  {bpm:>7}  {(f.get('camelot') or '-'):>3}  {pct(f.get('energy'))} {pct(f.get('danceability'))} "
                  f"{pct(f.get('acousticness'))}  {label:<44} {note}")
        else:
            label = f"{t.name} - {t.artist}"[:52]
            print(f"{i:>3}  {bpm:>7}  {label:<52} {note}")
        prev = t.id

    if any_folded:
        print("\n* tempo folded by a whole number of octaves into the mixing window (half/double time)")
    print(f"\nAnalyzed {len(r.bpms)} unique tracks; {len(r.unanalyzed)} without a BPM (placed last).")
    print(f"Out-of-window transitions (tempo):       {r.cuts_before}/{r.pairs} -> {r.cuts_after}/{r.pairs}")
    if r.arc:
        print(f"Energy arc:                              on (strength {r.arc.get('weight')})")
        fb, fa = (r.quality_before or {}).get("arc_fit"), (r.quality_after or {}).get("arc_fit")
        if fb is not None and fa is not None:
            print(f"Distance from the energy curve:          {fb * 100:.0f} -> {fa * 100:.0f} points (0-100 scale; lower is better)")
    qb, qa = r.quality_before or {}, r.quality_after or {}
    if qa.get("key_pairs"):
        print(f"Key clashes (Camelot wheel):             {qb.get('key_clashes', 0)}/{qb.get('key_pairs', 0)} -> "
              f"{qa['key_clashes']}/{qa['key_pairs']}")
    if qa.get("energy_moves"):
        print(f"Average energy change per transition:    {qb.get('avg_energy_move', 0):.2f} -> {qa['avg_energy_move']:.2f}"
              f"   (largest {qb.get('max_energy_move', 0):.2f} -> {qa['max_energy_move']:.2f})")
    if r.arc and (r.quality_after or {}).get("energy_profile"):
        from echoseed.agents.sequencer import arc_target_profile

        def row(label, vals):
            print(f"  {label:<7}" + " ".join(f"{v * 100:>3.0f}" if v is not None else "  -" for v in vals))

        print("\nEnergy across the set, in tenths from start to end (0-100):")
        row("before", (r.quality_before or {}).get("energy_profile", []))
        row("after", r.quality_after["energy_profile"])
        row("target", arc_target_profile(r.arc))
    if r.applied:
        print(f"Applied. Original order backed up at {r.backup_path}")
    elif r.already_sorted:
        print("The playlist is already in this order; nothing to change.")
    else:
        print("Dry run: nothing was changed. The plan is saved; run again with --apply"
              + (" (keep the same --arc options)" if r.arc else "")
              + " to write this exact order without re-analyzing.")


def print_extend_report(r: ExtendResult) -> None:
    print(f"\n'{r.playlist_name}': {len(r.added)} of {r.requested} requested songs found\n")
    if r.genres:
        print("Playlist genres (Spotify): " + ", ".join(r.genres) + "\n")
    if r.reused_plan and r.plan_created:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(r.plan_created))
        print(f"Using the plan saved on {when}; no new search was needed.\n")

    for i, a in enumerate(r.added, 1):
        print(f"{i:>3}  {a['label']}")

    if len(r.added) < r.requested:
        print("\nFewer than requested passed the Spotify and genre checks. --fresh asks the agent for new suggestions.")
    if r.applied:
        print(f"\nAdded {len(r.added)} song(s) to the end of the playlist. To fit them into the flow, run:")
        print(f'  python3 -m echoseed.api.playlist_service "{r.playlist_name}" --bpm-sort --apply')
    elif r.added:
        print("\nDry run: nothing was changed. The plan is saved; run again with --apply to add exactly these "
              "(they go at the end).")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EchoSeed Playlist Tools")
    parser.add_argument("playlist", nargs="?", help="Playlist name (exact), URL, URI or ID.")
    parser.add_argument("--playlists", action="store_true",
                        help="List all your playlists with their descriptions (read-only).")
    parser.add_argument("--list", action="store_true",
                        help="Just list the tracks in the playlist (read-only).")
    parser.add_argument("--add", type=int, metavar="N",
                        help="Add N songs that match the playlist's genre, at the end. Dry run unless --apply.")
    parser.add_argument("--bpm-sort", action="store_true",
                        help="Reorder by BPM so tempos flow. Dry run unless --apply is given.")
    parser.add_argument("--arc", action="store_true",
                        help="With --bpm-sort: also shape the set's energy (warm-up, build, peak, cool-down).")
    parser.add_argument("--arc-strength", type=float, default=ARC_DEFAULT_STRENGTH, metavar="X",
                        help=f"With --arc: how strongly energy shaping outweighs smooth transitions "
                             f"(default {ARC_DEFAULT_STRENGTH}; try 0.3 to 1.5).")
    parser.add_argument("--apply", action="store_true",
                        help="With --bpm-sort: write the new order to Spotify (a backup is saved first).")
    parser.add_argument("--force", action="store_true",
                        help="Proceed even if local/unavailable items would be dropped.")
    parser.add_argument("--fresh", action="store_true",
                        help="Ignore any saved plan and analyze the playlist again.")
    parser.add_argument("--max-tracks", type=int, default=MAX_REORDER_TRACKS,
                        help=f"Safety cap for --bpm-sort (default {MAX_REORDER_TRACKS}).")
    parser.add_argument("--restore", metavar="BACKUP_JSON",
                        help="Restore a playlist from a backup file written by this tool.")
    parser.add_argument("--analyze", action="store_true",
                        help="AI analysis of the playlist: genres, vibe, who would love it, and how well it fits your listening.")
    parser.add_argument("--no-history", action="store_true",
                        help="With --analyze: describe the playlist without rating it against your listening history.")
    parser.add_argument("--personality", action="store_true",
                        help="AI profile of your musical personality, from your playlists and listening history.")
    parser.add_argument("--sync", action="store_true",
                        help="Add Spotify's latest 50 plays to the local play log (run it on a schedule for real play counts).")
    parser.add_argument("--json", action="store_true", help="With --analyze or --personality: print the raw JSON.")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.WARNING if (args.list or args.playlists or args.analyze or args.personality or args.sync) else logging.INFO,
        format="%(name)s | %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)   # hides one "HTTP Request" line per download

    if not args.playlist and not (args.restore or args.playlists or args.personality or args.sync):
        parser.error("Provide a playlist, or use --playlists / --personality / --sync / --restore BACKUP_JSON.")

    auth_service = SpotifyAuthService()
    auth_service.authenticate()
    sp_client = auth_service.get_spotify_client()
    playlist_service = SpotifyPlaylistService(sp_client)

    if args.restore:
        playlist_service.restore_playlist_order(args.restore)
        print("Restored.")
    elif args.playlists:
        playlist_service.list_user_playlists()
    elif args.sync:
        from echoseed.api import playlist_analyzer as analyzer

        log, answered = analyzer.sync_play_log(sp_client)
        print(f"{len(log['plays'])} plays in the log" if answered else "Spotify did not return recent plays.")
    elif args.personality:
        from echoseed.api import playlist_analyzer as analyzer

        try:
            persona = analyzer.analyze_personality(sp_client, analyzer.make_ai_client())
        except RuntimeError as e:
            print(e)
        else:
            print(json.dumps(persona, indent=2) if args.json else analyzer.format_personality_report(persona))
    elif args.analyze:
        from echoseed.api import playlist_analyzer as analyzer

        try:
            pid, pname = analyzer.find_playlist(sp_client, args.playlist)
            analysis = analyzer.analyze_playlist(
                sp_client, analyzer.make_ai_client(), pid, pname, use_history=not args.no_history
            )
        except (LookupError, RuntimeError, analyzer.PlaylistUnreadable) as e:
            print(e)
        else:
            print(json.dumps(analysis, indent=2) if args.json else analyzer.format_report(analysis))
    elif args.list:
        if playlist_service.list_playlist(args.playlist) is None:
            print(f"Could not find playlist '{args.playlist}'.")
    elif args.add:
        from echoseed.agents.playlist_generator import PlaylistGenerator, PlaylistRequest

        agent = PlaylistGenerator(sp_client, PlaylistRequest())
        extended = playlist_service.extend_playlist(
            args.playlist, agent.suggest_additions, count=args.add, apply=args.apply, fresh=args.fresh,
        )
        if extended:
            print_extend_report(extended)
        else:
            print(f"Could not extend '{args.playlist}'.")
    elif args.bpm_sort:
        outcome = playlist_service.reorder_playlist_by_bpm(
            args.playlist, apply=args.apply, force=args.force, max_tracks=args.max_tracks, fresh=args.fresh,
            arc={"weight": args.arc_strength} if args.arc else None,
        )
        if outcome:
            print_reorder_report(outcome)
        else:
            print(f"Could not reorder '{args.playlist}'.")
    else:
        playlist_service.randomize_playlist(args.playlist, force=args.force)
