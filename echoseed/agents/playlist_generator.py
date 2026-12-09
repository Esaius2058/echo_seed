import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Optional, Union

from config.logger_config import setup_logger
from dotenv import load_dotenv
from openai import OpenAI
from spotipy import Spotify

load_dotenv()
setup_logger()
logger = logging.getLogger("echoseed.playlist_generator")

base_dir = Path(__file__).resolve().parents[2]
mood_labels_file = base_dir / "cluster_mood_map.json"

MODEL = "gemini-2.5-flash"
MAX_ROUNDS = 3  # LLM retries when filters reject too many candidates
HISTORY_ARTIST_CAP = 40  # max listening-history artists passed into the prompt
MAINSTREAM_MIN = 60  # Spotify popularity >= this counts as mainstream
UNDERGROUND_MAX = 40  # Spotify popularity <= this counts as underground
HISTORY_CACHE_FILE = Path.home() / ".mzooqa_history_cache.json"
HISTORY_CACHE_TTL = 24 * 3600  # seconds before the taste profile is rebuilt
PLAYLIST_FETCH_WORKERS = 4  # parallel playlist reads; keep low to avoid 429s
MAX_HISTORY_PLAYLISTS = 24  # upper bound on playlists scanned for taste

DESCRIPTION_MAX_CHARS = 150
DESCRIPTION_FALLBACK = "ai-generated, tread carefully"
DESCRIPTION_SYSTEM_PROMPT = (
    "You write playlist descriptions the way a funny, self-aware friend would: one short, casual "
    "line, mostly lowercase, with personality. You capture the vibe of the music, not the tracklist."
)

SYSTEM_PROMPT = (
    "You are an elite music curation engine. You weave together mood, sonic "
    "references, era, genre and popularity constraints into one cohesive playlist. "
    "You only recommend songs that really exist."
)

CURATION_SAMPLES = {
    "chill_thursday_evening": {
        "label": "chill thursday evening (warm neo-soul, alt-R&B, melodic rap, indie funk)",
        "keywords": {
            "chill",
            "r&b",
            "soul",
            "evening",
            "late night",
            "smooth",
            "vibe",
            "sunday",
            "thursday",
        },
        "tracks": (
            "My Favorite Part | Mac Miller | 2016\n"
            "MUTT | Leon Thomas | 2024\n"
            "Charcoal Baby | Blood Orange | 2018\n"
            "Love Is Only a Feeling | Joey Bada$$ | 2017\n"
            "Sunshine (feat. Fousheé) | Steve Lacy | 2022\n"
            "Too Fast | Sonder | 2017\n"
            "Pyramids | Frank Ocean | 2012\n"
            "Snap My Finger (feat. PinkPantheress) | KAYTRANADA | 2024\n"
            "Jealousy | RUBII | 2023\n"
            "Didn't Cha Know | Erykah Badu | 2000\n"
            "John Redcorn | SiR | 2019\n"
            "LEAVE ME ALONE - A COLORS SHOW | Amaarae | 2021"
        ),
    },
    "lyrical_rap_cypher": {
        "label": "raw lyrical rap & boom-bap cypher (jazz loops, sharp bars, underground & modern classics)",
        "keywords": {
            "rap",
            "hip hop",
            "hip-hop",
            "lyrical",
            "bars",
            "boom bap",
            "raw",
            "freestyle",
            "cypher",
        },
        "tracks": (
            "Lost & Found | Cordae | 2019\n"
            "MAVKAST! | Ovrkast. | 2023\n"
            "Rusty (feat. Domo Genesis & Earl Sweatshirt) | Tyler, The Creator | 2013\n"
            "100 Grandkids | Mac Miller | 2015\n"
            "Westside Bound Pt. 4 (feat. MFnMelo) | Saba | 2016\n"
            "Thuggin' | Freddie Gibbs | 2011\n"
            "Streatham | Dave | 2019\n"
            "94 Camry Music | femdot. | 2019\n"
            "Off Da Zoinkys | JID | 2018\n"
            "Crowns for Kings (feat. Black Thought) | Benny The Butcher | 2019\n"
            "Survival Tactics | Joey Bada$$ | 2012\n"
            "Find a Topic (homies begged) | Isaiah Rashad | 2016"
        ),
    },
    "genre_moshpit_rage_rock": {
        "label": "chaos moshpit & alt-rock crossover (punk-rap, rage, grunge, 80s/90s rock staples)",
        "keywords": {
            "rock",
            "rage",
            "punk",
            "metal",
            "mosh",
            "grunge",
            "alt",
            "heavy",
            "energetic",
            "workout",
        },
        "tracks": (
            "Taste Like Metal | Jean Dawson | 2023\n"
            "SMOKE BREAK | Rico Nasty | 2025\n"
            "either on or off the drugs | JPEGMAFIA | 2024\n"
            "PANIC!!! | Paris Texas | 2023\n"
            "US | Kenny Mason | 2024\n"
            "BANDIT | Don Toliver | 2024\n"
            "Lithonia | Childish Gambino | 2024\n"
            "STILL IN THE PAINT (with LAZER DIM 700 & Bktherula) | Denzel Curry | 2024\n"
            "The Chain | Fleetwood Mac | 1977\n"
            "Smells Like Teen Spirit | Nirvana | 1991\n"
            "Disorder | Joy Division | 1979\n"
            "Fake Plastic Trees | Radiohead | 1995"
        ),
    },
    "afro_expressionism_lagos": {
        "label": "african expressionism: lagos 3.0 (afrobeats, alté, afro-r&b, amapiano bounce)",
        "keywords": {
            "afro",
            "afrobeats",
            "lagos",
            "alte",
            "alté",
            "amapiano",
            "african",
            "naija",
            "bounce",
        },
        "tracks": (
            "Anybody | Burna Boy | 2019\n"
            "Reckless & Sweet | Amaarae | 2023\n"
            "Ototo | Asake | 2022\n"
            "Miami (feat. Leon Thomas) | Odeal | 2025\n"
            "Ready | Tems | 2024\n"
            "1sa l0t | Zaylevelten | 2024\n"
            "Charm | Rema | 2023\n"
            "soso | OMAH LAY | 2022\n"
            "For Days | melvitto | 2024\n"
            "True Love (feat. Tay Iwar & Projexx) | Wizkid | 2020\n"
            "All I Ever Wanted | Aṣa | 2022\n"
            "Yebo/Sema | Masego | 2023"
        ),
    },
}


# ── Helpers ───────────────────────────────────────────────────────────────────


def _norm(text: str) -> str:
    """Lowercase and strip punctuation/whitespace (keeps letters in any script)."""
    return re.sub(r"[\W_]+", "", text.lower())


_GENRE_STOPWORDS = {
    "music",
    "new",
    "modern",
    "contemporary",
    "alternative",
    "underground",
    "classic",
    "old",
    "school",
    "indie",
    "and",
    "the",
    "of",
}


def _genre_words(genres: list[str]) -> set[str]:
    """
    Meaningful words in genre names, so related genres count as one family:
    'southern hip hop' and 'conscious hip hop' share 'hip' and 'hop'.
    """
    return {
        w
        for g in genres
        for w in re.split(r"[^a-z0-9&+]+", g.lower())
        if w and w not in _GENRE_STOPWORDS
    }


def parse_era(era: Optional[str]) -> Optional[tuple[int, int]]:
    """
    Turns an era string into an inclusive (start_year, end_year) range.
    Accepts: "1990s", "90s", "2015-2020", "2015 to 2020", "1999", "any".
    """
    if not era or era.strip().lower() in {"any", "all", "none"}:
        return None

    text = era.strip().lower()

    m = re.fullmatch(r"(\d{4})\s*(?:-|–|to)\s*(\d{4})", text)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return min(a, b), max(a, b)

    m = re.fullmatch(r"(\d{4})s", text)
    if m:
        start = int(m.group(1))
        return start, start + 9

    m = re.fullmatch(r"(\d{2})s", text)
    if m:
        yy = int(m.group(1))
        start = 1900 + yy if yy >= 30 else 2000 + yy
        return start, start + 9

    if re.fullmatch(r"\d{4}", text):
        return int(text), int(text)

    raise ValueError(
        f"Could not parse era '{era}'. Use forms like 1990s, 90s, 2015-2020, or any."
    )


@dataclass
class PlaylistRequest:
    mood: Optional[str] = None  # optional
    limit: int = 25
    seed_artists: list[str] = field(default_factory=list)  # optional benchmarks
    seed_songs: list[str] = field(default_factory=list)  # optional, "Title - Artist"
    era: Optional[str] = None  # None = any era
    genre: Optional[str] = None  # None = genre-less
    use_history: bool = True  # on unless stated otherwise
    refresh_history: bool = False  # ignore the cached taste profile
    popularity: str = "hybrid"  # mainstream | underground | hybrid
    era_range: Optional[tuple[int, int]] = field(init=False, default=None)

    def __post_init__(self):
        self.mood = (self.mood or "").strip() or None
        self.popularity = self.popularity.lower()
        if self.popularity not in {"mainstream", "underground", "hybrid"}:
            raise ValueError("popularity must be mainstream, underground, or hybrid")
        if self.genre and self.genre.strip().lower() in {
            "any",
            "none",
            "genreless",
            "genre-less",
        }:
            self.genre = None
        self.era_range = parse_era(self.era)


@dataclass
class Candidate:
    title: str
    artist: str
    year: Optional[int] = None

    @property
    def label(self) -> str:
        return f"{self.title} - {self.artist}"

    @property
    def key(self) -> tuple[str, str]:
        return _norm(self.title), _norm(self.artist)


# ── Generator ─────────────────────────────────────────────────────────────────


class PlaylistGenerator:
    def __init__(self, spotify_client: Spotify, request: Union[str, PlaylistRequest]):
        # A bare string is treated as a mood-only request (old call style still works).
        if isinstance(request, str):
            request = PlaylistRequest(mood=request)

        self.spotify = spotify_client
        self.request = request
        self.mood = request.mood
        self.user = self.spotify.me()
        self._last_accepted: list[dict] = []
        logger.info("[PlaylistGenerator] Authenticated user: %s", self.user.get("id"))

        self.ai_client = OpenAI(
            api_key=os.getenv("GEMINI_API_KEY"),
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )
        self.mood_labels = self._load_mood_labels()

    # ── Setup ─────────────────────────────────────────────────────────────────

    def _load_mood_labels(self) -> dict:
        try:
            with open(mood_labels_file, "r") as f:
                return json.load(f)
        except FileNotFoundError:
            logger.warning(
                "[PlaylistGenerator] %s not found, skipping cluster labels",
                mood_labels_file,
            )
            return {}

    def get_clusters_for_mood(self) -> list:
        if not self.mood:
            return []
        return [cid for cid, label in self.mood_labels.items() if label == self.mood]

    def _complete(self, user_prompt: str, system_prompt: str = SYSTEM_PROMPT) -> str:
        response = self.ai_client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content.strip()

    # ── Listening history ─────────────────────────────────────────────────────

    def _owned_playlists(self) -> list[dict]:
        """Playlists the user owns or collaborates on, via /me/playlists (paged)."""
        playlists: list[dict] = []
        page = self.spotify.current_user_playlists(limit=50)
        while page:
            playlists.extend(page.get("items", []))
            page = self.spotify.next(page) if page.get("next") else None

        mine = []
        for p in playlists:
            if not p:
                continue
            owned = (p.get("owner") or {}).get("id") == self.user["id"]
            if not (owned or p.get("collaborative")):
                continue  # followed playlists: Spotify blocks their items, and they are not your taste
            summary = (
                p.get("items") or p.get("tracks") or {}
            )  # "tracks" was renamed "items"
            if summary.get("total") == 0:
                continue
            mine.append(p)
        return mine[:MAX_HISTORY_PLAYLISTS]

    def _fetch_playlist_artists(self, playlist_id: str) -> list[str]:
        """Artist names for one playlist. The response is trimmed to artist names only."""
        kwargs = {"limit": 100, "additional_types": ("track",)}
        try:
            page = self.spotify.playlist_items(
                playlist_id,
                fields="items(item(artists(name)),track(artists(name))),next",
                **kwargs,
            )
        except Exception:
            page = self.spotify.playlist_items(playlist_id, **kwargs)  # untrimmed retry

        names: list[str] = []
        while page:
            for entry in page.get("items", []):
                track = entry.get("item") or entry.get("track")
                if track:
                    names.extend(
                        a["name"] for a in track.get("artists", []) if a.get("name")
                    )
            page = self.spotify.next(page) if page.get("next") else None
        return names

    def _playlist_artist_counts(self) -> Counter:
        """How often each artist appears across the user's own playlists (a taste signal)."""
        counts: Counter = Counter()
        try:
            playlists = self._owned_playlists()
        except Exception as e:
            logger.warning("[PlaylistGenerator] Could not list playlists: %s", e)
            return counts

        def fetch(playlist: dict) -> list[str]:
            try:
                return self._fetch_playlist_artists(playlist["id"])
            except Exception as e:
                logger.debug(
                    "[PlaylistGenerator] Skipping playlist %s: %s",
                    playlist.get("name"),
                    e,
                )
                return []

        with ThreadPoolExecutor(max_workers=PLAYLIST_FETCH_WORKERS) as pool:
            for names in pool.map(fetch, playlists):
                counts.update(names)

        logger.info(
            "[PlaylistGenerator] Scanned %d playlists, %d unique artists",
            len(playlists),
            len(counts),
        )
        return counts

    def _load_history_cache(self) -> Optional[list[str]]:
        try:
            entry = json.loads(HISTORY_CACHE_FILE.read_text()).get(self.user["id"])
            if entry and time.time() - entry["ts"] < HISTORY_CACHE_TTL:
                return entry["artists"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    def _save_history_cache(self, artists: list[str]) -> None:
        try:
            try:
                data = json.loads(HISTORY_CACHE_FILE.read_text())
            except (OSError, ValueError):
                data = {}
            data[self.user["id"]] = {"ts": time.time(), "artists": artists}
            HISTORY_CACHE_FILE.write_text(json.dumps(data))
        except OSError as e:
            logger.warning("[PlaylistGenerator] Could not write history cache: %s", e)

    def _top_artists(self) -> list[str]:
        try:
            res = self.spotify.current_user_top_artists(
                limit=20, time_range="medium_term"
            )
            return [a["name"] for a in res.get("items", [])]
        except Exception as e:
            logger.warning(
                "[PlaylistGenerator] Top artists unavailable. Add the user-top-read scope "
                "and re-authenticate: %s",
                e,
            )
            return []

    def get_history_artists(self, refresh: bool = False) -> list[str]:
        """
        Top artists from Spotify (if the scope allows), then the artists who appear most
        across your own playlists. Half of the remaining room goes to the most frequent
        artists, the rest to a random pick from the next tier so results vary run to run.
        The playlist scan is cached for 24 hours.
        """
        top = self._top_artists()

        ranked = None if refresh else self._load_history_cache()
        if ranked is None:
            counts = self._playlist_artist_counts()
            ranked = [name for name, _ in counts.most_common(100)]
            if ranked:
                self._save_history_cache(ranked)
        ranked = [a for a in ranked if a not in top]

        room = max(0, HISTORY_ARTIST_CAP - len(top))
        core_n = min(math.ceil(room / 2), len(ranked))
        core, rest = ranked[:core_n], ranked[core_n:]
        extra = random.sample(rest, min(room - core_n, len(rest)))
        return top + core + extra

    # ── Prompting ─────────────────────────────────────────────────────────────

    @staticmethod
    def _select_curation_sample(mood: Optional[str], genre: Optional[str]) -> str:
        query = f"{mood or ''} {genre or ''}".lower()
        best_key, best_hits = "chill_thursday_evening", 0
        for key, data in CURATION_SAMPLES.items():
            hits = sum(1 for kw in data["keywords"] if kw in query)
            if hits > best_hits:
                best_key, best_hits = key, hits
        sample = CURATION_SAMPLES[best_key]
        return (
            f"CURATION & FORMAT BENCHMARK — Example of target taste, deep-cut-to-staple balance, "
            f"and era blending for '{sample['label']}' (match this curation standard, do NOT "
            f"blindly copy these tracks unless they fit the current request):\n{sample['tracks']}"
        )

    @staticmethod
    def _tidy_description(text: str) -> str:
        """First non-empty line, wrapping quotes and HTML removed, trimmed to a safe length."""
        line = next((l.strip() for l in (text or "").splitlines() if l.strip()), "")
        line = re.sub(r"^[\s\"'“”‘’`*_-]+|[\s\"'“”‘’`*_]+$", "", line)
        line = re.sub(r"<[^>]*>", "", line)  # drop any tags entirely
        line = re.sub(r"[<>]", "", line)  # and stray brackets
        if len(line) > DESCRIPTION_MAX_CHARS:
            line = line[:DESCRIPTION_MAX_CHARS].rsplit(" ", 1)[0].rstrip(" ,;:-")
        return line

    def build_prompt(self, count: int, history: list[str], exclude: list[str]) -> str:
        r = self.request
        if r.mood:
            parts = [
                f"Recommend {count} songs for a playlist with this mood/theme: '{r.mood}'."
            ]
        else:
            parts = [
                f"Recommend {count} songs for a cohesive playlist. No mood was specified: "
                "infer the vibe from the benchmarks and listener taste below if given, "
                "otherwise choose a varied but consistent set."
            ]

        if r.seed_artists:
            parts.append(
                "Benchmark artists. Match their sound and feel; including them is optional: "
                + ", ".join(r.seed_artists)
                + "."
            )
        if r.seed_songs:
            parts.append(
                "Benchmark songs. Match their sonic feel. Do NOT include these songs: "
                + "; ".join(r.seed_songs)
                + "."
            )
        if history:
            parts.append(
                "The listener's taste, from their library: " + ", ".join(history) + ". "
                "Use it to calibrate taste. You may use these artists or similar ones."
            )

        if r.era_range:
            start, end = r.era_range
            parts.append(
                f"Every song must have originally been released between {start} and {end}."
            )

        if r.genre:
            parts.append(
                f"Stay strictly within the genre: {r.genre}. No crossover outside it."
            )
        else:
            parts.append(
                "Do not restrict by genre. Choose on sonic feel, energy and mood, and cross "
                "genres freely instead of clustering in one."
            )

        if r.popularity == "mainstream":
            parts.append("Pick well-known songs: chart hits and widely played staples.")
        elif r.popularity == "underground":
            parts.append(
                "Pick lesser-known tracks: deep cuts and independent or small artists. "
                "Avoid anything that charted or is a household name."
            )
        else:
            parts.append(
                "Mix roughly half widely known songs with half lesser-known tracks."
            )

        parts.append(self._select_curation_sample(r.mood, r.genre))

        if exclude:
            parts.append(
                "Do NOT include any of these (already used or rejected): "
                + "; ".join(exclude)
                + "."
            )

        parts.append(
            "STRICT FORMAT: one song per line, exactly `Title | Artist | Original release year`. "
            "No numbering, bullets, bold text, or commentary."
        )
        return "\n".join(parts)

    @staticmethod
    def _parse_candidates(text: str) -> list[Candidate]:
        candidates = []
        for raw in text.splitlines():
            line = raw.replace("**", "").strip()
            # Remove list markers only when followed by whitespace, so titles like
            # "99 Problems" or "1999" are left intact.
            line = re.sub(r"^\s*(?:[-•*]|\d+[.)])\s+", "", line)
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 2 or not parts[0] or not parts[1]:
                continue
            year = None
            if len(parts) >= 3:
                m = re.search(r"\b(\d{4})\b", parts[2])
                year = int(m.group(1)) if m else None
            candidates.append(Candidate(title=parts[0], artist=parts[1], year=year))
        return candidates

    # ── Validation against Spotify ────────────────────────────────────────────

    def _find_on_spotify(self, c: Candidate) -> Optional[dict]:
        """Returns the Spotify track only if the artist actually matches."""
        want = _norm(c.artist)
        queries = [f'track:"{c.title}" artist:"{c.artist}"', f"{c.title} {c.artist}"]
        for q in queries:
            try:
                results = self.spotify.search(q=q, type="track", limit=5)
            except Exception as e:
                logger.warning(
                    "[PlaylistGenerator] Search failed for '%s': %s", c.label, e
                )
                continue
            for item in results.get("tracks", {}).get("items", []):
                names = [_norm(a["name"]) for a in item.get("artists", [])]
                if want and any(n and (want in n or n in want) for n in names):
                    return item
        return None

    def _era_ok(self, c: Candidate) -> bool:
        if not self.request.era_range:
            return True
        if c.year is None:
            return False
        start, end = self.request.era_range
        return start <= c.year <= end

    def _popularity_ok(self, pop: Optional[int], accepted: list[dict]) -> bool:
        mode = self.request.popularity
        if pop is None:  # Spotify did not return popularity; cannot verify
            return True
        if mode == "mainstream":
            return pop >= MAINSTREAM_MIN
        if mode == "underground":
            return pop <= UNDERGROUND_MAX

        # hybrid: neither bucket may exceed 60% of the playlist
        cap = math.ceil(self.request.limit * 0.6)
        if pop >= MAINSTREAM_MIN:
            return (
                sum(
                    1
                    for t in accepted
                    if t["pop"] is not None and t["pop"] >= MAINSTREAM_MIN
                )
                < cap
            )
        if pop <= UNDERGROUND_MAX:
            return (
                sum(
                    1
                    for t in accepted
                    if t["pop"] is not None and t["pop"] <= UNDERGROUND_MAX
                )
                < cap
            )
        return True

    # ── Core loop ─────────────────────────────────────────────────────────────

    def collect_tracks(self) -> list[str]:
        r = self.request
        history = (
            self.get_history_artists(refresh=r.refresh_history) if r.use_history else []
        )

        seen: set[tuple[str, str]] = set()
        for song in r.seed_songs:
            title, _, artist = song.rpartition(" - ")
            if title:
                seen.add((_norm(title), _norm(artist)))

        accepted: list[dict] = []
        tried: list[str] = []
        popularity_seen = 0

        for round_no in range(1, MAX_ROUNDS + 1):
            remaining = r.limit - len(accepted)
            if remaining <= 0:
                break

            ask = min(
                remaining * 2 + 3, 60
            )  # over-request so filters don't starve the list
            prompt = self.build_prompt(ask, history, exclude=tried[-80:])
            candidates = self._parse_candidates(self._complete(prompt))
            logger.info(
                "[PlaylistGenerator] Round %d: %d candidates", round_no, len(candidates)
            )

            for c in candidates:
                if len(accepted) >= r.limit:
                    break
                if c.key in seen:
                    continue
                seen.add(c.key)
                tried.append(c.label)

                if not self._era_ok(c):
                    logger.debug("Era reject: %s (%s)", c.label, c.year)
                    continue

                item = self._find_on_spotify(c)
                if not item:
                    logger.debug("Not on Spotify: %s", c.label)
                    continue

                pop = item.get("popularity")
                if pop is not None:
                    popularity_seen += 1
                if not self._popularity_ok(pop, accepted):
                    logger.debug("Popularity reject: %s (%s)", c.label, pop)
                    continue

                accepted.append({"uri": item["uri"], "pop": pop, "label": c.label})

        if accepted and popularity_seen == 0 and r.popularity != "hybrid":
            logger.warning(
                "[PlaylistGenerator] Spotify returned no popularity data. The '%s' setting "
                "is steering the model only and was not verified.",
                r.popularity,
            )
        if len(accepted) < r.limit:
            logger.warning(
                "[PlaylistGenerator] Only %d/%d tracks passed the filters. "
                "Loosen era, genre or popularity for a fuller list.",
                len(accepted),
                r.limit,
            )

        random.shuffle(accepted)
        accepted = accepted[: r.limit]
        self._last_accepted = accepted
        return [t["uri"] for t in accepted]

    # ── Output ────────────────────────────────────────────────────────────────

    def get_playlist_name(self) -> str:
        r = self.request
        context = []
        if r.mood:
            context.append(f"mood/theme: {r.mood}")
        if r.genre:
            context.append(f"genre: {r.genre}")
        if r.era:
            context.append(f"era: {r.era}")
        if r.seed_artists:
            context.append("inspired by: " + ", ".join(r.seed_artists))
        if not context:
            context.append("a varied, cohesive set of songs")
        prompt = (
            "Create 5 unique playlist names (1-4 words) that capture this: "
            + "; ".join(context)
            + ". "
            "Do not include the word 'playlist' or 'mix'. "
            "Output only the names, one per line, no extra text."
        )
        text = self._complete(
            prompt,
            system_prompt="You are an expert music curator who writes short, catchy playlist names.",
        )
        names = [
            re.sub(r"^\s*(?:[-•*]|\d+[.)])\s+", "", line).strip()
            for line in text.splitlines()
            if line.strip()
        ]
        return random.choice(names) if names else "Untitled Mix"

    def _artist_genres(self, artist_ids: list[str]) -> dict[str, list[str]]:
        """Spotify genres per artist id. Empty if Spotify won't say."""
        ids = list(dict.fromkeys(i for i in artist_ids if i))
        out: dict[str, list[str]] = {}
        try:
            for i in range(0, len(ids), 50):
                for artist in self.spotify.artists(ids[i : i + 50]).get("artists", []):
                    if artist:
                        out[artist["id"]] = artist.get("genres") or []
        except Exception as e:
            logger.warning(
                "[PlaylistGenerator] Could not read artist genres (%s); skipping the genre check.",
                e,
            )
            return {}
        return out

    def suggest_additions(
        self,
        tracks: list,
        ask: int,
        exclude_ids: set,
        genres: Optional[list[str]] = None,
    ) -> list[dict]:
        """
        Songs that belong in an existing playlist: same genre and feel, real, on Spotify and not
        already in it. `tracks` are the playlist's tracks (objects with .name and .artist), and
        `genres` its main Spotify genres. Used by SpotifyPlaylistService.extend_playlist, which
        then checks tempo and decides where each song goes.
        """
        # A long playlist is shown as an evenly spaced sample of 50 songs.
        sample = (
            tracks
            if len(tracks) <= 50
            else [tracks[int(i * len(tracks) / 50)] for i in range(50)]
        )
        listing = "\n".join(
            f"{i}. {t.name} - {t.artist}" for i, t in enumerate(sample, 1)
        )

        parts = [f"Here are songs from an existing playlist, in order:\n{listing}"]
        if genres:
            parts.append(
                "Its main genres, according to Spotify: " + ", ".join(genres) + "."
            )
        parts.append(
            f"Recommend {ask} NEW songs that belong in this playlist: the same genre(s) and sound, with a "
            "similar tempo and energy, so each one could sit between the songs above without breaking the "
            "flow. Real songs only. Do NOT include any song listed above."
        )
        parts.append(
            "STRICT FORMAT: one song per line, exactly `Title | Artist | Original release year`. "
            "No numbering, bullets, bold text, or commentary."
        )
        candidates = self._parse_candidates(self._complete("\n".join(parts)))

        seen = {(_norm(t.name), _norm(t.artist)) for t in tracks}
        found = []
        for c in candidates:
            if c.key in seen:
                continue
            seen.add(c.key)
            item = self._find_on_spotify(c)
            if item and item["id"] not in exclude_ids:
                found.append(item)

        # Genre check against Spotify's own data. Artists Spotify lists no genres for can't be
        # checked, so they are kept and left to the tempo check.
        keywords = _genre_words(genres or [])
        artist_ids = [((it.get("artists") or [{}])[0].get("id")) for it in found]
        genre_of = self._artist_genres(artist_ids) if keywords else {}

        out = []
        for item, artist_id in zip(found, artist_ids):
            artist_genres = genre_of.get(artist_id) or []
            if (
                keywords
                and artist_genres
                and not (_genre_words(artist_genres) & keywords)
            ):
                logger.info(
                    "[PlaylistGenerator] Genre mismatch, skipping %s (%s)",
                    item["name"],
                    ", ".join(artist_genres),
                )
                continue
            out.append(
                {
                    "id": item["id"],
                    "uri": item["uri"],
                    "name": item["name"],
                    "artist": (item.get("artists") or [{}])[0].get(
                        "name", "unknown artist"
                    ),
                    "preview_url": item.get("preview_url"),
                }
            )
        return out

    def get_playlist_description(self, name: str, tracks: list[dict]) -> str:
        songs = "; ".join(t["label"] for t in tracks[:40])
        prompt = (
            f"Playlist title: {name}\n"
            f"Songs: {songs}\n\n"
            "Write this playlist's description: ONE line, under 120 characters, in a casual, funny, "
            "self-aware voice, based on the vibe of the songs and the title. "
            "Style references (do not copy them):\n"
            "- this playlist is ai-generated tread carefully lmao\n"
            "- music that speaks to YOU\n"
            "- technically it's just bongo with a couple of kenyan songs from my childhood...YOU JUST HAD TO BE THERE\n\n"
            "Rules: no hashtags, no emojis, no quotation marks, don't list song or artist names. "
            "Output only the line."
        )
        try:
            text = self._complete(prompt, system_prompt=DESCRIPTION_SYSTEM_PROMPT)
        except Exception as e:
            logger.warning("[PlaylistGenerator] Description generation failed: %s", e)
            text = ""
        return self._tidy_description(text) or DESCRIPTION_FALLBACK

    def _create_playlist(self, name: str, description: str) -> dict:
        try:
            return self.spotify.user_playlist_create(
                self.user["id"], name, description=description
            )
        except Exception as e:
            # Spotify reportedly moved playlist creation to POST /me/playlists in 2026.
            logger.warning(
                "[PlaylistGenerator] user_playlist_create failed (%s); trying /me/playlists",
                e,
            )
            return self.spotify._post(
                "me/playlists", payload={"name": name, "description": description}
            )

    def generate_playlist(self, limit: Optional[int] = None) -> Optional[dict]:
        if limit:
            self.request.limit = limit

        uris = self.collect_tracks()
        if not uris:
            logger.warning(
                "[PlaylistGenerator] No tracks passed the filters. Playlist not created."
            )
            return None

        name = self.get_playlist_name()
        playlist = self._create_playlist(
            name, self.get_playlist_description(name, self._last_accepted)
        )
        for i in range(0, len(uris), 100):  # Spotify caps adds at 100 per call
            self.spotify.playlist_add_items(playlist["id"], uris[i : i + 100])

        logger.info("[PlaylistGenerator] Created '%s' with %d tracks", name, len(uris))
        return playlist


if __name__ == "__main__":
    from echoseed.api.auth import SpotifyAuthService

    parser = argparse.ArgumentParser(
        description="Mzooqa Playlist Generation. Run with no arguments for guided prompts."
    )
    parser.add_argument("-m", "--mood", default=None, help="Mood or theme (optional).")
    parser.add_argument(
        "-n", "--length", type=int, default=25, help="Number of tracks (default 25)."
    )
    parser.add_argument(
        "--artist",
        action="append",
        default=[],
        help="Benchmark artist. Repeat for several.",
    )
    parser.add_argument(
        "--song",
        action="append",
        default=[],
        help="Benchmark song as 'Title - Artist'. Repeat for several.",
    )
    parser.add_argument(
        "--era", default=None, help="1990s, 90s, 2015-2020, or any (default)."
    )
    parser.add_argument(
        "--genre", default=None, help="Restrict to a genre. Omit for genre-less."
    )
    parser.add_argument(
        "--popularity",
        choices=["mainstream", "underground", "hybrid"],
        default="hybrid",
    )
    parser.add_argument(
        "--history",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use listening history (default on). Disable with --no-history.",
    )
    parser.add_argument(
        "--refresh-history",
        action="store_true",
        help="Rebuild the cached taste profile instead of reusing it.",
    )
    parser.add_argument(
        "-i", "--interactive", action="store_true", help="Force the guided prompts."
    )
    args = parser.parse_args()

    # No arguments at all, or -i, opens the guided prompts.
    if args.interactive or len(sys.argv) == 1:
        if not sys.stdin.isatty():
            parser.error(
                "No terminal available for the guided prompts. Pass flags instead."
            )
        from echoseed.ui.playlist_wizard import run_wizard

        answers = run_wizard(validate_era=parse_era)
        if answers is None:
            print("Cancelled.")
            sys.exit(0)
        request = PlaylistRequest(**answers)
    else:
        request = PlaylistRequest(
            mood=args.mood,
            limit=args.length,
            seed_artists=args.artist,
            seed_songs=args.song,
            era=args.era,
            genre=args.genre,
            use_history=args.history,
            refresh_history=args.refresh_history,
            popularity=args.popularity,
        )

    auth = SpotifyAuthService()
    auth.authenticate()
    sp_client = auth.get_spotify_client()

    generator = PlaylistGenerator(sp_client, request)
    logger.info(
        "[Main] Matching clusters for %s: %s",
        request.mood,
        generator.get_clusters_for_mood(),
    )
    playlist = generator.generate_playlist()

    if playlist:
        url = (playlist.get("external_urls") or {}).get("spotify")
        print(f"\nDone. {url or 'Playlist created in your Spotify account.'}")
    else:
        print("\nNo tracks passed the filters. Try loosening era, genre or popularity.")
