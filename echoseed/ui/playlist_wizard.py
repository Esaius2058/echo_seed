"""Interactive prompt flow for Mzooqa playlist generation.

Returns a plain dict whose keys match PlaylistRequest, so this module never
imports the generator (avoids a double import when the generator is run with -m).
"""

from typing import Callable, Optional

import questionary
from questionary import Choice

MAX_TRACKS = 50  # the generator's retry rounds cannot reliably fill more than this

ERAS = ["1960s", "1970s", "1980s", "1990s", "2000s", "2010s", "2020s"]
GENRES = [
    "Pop",
    "Rock",
    "Hip-hop",
    "R&B",
    "Electronic",
    "Jazz",
    "Classical",
    "Country",
    "Reggae",
    "Afrobeats",
    "Amapiano",
]
CUSTOM = "__custom__"
OTHER = "__other__"

FEATURES = [
    Choice("Benchmark artists  - sound like specific artists", value="artists"),
    Choice("Benchmark songs    - sound like specific songs", value="songs"),
    Choice("Era                - limit to a time period (off = any era)", value="era"),
    Choice(
        "Genre              - stay inside one genre (off = genre-less)", value="genre"
    ),
    Choice(
        "Popularity         - mainstream or underground (off = hybrid)",
        value="popularity",
    ),
    Choice("Listening history  - use my Spotify taste", value="history", checked=True),
]

POPULARITY_CHOICES = [
    Choice("Mainstream   - well-known hits and staples", value="mainstream"),
    Choice("Underground  - deep cuts and smaller artists", value="underground"),
    Choice("Hybrid       - a mix of both", value="hybrid"),
]


class WizardCancelled(Exception):
    pass


def _ask(question):
    """Ctrl+C makes questionary return None; turn that into an exception."""
    answer = question.ask()
    if answer is None:
        raise WizardCancelled()
    return answer


def _validate_count(value: str):
    value = value.strip()
    if value.isdigit() and 1 <= int(value) <= MAX_TRACKS:
        return True
    return f"Enter a number from 1 to {MAX_TRACKS}"


def _validate_song(value: str):
    if not value.strip() or " - " in value:  # blank finishes the list
        return True
    return "Use the format: Title - Artist"


def _era_validator(validate_era: Optional[Callable[[str], object]]):
    def check(value: str):
        if not value.strip():
            return "Enter a range like 1995-2005 or a decade like 90s"
        if validate_era is None:
            return True
        try:
            validate_era(value)
        except ValueError as e:
            return str(e)
        return True

    return check


def _collect_list(label: str, validate=None) -> list[str]:
    """Asks repeatedly until the user submits a blank line."""
    items: list[str] = []
    while True:
        value = _ask(
            questionary.text(
                f"{label} #{len(items) + 1} (leave blank to finish)", validate=validate
            )
        ).strip()
        if not value:
            return items
        items.append(value)


def _collect_answers(validate_era: Optional[Callable[[str], object]]) -> dict:
    mood = (
        _ask(questionary.text("What mood or theme? (leave blank to skip)")).strip()
        or None
    )

    limit = int(
        _ask(
            questionary.text(
                "How many tracks?",
                default="25",
                validate=_validate_count,
            )
        ).strip()
    )

    chosen = set(
        _ask(
            questionary.checkbox(
                "Which features should shape this playlist?",
                choices=FEATURES,
                instruction="(space to toggle, enter to confirm)",
            )
        )
    )

    seed_artists: list[str] = []
    if "artists" in chosen:
        seed_artists = _collect_list("Benchmark artist")

    seed_songs: list[str] = []
    if "songs" in chosen:
        seed_songs = _collect_list(
            "Benchmark song (Title - Artist)", validate=_validate_song
        )

    era: Optional[str] = None
    if "era" in chosen:
        era = _ask(
            questionary.select(
                "Which era?", choices=ERAS + [Choice("Custom range", value=CUSTOM)]
            )
        )
        if era == CUSTOM:
            era = _ask(
                questionary.text(
                    "Enter a range (1995-2005) or decade (90s):",
                    validate=_era_validator(validate_era),
                )
            ).strip()

    genre: Optional[str] = None
    if "genre" in chosen:
        genre = _ask(
            questionary.select(
                "Which genre?",
                choices=GENRES + [Choice("Other (type your own)", value=OTHER)],
            )
        )
        if genre == OTHER:
            genre = _ask(
                questionary.text(
                    "Genre:",
                    validate=lambda v: bool(v.strip()) or "Enter a genre",
                )
            ).strip()

    popularity = "hybrid"
    if "popularity" in chosen:
        popularity = _ask(
            questionary.select(
                "How well-known should the songs be?", choices=POPULARITY_CHOICES
            )
        )

    return {
        "mood": mood,
        "limit": limit,
        "seed_artists": seed_artists,
        "seed_songs": seed_songs,
        "era": era,
        "genre": genre,
        "use_history": "history" in chosen,
        "popularity": popularity,
    }


def _print_summary(a: dict) -> None:
    print("\nPlaylist setup")
    print(f"  Mood:               {a['mood'] or 'none'}")
    print(f"  Tracks:             {a['limit']}")
    print(f"  Benchmark artists:  {', '.join(a['seed_artists']) or 'none'}")
    print(f"  Benchmark songs:    {'; '.join(a['seed_songs']) or 'none'}")
    print(f"  Era:                {a['era'] or 'any'}")
    print(f"  Genre:              {a['genre'] or 'genre-less'}")
    print(f"  Popularity:         {a['popularity']}")
    print(f"  Listening history:  {'on' if a['use_history'] else 'off'}\n")
    if not (a["mood"] or a["seed_artists"] or a["seed_songs"] or a["use_history"]):
        print(
            "Note: nothing is steering the vibe, so you will get a varied set shaped only by the filters above.\n"
        )


def run_wizard(
    validate_era: Optional[Callable[[str], object]] = None,
) -> Optional[dict]:
    """Runs the prompts. Returns PlaylistRequest kwargs, or None if cancelled."""
    print("\nMzooqa playlist builder. Press Ctrl+C at any prompt to cancel.\n")
    try:
        while True:
            answers = _collect_answers(validate_era)
            _print_summary(answers)
            action = _ask(
                questionary.select(
                    "Ready?",
                    choices=[
                        Choice("Generate playlist", value="go"),
                        Choice("Start over", value="redo"),
                        Choice("Cancel", value="cancel"),
                    ],
                )
            )
            if action == "go":
                return answers
            if action == "cancel":
                return None
    except WizardCancelled:
        return None
