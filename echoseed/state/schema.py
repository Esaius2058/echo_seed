from typing import TypedDict, Any, List, Dict
from typing_extensions import NotRequired


class TrackMeta(TypedDict):
    name: str
    artist: str


class FeatureVector(TypedDict):
    track_id: str
    intro_bpm: float
    outro_bpm: float
    intro_energy: float
    outro_energy: float
    intro_brightness: float
    outro_brightness: float
    intro_danceability: float
    outro_danceability: float
    intro_embed: list[float]
    outro_embed: list[float]


class EchoSeedState(TypedDict):
    playlist_id:    str
    tracks:         list[str]
    track_metadata: dict[str, dict]
    preview_urls:   dict[str, str]
    features:       dict[str, FeatureVector]
