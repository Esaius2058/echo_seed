from typing import TypedDict, Any, List, Dict
from typing_extensions import NotRequired


class TrackMeta(TypedDict):
    name: str
    artist: str


class FeatureVector(TypedDict):
    track_id: str
    bpm: float


class EchoSeedState(TypedDict):
    playlist_id: str
    tracks: list[str]
    track_metadata: dict[str, dict]
    preview_urls: dict[str, str]
    features: dict[str, FeatureVector]
    transitions: list[dict]
    tempo_groups: list[list[str]]
