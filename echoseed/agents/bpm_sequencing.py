"""
Runs fetch -> analyze -> score -> sequence on a list of tracks and returns the BPM-sequenced order.
Used by SpotifyPlaylistService.reorder_playlist_by_bpm and the playlist generator.
"""
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

# These four lines must match the files that define each node. If one raises ImportError, run:
#   grep -rnE "def (fetcher|analyzer|scorer|sequencer)_node" echoseed/
# and change the module path to the file it shows.
from echoseed.agents.fetcher import fetcher_node
from echoseed.agents.analyzer import analyzer_node
from echoseed.agents.scorer import scorer_node
from echoseed.agents.sequencer import sequencer_node

logger = logging.getLogger("echoseed.bpm_sequencing")


async def _run_pipeline(state: dict) -> dict:
    state.update(await fetcher_node(state))
    state.update(await analyzer_node(state))
    state.update(scorer_node(state))
    state.update(sequencer_node(state))
    return state


def _run(coro):
    """asyncio.run, but safe to call from code that is already inside an event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def sequence_tracks(tracks: list[dict], arc: dict | None = None) -> dict:
    """
    tracks: [{"id": str, "name": str, "artist": str, "preview_url": str | None}, ...]
    arc:    optional energy arc, e.g. {"weight": 0.5}. None keeps the plain pairwise ordering.

    Returns:
      ordered_ids  - every input id, BPM-sequenced; tracks that could not be analyzed go last
      bpms         - {id: bpm} for tracks that were analyzed
      transitions  - sequencer transition dicts (status ok / stretch / cut)
      unanalyzed   - ids with no BPM (no preview found, download or analysis failed)
      features     - {id: feature vector}: bpm, bpm_raw, key, camelot, energy, danceability, acousticness...
    """
    ids = list(dict.fromkeys(t["id"] for t in tracks))   # de-dupe, keep order
    state = {
        "tracks": ids,
        "track_metadata": {t["id"]: {"name": t["name"], "artist": t["artist"]} for t in tracks},
        "preview_urls": {t["id"]: t["preview_url"] for t in tracks if t.get("preview_url")},
    }
    if arc:
        state["arc"] = arc
    state = _run(_run_pipeline(state))

    features = state.get("features", {})
    ordered = [t for t in state.get("ordered_tracks", []) if t in features]
    if not ordered:                      # sequencer returns [] when fewer than 2 tracks have a BPM
        ordered = list(features)
    unanalyzed = [t for t in ids if t not in features]

    logger.info("BPM sequencing: %d analyzed, %d without BPM", len(features), len(unanalyzed))
    return {
        "ordered_ids": ordered + unanalyzed,
        "bpms": {t: fv["bpm"] for t, fv in features.items()},
        "transitions": state.get("transitions", []),
        "unanalyzed": unanalyzed,
        "features": features,
    }
