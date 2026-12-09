import asyncio
import logging

import httpx

from echoseed.state.schema import EchoSeedState
from echoseed.tools import audio_features as af

logger = logging.getLogger("audio_analyzer")

MAX_CONCURRENT = 5     # preview downloads and local analysis per batch
TIMEOUT = 30.0         # uploads to ReccoBeats can be slower than a plain GET

_ANALYSIS_FIELDS = ("energy", "danceability", "acousticness")


def _make_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=TIMEOUT, follow_redirects=True)


async def _process_track(
    track_id: str,
    preview_url: str | None,
    catalog: dict | None,
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
) -> tuple[str, dict | None]:
    async with semaphore:
        audio = None
        if preview_url:
            try:
                resp = await client.get(preview_url)
                resp.raise_for_status()
                audio = resp.content
            except Exception as e:
                logger.warning(f"Preview download failed for {track_id}: {e}")

        # Local analysis: precise BPM and key. librosa blocks, so it runs on a thread.
        local: dict = {}
        if audio:
            try:
                local = await asyncio.to_thread(af.analyze_audio_bytes, audio)
            except Exception as e:
                logger.warning(f"Local analysis failed for {track_id}: {e}")

        # The catalog missed this track (or lacks fields): ask ReccoBeats to analyse the clip itself,
        # so energy/danceability/acousticness stay on one scale across the playlist.
        upload: dict = {}
        if audio and not all(f in (catalog or {}) for f in _ANALYSIS_FIELDS):
            upload = await af.extract_recco_from_audio(client, audio)

        fv = af.build_feature_vector(track_id, catalog, upload, local)
        if fv is None:
            logger.warning(f"No tempo found for {track_id}, skipping.")
        return track_id, fv


async def analyzer_node(state: EchoSeedState) -> dict:
    tracks = list(dict.fromkeys(state["tracks"]))
    preview_urls = state.get("preview_urls", {})

    features = af.load_cached_features(tracks)
    todo = [t for t in tracks if t not in features]
    logger.info("Analyzing %d tracks (%d from cache, %d to fetch)", len(tracks), len(features), len(todo))

    if todo:
        semaphore = asyncio.Semaphore(MAX_CONCURRENT)
        fresh: dict = {}
        async with _make_client() as client:
            catalog = await af.fetch_recco_features(client, todo)
            tasks = [
                asyncio.ensure_future(_process_track(t, preview_urls.get(t), catalog.get(t), client, semaphore))
                for t in todo
            ]
            try:
                for done, finished in enumerate(asyncio.as_completed(tasks), 1):
                    tid, fv = await finished
                    if fv:
                        fresh[tid] = fv
                        # Saved as each track finishes, so a run that is killed or interrupted keeps its
                        # progress and the next run only analyses what is left.
                        af.save_cached_features({tid: fv})
                    logger.info("Analyzed %d/%d tracks", done, len(todo))
            finally:
                for task in tasks:
                    task.cancel()        # stop outstanding work if the run is interrupted
        features.update(fresh)

        logger.info(
            "Catalog hits: %d/%d. Without a key: %d. Without energy/danceability/acousticness: %d.",
            len(catalog), len(todo),
            sum(1 for fv in fresh.values() if fv["key"] == "Unknown"),
            sum(1 for fv in fresh.values() if any(fv.get(f) is None for f in _ANALYSIS_FIELDS)),
        )

    # Fold tempos into the mixing window AFTER caching, so the cache keeps the raw reading and the
    # window can be changed without re-analysing anything. The raw value stays on the vector.
    ordered = {}
    for t in tracks:
        if t in features:
            fv = dict(features[t])
            fv["bpm_raw"] = fv["bpm"]
            fv["bpm"] = round(af.normalize_tempo(fv["bpm"]), 2)
            ordered[t] = fv
    folded = sum(1 for fv in ordered.values() if abs(fv["bpm"] - fv["bpm_raw"]) > 0.01)
    logger.info(f"Analysis complete. {len(ordered)}/{len(tracks)} tracks usable; {folded} tempo(s) folded into {af.MIX_BPM_LOW:g}-{2 * af.MIX_BPM_LOW:g} BPM.")
    return {"features": ordered}
