"""
Track features from free sources, with a local fallback.

  1. ReccoBeats catalog (free, no API key): tempo, energy, danceability, acousticness, valence,
     plus key/mode if the response includes them.
  2. ReccoBeats file upload (30 s clip, 5 MB max): the same features for tracks the catalog lacks.
  3. Local librosa analysis of the preview clip: precise BPM and musical key.

Energy, danceability and acousticness only ever come from ReccoBeats. A local proxy would sit on a
different scale and make track-to-track comparison meaningless, so those stay None instead.

Inspect what ReccoBeats actually returns for your tracks:
    python -m echoseed.tools.audio_features <spotify_track_id> [<spotify_track_id> ...]
"""

import asyncio
import gc
import json
import logging
import os
import re
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

import httpx
import librosa
import numpy as np

logger = logging.getLogger("echoseed.audio_features")

RECCO_BASE = "https://api.reccobeats.com/v1"
RECCO_BATCH = (
    20  # ids per catalog request; the docs state no maximum, so stay conservative
)
RECCO_RETRIES = 3  # extra attempts after a 429 or a network error
RECCO_MAX_UPLOAD = 5 * 1024 * 1024

SAMPLE_RATE = 22050
MIN_AUDIO_SECONDS = 5  # reject broken/truncated mp3 downloads (e.g. 684 samples)
MIN_AUDIO_BYTES = 8 * 1024  # < 8 KB is never a usable 30 s preview clip
_LIBROSA_SEM = threading.Semaphore(
    2
)  # cap concurrent CQT/HPSS runs so 100+ track playlists don't OOM

FEATURE_CACHE_FILE = Path.home() / ".mzooqa_features_cache.json"
FEATURE_CACHE_TTL = 30 * 24 * 3600  # seconds, for complete vectors
FEATURE_CACHE_PARTIAL_TTL = (
    6 * 3600
)  # incomplete vectors are retried after this long, not on every run

# Random noise already correlates with some key at ~0.5-0.7, so a weak match is worse than no key.
MIN_KEY_CONFIDENCE = 0.75

PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Tempos are folded by whole octaves into [MIX_BPM_LOW, 2 * MIX_BPM_LOW), here 70-140 BPM, because beat
# trackers (and catalogs) often report a slow track at double time. 80 and 160 BPM are the same pulse.
MIX_BPM_LOW = 70.0

# Circuit breaker for ReccoBeats upload endpoint when Cloudflare returns 530 / 5xx
_recco_upload_down = False


def normalize_tempo(bpm: float, low: float = MIX_BPM_LOW) -> float:
    """Fold a tempo into [low, 2*low) by halving or doubling: 158.9 -> 79.45, 62.4 -> 124.8."""
    if not bpm or bpm <= 0:
        return bpm
    while bpm >= 2 * low:
        bpm /= 2
    while bpm < low:
        bpm *= 2
    return bpm


# Krumhansl-Kessler key profiles, index 0 = tonic.
_KS_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
_KS_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)


# ── Key helpers ───────────────────────────────────────────────────────────────


def key_name(tonic: int, mode: int) -> str:
    """(0-11, 1=major / 0=minor) -> 'C# minor'. This is the format scorer/camelot.py expects."""
    return f"{PITCH_NAMES[tonic % 12]} {'major' if mode == 1 else 'minor'}"


def camelot_code(tonic: int, mode: int) -> str:
    """(0-11, mode) -> Camelot code such as '8B' (C major) or '8A' (A minor)."""
    major_tonic = (
        tonic if mode == 1 else (tonic + 3) % 12
    )  # a minor key shares its relative major's number
    hour = (7 + (major_tonic * 7) % 12) % 12 + 1  # each fifth up adds one hour
    return f"{hour}{'B' if mode == 1 else 'A'}"


# ── Local analysis (blocking; run in a thread) ────────────────────────────────


def precise_bpm(y: np.ndarray, sr: int, hop: int = 128) -> float:
    """Tempo on a 4x finer grid than librosa's default (hop 512)."""
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    return float(
        np.atleast_1d(librosa.feature.tempo(onset_envelope=env, sr=sr, hop_length=hop))[
            0
        ]
    )


def estimate_key(y: np.ndarray, sr: int) -> Optional[tuple[int, int, float]]:
    """(tonic, mode, correlation) by matching averaged chroma against Krumhansl-Schmuckler profiles."""
    y_h = librosa.effects.harmonic(y)  # drop drums, they smear the chroma
    tuning = librosa.estimate_tuning(y=y_h, sr=sr)
    chroma = librosa.feature.chroma_cqt(y=y_h, sr=sr, tuning=tuning).mean(axis=1)
    if (
        not np.isfinite(chroma).all() or np.ptp(chroma) < 1e-3
    ):  # silence or a flat spectrum has no key
        return None

    best_r, best_tonic, best_mode = -2.0, 0, 1
    for mode, profile in ((1, _KS_MAJOR), (0, _KS_MINOR)):
        for tonic in range(12):
            r = float(np.corrcoef(chroma, np.roll(profile, tonic))[0, 1])
            if r > best_r:
                best_r, best_tonic, best_mode = r, tonic, mode
    return best_tonic, best_mode, best_r


def analyze_audio_bytes(audio_bytes: bytes) -> dict:
    """Decode a preview clip and return {'bpm', 'key', 'mode', 'key_confidence'} (keys omitted on failure)."""
    if not audio_bytes or len(audio_bytes) < MIN_AUDIO_BYTES:
        logger.debug(
            "[audio_features] Preview clip too small (%d bytes), skipping.",
            len(audio_bytes or b""),
        )
        return {}

    with _LIBROSA_SEM:
        # A temp file decodes mp3 more reliably than BytesIO across librosa/soundfile versions.
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            f.write(audio_bytes)
            path = f.name
        try:
            y, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        except Exception as e:
            logger.warning("[audio_features] Could not decode audio bytes: %s", e)
            return {}
        finally:
            try:
                os.remove(path)
            except OSError:
                pass

        if y is None or len(y) < sr * MIN_AUDIO_SECONDS:
            logger.debug(
                "[audio_features] Decoded signal too short (%d samples), skipping.",
                len(y) if y is not None else 0,
            )
            return {}

        out: dict = {}
        try:
            bpm = precise_bpm(y, sr)
            if bpm > 0:
                out["bpm"] = round(bpm, 2)
            key = estimate_key(y, sr)
            if key and key[2] >= MIN_KEY_CONFIDENCE:
                out["key"], out["mode"], out["key_confidence"] = (
                    key[0],
                    key[1],
                    round(key[2], 3),
                )
        finally:
            del y
            gc.collect()
        return out


# ── ReccoBeats ────────────────────────────────────────────────────────────────

_SPOTIFY_ID = re.compile(r"track/([A-Za-z0-9]{22})")


def _recco_spotify_id(item) -> Optional[str]:
    """ReccoBeats items carry their own UUID, so recover the Spotify id from the href."""
    if not isinstance(item, dict):
        return None
    m = _SPOTIFY_ID.search(item.get("href") or "")
    return m.group(1) if m else None


def _features_from_recco(item) -> dict:
    """Keep only valid numeric fields; key/mode only when both are valid."""
    out: dict = {}
    if not isinstance(item, dict):
        return out
    for name in ("tempo", "energy", "danceability", "acousticness", "valence"):
        v = item.get(name)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[name] = float(v)
    if out.get("tempo", 1.0) <= 0:
        del out["tempo"]
    key, mode = item.get("key"), item.get("mode")
    if (
        isinstance(key, int) and 0 <= key <= 11 and mode in (0, 1)
    ):  # -1 means no key was detected
        out["key"], out["mode"] = key, int(mode)
    return out


def _retry_after(resp: httpx.Response, attempt: int) -> float:
    try:
        return min(float(resp.headers["Retry-After"]), 30.0)
    except (KeyError, ValueError):
        return float(min(2**attempt, 8))


async def _recco_request(
    client: httpx.AsyncClient, method: str, url: str, **kwargs
) -> Optional[httpx.Response]:
    """One request with retries on 429 (honouring Retry-After) and network errors."""
    for attempt in range(RECCO_RETRIES + 1):
        try:
            resp = await client.request(method, url, **kwargs)
        except httpx.HTTPError as e:
            logger.warning("[ReccoBeats] %s failed: %s", method, e)
            await asyncio.sleep(min(2**attempt, 8))
            continue
        if resp.status_code == 429:
            await asyncio.sleep(_retry_after(resp, attempt))
            continue
        return resp
    return None


async def fetch_recco_features(
    client: httpx.AsyncClient, spotify_ids: list[str]
) -> dict[str, dict]:
    """Catalog lookup by Spotify id. Returns {spotify_id: features} for the tracks it knows."""
    found: dict[str, dict] = {}
    for i in range(0, len(spotify_ids), RECCO_BATCH):
        batch = spotify_ids[i : i + RECCO_BATCH]
        # Built by hand so the commas stay literal; Spotify ids are plain base-62.
        resp = await _recco_request(
            client, "GET", f"{RECCO_BASE}/audio-features?ids={','.join(batch)}"
        )
        if resp is None or resp.status_code != 200:
            logger.warning(
                "[ReccoBeats] catalog batch of %d failed (status %s)",
                len(batch),
                getattr(resp, "status_code", "no response"),
            )
            continue
        try:
            payload = resp.json()
        except ValueError:
            logger.warning("[ReccoBeats] catalog response was not JSON")
            continue

        items = (payload.get("content") if isinstance(payload, dict) else payload) or []
        matched = 0
        for item in items:
            sid, feats = _recco_spotify_id(item), _features_from_recco(item)
            if sid in batch and feats:
                found[sid] = feats
                matched += 1
        if items and matched == 0:
            logger.warning(
                "[ReccoBeats] %d items came back but none could be matched to a Spotify id. "
                "Run `python -m echoseed.tools.audio_features <id>` and check the response shape.",
                len(items),
            )
    return found


async def extract_recco_from_audio(
    client: httpx.AsyncClient, audio_bytes: bytes
) -> dict:
    """Upload a clip (30 s, 5 MB max) and get its features. The docs list no key or mode here."""
    global _recco_upload_down
    if _recco_upload_down or not audio_bytes or len(audio_bytes) > RECCO_MAX_UPLOAD:
        return {}
    resp = await _recco_request(
        client,
        "POST",
        f"{RECCO_BASE}/analysis/audio-features",
        files={"audioFile": ("preview.mp3", audio_bytes, "audio/mpeg")},
    )
    if resp is None or resp.status_code != 200:
        status = getattr(resp, "status_code", "no response")
        if isinstance(status, int) and status >= 500:
            _recco_upload_down = True
            logger.warning(
                "[ReccoBeats] upload endpoint returned %s; disabling uploads for this run.",
                status,
            )
        else:
            logger.warning("[ReccoBeats] upload analysis failed (status %s)", status)
        return {}
    try:
        return _features_from_recco(resp.json())
    except ValueError:
        return {}


# ── Merge + cache ─────────────────────────────────────────────────────────────


def build_feature_vector(
    track_id: str,
    catalog: Optional[dict] = None,
    upload: Optional[dict] = None,
    local: Optional[dict] = None,
) -> Optional[dict]:
    """
    Precedence:
      bpm                              catalog > local preview > upload
      key / mode                       catalog > local preview
      energy, danceability, acousticness, valence    catalog > upload (never a local proxy)
    Returns None when no BPM could be found, because tracks without a tempo cannot be sequenced.
    """
    catalog, upload, local = catalog or {}, upload or {}, local or {}
    sources: dict[str, str] = {}

    bpm = None
    for name, src, field in (
        ("catalog", catalog, "tempo"),
        ("local", local, "bpm"),
        ("upload", upload, "tempo"),
    ):
        if src.get(field):
            bpm, sources["bpm"] = src[field], name
            break
    if not bpm:
        return None

    key = mode = None
    for name, src in (("catalog", catalog), ("local", local)):
        if "key" in src and "mode" in src:
            key, mode, sources["key"] = src["key"], src["mode"], name
            break

    fv: dict = {
        "track_id": track_id,
        "bpm": round(float(bpm), 2),
        "key": key_name(key, mode) if key is not None else "Unknown",
        "camelot": camelot_code(key, mode) if key is not None else None,
    }
    for field in ("energy", "danceability", "acousticness", "valence"):
        value, source = None, None
        for name, src in (("catalog", catalog), ("upload", upload)):
            if field in src:
                value, source = src[field], name
                break
        fv[field] = value
        if source:
            sources[field] = source
    fv["sources"] = sources
    return fv


def is_complete(fv: dict) -> bool:
    return bool(
        fv.get("bpm")
        and fv.get("key") not in (None, "Unknown")
        and all(
            fv.get(f) is not None for f in ("energy", "danceability", "acousticness")
        )
    )


def load_cached_features(track_ids: list[str]) -> dict[str, dict]:
    try:
        data = json.loads(FEATURE_CACHE_FILE.read_text())
    except (OSError, ValueError):
        return {}
    now = time.time()
    out = {}
    for tid in track_ids:
        entry = data.get(tid)
        if isinstance(entry, dict) and isinstance(entry.get("features"), dict):
            ttl = (
                FEATURE_CACHE_TTL
                if is_complete(entry["features"])
                else FEATURE_CACHE_PARTIAL_TTL
            )
            if now - entry.get("ts", 0) < ttl:
                out[tid] = entry["features"]
    return out


def save_cached_features(features: dict[str, dict]) -> None:
    if not features:
        return
    try:
        data = json.loads(FEATURE_CACHE_FILE.read_text())
    except FileNotFoundError:
        data = {}
    except (OSError, ValueError):
        try:  # corrupt: keep it for inspection instead of silently overwriting
            FEATURE_CACHE_FILE.replace(FEATURE_CACHE_FILE.with_suffix(".corrupt"))
        except OSError:
            pass
        data = {}
    now = time.time()
    for tid, fv in features.items():
        data[tid] = {"ts": now, "features": fv}
    tmp = FEATURE_CACHE_FILE.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(data))
        tmp.replace(
            FEATURE_CACHE_FILE
        )  # atomic: a kill can't leave a half-written cache
    except OSError as e:
        logger.warning("[audio_features] Could not write feature cache: %s", e)


# ── Diagnostic ────────────────────────────────────────────────────────────────


async def _diagnose(ids: list[str]) -> None:
    async with httpx.AsyncClient(timeout=30.0) as client:
        url = f"{RECCO_BASE}/audio-features?ids={','.join(ids)}"
        resp = await _recco_request(client, "GET", url)
        if resp is None:
            print("No response (network error or repeated 429).")
            return
        print(f"GET {url}\nstatus: {resp.status_code}\n{resp.text[:3000]}\n")
        if resp.status_code == 200:
            found = await fetch_recco_features(client, ids)
            for sid in ids:
                feats = found.get(sid)
                print(f"{sid}: {feats if feats else 'no usable features'}")
                if feats and "key" not in feats:
                    print(
                        "   no key/mode in the response, so keys will come from local analysis"
                    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(
            "usage: python -m echoseed.tools.audio_features <spotify_track_id> [...]"
        )
    asyncio.run(_diagnose(sys.argv[1:]))
