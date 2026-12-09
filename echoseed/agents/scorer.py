import logging
import math

from echoseed.scorer.camelot import get_harmonic_score
from echoseed.state.schema import EchoSeedState

logger = logging.getLogger("echoseed.scorer_node")

# Pitch-shift thresholds (% change applied to the incoming track).
# Based on common DJ practice: ~2% is unnoticeable, ~5% is the comfortable
# window, ~8% is the default pitch range on Serato.
SEAMLESS_PCT = 2.0
COMFORT_PCT = 5.0
MAX_PCT = 8.0

HALF_DOUBLE_PENALTY = 0.9   # 10% off when a transition needs half/double time

# When an energy arc is active (state["arc"]), the pairwise energy term stops punishing small moves,
# because a build or a cool-down is made of them. Only the part of a jump beyond this is penalised.
ARC_ENERGY_DEADBAND = 0.10

# Starting weights. Tune them by ear. Tempo is also a hard gate: a pair outside the tempo
# window scores 0 no matter how well the key or energy match.
WEIGHTS = {
    "tempo": 0.30,
    "key": 0.25,
    "energy": 0.20,
    "danceability": 0.15,
    "acousticness": 0.10,
}


# ---------- tempo ----------

def pitch_shift_pct(outgoing_bpm: float, incoming_bpm: float) -> tuple[float, float]:
    """
    Smallest pitch change (%) needed to match the incoming track to the outgoing one.
    Tempos are compared modulo an octave: the ratio is folded by the nearest power of two,
    so 80 and 160 BPM (or 70 and 280) count as the same tempo. Returns (pct, multiplier).
    """
    if outgoing_bpm <= 0 or incoming_bpm <= 0:
        return float("inf"), 1.0

    mult = 2.0 ** round(math.log2(outgoing_bpm / incoming_bpm))
    effective = incoming_bpm * mult
    return abs(outgoing_bpm - effective) / effective * 100.0, mult


def transition_score(outgoing_bpm: float, incoming_bpm: float) -> float:
    """0..1 tempo score. 0 means the transition is outside the usable tempo window."""
    pct, mult = pitch_shift_pct(outgoing_bpm, incoming_bpm)

    if pct > MAX_PCT:
        return 0.0
    if pct <= SEAMLESS_PCT:
        score = 1.0
    elif pct <= COMFORT_PCT:
        # 1.0 -> 0.7 across the comfortable band
        score = 1.0 - 0.3 * (pct - SEAMLESS_PCT) / (COMFORT_PCT - SEAMLESS_PCT)
    else:
        # 0.7 -> 0.3 across the stretch band
        score = 0.7 - 0.4 * (pct - COMFORT_PCT) / (MAX_PCT - COMFORT_PCT)

    if mult != 1.0:
        score *= HALF_DOUBLE_PENALTY
    return round(score, 4)


# ---------- blended score ----------

def _has_key(key) -> bool:
    return bool(key) and key != "Unknown"


def _similarity(a, b, deadband: float = 0.0):
    """1.0 for identical values on a 0..1 scale, None when either side is missing.
    A difference up to `deadband` costs nothing; deadband=0 is the plain 1 - |a - b|."""
    if a is None or b is None:
        return None
    return max(0.0, 1.0 - max(0.0, abs(a - b) - deadband))


def blend_score(fa: dict, fb: dict, energy_deadband: float = 0.0) -> tuple[float, dict]:
    """
    Score for playing fb right after fa. Returns (score, per-feature breakdown).
    Features missing on either track are left out and the remaining weights are rescaled,
    so a track with no key is judged on tempo, energy and the rest instead of being penalised.
    """
    tempo = transition_score(fa["bpm"], fb["bpm"])
    if tempo <= 0:
        return 0.0, {"tempo": 0.0}

    parts = {
        "tempo": tempo,
        "key": get_harmonic_score(fa["key"], fb["key"]) if _has_key(fa.get("key")) and _has_key(fb.get("key")) else None,
        "energy": _similarity(fa.get("energy"), fb.get("energy"), energy_deadband),
        "danceability": _similarity(fa.get("danceability"), fb.get("danceability")),
        "acousticness": _similarity(fa.get("acousticness"), fb.get("acousticness")),
    }
    used = {name: v for name, v in parts.items() if v is not None}
    total_weight = sum(WEIGHTS[name] for name in used)
    total = sum(WEIGHTS[name] * v for name, v in used.items()) / total_weight
    return round(total, 4), {name: round(v, 3) for name, v in used.items()}


# ---------- node ----------

def scorer_node(state: EchoSeedState) -> dict:
    features = state.get("features", {})
    if len(features) < 2:
        logger.warning("Not enough analyzed tracks to score.")
        return {"score_matrix": {}, "sorted_results": []}

    db = ARC_ENERGY_DEADBAND if state.get("arc") else 0.0

    # score_matrix[a][b] = how good is a -> b (a plays first, b is pitched to match)
    score_matrix = {
        a: {b: blend_score(fa, fb, db)[0] for b, fb in features.items() if b != a}
        for a, fa in features.items()
    }

    seed_id = next(iter(features))
    seed = features[seed_id]
    sorted_results = []
    for tid, fv in features.items():
        if tid == seed_id:
            continue
        score, parts = blend_score(seed, fv, db)
        parts.update(
            seed_bpm=seed["bpm"],
            bpm=fv["bpm"],
            pitch_shift_pct=round(pitch_shift_pct(seed["bpm"], fv["bpm"])[0], 2),
        )
        sorted_results.append({"track_id": tid, "score": score, "breakdown": parts})
    sorted_results.sort(key=lambda r: r["score"], reverse=True)

    in_range = sum(1 for row in score_matrix.values() for s in row.values() if s > 0)
    total = sum(len(row) for row in score_matrix.values())
    logger.info(f"Seed {seed_id}; {in_range}/{total} transitions within the ±{MAX_PCT}% tempo window.")
    return {"score_matrix": score_matrix, "sorted_results": sorted_results}
