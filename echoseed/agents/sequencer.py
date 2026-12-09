import logging
import math
from echoseed.agents.scorer import COMFORT_PCT, pitch_shift_pct
from echoseed.state.schema import EchoSeedState

logger = logging.getLogger("echoseed.sequencer")

# The score matrix gives every out-of-window pair 0, which hides how bad a cut is.
# While ordering, a cut costs CUT_BASE plus its BPM gap instead. The optimizer then
# avoids cuts first, and makes the unavoidable ones as small as possible.
CUT_BASE = 0.5

# A greedy path is built from every start track. Only the best few get refined.
REFINE_TOP_N = 6

# Up to this many tracks the best order is computed exactly (about 0.3 s at 15 tracks, and the
# time doubles with every extra track). Above it the greedy + 2-opt search is used, which finds
# the optimum most of the time but cannot promise it.
EXACT_MAX = 15


def _bpm(features: dict, track_id: str) -> float:
    return features.get(track_id, {}).get("bpm", 0.0)


def _ordering_matrix(score_matrix: dict, features: dict) -> dict:
    """Score matrix with each cut (score 0) replaced by a negative cost that grows with the BPM gap."""
    soft: dict = {}
    for a, row in score_matrix.items():
        soft[a] = {}
        for b, s in row.items():
            if s > 0:
                soft[a][b] = s
            else:
                gap = pitch_shift_pct(_bpm(features, a), _bpm(features, b))[0]
                soft[a][b] = -(CUT_BASE + min(gap, 100.0) / 100.0)
    return soft


# ---------- energy arc (optional) ----------
# A pairwise score cannot say WHERE in the set a track belongs. An arc adds that: a target energy
# curve over the set, plus a penalty for each track's squared distance from the curve at its position.
# Enabled by state["arc"], e.g. {"weight": 0.5, "curve": [(0.0, 0.45), (0.7, 0.85), (1.0, 0.55)]}.
# Curve points are (position 0..1 through the set, target energy 0..1).
DEFAULT_ARC_WEIGHT = 0.5
DEFAULT_ARC_CURVE = [(0.0, 0.45), (0.7, 0.85), (1.0, 0.55)]   # warm-up, build, peak at 70%, cool-down


def _arc_target(curve: list, pos: float) -> float:
    pts = sorted(curve)
    if pos <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if pos <= x1:
            return y1 if x1 <= x0 else y0 + (y1 - y0) * (pos - x0) / (x1 - x0)
    return pts[-1][1]


def _arc_table(nodes: list[str], features: dict, arc: dict) -> dict:
    """{track_id: [cost of this track at position 0, 1, ...]}. Tracks with no energy cost nothing anywhere."""
    n = len(nodes)
    weight = arc.get("weight", DEFAULT_ARC_WEIGHT)
    curve = arc.get("curve") or DEFAULT_ARC_CURVE
    targets = [_arc_target(curve, i / max(n - 1, 1)) for i in range(n)]
    table = {}
    for t in nodes:
        e = features.get(t, {}).get("energy")
        table[t] = [weight * (e - tg) ** 2 for tg in targets] if isinstance(e, (int, float)) else [0.0] * n
    return table


def arc_fit(order: list[str], features: dict, arc: dict) -> float | None:
    """How far the order's energy sits from the target curve: root-mean-square miss on the 0..1 energy
    scale (0 = perfect). Only analyzed tracks count, at the positions the sequencer gave them."""
    nodes = [t for t in order if t in features]
    n = len(nodes)
    if n < 2:
        return None
    curve = arc.get("curve") or DEFAULT_ARC_CURVE
    misses = [
        (features[t]["energy"] - _arc_target(curve, i / (n - 1))) ** 2
        for i, t in enumerate(nodes)
        if isinstance(features[t].get("energy"), (int, float))
    ]
    return math.sqrt(sum(misses) / len(misses)) if misses else None


def energy_profile(order: list[str], features: dict, bins: int = 10) -> list:
    """Average energy in each tenth of the order (None where a tenth has no energy values)."""
    nodes = [t for t in order if t in features]
    n = len(nodes)
    out = []
    for k in range(bins):
        vals = [
            features[t]["energy"] for t in nodes[k * n // bins:(k + 1) * n // bins]
            if isinstance(features[t].get("energy"), (int, float))
        ]
        out.append(sum(vals) / len(vals) if vals else None)
    return out


def arc_target_profile(arc: dict, bins: int = 10) -> list:
    curve = arc.get("curve") or DEFAULT_ARC_CURVE
    return [_arc_target(curve, (k + 0.5) / bins) for k in range(bins)]


# ---------- path ordering ----------

def _path_score(order: list[str], m: dict, pc: dict | None = None) -> float:
    score = sum(m[a][b] for a, b in zip(order, order[1:]))
    if pc:
        score -= sum(pc[t][i] for i, t in enumerate(order))
    return score


def _greedy_path(nodes: list[str], m: dict, start: str, pc: dict | None = None) -> list[str]:
    order = [start]
    remaining = set(nodes) - {start}
    while remaining:
        last = order[-1]
        pos = len(order)
        # sorted() keeps tie-breaking deterministic
        nxt = max(sorted(remaining), key=lambda n: m[last][n] - (pc[n][pos] if pc else 0.0))
        order.append(nxt)
        remaining.remove(nxt)
    return order


def _two_opt(order: list[str], m: dict, pc: dict | None = None) -> list[str]:
    """Reverse segments while it improves the total path score."""
    best, best_score = order, _path_score(order, m, pc)
    improved = True
    while improved:
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i : j + 1][::-1] + best[j + 1 :]
                s = _path_score(cand, m, pc)
                if s > best_score + 1e-9:
                    best, best_score, improved = cand, s, True
    return best


def _or_opt(order: list[str], m: dict, pc: dict) -> list[str]:
    """Move single tracks to better positions. Only used with an arc: reversing a segment (2-opt) flips
    its direction, which an arc cares about, whereas moving one track fixes its position directly."""
    best, best_score = order, _path_score(order, m, pc)
    improved = True
    while improved:
        improved = False
        for i in range(len(best)):
            rest = best[:i] + best[i + 1 :]
            for j in range(len(best)):
                if j == i:
                    continue
                cand = rest[:j] + [best[i]] + rest[j:]
                s = _path_score(cand, m, pc)
                if s > best_score + 1e-9:
                    best, best_score, improved = cand, s, True
                    break
    return best


def _exact_path(nodes: list[str], m: dict, pc: dict | None = None) -> list[str]:
    """Highest-scoring order of all nodes (open path, any start and end), by dynamic programming over subsets."""
    nodes = sorted(nodes)   # a fixed node order keeps ties deterministic
    n = len(nodes)
    w = [[(m[a][b] if a != b else 0.0) for b in nodes] for a in nodes]
    neg = float("-inf")
    size = 1 << n
    dp = [[neg] * n for _ in range(size)]
    parent = [[-1] * n for _ in range(size)]
    cost = [pc[t] for t in nodes] if pc else None   # cost[k][p]: track k at position p
    for i in range(n):
        dp[1 << i][i] = -(cost[i][0] if cost else 0.0)

    for mask in range(size):
        row = dp[mask]
        pos = bin(mask).count("1")                  # the track added next lands at this position
        for j in range(n):
            cur = row[j]
            if cur == neg:
                continue
            wj = w[j]
            for k in range(n):
                if mask >> k & 1:
                    continue
                nxt, val = mask | (1 << k), cur + wj[k] - (cost[k][pos] if cost else 0.0)
                if val > dp[nxt][k]:
                    dp[nxt][k], parent[nxt][k] = val, j

    full = size - 1
    j = max(range(n), key=lambda x: dp[full][x])
    order, mask = [], full
    while j != -1:
        order.append(nodes[j])
        prev = parent[mask][j]
        mask ^= 1 << j
        j = prev
    return order[::-1]


def _best_path(nodes: list[str], m: dict, pc: dict | None = None) -> list[str]:
    if len(nodes) == 1:
        return list(nodes)
    if len(nodes) <= EXACT_MAX:
        return _exact_path(nodes, m, pc)

    candidates = []
    for start in sorted(nodes):
        order = _greedy_path(nodes, m, start, pc)
        candidates.append((_path_score(order, m, pc), order))
    candidates.sort(key=lambda c: c[0], reverse=True)

    best_order, best_score = None, float("-inf")
    for _, order in candidates[:REFINE_TOP_N]:
        order = _two_opt(order, m, pc)
        if pc:
            order = _two_opt(_or_opt(order, m, pc), m, pc)
        score = _path_score(order, m, pc)
        if score > best_score:
            best_order, best_score = order, score
    return best_order


# ---------- node ----------

def sequencer_node(state: EchoSeedState) -> dict:
    m = state.get("score_matrix", {})
    features = state.get("features", {})

    if len(m) < 2:
        logger.warning("Not enough tracks to sequence, returning as-is.")
        return {"ordered_tracks": list(m.keys()), "transitions": [], "tempo_groups": [list(m.keys())]}

    arc = state.get("arc")
    pc = _arc_table(list(m), features, arc) if arc else None
    ordered = _best_path(list(m), _ordering_matrix(m, features), pc)

    transitions = []
    groups: list[list[str]] = [[ordered[0]]]   # runs of tracks with no cut between them
    for a, b in zip(ordered, ordered[1:]):
        score = m[a][b]
        gap = pitch_shift_pct(_bpm(features, a), _bpm(features, b))[0]
        # Status describes the tempo move only. The score also folds in key, energy and the rest.
        if score <= 0:
            status = "cut"        # outside the tempo window: needs a cut / echo-out / drop swap
        elif gap > COMFORT_PCT:
            status = "stretch"    # within ~5-8%, audible pitch shift
        else:
            status = "ok"
        transitions.append({
            "from": a,
            "to": b,
            "score": score,
            "from_bpm": features.get(a, {}).get("bpm"),
            "to_bpm": features.get(b, {}).get("bpm"),
            "from_key": features.get(a, {}).get("camelot"),
            "to_key": features.get(b, {}).get("camelot"),
            "shift_pct": round(gap, 1) if gap != float("inf") else None,
            "status": status,
        })
        if status == "cut":
            groups.append([b])
        else:
            groups[-1].append(b)
        if status != "ok":
            logger.warning(f"{a} -> {b}: {status} (score {score:.2f}, shift {transitions[-1]['shift_pct']}%)")

    cuts = [t for t in transitions if t["status"] == "cut"]
    method = "exact optimum" if len(ordered) <= EXACT_MAX else "heuristic search"
    logger.info(
        f"Sequenced {len(ordered)} tracks ({method}); {len(cuts)} unavoidable cut(s), "
        f"total gap {sum(t['shift_pct'] or 0 for t in cuts):.1f}%."
    )
    return {
        "ordered_tracks": ordered,
        "transitions": transitions,
        "tempo_groups": groups,
    }
