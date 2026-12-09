"""
Is this the best possible order? Compares a playlist's order with the exact optimum.

The sequencer's search for long playlists is a heuristic (greedy paths from every start, then
2-opt on the best few), so it usually lands on or near the best order but cannot promise it.
Up to 15 tracks the true optimum is computed by exhaustive search. Above that an integer solver
(Google OR-tools CP-SAT, `pip install ortools`, free) finds the best order it can within a time
limit and reports either "proven optimal" or an upper bound no order can beat. Both use the same
scores and cut costs as the sequencer.

    python3 -m echoseed.tools.check_optimality "My Playlist" [--time SECONDS]
        the playlist's current order in Spotify (BPM and features come from the local cache,
        so run --bpm-sort once first)

    python3 -m echoseed.tools.check_optimality ~/.mzooqa_playlist_plans/<playlist_id>.json
        a saved --bpm-sort dry run (the plan is deleted after --apply, so use the name form then)
"""
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

MAX_EXACT = 15       # exhaustive search: about 0.3 s at 15 tracks, and every extra track doubles it
CPSAT_TIME_LIMIT = 60.0    # seconds the solver may spend on playlists longer than MAX_EXACT
CPSAT_SCALE = 10_000       # the solver needs whole numbers, so scores are rounded to 4 decimals


def exact_best_path(nodes: List[str], m: dict):
    """
    Highest-scoring order of all `nodes` (an open path, any start and end), by dynamic programming
    over subsets (Held-Karp). m[a][b] is the score of playing b right after a, and may be asymmetric.
    Returns (score, order).
    """
    n = len(nodes)
    if n > MAX_EXACT:
        raise ValueError(f"{n} tracks is too many for an exact search (limit {MAX_EXACT}).")
    if n == 1:
        return 0.0, list(nodes)

    w = [[(m[a][b] if a != b else 0.0) for b in nodes] for a in nodes]
    NEG = float("-inf")
    size = 1 << n
    dp = [[NEG] * n for _ in range(size)]
    parent = [[-1] * n for _ in range(size)]
    for i in range(n):
        dp[1 << i][i] = 0.0

    for mask in range(size):
        row = dp[mask]
        for j in range(n):
            cur = row[j]
            if cur == NEG:
                continue
            wj = w[j]
            for k in range(n):
                if mask >> k & 1:
                    continue
                nxt = mask | (1 << k)
                val = cur + wj[k]
                if val > dp[nxt][k]:
                    dp[nxt][k] = val
                    parent[nxt][k] = j

    full = size - 1
    end = max(range(n), key=lambda j: dp[full][j])
    best = dp[full][end]
    order, mask, j = [], full, end
    while j != -1:
        order.append(nodes[j])
        prev = parent[mask][j]
        mask ^= 1 << j
        j = prev
    return best, order[::-1]


def cpsat_best_path(nodes: List[str], m: dict, time_limit: float = CPSAT_TIME_LIMIT, hint: Optional[List[str]] = None):
    """
    Best open path over `nodes` for playlists too long for the exhaustive search. It is an
    asymmetric travelling-salesman problem: a dummy node joins the two ends, and CP-SAT's circuit
    constraint forces every track to be visited exactly once.
    Returns (score, order, status, upper_bound). status is "proven optimal" or "time limit"; the
    bound is the highest score any order could possibly reach (it equals the score once proven).
    """
    from ortools.sat.python import cp_model

    n = len(nodes)
    w = [[round(m[a][b] * CPSAT_SCALE) if a != b else 0 for b in nodes] for a in nodes]
    model = cp_model.CpModel()
    dummy = n
    lit, arcs = {}, []
    for i in range(n):
        for j in range(n):
            if i != j:
                lit[i, j] = model.NewBoolVar(f"x{i}_{j}")
                arcs.append((i, j, lit[i, j]))
        lit[dummy, i] = model.NewBoolVar(f"start{i}")      # the path may start anywhere
        lit[i, dummy] = model.NewBoolVar(f"end{i}")        # and end anywhere, at no cost
        arcs.extend([(dummy, i, lit[dummy, i]), (i, dummy, lit[i, dummy])])
    model.AddCircuit(arcs)
    model.Maximize(sum(w[i][j] * lit[i, j] for i in range(n) for j in range(n) if i != j))

    if hint:   # start the search from the sequencer's own order
        idx = {t: k for k, t in enumerate(nodes)}
        chosen = {(dummy, idx[hint[0]]), (idx[hint[-1]], dummy)}
        chosen |= {(idx[a], idx[b]) for a, b in zip(hint, hint[1:])}
        for key, var in lit.items():
            model.AddHint(var, 1 if key in chosen else 0)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_workers = min(8, os.cpu_count() or 1)
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError("The solver found no order within the time limit. Try --time with a larger value.")

    nxt = {i: j for (i, j), var in lit.items() if solver.Value(var)}
    order, cur = [], nxt[dummy]
    while cur != dummy:
        order.append(nodes[cur])
        cur = nxt[cur]
    slack = (n - 1) * 0.5 / CPSAT_SCALE               # rounding error the integer scores can add up to
    bound = solver.BestObjectiveBound() / CPSAT_SCALE + slack
    return solver.ObjectiveValue() / CPSAT_SCALE, order, ("proven optimal" if status == cp_model.OPTIMAL else "time limit"), bound


def evaluate(features: dict, order: List[str], time_limit: float = CPSAT_TIME_LIMIT) -> dict:
    """Scores `order` and the exact optimum with the real scorer and the sequencer's own cut costs."""
    from echoseed.agents.scorer import scorer_node
    from echoseed.agents.sequencer import _best_path, _ordering_matrix, _path_score

    order = [t for t in dict.fromkeys(order) if t in features]
    state = {"features": {t: features[t] for t in order}}
    state.update(scorer_node(state))
    matrix = _ordering_matrix(state["score_matrix"], state["features"])

    heuristic = _best_path(list(order), matrix)
    if len(order) <= MAX_EXACT:
        best_score, best_order = exact_best_path(order, matrix)
        method, status, bound, tolerance = "exhaustive search", "proven optimal", best_score, 1e-9
    else:
        _, best_order, status, bound = cpsat_best_path(order, matrix, time_limit, hint=heuristic)
        best_score = _path_score(best_order, matrix)     # rescored with the unrounded numbers
        method, tolerance = "CP-SAT solver", (len(order) - 1) * 0.5 / CPSAT_SCALE
    return {
        "order": order,
        "score": _path_score(order, matrix),
        "best_score": best_score,
        "best_order": best_order,
        "heuristic_score": _path_score(heuristic, matrix),
        "transitions": len(order) - 1,
        "method": method,
        "status": status,
        "bound": bound,
        "tolerance": tolerance,
    }


def load_plan(path: str):
    plan = json.loads(Path(path).expanduser().read_text())
    features = plan.get("features") or {}
    if not features:
        raise SystemExit("That plan has no feature data (it was saved by an older version). Use the playlist name instead.")
    return features, list(plan.get("new_ids", [])), {}, plan.get("name", path)


def load_playlist(service, ref: str):
    """Current order of a playlist, with BPM and features read from the local cache."""
    import echoseed.tools.audio_features as af

    pid = service.resolve_playlist_id(ref)
    if not pid:
        raise SystemExit(f"Could not find playlist '{ref}'.")
    tracks = service.get_playlist_tracks(pid, ref)
    ids = list(dict.fromkeys(t.id for t in tracks))
    cached = af.load_cached_features(ids)
    features = {}
    for tid, fv in cached.items():
        fv = dict(fv)
        fv["bpm_raw"] = fv["bpm"]
        fv["bpm"] = round(af.normalize_tempo(fv["bpm"]), 2)       # the same fold the analyzer applies
        features[tid] = fv
    labels = {t.id: f"{t.name} - {t.artist}" for t in tracks}
    missing = [t for t in ids if t not in features]
    if missing:
        print(f"{len(missing)} of {len(ids)} tracks have no cached features and are left out. "
              f"Run --bpm-sort once to analyze them.\n")
    return features, ids, labels, ref


def report(result: dict, features: dict, labels: dict) -> None:
    def row(i, tid):
        f = features[tid]
        nrg = f"{round(f['energy'] * 100):>3d}" if isinstance(f.get("energy"), (int, float)) else "  -"
        name = labels.get(tid, tid)[:44]
        return f"{i:>3}  {f['bpm']:>6.1f}  {(f.get('camelot') or '-'):>3}  {nrg}  {name}"

    proven = result["status"] == "proven optimal"
    tol = result["tolerance"]
    gap = result["best_score"] - result["score"]
    n_moves = result["transitions"]
    print(f"{n_moves + 1} tracks, {n_moves} transitions  ({result['method']}: {result['status']})")
    print(f"score of this order       {result['score']:.3f}")
    print(f"score of the best order   {result['best_score']:.3f}" + ("" if proven else "  (best found, not proven)"))
    if not proven:
        print(f"no order can score above  {result['bound']:.3f}")

    if gap <= tol:
        if proven:
            print("\nThis IS an optimal order: no other order scores higher.")
        else:
            behind = (result["bound"] - result["score"]) / abs(result["bound"]) * 100 if result["bound"] else 0
            print(f"\nThis order ties the best the solver found, but time ran out before it could prove it. "
                  f"It is at most {behind:.1f}% below the best possible. Raise --time to tighten that.")
    else:
        pct = gap / abs(result["best_score"]) * 100 if result["best_score"] else 0
        print(f"\nA better order exists: +{gap:.3f} in total (+{gap / max(n_moves, 1):.3f} per transition, {pct:.1f}% higher).")
        print("\nBest order:")
        print(f"{'#':>3}  {'BPM':>6}  {'Key':>3}  {'Nrg':>3}  Track")
        for i, tid in enumerate(result["best_order"], 1):
            print(row(i, tid))
    found = result["heuristic_score"] >= result["best_score"] - tol
    print(f"\nThe sequencer's own search, run fresh on these tracks, {'finds the optimum' if found else 'does NOT find the optimum'} "
          f"({result['heuristic_score']:.3f}).")


def main(argv: Optional[List[str]] = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    time_limit = CPSAT_TIME_LIMIT
    if "--time" in argv:
        i = argv.index("--time")
        try:
            time_limit = float(argv[i + 1])
        except (IndexError, ValueError):
            raise SystemExit("--time needs a number of seconds, e.g. --time 120")
        del argv[i:i + 2]
    if len(argv) != 1:
        raise SystemExit(__doc__)
    ref = argv[0]
    if ref.endswith(".json") or Path(ref).expanduser().is_file():
        features, order, labels, name = load_plan(ref)
    else:
        from echoseed.api.auth import SpotifyAuthService
        from echoseed.api.playlist_service import SpotifyPlaylistService

        auth = SpotifyAuthService()
        auth.authenticate()
        service = SpotifyPlaylistService(auth.get_spotify_client())
        features, order, labels, name = load_playlist(service, ref)

    usable = [t for t in dict.fromkeys(order) if t in features]
    if len(usable) < 2:
        raise SystemExit("Need at least 2 tracks with features.")
    if len(usable) > MAX_EXACT:
        try:
            import ortools  # noqa: F401
        except ImportError:
            raise SystemExit(f"{len(usable)} tracks is more than the exhaustive search can handle ({MAX_EXACT}). "
                             f"Install the free solver with: pip install ortools")
        print(f"{len(usable)} tracks: using the CP-SAT solver, up to {time_limit:.0f} s.")
    print(f"\n'{name}'\n")
    report(evaluate(features, usable, time_limit), features, labels)


if __name__ == "__main__":
    main()
