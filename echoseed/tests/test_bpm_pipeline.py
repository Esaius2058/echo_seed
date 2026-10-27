import pytest

from echoseed.agents.scorer import scorer_node, transition_score
from echoseed.agents.sequencer import sequencer_node


def make_state(bpms: dict[str, float]) -> dict:
    return {
        "features": {tid: {"track_id": tid, "bpm": bpm} for tid, bpm in bpms.items()}
    }


def run_pipeline(bpms):
    state = make_state(bpms)
    state.update(scorer_node(state))
    state.update(sequencer_node(state))
    return state


# ---------- scoring window ----------


def test_seamless_within_2_percent():
    assert transition_score(120, 121) == 1.0


def test_comfort_band_scores_between_07_and_1():
    assert 0.7 < transition_score(120, 126) < 1.0  # ~4.8% shift


def test_stretch_band_scores_between_0_and_07():
    assert 0.0 < transition_score(120, 130) < 0.7  # ~7.7% shift


def test_out_of_range_is_zero():
    assert transition_score(120, 140) == 0.0


def test_half_time_is_allowed_with_penalty():
    assert transition_score(70, 140) == pytest.approx(0.9)


def test_zero_bpm_is_zero():
    assert transition_score(0, 120) == 0.0


# ---------- sequencing ----------


def test_two_tempo_clusters_produce_exactly_one_cut():
    bpms = {
        "a120": 120,
        "a124": 124,
        "a128": 128,
        "a132": 132,
        "b170": 170,
        "b174": 174,
    }
    out = run_pipeline(bpms)

    assert sorted(out["ordered_tracks"]) == sorted(bpms)

    # each cluster is contiguous, and the only out-of-window jump is between them
    order = out["ordered_tracks"]
    a_pos = [i for i, t in enumerate(order) if t.startswith("a")]
    b_pos = [i for i, t in enumerate(order) if t.startswith("b")]
    assert a_pos == list(range(min(a_pos), max(a_pos) + 1))
    assert b_pos == list(range(min(b_pos), max(b_pos) + 1))
    assert sum(t["status"] == "cut" for t in out["transitions"]) == 1


def test_chained_tempos_stay_in_one_group():
    out = run_pipeline({"a": 120, "b": 124, "c": 128, "d": 132})
    assert len(out["tempo_groups"]) == 1
    assert all(t["status"] != "cut" for t in out["transitions"])


def test_single_track_does_not_crash():
    out = sequencer_node({"score_matrix": {}, "features": {}})
    assert out["transitions"] == []


def test_transitions_report_shift_pct():
    out = run_pipeline({"a": 120, "b": 126, "c": 132})
    assert all(t["shift_pct"] is not None for t in out["transitions"])


# ---------- regression: the "Sun-Dipped Vibes" playlist ----------
# These are the BPMs the old estimator returned. They sit exactly on librosa's hop-512 tempo
# grid (60 * 22050 / (512 * lag)), so the grid values are used rather than the rounded printout.


def _grid(lag: int) -> float:
    return 60 * 22050 / (512 * lag)


SUN_DIPPED_LAGS = {
    "African Sun": 25,
    "Suzanna": 25,
    "Damage": 16,
    "Other Side": 32,
    "Black Truck": 30,
    "ORANGE SODA": 30,
    "Cleo Sol": 15,
    "Woman": 23,
    "Broken Clocks": 23,
    "Show You": 22,
    "Stop This Flame": 22,
    "Water & Garri": 22,
    "mmadu": 21,
    "Sweating": 21,
    "L$D": 21,
    "Another Life": 21,
    "Free Mind": 20,
    "Pretty Little Fears": 20,
    "No Idea": 20,
    "Lifestyle": 19,
    "Mood": 19,
    "Get You": 18,
}


def test_sun_dipped_vibes_regression():
    bpms = {name: _grid(lag) for name, lag in SUN_DIPPED_LAGS.items()}
    out = run_pipeline(bpms)
    order = out["ordered_tracks"]

    assert sorted(order) == sorted(bpms)  # nothing lost or duplicated

    cuts = [t for t in out["transitions"] if t["status"] == "cut"]
    assert len(cuts) <= 2  # three real tempo clusters
    assert sum(t["shift_pct"] for t in cuts) < 20.0  # and the gaps are kept small

    # The half-time pair (161.5 and 172.3 are exactly 2x 80.8 and 86.1) must stay together
    # with the slow tracks instead of being scattered through the playlist.
    slow = {"Damage", "Other Side", "Black Truck", "ORANGE SODA", "Cleo Sol"}
    pos = sorted(order.index(t) for t in slow)
    assert pos == list(range(pos[0], pos[0] + len(slow)))
