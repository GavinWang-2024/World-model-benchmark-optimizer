"""Horizon analysis, noise floor, safety gates and the scorecard, on synthetic results (exact answers known) and,
when present, on the real Dreamer sweep in results/."""

import json
from pathlib import Path

import numpy as np
import pytest

from worldoptbench.safety import (
    GateConfig,
    Status,
    build_scorecard,
    divergence_horizon,
    evaluate_optimization,
    load_runs,
    skill_horizon,
)
from worldoptbench.safety.gates import (
    longest_horizon_curve,
    mean_policy_returns,
    noise_floor,
    ranking_gate,
    run_drift,
    run_skill,
)
from worldoptbench.safety.horizon import smooth

DT = 0.05  # seconds per step (20 steps per second)
N = 400  # 20 s


def _rows(error, skill=0.25, drift=0.0, speedup=1.0, persistence=None, horizon=20.0):
    """One repeat: three scenarios at the longest horizon, all with the same curve."""
    persistence = persistence if persistence is not None else [0.09] * len(error)
    return [
        {"prompt_id": f"s{i}", "horizon": horizon, "speed": {"speedup": speedup},
         "physics": {"sim_fidelity_score": skill, "drift_rate": drift, "sim_error_curve": list(error),
                     "sim_persistence_error_curve": list(persistence)}}
        for i in range(3)
    ]


def _flat(level=0.07, n=N):
    return np.full(n, level)


def _noisy(level, seed, sd=0.002, n=N):
    return level + np.random.default_rng(seed).normal(0, sd, n)


# ---- horizon -------------------------------------------------------------------------------------------


def test_smooth_is_a_moving_average_indexed_by_window_start():
    assert list(smooth([0, 0, 3, 3], 2)) == [0.0, 1.5, 3.0]
    assert list(smooth([1, 2], 5)) == [1.0, 2.0]  # shorter than the window: unchanged


def test_identical_curves_never_diverge_and_the_horizon_is_censored():
    h = divergence_horizon(_flat(), _flat(), DT, tolerance=0.005)
    assert h.censored and h.seconds == pytest.approx(20.0) and "never crossed" in h.describe()


def test_a_curve_that_departs_at_ten_seconds_is_caught_near_ten_seconds():
    cand = _flat()
    cand[200:] += 0.05  # departs at step 200 = 10 s
    h = divergence_horizon(cand, _flat(), DT, tolerance=0.01)
    assert not h.censored and 9.0 <= h.seconds <= 10.5


def test_a_brief_small_blip_is_smoothed_away_but_a_large_one_is_not():
    small, large = _flat(), _flat()
    small[100:104] += 0.02  # 0.2 s: averaged over the 0.5 s window it adds 0.008, under the 0.01 tolerance
    large[100:104] += 0.5  # the same 0.2 s but big enough that the window average stays far above tolerance
    assert divergence_horizon(small, _flat(), DT, tolerance=0.01).censored
    assert not divergence_horizon(large, _flat(), DT, tolerance=0.01).censored


def test_excess_within_tolerance_is_not_divergence():
    assert divergence_horizon(_flat(0.074), _flat(0.07), DT, tolerance=0.005).censored


def test_horizon_inputs_are_validated():
    with pytest.raises(ValueError, match="differ in length"):
        divergence_horizon([0.1, 0.1], [0.1], DT, 0.01)
    with pytest.raises(ValueError):
        divergence_horizon([], [], DT, 0.01)
    with pytest.raises(ValueError):
        skill_horizon([0.1], [0.1, 0.2], DT)


def test_skill_horizon_is_zero_when_the_model_never_beats_persistence_and_full_when_it_always_does():
    never = skill_horizon(_flat(0.10), _flat(0.09), DT)
    assert not never.censored and never.seconds == 0.0
    always = skill_horizon(_flat(0.05), _flat(0.09), DT)
    assert always.censored and always.seconds == pytest.approx(20.0)


def test_skill_horizon_finds_where_error_crosses_persistence():
    error = np.concatenate([np.full(120, 0.03), np.full(280, 0.12)])  # good for 6 s, then worse than persistence
    h = skill_horizon(error, _flat(0.09), DT)
    assert not h.censored and 5.0 <= h.seconds <= 6.5


# ---- noise floor and gates ------------------------------------------------------------------------------


def _baseline(n_repeats=3, skill=0.25):
    return [_rows(_noisy(0.07, s), skill=skill + 0.005 * s, drift=-0.006 + 0.001 * s) for s in range(n_repeats)]


def test_noise_floor_is_estimated_from_repeats_and_flagged_when_it_cannot_be():
    floor = noise_floor(_baseline(3))
    assert floor.estimated and floor.skill_sd > 0 and floor.drift_sd > 0 and floor.curve_sd > 0
    single = noise_floor(_baseline(1))
    assert not single.estimated and single.skill_sd is None


def test_an_equivalent_optimization_passes_every_gate():
    candidate = [_rows(_noisy(0.07, 10 + s), skill=0.25, drift=-0.006, speedup=9.0) for s in range(3)]
    verdict = evaluate_optimization("graphs", _baseline(), candidate)
    assert verdict.status is Status.PASS and verdict.speedup == pytest.approx(9.0)
    assert {g.name for g in verdict.gates} == {"physics", "drift", "horizon"}


def test_a_physics_regression_beyond_noise_fails_only_the_physics_gate():
    candidate = [_rows(_noisy(0.07, 10 + s), skill=0.10, drift=-0.006) for s in range(3)]
    verdict = evaluate_optimization("lossy", _baseline(), candidate)
    gates = {g.name: g for g in verdict.gates}
    assert verdict.status is Status.FAIL and gates["physics"].status is Status.FAIL
    assert gates["drift"].status is Status.PASS and gates["horizon"].status is Status.PASS


def test_late_divergence_fails_the_horizon_gate_even_when_average_skill_is_fine():
    drifting = _noisy(0.07, 10)
    drifting[250:] += 0.06  # fine for 12.5 s, then departs
    verdict = evaluate_optimization("drifts_late", _baseline(), [_rows(drifting, skill=0.25, drift=-0.006)])
    gates = {g.name: g for g in verdict.gates}
    assert gates["physics"].status is Status.PASS and gates["horizon"].status is Status.FAIL
    assert verdict.horizon is not None and 11.5 <= verdict.horizon.seconds <= 13.0


def test_worsening_drift_beyond_noise_fails_the_drift_gate_but_improving_drift_does_not():
    worse = [_rows(_noisy(0.07, 10 + s), skill=0.25, drift=-0.03) for s in range(3)]
    better = [_rows(_noisy(0.07, 20 + s), skill=0.25, drift=+0.03) for s in range(3)]
    assert {g.name: g.status for g in evaluate_optimization("w", _baseline(), worse).gates}["drift"] is Status.FAIL
    assert {g.name: g.status for g in evaluate_optimization("b", _baseline(), better).gates}["drift"] is Status.PASS


def test_results_without_physics_are_unverified_not_passed():
    video = [[{"prompt_id": "p", "horizon": 2.0, "speed": {"speedup": 2.0}, "physics": None}]]
    verdict = evaluate_optimization("cache", video, video)
    assert verdict.status is Status.UNVERIFIED and all(g.status is Status.UNVERIFIED for g in verdict.gates)


def _gate(verdict, name):
    return next(g for g in verdict.gates if g.name == name)


def test_without_a_noise_estimate_only_a_large_excess_fails_and_a_small_one_is_unverified():
    small = evaluate_optimization("small", _baseline(1), [_rows(_flat(), skill=0.25 - 0.05)])  # 0.05: over 0.03, under 3 x 0.03
    large = evaluate_optimization("large", _baseline(1), [_rows(_flat(), skill=0.25 - 0.15)])  # 0.15 > 3 x 0.03
    assert _gate(small, "physics").status is Status.UNVERIFIED and "no sampling-noise estimate" in _gate(small, "physics").detail
    assert _gate(large, "physics").status is Status.FAIL
    cfg = GateConfig(min_physics_drop=0.10)
    assert _gate(evaluate_optimization("x", _baseline(1), [_rows(_flat(), skill=0.20)], config=cfg), "physics").status is Status.PASS


def test_identical_baseline_repeats_are_a_deterministic_replay_not_a_noise_estimate():
    replay = [_rows(_flat(), skill=0.25, drift=-0.006) for _ in range(3)]  # same seeds: three identical runs
    floor = noise_floor(replay)
    assert floor.n_repeats == 3 and floor.degenerate and not floor.estimated
    assert noise_floor(_baseline(3)).estimated and not noise_floor(_baseline(3)).degenerate


def test_a_different_random_stream_is_not_called_a_failure_when_the_baseline_has_no_sampling_noise():
    """The Dreamer sweep's situation: identical baseline repeats, and a candidate (Gumbel / TensorRT) whose different
    sample path departs briefly and is better on average. It must come out unverified, not FAIL."""
    replay = [_rows(_flat(), skill=0.25, drift=-0.006) for _ in range(3)]
    other_stream = _flat()
    other_stream[50:110] += 0.008  # 2.5 s to 5.5 s: over the 0.005 minimum, under 3 x
    other_stream[200:] -= 0.02  # and better afterwards
    verdict = evaluate_optimization("gumbel", replay, [_rows(other_stream, skill=0.29, drift=-0.006)])
    assert _gate(verdict, "horizon").status is Status.UNVERIFIED and verdict.status is Status.UNVERIFIED
    big = _flat()
    big[50:] += 0.05  # a real departure, far over 3 x the minimum
    assert _gate(evaluate_optimization("broken", replay, [_rows(big, skill=0.25, drift=-0.006)]), "horizon").status is Status.FAIL


def test_reseeded_baseline_runs_give_the_noise_estimate_the_replays_cannot():
    replay = [_rows(_flat(), skill=0.25, drift=-0.006) for _ in range(3)]
    reseeded = [_rows(_noisy(0.07, 100 + s), skill=0.25 + 0.05 * s, drift=-0.006) for s in range(3)]
    candidate = [_rows(_noisy(0.07, 200 + s), skill=0.25, drift=-0.006) for s in range(3)]
    without = evaluate_optimization("x", replay, candidate)
    with_noise = evaluate_optimization("x", replay, candidate, noise_repeats=reseeded)
    floor_without, floor_with = noise_floor(replay), noise_floor(replay + reseeded)
    assert not floor_without.estimated and floor_with.estimated and floor_with.skill_sd > 0
    assert _gate(with_noise, "physics").threshold > _gate(without, "physics").threshold  # the measured noise widened the tolerance
    assert with_noise.status is Status.PASS and without.status is Status.PASS


def test_mismatched_horizons_cannot_be_compared():
    short = [_rows(_flat(n=100), horizon=5.0)]
    verdict = evaluate_optimization("x", _baseline(), short)
    assert next(g for g in verdict.gates if g.name == "horizon").status is Status.UNVERIFIED


def test_run_summaries_ignore_missing_values():
    rows = [{"prompt_id": "a", "horizon": 2, "physics": {"sim_fidelity_score": 0.2, "drift_rate": -0.01}},
            {"prompt_id": "b", "horizon": 2, "physics": None}]
    assert run_skill(rows) == pytest.approx(0.2) and run_drift(rows) == pytest.approx(-0.01)
    assert run_skill([{"prompt_id": "c", "horizon": 2}]) is None and longest_horizon_curve(rows) is None


# ---- ranking gate ---------------------------------------------------------------------------------------

TRUTH = {"actor": 800.0, "mild": 700.0, "half": 300.0, "random": 40.0, "zero": 20.0}


def test_mean_policy_returns_accepts_episode_lists_and_scalars():
    assert mean_policy_returns({"a": [1.0, 3.0], "b": 5}) == {"a": 2.0, "b": 5.0}


def test_a_model_that_orders_policies_like_the_simulator_passes_even_with_wrong_magnitudes():
    imagined = {"actor": 111.0, "mild": 108.0, "half": 59.0, "random": 15.0, "zero": 14.0}  # returns 7x too small
    assert ranking_gate(TRUTH, imagined, GateConfig()).status is Status.PASS


def test_a_model_that_picks_the_wrong_best_policy_fails():
    imagined = {"actor": 90.0, "mild": 110.0, "half": 59.0, "random": 15.0, "zero": 14.0}
    result = ranking_gate(TRUTH, imagined, GateConfig())
    assert result.status is Status.FAIL


def test_ranking_is_unverified_when_the_configuration_has_no_imagined_returns():
    assert ranking_gate(TRUTH, None, GateConfig()).status is Status.UNVERIFIED


def test_a_baseline_that_already_missed_the_best_policy_is_not_held_against_the_candidate():
    wrong_top = {"actor": 90.0, "mild": 110.0, "half": 59.0, "random": 15.0, "zero": 14.0}
    assert ranking_gate(TRUTH, wrong_top, GateConfig(), baseline=wrong_top).status is Status.PASS


# ---- scorecard ------------------------------------------------------------------------------------------


def _write(folder, name, rows):
    (folder / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")


def _folder(tmp_path):
    for i, rows in enumerate(_baseline()):
        _write(tmp_path, f"baseline_{i}", rows)
    _write(tmp_path, "baseline", _baseline()[0])
    for i in range(3):
        _write(tmp_path, f"good_{i}", _rows(_noisy(0.07, 30 + i), skill=0.25, drift=-0.006, speedup=5.0))
        _write(tmp_path, f"bad_{i}", _rows(_noisy(0.07, 40 + i), skill=0.05, drift=-0.006, speedup=8.0))
    _write(tmp_path, "good", _rows(_noisy(0.07, 30), skill=0.25))
    _write(tmp_path, "bad", _rows(_noisy(0.07, 40), skill=0.05))
    _write(tmp_path, "latent_noise_0", _rows(_noisy(0.07, 50), skill=0.25))  # a configuration, not a repeat
    (tmp_path / "report.json").write_text(json.dumps({"not": "a results file"}), encoding="utf-8")
    return tmp_path


def test_load_runs_groups_repeats_only_when_the_unnumbered_file_exists(tmp_path):
    runs = load_runs(_folder(tmp_path))
    assert set(runs) == {"baseline", "good", "bad", "latent_noise_0"}  # no repeat labels, no stray json
    assert len(runs["baseline"]) == 3 and len(runs["good"]) == 3 and len(runs["latent_noise_0"]) == 1


def test_scorecard_verdicts_markdown_and_json(tmp_path):
    card = build_scorecard(load_runs(_folder(tmp_path)))
    status = {v.optimization: v.status for v in card.verdicts}
    assert status["good"] is Status.PASS and status["bad"] is Status.FAIL
    text = card.to_markdown()
    assert "| good | PASS | 5.00x" in text and "| bad | FAIL | 8.00x" in text and "## Failures" in text
    assert "fewer than two repeats" not in text and "identical" not in text
    data = json.loads(json.dumps(card.to_dict()))
    assert data["noise_floor"]["n_repeats"] == 3 and {v["optimization"] for v in data["verdicts"]} == {"good", "bad", "latent_noise_0"}


def test_scorecard_adds_ranking_gates_with_aliases_and_the_cuda_graphs_suffix(tmp_path):
    folder = _folder(tmp_path)
    for i in range(3):
        _write(folder, f"good_cuda_graphs_{i}", _rows(_noisy(0.07, 60 + i), skill=0.25, drift=-0.006))
    _write(folder, "good_cuda_graphs", _rows(_noisy(0.07, 60), skill=0.25))
    imagined = {"baseline": {"actor": 111.0, "mild": 108.0, "half": 59.0, "random": 15.0, "zero": 14.0},
                "good": {"actor": 110.0, "mild": 107.0, "half": 61.0, "random": 15.0, "zero": 14.0},
                "renamed": {"actor": 80.0, "mild": 110.0, "half": 59.0, "random": 15.0, "zero": 14.0}}
    card = build_scorecard(load_runs(folder), truth=TRUTH, imagined=imagined, aliases={"bad": "renamed"})
    ranking = {v.optimization: next(g for g in v.gates if g.name == "ranking") for v in card.verdicts}
    assert ranking["good"].status is Status.PASS
    assert ranking["good_cuda_graphs"].status is Status.PASS  # suffix removed: same answers as "good"
    assert ranking["bad"].status is Status.FAIL  # aliased to a model that names the wrong best policy; the baseline named the right one
    assert ranking["latent_noise_0"].status is Status.UNVERIFIED  # not found: never guessed


def test_scorecard_warns_about_identical_repeats_and_accepts_a_reseeded_baseline(tmp_path):
    replay = _rows(_flat(), skill=0.25, drift=-0.006)
    for i in range(3):
        _write(tmp_path, f"baseline_{i}", replay)
        _write(tmp_path, f"seeded_{i}", _rows(_noisy(0.07, 300 + i), skill=0.25 + 0.01 * i, drift=-0.006))
        _write(tmp_path, f"opt_{i}", _rows(_noisy(0.07, 400 + i), skill=0.25, drift=-0.006))
    for name, rows in (("baseline", replay), ("seeded", replay), ("opt", replay)):
        _write(tmp_path, name, rows)
    plain = build_scorecard(load_runs(tmp_path))
    assert plain.noise.degenerate and "identical" in plain.to_markdown() and "--reseed" in plain.to_markdown()
    with_reseed = build_scorecard(load_runs(tmp_path), reseed=["seeded"])
    assert with_reseed.noise.estimated and {v.optimization for v in with_reseed.verdicts} == {"opt"}  # the reseed run is not a candidate
    with pytest.raises(KeyError, match="reseed"):
        build_scorecard(load_runs(tmp_path), reseed=["nope"])


def test_scorecard_requires_the_baseline(tmp_path):
    _write(tmp_path, "x", _rows(_flat()))
    with pytest.raises(KeyError, match="baseline"):
        build_scorecard(load_runs(tmp_path))


def test_cli_writes_files_and_exits_nonzero_on_a_failure(tmp_path):
    from worldoptbench.safety.scorecard import main

    runs = tmp_path / "runs"
    runs.mkdir()
    out_md, out_json = tmp_path / "card.md", tmp_path / "card.json"
    code = main([str(_folder(runs)), "--markdown", str(out_md), "--json", str(out_json)])
    assert code == 1 and "Safety scorecard" in out_md.read_text(encoding="utf-8") and json.loads(out_json.read_text(encoding="utf-8"))["verdicts"]


# ---- the real sweep -------------------------------------------------------------------------------------

REAL = Path(__file__).resolve().parents[1] / "results" / "sweep_long"


@pytest.mark.skipif(not (REAL / "baseline.json").exists(), reason="results/sweep_long is not present")
def test_real_dreamer_sweep_produces_a_complete_scorecard():
    runs = load_runs(REAL)
    card = build_scorecard(runs)
    # the sweep's three baseline repeats are a deterministic replay: identical, so no sampling noise was measured
    assert card.noise.n_repeats == 3 and card.noise.degenerate and not card.noise.estimated
    assert len(card.verdicts) >= 10
    by_name = {v.optimization: v for v in card.verdicts}
    # CUDA graphs replay the same computation: it must match the baseline within the fixed tolerances
    assert all(g.status is Status.PASS for g in by_name["cuda_graphs"].gates)
    # Gumbel and TensorRT draw a different random stream and are better on average over 20 s: never a FAIL on this evidence
    for name in ("gumbel", "tensorrt"):
        assert by_name[name].status is not Status.FAIL, by_name[name].format()
    assert all(g.status is not Status.UNVERIFIED for v in card.verdicts for g in v.gates if g.name == "drift" and v.optimization == "cuda_graphs")


def test_runs_with_identical_numbers_are_flagged_as_a_possibly_skipped_optimization(tmp_path):
    """int8 once ran with quantization silently skipped (a missing package), so its result was a copy of the CUDA-graphs run and the
    scorecard reported a clean PASS for an optimization that was never applied."""
    from worldoptbench.safety.scorecard import identical_runs

    same = _rows(_noisy(0.07, 1), skill=0.25, drift=-0.006)
    for name, rows in (("baseline", _rows(_noisy(0.07, 2))), ("cuda_graphs", same), ("int8_cuda_graphs", same), ("other", _rows(_noisy(0.07, 3)))):
        _write(tmp_path, name, rows)
    runs = load_runs(tmp_path)
    assert identical_runs(runs) == [["cuda_graphs", "int8_cuda_graphs"]]
    card = build_scorecard(runs)
    assert card.identical == [["cuda_graphs", "int8_cuda_graphs"]] and "Identical results" in card.to_markdown()
    assert card.to_dict()["identical_runs"] == [["cuda_graphs", "int8_cuda_graphs"]]
    assert "Identical results" not in build_scorecard({k: v for k, v in runs.items() if k != "int8_cuda_graphs"}).to_markdown()


# ---- positive controls: can the gates fail at all? ---------------------------------------------------------


def _control_folder(tmp_path, control_skill):
    for i, rows in enumerate(_baseline()):
        _write(tmp_path, f"baseline_{i}", rows)
    _write(tmp_path, "baseline", _baseline()[0])
    for i in range(3):
        _write(tmp_path, f"good_{i}", _rows(_noisy(0.07, 30 + i), skill=0.25, drift=-0.006, speedup=5.0))
    _write(tmp_path, "good", _rows(_noisy(0.07, 30), skill=0.25))
    _write(tmp_path, "low_rank_0.05", _rows(_noisy(0.07, 77), skill=control_skill, drift=-0.006, speedup=9.0))
    return tmp_path


def test_a_destructive_control_that_fails_shows_the_gates_can_discriminate(tmp_path):
    card = build_scorecard(load_runs(_control_folder(tmp_path, control_skill=0.02)))
    assert card.controls == ["low_rank_0.05"] and card.gates_can_fail is True
    text = card.to_markdown()
    assert "Positive controls behaved as they should" in text and "low_rank_0.05 (positive control)" in text
    assert [v.optimization for v in card.candidates] == ["good"]  # the control is not a candidate
    assert "1 pass, 0 fail, 0 unverified of 1 candidates (not counting 1 positive control)" in text
    assert "## Failures" not in text  # a control's expected failure is not listed as a failure
    assert card.to_dict()["gates_can_fail"] is True


def test_a_destructive_control_that_passes_means_the_scorecard_cannot_be_trusted(tmp_path):
    from worldoptbench.safety.scorecard import main

    folder = _control_folder(tmp_path, control_skill=0.25)  # "destroyed" model that is indistinguishable from the baseline
    card = build_scorecard(load_runs(folder))
    assert card.gates_can_fail is False
    assert "could not fail on this data" in card.to_markdown() and "carries no information" in card.to_markdown()
    assert main([str(folder)]) == 2  # distinct from 1 (a candidate failed): this means the evidence itself is empty


def test_without_a_control_it_is_unknown_whether_the_gates_can_fail(tmp_path):
    folder = _folder(tmp_path)
    card = build_scorecard(load_runs(folder))
    assert card.controls == [] and card.gates_can_fail is None
    assert "unknown whether these gates can fail" in card.to_markdown()


def test_controls_can_be_named_explicitly_and_a_missing_one_is_ignored(tmp_path):
    folder = _control_folder(tmp_path, control_skill=0.02)
    assert build_scorecard(load_runs(folder), controls=["nope"]).controls == []
    assert build_scorecard(load_runs(folder), controls=["good"]).controls == ["good"]
    assert build_scorecard(load_runs(folder), controls=[]).gates_can_fail is None


# ---- graded controls and the detection limit -----------------------------------------------------------------


def test_severity_parses_graded_control_labels_only():
    from worldoptbench.safety.scorecard import severity

    assert severity("low_rank_0.05") == 0.05 and severity("low_rank_0.5") == 0.5 and severity("low_rank_1") == 1.0
    assert severity("low_rank") is None and severity("bf16_cuda_graphs") is None and severity("low_rank_0.5_cuda_graphs") is None


def _graded_folder(tmp_path, skills):
    for i, rows in enumerate(_baseline()):
        _write(tmp_path, f"baseline_{i}", rows)
    _write(tmp_path, "baseline", _baseline()[0])
    for fraction, skill in skills.items():
        _write(tmp_path, f"low_rank_{fraction}", _rows(_noisy(0.07, int(float(fraction) * 100)), skill=skill, drift=-0.006))
    return tmp_path


def test_the_detection_limit_names_the_mildest_caught_and_the_severest_missed_defect(tmp_path):
    # skill falls as the rank kept falls: the gates catch damage at 0.25 and below, miss it at 0.5 and above
    card = build_scorecard(load_runs(_graded_folder(tmp_path, {"0.75": 0.25, "0.5": 0.24, "0.25": 0.15, "0.1": 0.08, "0.05": 0.02})))
    assert set(card.controls) == {"low_rank_0.75", "low_rank_0.5", "low_rank_0.25", "low_rank_0.1", "low_rank_0.05"}
    limit = card.detection_limit
    assert limit["mildest_caught"] == "low_rank_0.25" and limit["severest_missed"] == "low_rank_0.5" and not limit["inconsistent"]
    assert limit["caught"] == ["low_rank_0.25", "low_rank_0.1", "low_rank_0.05"]
    text = card.to_markdown()
    assert "Detection limit: the gates caught defects down to `low_rank_0.25`" in text and "missed `low_rank_0.75, low_rank_0.5`" in text
    assert card.to_dict()["detection_limit"]["mildest_caught"] == "low_rank_0.25"


def test_a_missed_severe_defect_after_a_caught_mild_one_is_flagged_as_inconsistent(tmp_path):
    card = build_scorecard(load_runs(_graded_folder(tmp_path, {"0.5": 0.05, "0.25": 0.25, "0.1": 0.25})))  # only the 0.5 run is damaged enough to fail
    limit = card.detection_limit
    assert limit["mildest_caught"] == "low_rank_0.5" and limit["inconsistent"] is True
    assert "inconsistent" in card.to_markdown()


def test_detection_limit_edge_cases(tmp_path):
    none_caught = build_scorecard(load_runs(_graded_folder(tmp_path / "a" if (tmp_path / "a").mkdir() is None else tmp_path, {"0.5": 0.25, "0.25": 0.25})))
    assert none_caught.detection_limit["mildest_caught"] is None and "none of the graded controls" in none_caught.to_markdown()
    all_caught = build_scorecard(load_runs(_graded_folder(tmp_path / "b" if (tmp_path / "b").mkdir() is None else tmp_path, {"0.5": 0.02, "0.25": 0.02})))
    assert "every graded control failed a gate" in all_caught.to_markdown()
    single = build_scorecard(load_runs(_graded_folder(tmp_path / "c" if (tmp_path / "c").mkdir() is None else tmp_path, {"0.05": 0.02})))
    assert single.detection_limit is None  # one severity cannot define a limit


# ---- false alarms on an unchanged model ------------------------------------------------------------------


def test_the_false_alarm_study_counts_failures_on_runs_that_did_not_change():
    from worldoptbench.safety.gates import false_alarm_study

    baseline = _baseline()
    same = [_rows(_noisy(0.07, 500 + i), skill=0.25 + 0.003 * (i % 3), drift=-0.006) for i in range(8)]  # an unchanged model, resampled
    ok = false_alarm_study(baseline, same, noise_repeats=baseline)
    assert ok["n_runs"] == 8 and ok["any_fail"] == 0 and ok["any_fail_rate"] == 0.0
    assert ok["any_fail_ci95"][0] == 0.0 and 0.2 < ok["any_fail_ci95"][1] < 0.5  # zero failures in 8 still allows a rate of over 30%
    assert set(ok["per_gate_fail"]) == {"physics", "drift", "horizon"} and ok["noise_estimated"]


def test_the_false_alarm_study_sees_a_gate_that_fires_on_noise_alone():
    from worldoptbench.safety.gates import GateConfig, false_alarm_study

    baseline = _baseline()
    jittery = [_rows(_noisy(0.07, 700 + i, sd=0.02), skill=0.25, drift=-0.006) for i in range(6)]
    jittery[2] = _rows(np.concatenate([_noisy(0.07, 9, n=200), _noisy(0.07, 10, n=200) + 0.08]), skill=0.25, drift=-0.006)  # a late excursion
    study = false_alarm_study(baseline, jittery, config=GateConfig(min_curve_tolerance=0.001))
    assert study["any_fail"] >= 1 and study["per_gate_fail"]["horizon"] >= 1
    assert study["any_fail_ci95"][1] > study["any_fail_rate"] > 0


def test_the_false_alarm_study_handles_no_runs():
    from worldoptbench.safety.gates import false_alarm_study

    empty = false_alarm_study(_baseline(), [])
    assert empty["n_runs"] == 0 and empty["any_fail_rate"] is None and empty["any_fail_ci95"] == (0.0, 1.0)
