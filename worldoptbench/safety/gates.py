"""Safety gates for an optimization: does a faster world model still behave like the original, and can its answers
still be used?

An optimization is compared with the unoptimized model on four things, each a gate that passes, fails or cannot be
verified (the same "could not be verified is not a pass" rule as `constraints.py`):

  physics   the simulator skill score must not drop by more than the baseline's own run-to-run noise allows
  drift     the drift rate (how the score changes per second) must not get worse beyond that noise
  horizon   the optimized model's error must stay within noise of the original's for the whole tested horizon
            (`horizon.divergence_horizon`): a speedup that matches at 2 s but drifts by 20 s fails here
  ranking   when the model is used to compare policies, it must still order them like the real simulator
            (`utility.rank_agreement`)

Noise comes from repeats of the baseline (`NoiseFloor`): a change the baseline's own repeats could produce is not a
failure. Repeats only measure *sampling* noise if they use different seeds. Repeats that replay the same seeds come out
identical (the Dreamer sweep's three baseline repeats agree to 1e-7), which measures timing noise and nothing else, so
such a floor is treated as not estimated, exactly like having a single repeat. Without an estimate only the fixed
minimum tolerances in `GateConfig` apply, and a failure is then only reported when it exceeds them by
`fixed_fail_factor`; a smaller excess is `unverified`, because a candidate that draws a different random stream (Gumbel
sampling, TensorRT) legitimately differs from the baseline's single sample path. To get a real estimate, run the
baseline again with other seeds and pass it as `reseed` to the scorecard. The minimums are choices, not measurements;
change them in `GateConfig` for your use.

Rows are the dicts of a results JSON (`RunResult` as written by `run_benchmark`): one list of rows per repeat.
"""

from __future__ import annotations

import math
import statistics as st
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from worldoptbench.safety.horizon import Horizon, divergence_horizon

Rows = Sequence[Mapping[str, Any]]


class Status(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNVERIFIED = "unverified"


@dataclass(frozen=True)
class GateConfig:
    noise_k: float = 2.0  # how many noise standard deviations a change must exceed to count
    min_physics_drop: float = 0.03  # smallest skill-score drop that can fail, whatever the noise says
    min_drift_shift: float = 0.005  # smallest worsening of the drift rate (score per second) that can fail
    min_curve_tolerance: float = 0.005  # smallest error-curve excess (normalised error) that can count as divergence
    window_seconds: float = 0.5
    patience_seconds: float = 0.5
    min_pairwise: float = 0.8  # fraction of policy pairs the model must still order like the simulator
    require_same_best_policy: bool = True
    fixed_fail_factor: float = 3.0  # without a noise estimate, fail only beyond this multiple of the fixed tolerance


@dataclass
class GateResult:
    name: str
    status: Status
    value: float | None  # the measured change (a drop, a shift, a time, an agreement)
    threshold: float | None
    detail: str


@dataclass
class NoiseFloor:
    """Run-to-run spread of the unoptimized model, from its repeats."""

    n_repeats: int
    skill_sd: float | None = None
    drift_sd: float | None = None
    curve_sd: float | None = None  # mean over steps of the sd of the per-repeat mean error curve

    @property
    def degenerate(self) -> bool:
        """Two or more repeats that are identical: a deterministic replay, so no sampling noise was observed."""
        sds = [x for x in (self.skill_sd, self.drift_sd, self.curve_sd) if x is not None]
        return self.n_repeats >= 2 and bool(sds) and all(x < 1e-6 for x in sds)

    @property
    def estimated(self) -> bool:
        return self.n_repeats >= 2 and not self.degenerate


@dataclass
class Verdict:
    optimization: str
    gates: list[GateResult] = field(default_factory=list)
    speedup: float | None = None
    horizon: Horizon | None = None
    n_repeats: int = 0

    @property
    def status(self) -> Status:
        if any(g.status is Status.FAIL for g in self.gates):
            return Status.FAIL
        if not self.gates or any(g.status is Status.UNVERIFIED for g in self.gates):
            return Status.UNVERIFIED
        return Status.PASS

    def format(self) -> str:
        parts = [f"{g.name} {g.status.value}" for g in self.gates]
        return f"{self.optimization}: {self.status.value.upper()} ({', '.join(parts)})"


# ---- reading rows -------------------------------------------------------------------------------------


def _physics(row: Mapping[str, Any]) -> Mapping[str, Any]:
    return row.get("physics") or {}


def run_skill(rows: Rows) -> float | None:
    """Mean simulator skill over a run's rollouts, or None when none has one (text-to-video models)."""
    values = [p for r in rows if (p := _physics(r).get("sim_fidelity_score")) is not None]
    return st.fmean(values) if values else None


def run_drift(rows: Rows) -> float | None:
    """Mean drift rate over a run's scenarios (one rate per prompt, as `reporting.drift_stats`)."""
    per_prompt: dict[str, float] = {}
    for r in rows:
        rate = _physics(r).get("drift_rate")
        if rate is not None:
            per_prompt[r["prompt_id"]] = rate
    return st.fmean(per_prompt.values()) if per_prompt else None


def run_speedup(rows: Rows) -> float | None:
    values = [s for r in rows if (s := (r.get("speed") or {}).get("speedup")) is not None]
    return st.fmean(values) if values else None


def longest_horizon_curve(rows: Rows) -> tuple[float, np.ndarray] | None:
    """(seconds per step, mean error curve over the scenarios) at the longest horizon of the run, or None."""
    curves: list[Any] = []
    horizon = 0.0
    for r in rows:
        curve = _physics(r).get("sim_error_curve")
        if curve and float(r["horizon"]) >= horizon:
            if float(r["horizon"]) > horizon:
                curves, horizon = [], float(r["horizon"])
            curves.append(np.asarray(curve, dtype=float))
    if not curves or len({len(c) for c in curves}) != 1:
        return None
    return horizon / len(curves[0]), np.mean(curves, axis=0)


def _sd(values: Sequence[float]) -> float | None:
    return st.stdev(values) if len(values) >= 2 else None


def noise_floor(baseline_repeats: Sequence[Rows]) -> NoiseFloor:
    skills = [s for rows in baseline_repeats if (s := run_skill(rows)) is not None]
    drifts = [d for rows in baseline_repeats if (d := run_drift(rows)) is not None]
    curves = [c for rows in baseline_repeats if (c := longest_horizon_curve(rows)) is not None]
    curve_sd = None
    if len(curves) >= 2 and len({len(c[1]) for c in curves}) == 1:
        curve_sd = float(np.mean(np.std([c[1] for c in curves], axis=0, ddof=1)))
    return NoiseFloor(len(baseline_repeats), _sd(skills), _sd(drifts), curve_sd)


def _tolerance(sd: float | None, minimum: float, k: float, n_candidate: int, n_baseline: int) -> float:
    """Noise allowance for a difference of two means: k x sd x sqrt(1/n_c + 1/n_b), never below `minimum`."""
    if sd is None:
        return minimum
    return max(minimum, k * sd * math.sqrt(1.0 / max(n_candidate, 1) + 1.0 / max(n_baseline, 1)))


# ---- the gates ----------------------------------------------------------------------------------------

_NO_NOISE = " (no sampling-noise estimate: only a large excess is called a failure; see the module docstring)"


def _decide(excess: float, tolerance: float, floor: NoiseFloor, cfg: GateConfig) -> tuple[Status, str]:
    """pass / fail / unverified for a one-sided excess over a tolerance, given whether noise was measured."""
    if excess <= tolerance:
        return Status.PASS, ""
    if floor.estimated:
        return Status.FAIL, ""
    if excess > cfg.fixed_fail_factor * tolerance:
        return Status.FAIL, _NO_NOISE
    return Status.UNVERIFIED, _NO_NOISE + ": inconclusive"


def physics_gate(baseline: Sequence[Rows], candidate: Sequence[Rows], floor: NoiseFloor, cfg: GateConfig) -> GateResult:
    base = [s for r in baseline if (s := run_skill(r)) is not None]
    cand = [s for r in candidate if (s := run_skill(r)) is not None]
    if not base or not cand:
        return GateResult("physics", Status.UNVERIFIED, None, None, "no simulator skill score in the results (text-to-video models have none)")
    drop = st.fmean(base) - st.fmean(cand)
    tol = _tolerance(floor.skill_sd, cfg.min_physics_drop, cfg.noise_k, len(cand), len(base))
    status, note = _decide(drop, tol, floor, cfg)
    return GateResult("physics", status, drop, tol, f"skill {st.fmean(cand):.3f} vs baseline {st.fmean(base):.3f}: drop {drop:+.3f}, allowed {tol:.3f}{note}")


def drift_gate(baseline: Sequence[Rows], candidate: Sequence[Rows], floor: NoiseFloor, cfg: GateConfig) -> GateResult:
    base = [d for r in baseline if (d := run_drift(r)) is not None]
    cand = [d for r in candidate if (d := run_drift(r)) is not None]
    if not base or not cand:
        return GateResult("drift", Status.UNVERIFIED, None, None, "no drift rate in the results")
    worse = st.fmean(base) - st.fmean(cand)  # drift rate is a score change per second: more negative is worse
    tol = _tolerance(floor.drift_sd, cfg.min_drift_shift, cfg.noise_k, len(cand), len(base))
    status, note = _decide(worse, tol, floor, cfg)
    return GateResult("drift", status, worse, tol, f"drift {st.fmean(cand):+.4f}/s vs baseline {st.fmean(base):+.4f}/s: worsening {worse:+.4f}, allowed {tol:.4f}{note}")


def horizon_gate(
    baseline: Sequence[Rows], candidate: Sequence[Rows], floor: NoiseFloor, cfg: GateConfig,
) -> tuple[GateResult, Horizon | None]:
    base = [c for r in baseline if (c := longest_horizon_curve(r)) is not None]
    cand = [c for r in candidate if (c := longest_horizon_curve(r)) is not None]
    if not base or not cand:
        return GateResult("horizon", Status.UNVERIFIED, None, None, "no per-step error curves in the results"), None
    if len({len(c[1]) for c in base + cand}) != 1:
        return GateResult("horizon", Status.UNVERIFIED, None, None, "baseline and candidate were run at different horizons"), None
    dt = base[0][0]
    tol = _tolerance(floor.curve_sd, cfg.min_curve_tolerance, cfg.noise_k, len(cand), len(base))
    horizon = divergence_horizon(
        np.mean([c[1] for c in cand], axis=0), np.mean([c[1] for c in base], axis=0), dt, tol,
        window_seconds=cfg.window_seconds, patience_seconds=cfg.patience_seconds,
    )
    status, note = Status.PASS, ""
    if not horizon.censored:
        status = Status.FAIL
        if not floor.estimated:
            note = _NO_NOISE
            wide = divergence_horizon(
                np.mean([c[1] for c in cand], axis=0), np.mean([c[1] for c in base], axis=0), dt, tol * cfg.fixed_fail_factor,
                window_seconds=cfg.window_seconds, patience_seconds=cfg.patience_seconds,
            )
            if wide.censored:
                status, note = Status.UNVERIFIED, _NO_NOISE + ": inconclusive"
    return GateResult("horizon", status, horizon.seconds, horizon.limit,
                      f"stays within noise of the original for {horizon.describe()} of {horizon.limit:g} s tested (tolerance {tol:.4f}){note}"), horizon


def mean_policy_returns(returns: Mapping[str, Any]) -> dict[str, float]:
    """{policy: mean return}, from either {policy: [episode returns]} or {policy: return}."""
    out = {}
    for policy, value in returns.items():
        out[policy] = float(np.mean(value)) if isinstance(value, (list, tuple)) else float(value)
    return out


def ranking_gate(
    truth: Mapping[str, float], candidate: Mapping[str, float] | None, cfg: GateConfig,
    baseline: Mapping[str, float] | None = None,
) -> GateResult:
    """Does the optimized model still order policies like the real simulator? `truth` and `candidate` map policy to
    return. When `baseline` is given and it already disagreed with the simulator on the best policy, that is not
    held against the candidate."""
    if candidate is None:
        return GateResult("ranking", Status.UNVERIFIED, None, cfg.min_pairwise, "no imagined policy returns for this optimization")
    from worldoptbench.utility import rank_agreement

    agreement = rank_agreement(dict(truth), dict(candidate))
    if agreement.pairwise is None:
        return GateResult("ranking", Status.UNVERIFIED, None, cfg.min_pairwise, "too few policies to compare orderings")
    wanted_best = cfg.require_same_best_policy
    if wanted_best and baseline is not None and not rank_agreement(dict(truth), dict(baseline)).top1:
        wanted_best = False
    ok = agreement.pairwise >= cfg.min_pairwise and (not wanted_best or bool(agreement.top1))
    return GateResult("ranking", Status.PASS if ok else Status.FAIL, agreement.pairwise, cfg.min_pairwise,
                      agreement.summary())


def evaluate(
    name: str, baseline_repeats: Sequence[Rows], candidate_repeats: Sequence[Rows], *,
    config: GateConfig | None = None, ranking: GateResult | None = None, noise_repeats: Sequence[Rows] | None = None,
) -> Verdict:
    """Run the physics, drift and horizon gates (plus `ranking`, already computed, if given) for one optimization.
    `noise_repeats` are extra baseline runs with other seeds, used for the noise floor only (the comparison is still
    against `baseline_repeats`)."""
    cfg = config or GateConfig()
    floor = noise_floor(list(baseline_repeats) + list(noise_repeats or []))
    horizon_result, horizon = horizon_gate(baseline_repeats, candidate_repeats, floor, cfg)
    gates = [physics_gate(baseline_repeats, candidate_repeats, floor, cfg), drift_gate(baseline_repeats, candidate_repeats, floor, cfg), horizon_result]
    if ranking is not None:
        gates.append(ranking)
    speed = [s for r in candidate_repeats if (s := run_speedup(r)) is not None]
    return Verdict(name, gates, st.fmean(speed) if speed else None, horizon, len(candidate_repeats))


def false_alarm_study(
    baseline_repeats: Sequence[Rows], pseudo_runs: Sequence[Rows], *, noise_repeats: Sequence[Rows] = (), config: GateConfig | None = None,
    leave_one_out: bool = True,
) -> dict[str, Any]:
    """How often do the gates fail a model that has not changed? Each `pseudo_run` is the unoptimized model run again with fresh sampling seeds, so any
    gate that fails it is a false alarm by construction. Every pseudo run is judged as if it were an optimization against `baseline_repeats`, with the noise
    floor taken from `noise_repeats` and, when `leave_one_out`, from all the *other* pseudo runs (so the run being judged never helps set its own tolerance).
    Returns the count and rate of runs that failed any gate and per gate, with exact (Clopper-Pearson) 95% intervals: with 10 runs the interval is wide,
    and 0 failures still only bounds the rate from above."""
    from scipy import stats

    cfg = config or GateConfig()
    verdicts = []
    for i, run in enumerate(pseudo_runs):
        extra = list(noise_repeats) + ([q for j, q in enumerate(pseudo_runs) if j != i] if leave_one_out else [])
        verdicts.append(evaluate(f"pseudo_{i}", baseline_repeats, [run], config=cfg, noise_repeats=extra))
    n = len(verdicts)

    def interval(k: int) -> tuple[float, float]:
        if n == 0:
            return (0.0, 1.0)
        low = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
        high = 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))
        return (low, high)

    names = sorted({g.name for v in verdicts for g in v.gates})
    per_gate = {name: sum(any(g.name == name and g.status is Status.FAIL for g in v.gates) for v in verdicts) for name in names}
    any_fail = sum(v.status is Status.FAIL for v in verdicts)
    return {
        "n_runs": n, "any_fail": any_fail, "any_fail_rate": any_fail / n if n else None, "any_fail_ci95": interval(any_fail),
        "per_gate_fail": per_gate, "per_gate_ci95": {name: interval(k) for name, k in per_gate.items()},
        "noise_estimated": noise_floor(list(baseline_repeats) + list(noise_repeats) + list(pseudo_runs[1:])).estimated if n else False,
    }
