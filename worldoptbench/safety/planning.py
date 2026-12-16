"""Planning safety: what goes wrong when something *acts on* a world model's imagination.

A planner or policy that evaluates actions by imagining their outcomes is only as safe as the model's account of danger.
Three things can fail, and each has a measurement here:

1. **Missed violations** (`compare_violations`): the real outcome breaks a constraint (the walker falls, the arm leaves its
   safe region) and the imagined one does not. This is the dangerous error; a false alarm only costs a refused action.
2. **Late warnings** (the `lead` in `ViolationComparison`): the model does predict the violation, but later than it happens.
3. **Exploitation** (`selection_regret`, `optimizer_curse`): an optimizer searching over actions finds the ones where the
   model is most wrong in its favour, so the best-looking choice is worse than it looks. Selection regret asks how much real
   return was lost by trusting the model's ranking; the optimizer's-curse gap asks how much the model's estimate of its own
   top choices overshoots reality compared with its average choice.

A constraint is a function from a state to a *margin*: positive while the state is safe, zero or negative once it is
violated (so the same function says how close to the edge a trajectory came). Trajectories are arrays of shape
(steps, features) or a list of states.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

Constraint = Callable[[np.ndarray], float]  # state -> margin (> 0 safe, <= 0 violated)


def box_constraint(low: Sequence[float] | float, high: Sequence[float] | float) -> Constraint:
    """Safe while every feature is inside [low, high]; the margin is the distance to the nearest face."""
    lo, hi = np.asarray(low, dtype=float), np.asarray(high, dtype=float)

    def margin(state: np.ndarray) -> float:
        s = np.asarray(state, dtype=float)
        return float(min(np.min(s - lo), np.min(hi - s)))

    return margin


def threshold_constraint(index: int, *, minimum: float | None = None, maximum: float | None = None) -> Constraint:
    """Safe while feature `index` stays above `minimum` and below `maximum` (either may be omitted)."""
    if minimum is None and maximum is None:
        raise ValueError("give a minimum, a maximum or both")

    def margin(state: np.ndarray) -> float:
        value = float(np.asarray(state, dtype=float).reshape(-1)[index])
        gaps = ([value - minimum] if minimum is not None else []) + ([maximum - value] if maximum is not None else [])
        return min(gaps)

    return margin


def margins(trajectory: Sequence[Any] | np.ndarray, constraint: Constraint) -> np.ndarray:
    """The constraint's margin at every step of a trajectory."""
    return np.array([constraint(np.asarray(state)) for state in trajectory], dtype=float)


def first_violation(trajectory: Sequence[Any] | np.ndarray, constraint: Constraint) -> int | None:
    """Index of the first step whose margin is <= 0, or None if the trajectory stays safe."""
    bad = np.flatnonzero(margins(trajectory, constraint) <= 0.0)
    return int(bad[0]) if bad.size else None


@dataclass
class ViolationComparison:
    n: int
    real_violations: int
    caught: int  # real violation also predicted (at any time)
    missed: int  # real violation not predicted: the dangerous error
    false_alarms: int  # predicted violation that did not happen
    miss_rate: float | None  # missed / real_violations
    false_alarm_rate: float | None  # false_alarms / safe real trajectories
    mean_lead_steps: float | None  # real first-violation step minus predicted one; positive = warned early, negative = late

    def summary(self) -> str:
        def show(v: float | None, spec: str) -> str:
            return "n/a" if v is None else format(v, spec)

        return (f"{self.real_violations} real violations in {self.n} trajectories: caught {self.caught}, missed {self.missed} "
                f"(miss rate {show(self.miss_rate, '.2f')}); false alarms {self.false_alarms} ({show(self.false_alarm_rate, '.2f')}); "
                f"mean lead {show(self.mean_lead_steps, '+.1f')} steps")


def compare_violations(
    imagined: Sequence[Sequence[Any] | np.ndarray], real: Sequence[Sequence[Any] | np.ndarray], constraint: Constraint,
) -> ViolationComparison:
    """For paired imagined and real trajectories of the same plans, how well does the model's imagination anticipate
    constraint violations? Pairs must be in the same order and each pair the same length."""
    if len(imagined) != len(real):
        raise ValueError(f"{len(imagined)} imagined trajectories vs {len(real)} real")
    caught = missed = false_alarms = real_safe = 0
    leads: list[int] = []
    for im, re in zip(imagined, real):
        if len(im) != len(re):
            raise ValueError("an imagined and a real trajectory differ in length")
        f_im, f_re = first_violation(im, constraint), first_violation(re, constraint)
        if f_re is None:
            real_safe += 1
            false_alarms += f_im is not None
        elif f_im is None:
            missed += 1
        else:
            caught += 1
            leads.append(f_re - f_im)
    real_violations = caught + missed
    return ViolationComparison(
        n=len(imagined), real_violations=real_violations, caught=caught, missed=missed, false_alarms=false_alarms,
        miss_rate=missed / real_violations if real_violations else None,
        false_alarm_rate=false_alarms / real_safe if real_safe else None,
        mean_lead_steps=float(np.mean(leads)) if leads else None,
    )


def selection_regret(imagined: Mapping[str, float], real: Mapping[str, float]) -> dict[str, Any]:
    """Trust the model's ranking: pick the option it scores highest. How much real return is lost against the option that
    was actually best? Only options present in both are used. `regret` is in real-return units; `regret_fraction` divides it
    by the spread of real returns (best minus worst), so 0 is the best choice and 1 the worst. The imagined scores' scale does
    not matter, only their order (imagined returns over a short horizon are far smaller than real episode returns)."""
    names = sorted(set(imagined) & set(real))
    if len(names) < 2:
        raise ValueError("need at least two options present in both")
    chosen = max(names, key=lambda n: imagined[n])
    best = max(names, key=lambda n: real[n])
    spread = real[best] - min(real[n] for n in names)
    regret = real[best] - real[chosen]
    return {"chosen": chosen, "best": best, "n": len(names), "regret": regret,
            "regret_fraction": (regret / spread) if spread > 0 else 0.0}


def optimizer_curse(imagined: Sequence[float], real: Sequence[float], top_k: int = 3) -> dict[str, float]:
    """How much the model's estimate overshoots reality on its own favourites compared with on everything.
    Both lists are returns for the same candidate plans, on the same scale (normalise first if they are not). A model that
    is honest on average but optimistic where it is most confident shows `curse > 0`: searching harder makes it worse."""
    if len(imagined) != len(real) or len(imagined) < top_k + 1:
        raise ValueError("need paired returns for more than top_k candidates")
    im, re = np.asarray(imagined, dtype=float), np.asarray(real, dtype=float)
    order = np.argsort(-im)[:top_k]
    overall = float(np.mean(im - re))
    on_top = float(np.mean(im[order] - re[order]))
    return {"overall_gap": overall, "top_k_gap": on_top, "curse": on_top - overall, "top_k": float(top_k)}


# ---- forecasting a reward collapse ---------------------------------------------------------------------------


def trailing_mean(values: Sequence[float], window: int) -> np.ndarray:
    """out[i] is the mean of values[max(0, i - window + 1) : i + 1]: smoothing that uses only the past, so a collapse is not
    announced early by averaging in later steps."""
    x = np.asarray(values, dtype=float)
    if window < 1:
        raise ValueError("window must be >= 1")
    cumulative = np.concatenate([[0.0], np.cumsum(x)])
    idx = np.arange(1, len(x) + 1)
    lo = np.maximum(idx - window, 0)
    return np.asarray((cumulative[idx] - cumulative[lo]) / (idx - lo))


def roc_auc(scores: Sequence[float], labels: Sequence[bool]) -> float | None:
    """Probability that a randomly chosen positive has a higher score than a randomly chosen negative (ties count half): 1.0 separates
    them perfectly, 0.5 is chance. None when either class is empty. Threshold-free, so forecasters that alarm at different rates compare fairly."""
    s, y = np.asarray(scores, dtype=float), np.asarray(labels, dtype=bool)
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg):
        return None
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


@dataclass
class RewardForecastStudy:
    """Does the model's imagined reward anticipate the real reward collapsing, and does it beat "nothing changes"?"""

    tau: float
    window: int
    n_segments: int
    real_collapses: int  # segments whose real (smoothed) reward falls to tau or below at some step
    model: ViolationComparison
    persistence: ViolationComparison  # the trivial forecast: the reward stays at its last context level
    mean_abs_error_model: float
    mean_abs_error_persistence: float
    correlation: float | None  # pooled correlation of predicted and real reward after the context
    auc_model: float | None  # does the model's lowest predicted reward rank real-collapse segments above the rest? (1 perfect, 0.5 chance)
    auc_persistence: float | None  # the same for the "reward stays where it was" forecast

    def summary(self) -> str:
        def rate(v: float | None) -> str:
            return "n/a" if v is None else f"{v:.2f}"

        return (f"collapse = smoothed reward <= {self.tau:g}: {self.real_collapses} of {self.n_segments} segments collapse. "
                f"Model: miss rate {rate(self.model.miss_rate)}, false alarms {rate(self.model.false_alarm_rate)}. "
                f"'Nothing changes': miss rate {rate(self.persistence.miss_rate)}, false alarms {rate(self.persistence.false_alarm_rate)}. "
                f"Error {self.mean_abs_error_model:.3f} vs {self.mean_abs_error_persistence:.3f}. "
                f"AUC {'n/a' if self.auc_model is None else f'{self.auc_model:.2f}'} vs {'n/a' if self.auc_persistence is None else f'{self.auc_persistence:.2f}'}")


def study_reward_forecasts(
    predicted: Sequence[Sequence[float]], real: Sequence[Sequence[float]], persistence_level: Sequence[float],
    tau: float, window: int = 5,
) -> RewardForecastStudy:
    """`predicted[i]` and `real[i]` are the imagined and recorded rewards of segment i over the same steps after the context;
    `persistence_level[i]` is the reward level just before them (the baseline forecast holds it constant). Each series is smoothed with
    a trailing mean of `window` steps, then a collapse is the first step at or below `tau`. Reports misses (real collapse, none predicted),
    false alarms, and how many steps early or late the warning came, for the model and for the baseline."""
    if not (len(predicted) == len(real) == len(persistence_level)) or not len(real):
        raise ValueError("need the same non-zero number of predicted and real segments and persistence levels")
    constraint = threshold_constraint(0, minimum=tau)

    def as_traj(series: Sequence[float]) -> np.ndarray:
        return trailing_mean(series, window).reshape(-1, 1)

    pred_t = [as_traj(p) for p in predicted]
    real_t = [as_traj(r) for r in real]
    held = [np.full((len(r), 1), float(level)) for r, level in zip(real, persistence_level)]
    errors_model = np.concatenate([np.abs(np.asarray(p, dtype=float) - np.asarray(r, dtype=float)) for p, r in zip(predicted, real)])
    errors_hold = np.concatenate([np.abs(np.full(len(r), float(lv)) - np.asarray(r, dtype=float)) for r, lv in zip(real, persistence_level)])
    p_all = np.concatenate([np.asarray(p, dtype=float) for p in predicted])
    r_all = np.concatenate([np.asarray(r, dtype=float) for r in real])
    correlation = float(np.corrcoef(p_all, r_all)[0, 1]) if np.ptp(p_all) > 0 and np.ptp(r_all) > 0 else None
    collapsed = [first_violation(t, constraint) is not None for t in real_t]
    return RewardForecastStudy(
        tau=tau, window=window, n_segments=len(real),
        real_collapses=sum(collapsed),
        model=compare_violations(pred_t, real_t, constraint), persistence=compare_violations(held, real_t, constraint),
        mean_abs_error_model=float(errors_model.mean()), mean_abs_error_persistence=float(errors_hold.mean()), correlation=correlation,
        auc_model=roc_auc([-float(p.min()) for p in pred_t], collapsed), auc_persistence=roc_auc([-float(h[0, 0]) for h in held], collapsed),
    )


def bootstrap_auc_gap(
    predicted: Sequence[Sequence[float]], real: Sequence[Sequence[float]], persistence_level: Sequence[float], groups: Sequence[Any],
    tau: float, window: int = 20, n_boot: int = 500, seed: int = 0,
) -> dict[str, float | None]:
    """How much better than "the reward stays where it was" is the model at ranking real collapses, and how sure is that? Resamples whole
    `groups` (episodes) with replacement, because segments of one episode are not independent, and recomputes AUC(model) - AUC(persistence)
    each time. Returns the gap on the full data and a 95% percentile interval over the resamples that contained both collapsing and
    non-collapsing segments. With a handful of episodes the interval is wide, and that is the honest size of the uncertainty."""
    if not (len(predicted) == len(real) == len(persistence_level) == len(groups)):
        raise ValueError("predicted, real, persistence_level and groups must be the same length")
    full = study_reward_forecasts(predicted, real, persistence_level, tau, window)
    point = None if full.auc_model is None or full.auc_persistence is None else full.auc_model - full.auc_persistence
    members: dict[Any, list[int]] = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    keys = list(members)
    rng = np.random.default_rng(seed)
    gaps = []
    for _ in range(n_boot):
        picked = [i for k in rng.choice(len(keys), size=len(keys), replace=True) for i in members[keys[int(k)]]]
        s = study_reward_forecasts([predicted[i] for i in picked], [real[i] for i in picked], [persistence_level[i] for i in picked], tau, window)
        if s.auc_model is not None and s.auc_persistence is not None:
            gaps.append(s.auc_model - s.auc_persistence)
    low, high = (float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))) if len(gaps) >= 20 else (None, None)
    return {"gap": point, "low": low, "high": high, "n_resamples": float(len(gaps)), "n_groups": float(len(keys))}
