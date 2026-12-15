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
