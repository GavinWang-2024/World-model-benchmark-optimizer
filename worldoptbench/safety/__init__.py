"""Safety for world models.

Two families live here, in separate modules.

Content safety, for what the model is asked to make and what it makes:
* `content`: refuse requests that ask the model to simulate harm (violence, sexual content, self-harm, weapons), with a native
  Rust engine. Used by `worldserve`.
* `frames`: a zero-shot CLIP screen for the generated frames (the output hook), also usable with models that take no text.
* `provenance`: a signed, tamper-evident manifest that ties generated frames to the model and stack that made them.

Trust in the model itself, for deciding whether a world model can be relied on:
* `horizon`, `gates`, `scorecard`: whether an optimized model still behaves like the original (physics, drift, divergence over
  the horizon, policy ranking), judged against the baseline's own noise.
  `python -m worldoptbench.safety scorecard <results folder>` produces the verdicts.
* `uncertainty`: novelty (is this state unlike the training data?) and disagreement (do predictions of one future agree?), and
  how far a forecast can be believed.
* `planning`: what goes wrong when a planner acts on the model's imagination: missed constraint violations, late warnings,
  selection regret, and the optimizer's curse.
* `robustness`: how far small perturbations of the input move the output, against the model's own sampling noise.

`from worldoptbench.safety import SafetyPolicy` and the other content names keep working as before. SAFETY.md explains
what each part measures and what it cannot.
"""

from worldoptbench.safety import planning, robustness, uncertainty
from worldoptbench.safety.content import (
    ALLOWED,
    Rule,
    SafetyAudit,
    SafetyDecision,
    SafetyPolicy,
    SafetyRefusal,
    evaluate,
    normalize,
    normalize_readings,
)
from worldoptbench.safety.frames import ClipFrameScreen, evaluate_frames
from worldoptbench.safety.gates import GateConfig, GateResult, NoiseFloor, Status, Verdict
from worldoptbench.safety.gates import evaluate as evaluate_optimization
from worldoptbench.safety.horizon import Horizon, divergence_horizon, skill_horizon
from worldoptbench.safety.provenance import VerifyResult, make_manifest, verify_manifest
from worldoptbench.safety.report import SafetyReport, build_report
from worldoptbench.safety.scorecard import Scorecard, build_scorecard, load_runs

__all__ = [
    "ALLOWED", "ClipFrameScreen", "GateConfig", "GateResult", "Horizon", "NoiseFloor", "Rule", "SafetyAudit",
    "SafetyDecision", "SafetyPolicy", "SafetyRefusal", "SafetyReport", "Scorecard", "Status", "Verdict", "VerifyResult",
    "build_report", "build_scorecard", "divergence_horizon", "evaluate", "evaluate_frames", "evaluate_optimization", "load_runs",
    "make_manifest", "normalize", "normalize_readings", "planning", "robustness", "skill_horizon", "uncertainty", "verify_manifest",
]
