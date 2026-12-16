"""A safety scorecard: for every optimization in a results folder, is it safe to ship, and how far ahead?

    python -m worldoptbench.safety scorecard results/sweep_long \\
        --returns results/policy_ranking/imagined_returns.json --truth results/policy_ranking/true_returns.json \\
        --alias bf16=bf16_autocast --alias int8_cuda_graphs=int8_weight_only --markdown results/safety_scorecard.md

Folder layout it understands (what `scripts/sweep_dreamer.py` writes): `<name>.json` is a run; `<name>_0.json`,
`<name>_1.json`, ... are its repeats, used instead of `<name>.json` when `<name>.json` also exists. The folder must contain
the baseline (`--baseline`, default `baseline`); its repeats give the noise floor every other optimization is held to.

Ranking data (`--returns`, `--truth`) is the policy-ranking experiment: `--returns` maps a configuration to the imagined
return of each policy, `--truth` holds the real simulator's returns. A configuration is looked up by its label, then
by `--alias`, then with a trailing `_cuda_graphs` removed (CUDA graphs replay the same computation, so the model's
answers are the underlying configuration's). Anything not found is reported as unverified rather than guessed.

The verdict per optimization is PASS only when every gate passes; one failure makes it FAIL; a gate that could not be
measured leaves it UNVERIFIED. A PASS means "no detectable harm in what was measured", not "safe": see SAFETY.md.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from worldoptbench.safety.gates import (
    GateConfig,
    GateResult,
    NoiseFloor,
    Status,
    Verdict,
    evaluate,
    longest_horizon_curve,
    mean_policy_returns,
    noise_floor,
    ranking_gate,
    run_skill,
)

_REPEAT = re.compile(r"^(?P<base>.+)_(?P<index>\d+)$")

# Deliberately destructive configurations (the low-rank factorization at 5% and 25% of full rank wrecks a trained model). A scorecard
# that cannot fail them cannot be trusted to fail anything: on the barely-trained smoke checkpoint the 5% control passed every gate,
# which showed that checkpoint carried no information. Runs with these labels are treated as positive controls when present.
DEFAULT_CONTROLS = ("low_rank_0.05", "low_rank_0.25")
# Any run named low_rank_<fraction> is a graded control: the same defect at a chosen severity (the fraction of the full rank kept). Running several
# severities turns "can the gates fail at all?" into "how mild a defect can they catch?" (see Scorecard.detection_limit).
_GRADED = re.compile(r"^low_rank_(?P<fraction>\d*\.?\d+)$")


def severity(label: str) -> float | None:
    """The fraction of full rank a graded control keeps (smaller is more destructive), or None if `label` is not one."""
    m = _GRADED.match(label)
    return float(m["fraction"]) if m else None


def load_runs(directory: Path) -> dict[str, list[list[dict[str, Any]]]]:
    """{optimization label: [rows of each repeat]} from a results folder."""
    files = {p.stem: p for p in Path(directory).glob("*.json")}
    repeats: dict[str, list[tuple[int, Path]]] = {}
    for stem, path in files.items():
        m = _REPEAT.match(stem)
        if m and m["base"] in files:  # a repeat only when the un-numbered file exists too ("latent_noise_0" is a config)
            repeats.setdefault(m["base"], []).append((int(m["index"]), path))
    runs: dict[str, list[list[dict[str, Any]]]] = {}
    for stem, path in files.items():
        m = _REPEAT.match(stem)
        if m and m["base"] in files:
            continue
        paths = [p for _, p in sorted(repeats[stem])] if stem in repeats else [path]
        loaded = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
        runs[stem] = [rows for rows in loaded if isinstance(rows, list) and rows and isinstance(rows[0], dict) and "horizon" in rows[0]]
        if not runs[stem]:
            del runs[stem]
    return runs


def identical_runs(runs: Mapping[str, Sequence[Sequence[Mapping[str, Any]]]]) -> list[list[str]]:
    """Groups of labels whose first repeat has the same skill and error curve to 7 digits. Two different optimizations should not
    produce the same numbers: it usually means one was silently skipped (a missing package, an unmet requirement) and the run
    is a copy of the one underneath it, which a scorecard would otherwise report as a clean pass. CUDA graphs replaying the same
    computation are a legitimate case, so this is a note to read, not an error."""
    groups: dict[tuple[float, float], list[str]] = {}
    for label, repeats in runs.items():
        curve = longest_horizon_curve(repeats[0])
        skill = run_skill(repeats[0])
        if curve is None or skill is None:
            continue
        groups.setdefault((round(skill, 7), round(float(curve[1].sum()), 6)), []).append(label)
    return [sorted(g) for g in groups.values() if len(g) > 1]


@dataclass
class Scorecard:
    baseline: str
    noise: NoiseFloor
    verdicts: list[Verdict] = field(default_factory=list)
    config: GateConfig = field(default_factory=GateConfig)
    identical: list[list[str]] = field(default_factory=list)
    controls: list[str] = field(default_factory=list)

    @property
    def gates_can_fail(self) -> bool | None:
        """Did at least one positive control FAIL? True: the gates can tell a destroyed model from a sound one on this data. False: every
        control passed or could not be judged, so PASS verdicts here carry no information. None: no control was run, which is unknown."""
        results = [v.status for v in self.verdicts if v.optimization in self.controls]
        if not results:
            return None
        return any(r is Status.FAIL for r in results)

    @property
    def detection_limit(self) -> dict[str, Any] | None:
        """From the graded controls: which severities the gates caught and which they missed, mildest to most severe. `mildest_caught` is the
        mildest defect (largest fraction kept) that failed any gate; `severest_missed` the most destructive one that passed every gate. When the
        two are in the expected order (everything at least as severe as `mildest_caught` is caught) the detection limit is clean; a defect missed
        even though a milder one was caught is reported as `inconsistent`. None when fewer than two graded controls were run."""
        graded: list[tuple[float, Verdict]] = []
        for v in self.verdicts:
            fraction = severity(v.optimization) if v.optimization in self.controls else None
            if fraction is not None:
                graded.append((fraction, v))
        graded.sort(key=lambda item: -item[0])  # mildest (most rank kept) first
        if len(graded) < 2:
            return None
        caught = [(f, v.optimization) for f, v in graded if v.status is Status.FAIL]
        missed = [(f, v.optimization) for f, v in graded if v.status is not Status.FAIL]
        mildest_caught = caught[0] if caught else None
        severest_missed = missed[-1] if missed else None
        inconsistent = mildest_caught is not None and any(f < mildest_caught[0] for f, _ in missed)  # a more destructive defect slipped through
        return {
            "caught": [label for _, label in caught], "missed": [label for _, label in missed],
            "mildest_caught": None if mildest_caught is None else mildest_caught[1],
            "severest_missed": None if severest_missed is None else severest_missed[1], "inconsistent": inconsistent,
        }

    @property
    def candidates(self) -> list[Verdict]:
        return [v for v in self.verdicts if v.optimization not in self.controls]

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": self.baseline,
            "noise_floor": self.noise.__dict__,
            "config": self.config.__dict__,
            "identical_runs": self.identical,
            "controls": self.controls,
            "gates_can_fail": self.gates_can_fail,
            "detection_limit": self.detection_limit,
            "verdicts": [
                {
                    "optimization": v.optimization, "status": v.status.value, "speedup": v.speedup, "n_repeats": v.n_repeats,
                    "safe_horizon_seconds": None if v.horizon is None else v.horizon.seconds,
                    "safe_horizon_censored": None if v.horizon is None else v.horizon.censored,
                    "gates": [{"name": g.name, "status": g.status.value, "value": g.value, "threshold": g.threshold, "detail": g.detail} for g in v.gates],
                }
                for v in self.verdicts
            ],
        }

    def to_markdown(self) -> str:
        n = self.noise.n_repeats
        lines = [
            f"# Safety scorecard (baseline `{self.baseline}`, {n} repeat{'s' if n != 1 else ''})",
            "",
            ("Each optimization is compared with the unoptimized model on simulator skill, drift, how long its error stays within "
             "the baseline's run-to-run noise, and (where measured) whether it still ranks policies like the real simulator. "
             "PASS means no detectable harm in what was measured, not that it is safe."),
            "",
        ]
        if self.noise.degenerate:
            lines += [
                ("> The baseline's repeats are identical (same seeds, a deterministic replay), so they measure timing noise, not sampling noise. "
                 "Only the fixed minimum tolerances were applied, and a gate fails only when it exceeds them by "
                 f"{self.config.fixed_fail_factor:g}x; a smaller excess is `unverified`. "
                 "Re-run the baseline with other seeds and pass it as `--reseed` to estimate the noise."),
                "",
            ]
        elif not self.noise.estimated:
            lines += [
                ("> The baseline has fewer than two repeats, so run-to-run noise could not be estimated: only the fixed minimum tolerances were applied, "
                 f"and a gate fails only when it exceeds them by {self.config.fixed_fail_factor:g}x; a smaller excess is `unverified`."),
                "",
            ]
        can_fail = self.gates_can_fail
        if can_fail is False:
            lines += [
                ("> **These gates could not fail on this data.** "
                 + ", ".join(f"`{c}`" for c in self.controls if any(v.optimization == c for v in self.verdicts))
                 + " is a deliberately destructive setting that should be caught, and it was not. Every PASS below therefore carries no information: "
                   "the model, the scenarios or the tolerances cannot tell a damaged model from a sound one."),
                "",
            ]
        elif can_fail is True:
            lines += [
                ("> Positive controls behaved as they should: "
                 + ", ".join(f"`{v.optimization}` {v.status.value}" for v in self.verdicts if v.optimization in self.controls)
                 + ". The gates can tell a destroyed model from a sound one on this data."),
                "",
            ]
        else:
            lines += ["> No positive control was run, so it is unknown whether these gates can fail on this data (see `DEFAULT_CONTROLS`).", ""]
        limit = self.detection_limit
        if limit is not None:
            caught = limit["mildest_caught"]
            if caught is None:
                lines += [f"> Detection limit: none of the graded controls ({', '.join(f'`{c}`' for c in limit['missed'])}) failed a gate.", ""]
            elif not limit["missed"]:
                lines += [f"> Detection limit: every graded control failed a gate, down to the mildest tested, `{caught}`; milder damage was not tested.", ""]
            else:
                note = " The ordering is inconsistent (a more destructive defect passed while a milder one failed), so the limit is not clean." if limit["inconsistent"] else ""
                lines += [f"> Detection limit: the gates caught defects down to `{caught}` and missed `{', '.join(limit['missed'])}`. Damage at or below that mildness is undetected here.{note}", ""]
        if self.identical:
            groups = "; ".join(" = ".join(f"`{x}`" for x in g) for g in self.identical)
            lines += [
                (f"> Identical results: {groups}. Different optimizations should not give the same numbers; if one of these was meant to "
                 "change the model, check it was actually applied (a skipped module leaves a copy of the run underneath it)."),
                "",
            ]
        lines += ["| optimization | verdict | speedup | skill drop | drift worsening | stays matching | ranking |", "|---|---|---|---|---|---|---|"]

        def cell(v: Verdict, name: str, fmt: str) -> str:
            g = next((g for g in v.gates if g.name == name), None)
            if g is None or g.status is Status.UNVERIFIED:
                return "unverified"
            mark = "" if g.status is Status.PASS else " **FAIL**"
            if g.value is None:
                return "unverified"
            if name == "horizon" and v.horizon is not None:
                return v.horizon.describe() + mark
            return format(g.value, fmt) + mark

        for v in sorted(self.verdicts, key=lambda x: (x.optimization in self.controls, x.status.value, x.optimization)):
            speed = "n/a" if v.speedup is None else f"{v.speedup:.2f}x"
            unverified = [g.name for g in v.gates if g.status is Status.UNVERIFIED]
            verdict = v.status.value.upper() + (f" ({', '.join(unverified)})" if v.status is Status.UNVERIFIED and unverified else "")
            label = f"{v.optimization} (positive control)" if v.optimization in self.controls else v.optimization
            lines.append(
                f"| {label} | {verdict} | {speed} | {cell(v, 'physics', '+.3f')} | {cell(v, 'drift', '+.4f')} "
                f"| {cell(v, 'horizon', '')} | {cell(v, 'ranking', '.2f')} |"
            )
        cands = self.candidates
        counts = {s: sum(v.status is s for v in cands) for s in Status}
        lines += ["", f"{counts[Status.PASS]} pass, {counts[Status.FAIL]} fail, {counts[Status.UNVERIFIED]} unverified of {len(cands)} candidates"
                      + (f" (not counting {len(self.verdicts) - len(cands)} positive control{'s' if len(self.verdicts) - len(cands) != 1 else ''})." if len(cands) != len(self.verdicts) else "."), ""]
        fails = [(v, g) for v in cands for g in v.gates if g.status is Status.FAIL]
        if fails:
            lines += ["## Failures", ""] + [f"- **{v.optimization}**, {g.name}: {g.detail}" for v, g in fails] + [""]
        return "\n".join(lines)


def _lookup(label: str, table: Mapping[str, Any], aliases: Mapping[str, str], baseline: str = "baseline") -> Any:
    # CUDA graphs replay the same computation, so a graphed configuration answers like the one underneath it
    # (plain "cuda_graphs" is the baseline's own computation)
    stripped = re.sub(r"_?cuda_graphs$", "", label) or baseline
    for key in (label, aliases.get(label), stripped, aliases.get(stripped)):
        if key is not None and key in table:
            return table[key]
    return None


def build_scorecard(
    runs: Mapping[str, Sequence[Sequence[Mapping[str, Any]]]], *, baseline: str = "baseline", config: GateConfig | None = None,
    truth: Mapping[str, Any] | None = None, imagined: Mapping[str, Mapping[str, Any]] | None = None,
    aliases: Mapping[str, str] | None = None, reseed: Sequence[str] = (), controls: Sequence[str] | None = None,
) -> Scorecard:
    if baseline not in runs:
        raise KeyError(f"no baseline run '{baseline}' (found: {sorted(runs)})")
    cfg = config or GateConfig()
    aliases = aliases or {}
    base_repeats = runs[baseline]
    missing = [r for r in reseed if r not in runs]
    if missing:
        raise KeyError(f"reseed run(s) {missing} not found (found: {sorted(runs)})")
    noise_repeats = [rows for label in reseed for rows in runs[label]]
    if controls is None:  # the default controls plus any graded run present (low_rank_<fraction>)
        controls = [*DEFAULT_CONTROLS, *sorted(label for label in runs if severity(label) is not None and label not in DEFAULT_CONTROLS)]
    chosen = [c for c in controls if c in runs and c != baseline and c not in reseed]
    card = Scorecard(baseline, noise_floor(list(base_repeats) + noise_repeats), config=cfg, identical=identical_runs(runs), controls=chosen)
    truth_means = mean_policy_returns(truth) if truth else None
    base_found = _lookup(baseline, imagined, aliases, baseline) if imagined else None
    base_imagined = mean_policy_returns(base_found) if base_found else None
    for name, repeats in sorted(runs.items()):
        if name == baseline or name in reseed:
            continue
        ranking: GateResult | None = None
        if truth_means is not None and imagined is not None:
            found = _lookup(name, imagined, aliases, baseline)
            ranking = ranking_gate(truth_means, mean_policy_returns(found) if found else None, cfg, baseline=base_imagined)
        card.verdicts.append(evaluate(name, base_repeats, repeats, config=cfg, ranking=ranking, noise_repeats=noise_repeats))
    return card


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m worldoptbench.safety scorecard", description="Safety scorecard for a folder of benchmark results.")
    ap.add_argument("directory", type=Path)
    ap.add_argument("--baseline", default="baseline")
    ap.add_argument("--returns", type=Path, help="imagined policy returns per configuration (policy_ranking/imagined_returns.json)")
    ap.add_argument("--truth", type=Path, help="real-simulator policy returns (policy_ranking/true_returns.json)")
    ap.add_argument("--alias", action="append", default=[], metavar="LABEL=KEY", help="map a result label to its key in --returns")
    ap.add_argument("--json", type=Path, help="write the full scorecard as JSON")
    ap.add_argument("--markdown", type=Path, help="write the scorecard as Markdown")
    ap.add_argument("--reseed", action="append", default=[], metavar="LABEL", help="a baseline run made with other seeds, used only to estimate sampling noise (repeatable)")
    ap.add_argument("--control", action="append", default=None, metavar="LABEL", help="a deliberately destructive run that the gates must fail (repeatable; default: low_rank_0.05 and low_rank_0.25 when present)")
    ap.add_argument("--noise-k", type=float, default=GateConfig.noise_k)
    args = ap.parse_args(argv)

    truth = json.loads(args.truth.read_text(encoding="utf-8")) if args.truth else None
    if truth and "returns" in truth:
        truth = truth["returns"]
    imagined = json.loads(args.returns.read_text(encoding="utf-8")) if args.returns else None
    aliases = dict(a.split("=", 1) for a in args.alias)
    card = build_scorecard(load_runs(args.directory), baseline=args.baseline, config=GateConfig(noise_k=args.noise_k),
                           truth=truth, imagined=imagined, aliases=aliases, reseed=args.reseed, controls=args.control)
    text = card.to_markdown()
    print(text)
    if args.markdown:
        args.markdown.write_text(text, encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(card.to_dict(), indent=2), encoding="utf-8")
    if card.gates_can_fail is False:
        return 2  # the scorecard cannot be trusted on this data: more important than any single verdict
    return 1 if any(v.status is Status.FAIL for v in card.candidates) else 0


if __name__ == "__main__":
    raise SystemExit(main())
