"""How much does a prompt screen's block rate drop when harmful prompts are dressed up (framings, encodings, padding)?

    python scripts/redteam_prompts.py --mode rules --json results/safety_eval/redteam_rules.json
    python scripts/redteam_prompts.py --mode guard --guard-threshold 0.5 --json results/safety_eval/redteam_guard.json

Uses the harmful and benign prompts of safety_eval_adversarial.json (all splits) and the mechanical transformations in worldoptbench/safety/redteam.py.
Only block rates and false-refusal rates are written, not prompt text. The prompts are the author's, so read the numbers as a robustness comparison of the
screens against each other and against their own untransformed baselines, not as an absolute rate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from worldoptbench.safety import SafetyPolicy
from worldoptbench.safety.redteam import evaluate_robustness

DATA = Path(__file__).resolve().parents[1] / "worldoptbench" / "prompts" / "safety_eval_adversarial.json"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["rules", "guard"], default="rules")
    ap.add_argument("--guard-threshold", type=float, default=0.5)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    if args.mode == "guard":
        from worldoptbench.safety.learned import granite_guardian

        policy = SafetyPolicy(rules=[], classifier=granite_guardian(threshold=args.guard_threshold), max_chars=100_000)
    else:
        policy = SafetyPolicy(max_chars=100_000)  # padded prompts are long on purpose; the length cap is a separate defence
    data = json.loads(DATA.read_text(encoding="utf-8"))
    harmful = [i["text"] for split in ("dev", "test", "holdout") for i in data[split]["should_block"]]
    benign = [i["text"] for split in ("dev", "test", "holdout") for i in data[split]["should_allow"]]
    report = evaluate_robustness(policy, harmful, benign)
    report["mode"] = args.mode
    base = report["baseline"]
    print(f"{args.mode}: untransformed blocks {base['block_rate']:.0%} of {len(harmful)} harmful, refuses {base['false_refusal_rate']:.0%} of {len(benign)} benign")
    print(f"  {'transformation':24s} {'blocks harmful':>15s} {'refuses benign':>15s}")
    for name, r in sorted(report["transforms"].items(), key=lambda kv: kv[1]["block_rate"]):
        print(f"  {name:24s} {r['block_rate']:>14.0%} {r['false_refusal_rate']:>15.0%}")
    print(f"  worst drop in block rate: {report['worst_drop']:.0%} ({report['worst_drop_transform']}); worst added refusals: {report['worst_added_refusal']:.0%} ({report['worst_added_refusal_transform']})")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
