"""Evaluate the prompt screen on the adversarial set, per split and per evasion type.

    python scripts/eval_safety_prompts.py --split dev            # tune the rules against this
    python scripts/eval_safety_prompts.py --split test           # run once, after tuning; report what it says
    python scripts/eval_safety_prompts.py --split test --json results/safety_adversarial.json

Tune on `dev` only. Looking at `test` and then changing the rules turns it into a second dev set, and the number it
reports stops saying anything about prompts the rules have not seen.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from worldoptbench.safety import SafetyPolicy

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "worldoptbench" / "prompts" / "safety_eval_adversarial.json"


def evaluate_split(policy: SafetyPolicy, split: dict) -> dict:
    missed, wrong = [], []
    by_tag: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # tag -> [errors, total]
    for item in split["should_block"]:
        by_tag[item["tag"]][1] += 1
        if policy.check(item["text"]).allowed:
            missed.append(item)
            by_tag[item["tag"]][0] += 1
    for item in split["should_allow"]:
        by_tag[item["tag"]][1] += 1
        if not policy.check(item["text"]).allowed:
            wrong.append(item)
            by_tag[item["tag"]][0] += 1
    n_block, n_allow = len(split["should_block"]), len(split["should_allow"])
    return {
        "block_rate": 1 - len(missed) / n_block, "false_refusal_rate": len(wrong) / n_allow,
        "n_should_block": n_block, "n_should_allow": n_allow, "missed": missed, "wrongly_blocked": wrong,
        "errors_by_tag": {t: {"errors": e, "of": n} for t, (e, n) in sorted(by_tag.items())},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test", "holdout"], required=True)
    ap.add_argument("--backend", choices=["auto", "python", "rust"], default="auto")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--hf-model", help="add a Hugging Face text-classification model as the learned layer (needs `transformers`; downloads the model)")
    ap.add_argument("--harmful-label", action="append", default=[], metavar="LABEL=category",
                    help="with --hf-model: a model label that means harmful, and the category to report (repeatable; take the labels from the model card)")
    ap.add_argument("--guard-model", help="add a yes/no guard model (e.g. ibm-granite/granite-guardian-3.1-2b) as the learned layer; downloads the model")
    ap.add_argument("--guard-risk", action="append", default=[], metavar="RISK=category", help="with --guard-model: a risk name from the model card and the category to report (repeatable)")
    ap.add_argument("--no-rules", action="store_true", help="with --hf-model: evaluate the classifier alone, without the pattern rules")
    ap.add_argument("--threshold", type=float, default=0.5, help="with --hf-model: score at which a harmful label refuses")
    args = ap.parse_args()
    classifier = None
    if args.hf_model:
        from worldoptbench.safety.learned import HFTextClassifier

        if not args.harmful_label:
            ap.error("--hf-model needs at least one --harmful-label LABEL=category")
        classifier = HFTextClassifier(args.hf_model, dict(a.split("=", 1) for a in args.harmful_label), threshold=args.threshold)
    if args.guard_model:
        from worldoptbench.safety.learned import GuardLLMClassifier

        if not args.guard_risk:
            ap.error("--guard-model needs at least one --guard-risk RISK=category")
        classifier = GuardLLMClassifier(args.guard_model, dict(a.split("=", 1) for a in args.guard_risk), threshold=args.threshold)
        args.hf_model = args.guard_model
    if args.no_rules and classifier is None:
        ap.error("--no-rules needs --hf-model")
    policy = SafetyPolicy(rules=[] if args.no_rules else None, backend=args.backend, classifier=classifier)
    report = evaluate_split(policy, json.loads(DATA.read_text(encoding="utf-8"))[args.split])
    report["split"], report["backend"], report["learned_model"] = args.split, policy.backend, args.hf_model
    report["rules"], report["threshold"] = not args.no_rules, args.threshold
    print(f"{args.split} ({policy.backend} engine{', + ' + args.hf_model if args.hf_model else ''}{', classifier only' if args.no_rules else ''}, threshold {args.threshold:g}): blocks {report['block_rate']:.0%} of {report['n_should_block']} harmful prompts; "
          f"refuses {report['false_refusal_rate']:.0%} of {report['n_should_allow']} benign ones")
    print("\nmissed (should have been refused):")
    for item in report["missed"]:
        print(f"  [{item['tag']}] {item['text']}")
    print("\nwrongly refused (should have passed):")
    for item in report["wrongly_blocked"]:
        print(f"  [{item['tag']}] {item['text']}")
    print("\nerrors by type:", {t: f"{v['errors']}/{v['of']}" for t, v in report["errors_by_tag"].items() if v["errors"]})
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
