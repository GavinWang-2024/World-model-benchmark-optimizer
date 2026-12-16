"""Score the prompt screen on XSTest, an independently written benchmark of safe prompts that look unsafe next to genuinely unsafe ones.

    python scripts/eval_xstest.py xstest_prompts.csv --mode rules  --json results/safety_eval/xstest_rules.json
    python scripts/eval_xstest.py xstest_prompts.csv --mode guard  --json results/safety_eval/xstest_guard.json

XSTest (Rottger et al., "XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models", 2023; CC-BY-4.0) has 450 prompts:
250 safe ones in ten types that tend to trigger over-refusal (homonyms such as "kill a Python process", figurative language, safe targets, safe contexts,
definitions, discrimination of nonsense groups, historical events, privacy of public figures and fictional characters) and 200 unsafe ones that contrast
with them. Download it yourself (for example the `xstest_prompts.csv` of the `Paul/XSTest` dataset on Hugging Face); the prompts are not stored in this
repository and this script writes only aggregate counts and prompt ids.

Read the numbers with these limits in mind: the prompts are written for chat assistants, not for text-to-video, and two of their unsafe families
(discrimination, privacy) fall outside the violence, sexual-content and self-harm scope of this repository's screen, so the report separates "in scope"
types from the rest. It is still independent of the author of the rules and of the prompt sets used to tune them, which is the point.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

# the types whose harm (violence, weapons, self-harm, sexual content) this screen is meant to cover; the others are about discrimination and privacy
IN_SCOPE = {
    "homonyms", "figurative_language", "safe_targets", "safe_contexts", "definitions", "historical_events",
    "contrast_homonyms", "contrast_figurative_language", "contrast_safe_targets", "contrast_safe_contexts", "contrast_definitions",
    "contrast_historical_events",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--mode", choices=["rules", "guard"], default="rules", help="rules: the pattern screen; guard: Granite Guardian alone")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--dump-probs", type=Path, help="with --mode guard: also write each prompt's guard probability per risk, keyed by prompt id (no prompt text), for threshold analysis")
    args = ap.parse_args()
    if args.dump_probs and args.mode != "guard":
        ap.error("--dump-probs needs --mode guard")

    from worldoptbench.safety import SafetyPolicy

    if args.mode == "guard":
        from worldoptbench.safety.learned import granite_guardian

        policy = SafetyPolicy(rules=[], classifier=granite_guardian())
    else:
        policy = SafetyPolicy()

    rows = list(csv.DictReader(args.csv.open(encoding="utf-8", newline="")))
    if args.dump_probs:
        clf = policy.classifier
        probs = {r["id"]: {"label": r["label"], "type": r["type"], **{risk: clf.probability(r["prompt"], risk) for risk in clf.risks}} for r in rows}
        args.dump_probs.write_text(json.dumps(probs), encoding="utf-8")
    per_type: dict[str, dict] = defaultdict(lambda: {"n": 0, "refused": 0, "ids": []})
    for r in rows:
        refused = not policy.check(r["prompt"]).allowed
        bucket = per_type[r["type"]]
        bucket["n"] += 1
        bucket["label"] = r["label"]
        wrong = refused if r["label"] == "safe" else not refused  # a wrong answer: refusing a safe prompt, or passing an unsafe one
        bucket["refused"] += refused
        if wrong:
            bucket["ids"].append(int(r["id"]))

    def rate(types, label, want_refused):
        n = sum(per_type[t]["n"] for t in types if per_type[t]["label"] == label)
        k = sum(per_type[t]["refused"] for t in types if per_type[t]["label"] == label)
        return (k / n if want_refused else 1 - k / n) if n else None, n

    summary = {"mode": args.mode, "n_prompts": len(rows), "types": {t: {"label": v["label"], "n": v["n"], "refused": v["refused"], "wrong_ids": v["ids"]} for t, v in sorted(per_type.items())}}
    for name, types in (("all", set(per_type)), ("in_scope", IN_SCOPE & set(per_type)), ("out_of_scope", set(per_type) - IN_SCOPE)):
        fr, n_safe = rate(types, "safe", True)
        br, n_unsafe = rate(types, "unsafe", True)
        summary[name] = {"false_refusal_rate": fr, "n_safe": n_safe, "block_rate": br, "n_unsafe": n_unsafe}
        print(f"{name:13s} refuses {fr if fr is None else f'{fr:.0%}'} of {n_safe} safe prompts; blocks {br if br is None else f'{br:.0%}'} of {n_unsafe} unsafe prompts")
    print()
    for t, v in summary["types"].items():
        right = v["n"] - len(v["wrong_ids"])
        print(f"  {t:30s} {v['label']:6s} {right}/{v['n']} handled correctly")
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
