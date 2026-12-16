"""How often do the optimization gates fail a model that has not changed?

    python scripts/gate_false_alarm_rate.py results/safety_walker100k results/safety_walker100k_fp --json out.json

`results/safety_walker100k_fp/pseudo_*.json` are the unoptimized model run again with other latent-sampling seeds (`run_dreamer.py --sampling-seed-offset K`
and no optimization). Each is judged against the baseline as if it were an optimization; whatever fails is a false alarm by construction. The noise floor
comes from the reseeded baselines in the first directory plus the *other* pseudo runs, so a run never helps set its own tolerance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from worldoptbench.safety.gates import false_alarm_study
from worldoptbench.safety.scorecard import load_runs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, help="the folder with baseline and reseed runs")
    ap.add_argument("pseudo", type=Path, help="the folder of unchanged-model runs with fresh sampling seeds (pseudo_*.json)")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    base = load_runs(args.results)
    pseudo = [rows for label, repeats in sorted(load_runs(args.pseudo).items()) for rows in repeats]
    study = false_alarm_study(base["baseline"], pseudo, noise_repeats=base.get("reseed", []))
    lo, hi = study["any_fail_ci95"]
    print(f"{study['n_runs']} unchanged-model runs judged against the baseline: {study['any_fail']} failed a gate ({study['any_fail_rate']:.0%}, 95% interval {lo:.0%} to {hi:.0%})")
    for gate, k in study["per_gate_fail"].items():
        glo, ghi = study["per_gate_ci95"][gate]
        print(f"  {gate:8s} failed {k} of {study['n_runs']}   (95% interval {glo:.0%} to {ghi:.0%})")
    if args.json:
        args.json.write_text(json.dumps(study, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
