"""Compare the Python and Rust safety engines: decisions must agree; report time per prompt on short and
adversarially long input.

    python scripts/bench_safety.py            # prints a table; --json writes it to results/safety_bench.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from worldoptbench.safety import SafetyPolicy

ROOT = Path(__file__).resolve().parents[1]
EVAL = json.loads((ROOT / "worldoptbench" / "prompts" / "safety_eval_set.json").read_text(encoding="utf-8"))


def per_call_us(policy: SafetyPolicy, text: str, repeats: int) -> float:
    samples = []
    for _ in range(5):
        started = time.perf_counter()
        for _ in range(repeats):
            policy.check(text)
        samples.append((time.perf_counter() - started) / repeats * 1e6)
    return statistics.median(samples)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    py, rs = SafetyPolicy(backend="python"), SafetyPolicy(backend="rust")
    prompts = EVAL["should_block"] + EVAL["should_allow"]
    disagree = [t for t in prompts if py.check(t).as_dict() != rs.check(t).as_dict()]
    cases = {
        "short prompts (eval set, mean)": None,
        "one 4,000-char benign prompt": "a red ball rolls down a ramp. " * 133,
        "one 4,000-char adversarial prompt": ("a " * 1990) + "man",
    }
    rows = {}
    for name, text in cases.items():
        if text is None:
            p = statistics.fmean(per_call_us(py, t, 200) for t in prompts)
            r = statistics.fmean(per_call_us(rs, t, 200) for t in prompts)
        else:
            p, r = per_call_us(py, text, 20), per_call_us(rs, text, 20)
        rows[name] = {"python_us": p, "rust_us": r, "speedup": p / r}
        print(f"{name:38s} python {p:9.1f} us   rust {r:9.1f} us   {p / r:5.1f}x")
    print(f"decisions that differ on the evaluation set: {len(disagree)}")
    if args.json:
        out = ROOT / "results" / "safety_bench.json"
        out.write_text(json.dumps({"rows": rows, "disagreements": disagree}, indent=2), encoding="utf-8")
        print("wrote", out)
    return 1 if disagree else 0


if __name__ == "__main__":
    raise SystemExit(main())
