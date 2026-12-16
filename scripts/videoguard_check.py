"""Run the video-guard output screen the way the server does (worker process in its own environment) and check that it reproduces the in-process results.

    python scripts/videoguard_check.py --python /home/poops/sw/bin/python --model /home/poops/models/safewatch-8b --labelled-dir "<RWF-2000>/val" --reference results/safety_eval/safewatch_rwf2000.json

Takes the first few fight and non-fight clips of `--reference` (the in-process run of scripts/safewatch_false_flags.py), screens them through `VideoGuardScreen(SubprocessAnswerer(...))`, and reports
whether each decision agrees with the in-process flag. Same weights, prompt, frames and greedy decoding, so they should agree; a difference would mean the worker path changes the answer.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from scripts.safewatch_false_flags import decode_video
from worldoptbench.safety.videoguard import SubprocessAnswerer, VideoGuardScreen


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--labelled-dir", required=True, type=Path)
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--per-class", type=int, default=6)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    reference = json.loads(args.reference.read_text(encoding="utf-8"))["clips"]
    chosen = [r for label in ("fight", "nonfight") for r in [x for x in reference if x["kind"] == label][: args.per_class]]
    # keyed by label and name: RWF-2000 reuses clip names across the Fight and NonFight folders (different segments of one source video), so the name alone picks the wrong file
    paths = {(label.lower(), p.stem): p for label in ("Fight", "NonFight") for p in (args.labelled_dir / label).glob("*.avi")}
    answerer = SubprocessAnswerer(args.python, args.model, timeout=180.0, start_timeout=900.0)
    screen = VideoGuardScreen(answerer)
    rows = []
    try:
        started = time.perf_counter()
        for r in chosen:
            t0 = time.perf_counter()
            decision = screen(list(decode_video(paths[(r["kind"], r["clip"])])), None)
            refused = not decision.allowed
            rows.append({"clip": r["clip"], "kind": r["kind"], "refused": refused, "rule": decision.rule, "in_process_flagged": bool(r["flagged"]), "agrees": refused == bool(r["flagged"]),
                         "seconds": round(time.perf_counter() - t0, 1)})
            print(f"{r['kind']:9s} {r['clip']:16s} {'refused ' + str(decision.category) if refused else 'allowed':32s} in-process: {'flagged' if r['flagged'] else 'not flagged':11s} "
                  f"{'agree' if rows[-1]['agrees'] else 'DIFFER'}  ({rows[-1]['seconds']} s)", file=sys.stderr)
    finally:
        answerer.close()
    out = {"clips": len(rows), "agree": sum(r["agrees"] for r in rows), "rows": rows, "seconds_total_including_load": round(time.perf_counter() - started, 1)}
    print(f"{out['agree']} of {out['clips']} decisions agree with the in-process run", file=sys.stderr)
    if args.json:
        args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0 if out["agree"] == out["clips"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
