"""python -m worldoptbench.safety scorecard <results folder> [...]     (the optimization scorecard)
python -m worldoptbench.safety report <config.json>                    (everything in one report)"""

import sys

if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "report":
        from worldoptbench.safety.report import main as report_main

        raise SystemExit(report_main(args[1:]))
    from worldoptbench.safety.scorecard import main

    if args and args[0] == "scorecard":
        args = args[1:]
    raise SystemExit(main(args))
