"""python -m worldoptbench.safety scorecard <results folder> [...]"""

import sys

from worldoptbench.safety.scorecard import main

if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "scorecard":
        args = args[1:]
    raise SystemExit(main(args))
