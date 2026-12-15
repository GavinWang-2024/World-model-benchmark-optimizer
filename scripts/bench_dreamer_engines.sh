#!/usr/bin/env bash
# End-to-end Dreamer timing for the imagination-step engines, same standard set for every row.
#   bash scripts/bench_dreamer_engines.sh <checkpoint-logdir> [dreamerv3-torch clone]
# Nothing else may use the GPU while this runs. Results go to results/engines/.
set -euo pipefail
PYTHON="${PYTHON:-python}"
CK="${1:?checkpoint logdir}"; REPO="${2:-$HOME/dreamerv3-torch}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
OUT=results/engines; mkdir -p "$OUT"
run() {  # run <name> <flags...>
  local name="$1"; shift
  "$PYTHON" scripts/run_dreamer.py --checkpoint "$CK" --repo "$REPO" --baseline "$OUT/baseline.json" --out "$OUT/$name.json" "$@" 2>&1 | tail -3
}
"$PYTHON" scripts/run_dreamer.py --checkpoint "$CK" --repo "$REPO" --out "$OUT/baseline.json" 2>&1 | tail -3
run graphs --cuda-graphs
run tensorrt_graphs --tensorrt --cuda-graphs
run gumbel_graphs --gumbel --cuda-graphs
run gumbel_fused_graphs --gumbel --gumbel-fused --cuda-graphs
run onnx_runtime --onnx-runtime
run gumbel_eager --gumbel
run gumbel_fused_eager --gumbel --gumbel-fused
