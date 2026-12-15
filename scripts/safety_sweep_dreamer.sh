#!/usr/bin/env bash
# The runs the safety scorecard needs on one checkpoint: the baseline, two baselines with other latent-sampling seeds
# (the noise floor), and each candidate. Then:
#   python -m worldoptbench.safety scorecard results/safety_smoke --reseed reseed
#   bash scripts/safety_sweep_dreamer.sh <checkpoint-logdir> [dreamerv3-torch clone] [out dir]
set -euo pipefail
PYTHON="${PYTHON:-python}"
CK="${1:?checkpoint logdir}"; REPO="${2:-$HOME/dreamerv3-torch}"; OUT="${3:-results/safety_smoke}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p "$OUT"
run() {  # run <name> <flags...>
  local name="$1"; shift
  echo ">> $name"; "$PYTHON" scripts/run_dreamer.py --checkpoint "$CK" --repo "$REPO" --baseline "$OUT/baseline.json" --out "$OUT/$name.json" "$@" 2>&1 | tail -1
}
"$PYTHON" scripts/run_dreamer.py --checkpoint "$CK" --repo "$REPO" --out "$OUT/baseline.json" 2>&1 | tail -1
run reseed_0 --sampling-seed-offset 1
run reseed_1 --sampling-seed-offset 2
cp "$OUT/reseed_0.json" "$OUT/reseed.json"   # the scorecard groups reseed_N under reseed when reseed.json exists
run cuda_graphs --cuda-graphs
run gumbel_cuda_graphs --gumbel --cuda-graphs
run tensorrt_cuda_graphs --tensorrt --cuda-graphs
run gumbel_fused_cuda_graphs --gumbel --gumbel-fused --cuda-graphs
run bf16_cuda_graphs --precision bfloat16 --cuda-graphs
run int8_cuda_graphs --quantize int8_weight_only --cuda-graphs
run onnx_runtime --onnx-runtime
