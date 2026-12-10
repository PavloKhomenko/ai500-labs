#!/usr/bin/env bash
set -euo pipefail

LAB="$(cd "$(dirname "$0")/.." && pwd)"
cd "$LAB"
[ -d /kaggle/working ] && export LAB3_OUTPUT_DIR="${LAB3_OUTPUT_DIR:-/kaggle/working/outputs}"
OUT="${LAB3_OUTPUT_DIR:-$LAB/outputs}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$LAB/src${PYTHONPATH:+:$PYTHONPATH}"

SEED="${SEED:-42}"
MICRO_R1="${MICRO_R1:-8}"
MICRO_R2="${MICRO_R2:-8}"
MICRO_R3="${MICRO_R3:-4}"

secret() {
  python - "$1" <<'PY' 2>/dev/null || true
import sys
from kaggle_secrets import UserSecretsClient
print(UserSecretsClient().get_secret(sys.argv[1]))
PY
}

wandb_env() {
  for name in WANDB_API_KEY WANDB_ENTITY WANDB_BASE_URL; do
    if [ -z "${!name:-}" ]; then
      value="$(secret "$name")"
      [ -n "$value" ] && export "$name=$value"
    fi
  done
  if [ -z "${WANDB_API_KEY:-}" ]; then
    echo "no WANDB_API_KEY (env or Kaggle secret): logging offline to $OUT/wandb"
    export WANDB_MODE=offline
  fi
  export WANDB_DIR="$OUT"
  mkdir -p "$OUT/part2/logs"
}

micro() { local v="MICRO_$1"; echo "${!v}"; }

train() {
  local r="$1" gpu="${2:-${GPU:-0}}"
  CUDA_VISIBLE_DEVICES="$gpu" python -m lab3.part2.run train "$r" --seed "$SEED" --micro_batch "$(micro "$r")" "${@:3}"
}

pipeline() {
  local r="$1" gpu="${2:-${GPU:-0}}"
  CUDA_VISIBLE_DEVICES="$gpu" python -m lab3.part2.run check "$r"
  train "$r" "$gpu"
  CUDA_VISIBLE_DEVICES="$gpu" python -m lab3.part2.run predict "$r" --seed "$SEED"
}

parallel() {
  local a="$1" b="$2" status=0
  if [ "$(python -c 'import torch; print(torch.cuda.device_count())')" -lt 2 ]; then
    echo "one GPU: $a, then $b"
    pipeline "$a" 0 && pipeline "$b" 0
    return
  fi
  pipeline "$a" 0 > "$OUT/part2/logs/$a-s$SEED.log" 2>&1 &
  local pa=$!
  pipeline "$b" 1 > "$OUT/part2/logs/$b-s$SEED.log" 2>&1 &
  local pb=$!
  echo "$a on GPU 0 (pid $pa), $b on GPU 1 (pid $pb); logs in $OUT/part2/logs/"
  wait "$pa" || { echo "$a failed"; status=1; }
  wait "$pb" || { echo "$b failed"; status=1; }
  tail -n 5 "$OUT/part2/logs/$a-s$SEED.log" "$OUT/part2/logs/$b-s$SEED.log"
  return $status
}

case "${1:-}" in
  setup)
    nvidia-smi -L || true
    python -m pip install -q -e "$LAB"
    python -c "import torch, transformers, peft; print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__)"
    python -c "import torch; assert torch.cuda.is_available(), 'no GPU: turn on the GPU accelerator'; print('GPUs:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
    wandb_env
    python -c "import os; print('wandb:', os.environ.get('WANDB_MODE', 'online'))"
    ;;
  test) python -m pytest -q tests/test_readouts.py ;;
  check) wandb_env; CUDA_VISIBLE_DEVICES="${GPU:-0}" python -m lab3.part2.run check "${2:?readout}" "${@:3}" ;;
  timing) wandb_env; train "${2:?readout}" "${GPU:-0}" --max_steps "${3:-20}" ;;
  train) wandb_env; train "${2:?readout}" "${GPU:-0}" "${@:3}" ;;
  predict) wandb_env; CUDA_VISIBLE_DEVICES="${GPU:-0}" python -m lab3.part2.run predict "${2:?readout}" --seed "$SEED" ;;
  run) wandb_env; pipeline "${2:?readout}" ;;
  r1r3) wandb_env; parallel R1 R3 ;;
  evaluate) wandb_env; CUDA_VISIBLE_DEVICES="${GPU:-0}" python -m lab3.part2.run evaluate "${@:2}" --seed "$SEED" ;;
  *) cat <<USAGE
usage: $0 COMMAND           (env: SEED=$SEED GPU=0 MICRO_R1=$MICRO_R1 MICRO_R2=$MICRO_R2 MICRO_R3=$MICRO_R3)
  setup                     install the package, read the W&B secrets
  test                      CPU tests of the R1/R3 masks on a tiny model
  check R1|R3               mask, packing, order and batching checks on Qwen3-0.6B
  timing R1|R3 [steps]      a short training run (default 20 steps), not saved as a run
  train R1|R2|R3            one epoch with LoRA, adapter and head saved, W&B artifact
  predict R0|R1|R2|R3       val and test predictions, also with reversed options
  run R1|R3                 check + train + predict on one GPU
  r1r3                      run R1 on GPU 0 and R3 on GPU 1 in parallel (Kaggle 2xT4)
  evaluate R0 R1 R2 R3      temperatures, accuracy, ECE, flip rate, reliability diagrams
USAGE
     exit 1 ;;
esac
