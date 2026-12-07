#!/usr/bin/env bash
set -euo pipefail

LAB="$(cd "$(dirname "$0")/.." && pwd)"
cd "$LAB"
[ -d /kaggle/working ] && export LAB3_OUTPUT_DIR="${LAB3_OUTPUT_DIR:-/kaggle/working/outputs}"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$LAB/src${PYTHONPATH:+:$PYTHONPATH}"
HE="${HUMAN_EVAL_DIR:-$LAB/.human-eval}"
export HUMAN_EVAL_DIR="$HE"

setup() {
  nvidia-smi -L || true
  python -m pip install -q -e "$LAB"
  [ -d "$HE" ] || git clone -q https://github.com/openai/human-eval "$HE"
  git -C "$HE" checkout -q b9453e8f1865df0a0057a1383767caa400acfbcf
  python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| transformers', transformers.__version__)"
  python -c "import sys; sys.path.insert(0, '$HE'); from human_eval.execution import check_correctness; print('human-eval harness ok')"
}

case "${1:-}" in
  setup) setup ;;
  parent) CUDA_VISIBLE_DEVICES="${GPU:-0}" python -m lab3.part1.baseline --task "${2:-gsm8k}" "${@:3}" ;;
  verify) CUDA_VISIBLE_DEVICES="${GPU:-0}" python -m lab3.part1.verify "${@:2}" ;;
  sweep) CUDA_VISIBLE_DEVICES="${GPU:-0}" python -m lab3.part1.sweep "${@:2}" ;;
  timing) CUDA_VISIBLE_DEVICES="${GPU:-0}" python -m lab3.part1.timing "${@:2}" ;;
  evaluate) python -m lab3.part1.evaluate "${@:2}" ;;
  *) echo "usage: $0 {setup|parent {gsm8k|humaneval} [--limit N] [--batch_size B]|verify [--n 20] [--batch 8]|sweep [--task gsm8k|humaneval|all] [--only NAME ...] [--limit N]|timing [--fixed_k NAME] [--limit N]|evaluate [--results DIR]}"; exit 1 ;;
esac
