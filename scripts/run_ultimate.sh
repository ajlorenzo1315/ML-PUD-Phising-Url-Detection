#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -f .venv/bin/activate && -z "${VIRTUAL_ENV:-}" ]]; then source .venv/bin/activate; fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" OLLAMA_HOST=127.0.0.1:11434
export OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1
if [[ "${1:-}" == --plan ]]; then
  shift
  exec bash scripts/run_all.sh --demo --mode fast --extended --dry-run --device cuda --strategies S06 "$@"
fi
python -c 'import torch; assert torch.cuda.is_available(), "Install CUDA PyTorch first"; print(torch.cuda.get_device_name(0))'
python -m pip install -e '.[gpu,extended]'
if ! command -v ollama >/dev/null; then
  echo 'Install Ollama from https://ollama.com/download/linux then rerun.' >&2; exit 1
fi
if ! curl --noproxy '*' -fsS http://127.0.0.1:11434/api/version >/dev/null; then
  mkdir -p results/ollama
  ollama serve >results/ollama/server.log 2>&1 &
  server=$!
  trap 'kill "$server" 2>/dev/null || true' EXIT
  for i in {1..30}; do
    if curl --noproxy '*' -fsS http://127.0.0.1:11434/api/version >/dev/null 2>&1; then break; fi
    sleep 1
  done
fi
python scripts/download_extended.py
bash scripts/run_all.sh --mode fast --extended --extended-checkpoints models/checkpoints/extended.json --device cuda --strategies S06 --jobs 8 --epochs 2 --trials 5 --folds 3 --pretrained-batch 4 --prompt-batch 1 --pretrained-length 128 --download-weights --storage research "$@"
