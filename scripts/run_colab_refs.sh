#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRIVE="/content/drive/MyDrive"
if [[ ! -d "$DRIVE" ]]; then
  echo "Google Drive must be mounted at $DRIVE" >&2
  exit 1
fi

export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"

DEPENDENCIES='import pyarrow.parquet, safetensors, accelerate, huggingface_hub
from transformers import Qwen3_5ForCausalLM'
if ! python3 -c "$DEPENDENCIES" >/dev/null 2>&1; then
  python3 -m pip install -q -U transformers accelerate safetensors pyarrow huggingface_hub
  python3 -c "$DEPENDENCIES"
fi

LOCK="/tmp/fjpt-3090-device0.lock"
if [[ -e "$LOCK" ]] && ! flock -n "$LOCK" rm -f -- "$LOCK"; then
  echo "Could not clear the idle FJPT CUDA lock at $LOCK" >&2
  exit 1
fi

exec python3 -B -u "$ROOT/scripts/eval_references.py" \
  --allow-any-cuda \
  --save-root "$DRIVE/fjpt_colab/v15_references" \
  --model-cache-dir /content/hf_ref_models \
  --clean-model-cache "$@"
