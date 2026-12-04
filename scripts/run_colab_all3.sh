#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRIVE_ROOT="/content/drive/MyDrive/fjpt_colab"
OMNI_EXTRACT="/content/omni_v3_1b"

if [ ! -d "/content/drive/MyDrive" ]; then
  echo "ERROR: Google Drive is not mounted at /content/drive/MyDrive" >&2
  exit 1
fi

if ! pgrep -f "run_fjpt.py" >/dev/null 2>&1; then
  rm -f /tmp/fjpt-3090-device0.lock
fi

if ! command -v zstd >/dev/null 2>&1; then
  apt-get -qq update && apt-get -qq install -y zstd
fi

python3 -c "import pyarrow, safetensors, accelerate; from transformers import Qwen3_5ForCausalLM" >/dev/null 2>&1 || \
  python3 -m pip install -q -U transformers accelerate safetensors pyarrow huggingface-hub

if [ ! -f "${OMNI_EXTRACT}/minicpm5_v8/tokenizer.json" ]; then
  OMNI_ARCHIVE="$(find /content/drive/MyDrive -name 'OMNI_PHYSICS_CORPUS_V3_1B_50K_20261128.tar.zst' -print -quit)"
  if [ -z "${OMNI_ARCHIVE}" ]; then
    echo "ERROR: OMNI_PHYSICS_CORPUS_V3_1B_50K_20261128.tar.zst not found in /content/drive/MyDrive" >&2
    exit 1
  fi
  echo "[setup] Extracting ${OMNI_ARCHIVE} -> ${OMNI_EXTRACT} ..."
  mkdir -p "${OMNI_EXTRACT}"
  tar --zstd -xf "${OMNI_ARCHIVE}" -C "${OMNI_EXTRACT}"
fi

OMNI_DIR="$(dirname "$(find "${OMNI_EXTRACT}" -name 'tokenizer.json' -print -quit)")"
echo "[setup] Using canonical 29-bank OMNI dir: ${OMNI_DIR}"

export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"

format_progress() {
  python3 -u -c '
import json, sys
for line in sys.stdin:
    try:
        r = json.loads(line)
    except Exception:
        sys.stdout.write(line)
        sys.stdout.flush()
        continue
    ev = r.get("event")
    if ev == "step":
        s = r["step"]
        if s <= 5 or s % 50 == 0:
            gb = r.get("peak_reserved_bytes", 0) / 1e9
            sec = r["seconds"]
            lim = r.get("step_limit", 2.0)
            aln = r["vec_align"]
            co3 = r["high_rank_co"]
            bmx = r["fb_blend_max"]
            print(
                f"  step {s:4d}/3000 | {sec:.2f}s | VRAM={gb:.1f}GB"
                f" | lim={lim:.2f} | align={aln:.4f}"
                f" | co3={co3:+.4f} | blend_max={bmx:.3f}",
                flush=True,
            )
    else:
        sys.stdout.write(line)
        sys.stdout.flush()
'
}

run_stage() {
  local tag="$1"
  local model="$2"
  local rev="$3"
  local extra_flag="$4"
  local save_dir="${DRIVE_ROOT}/${tag}"

  if [ -f "${save_dir}/hf-export/FJPT_EXPORT.json" ]; then
    echo "================================================================"
    echo "[skip] ${tag} (${model}) already completed at ${save_dir}"
    echo "================================================================"
    return 0
  fi

  echo "================================================================"
  echo "[start] ${tag}: ${model} @ ${rev} -> ${save_dir}"
  echo "================================================================"
  mkdir -p "${save_dir}"

  local vram_gb
  vram_gb="$(python3 -c 'import torch; print(int(torch.cuda.get_device_properties(0).total_memory // 1_000_000_000))')"
  local mem_args=()
  local mmap_dir=""
  if [ "${vram_gb}" -ge 70 ]; then
    echo "[config] Detected ${vram_gb}GB GPU -> using --in-memory-master --probe-batch 4"
    mem_args=(--in-memory-master --probe-batch 4)
  else
    mmap_dir="/content/master_mmap_${tag}"
    rm -rf "${mmap_dir}"
    echo "[config] Detected ${vram_gb}GB GPU -> using --master-mmap-dir ${mmap_dir} --probe-batch 2 (VRAM ~15-18GB)"
    mem_args=(--master-mmap-dir "${mmap_dir}" --probe-batch 2)
  fi

  local args=(
    --model "${model}"
    --revision "${rev}"
    --omni-dir "${OMNI_DIR}"
    --save-dir "${save_dir}"
    "${mem_args[@]}"
    --steps 3000
    --eval-every 1000
    --allow-any-cuda
    --auto-resume
    --export-hf
  )
  if [ -n "${extra_flag}" ]; then
    args+=("${extra_flag}")
  fi

  python3 -B -u "${ROOT}/scripts/run_fjpt.py" "${args[@]}" | format_progress
  if [ -n "${mmap_dir}" ]; then
    rm -rf "${mmap_dir}"
  fi
}

# 1. MiniCPM5-1B-Base (~1.1h on A100; Step 0 V15 baseline already recorded in repo)
run_stage "final_minicpm5_1b_3000" "openbmb/MiniCPM5-1B-Base" "777abd79fbb0d0d60c7c7b6d69d3f2c904b2f987" "--skip-step0-eval"

# 2. IFM/K2-Horizon-3.7B (~5.0h on A100; full V15 at 0, 1000, 2000, 3000)
run_stage "final_k2_37b_3000" "IFM/K2-Horizon-3.7B" "pretrain_1100000" ""

# 3. Qwen/Qwen3.5-4B-Base (~5.0h on A100; full V15 at 0, 1000, 2000, 3000)
run_stage "final_qwen35_4b_3000" "Qwen/Qwen3.5-4B-Base" "daa9c16f371249f9ad1c75a9ed6f956c08ea08f5" ""

echo "ALL 3 FJPT FINAL RUNS COMPLETED SUCCESSFULLY!"
