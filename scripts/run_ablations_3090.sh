#!/usr/bin/env bash
# Sequential RTX 3090 (<=22 GB VRAM) Plan A runner for FJPT review experiments.
# Do NOT launch while another GPU job owns GPU 0. Supports clean interruption and --auto-resume.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/home/youthk/.local/share/venvs/llm-cu130-py312/bin/python}"
OMNI_DIR="${OMNI_DIR:-/mnt/experiments/OMNI_PHYSICS_CORPUS_V3_1B_50K_20261128/minicpm5_v8}"
WORK_ROOT="${WORK_ROOT:-/mnt/experiments/FJPT_PLAN_A_1B_20261202}"
RESULTS_FINAL="${REPO_ROOT}/results/main_experiments"

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"

mkdir -p "${WORK_ROOT}" "${RESULTS_FINAL}/plan_a"

echo "[Plan A] Stage 1/5: Canonical V15 re-evaluation of MiniCPM5-1B Base & Instruct with per-item capture"
"${PYTHON}" -B "${REPO_ROOT}/scripts/paired_benchmark_stats.py" eval-1b-refs \
  --results-root "${RESULTS_FINAL}" \
  --device cuda

echo "[Plan A] Stage 2/5: Oracle Backpropagation Gradient & Jacobian Surrogate Diagnostics (0..500 steps)"
if [[ ! -f "${RESULTS_FINAL}/plan_a/DIAGNOSTICS_BP_JACOBIAN_500.json" ]]; then
  "${PYTHON}" -B "${REPO_ROOT}/scripts/run_jacobian_bp_diagnostics.py" \
    --model openbmb/MiniCPM5-1B-Base \
    --omni-dir "${OMNI_DIR}" \
    --save-dir "${WORK_ROOT}/diag_bp_500" \
    --steps 500 \
    --diag-steps 0 50 100 250 500 \
    --diag-batches 12 \
    --probe-batch 2 \
    --device cuda
  cp -f "${WORK_ROOT}/diag_bp_500/DIAGNOSTICS_BP_JACOBIAN.json" "${RESULTS_FINAL}/plan_a/DIAGNOSTICS_BP_JACOBIAN_500.json"
fi

run_ablation() {
  local mode="$1"
  local seed="$2"
  local tag="$3"
  local run_dir="${WORK_ROOT}/${tag}"
  echo "[Plan A] Running ablation=${mode} seed=${seed} -> ${run_dir}"
  "${PYTHON}" -B "${REPO_ROOT}/scripts/run_ablations.py" \
    --ablation "${mode}" \
    --seed "${seed}" \
    --model openbmb/MiniCPM5-1B-Base \
    --omni-dir "${OMNI_DIR}" \
    --save-dir "${run_dir}" \
    --steps 3000 \
    --eval-every 1000 \
    --probe-batch 2 \
    --skip-step0-eval \
    --auto-resume \
    --device cuda
  mkdir -p "${RESULTS_FINAL}/plan_a/${tag}"
  cp -f "${run_dir}"/EVAL_V15_*.json "${run_dir}"/PER_ITEM_V15_*.json "${run_dir}/RUN_CONTRACT.json" "${RESULTS_FINAL}/plan_a/${tag}/"
}

echo "[Plan A] Stage 3/5: Subtractive Ablation — No Jacobian (seed 20261129)"
run_ablation "no_jacobian" 20261129 "1b_no_jacobian_s20261129"

echo "[Plan A] Stage 4/5: Subtractive Ablation — Fixed Random Feedback / DFA (seed 20261129)"
run_ablation "random_feedback" 20261129 "1b_random_feedback_s20261129"

echo "[Plan A] Stage 5/5: Subtractive Ablation — No Annealing (seed 20261129) + FJPT Full Seed-2 / mmap audit"
run_ablation "no_annealing" 20261129 "1b_no_annealing_s20261129"
run_ablation "full" 20261202 "1b_fjpt_full_s20261202"

echo "[Plan A] Computing paired bootstrap & exact McNemar statistics"
for tag in 1b_no_jacobian_s20261129 1b_random_feedback_s20261129 1b_no_annealing_s20261129 1b_fjpt_full_s20261202; do
  for step in 002000 003000; do
    "${PYTHON}" -B "${REPO_ROOT}/scripts/paired_benchmark_stats.py" compare \
      --items-a "${RESULTS_FINAL}/minicpm5_1b/PER_ITEM_V15_000000.json" \
      --items-b "${RESULTS_FINAL}/plan_a/${tag}/PER_ITEM_V15_${step}.json" \
      --output "${RESULTS_FINAL}/plan_a/PAIRED_BASE_vs_${tag}_${step}.json"
  done
done

"${PYTHON}" -B "${REPO_ROOT}/scripts/paired_benchmark_stats.py" compare \
  --items-a "${RESULTS_FINAL}/plan_a/1b_no_jacobian_s20261129/PER_ITEM_V15_002000.json" \
  --items-b "${RESULTS_FINAL}/plan_a/1b_fjpt_full_s20261202/PER_ITEM_V15_002000.json" \
  --output "${RESULTS_FINAL}/plan_a/PAIRED_NOJAC_vs_FULL_002000.json"

echo "[Plan A] All stages complete."
