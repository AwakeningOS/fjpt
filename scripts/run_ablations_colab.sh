#!/usr/bin/env bash
# MODE=full bash scripts/run_ablations_colab.sh includes the second training seed.
# MODE=core runs the first seed, diagnostics, ablations, profile and paired tests.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONTENT="$(realpath -e "${PLAN_A_CONTENT_ROOT:-/content}")"
DRIVE_MYDRIVE="$CONTENT/drive/MyDrive"
DRIVE_ROOT="$DRIVE_MYDRIVE/fjpt_colab"
PLAN_ROOT="$DRIVE_ROOT/fjpt_plan_a"
OMNI_EXTRACT="$CONTENT/omni_v3_1b"
STREAM_CACHE="$CONTENT/stream_cache_minicpm5_1b.json"
HF_CACHE="$CONTENT/hf_cache"
PYTHON="${PYTHON:-python3}"
MODE="${MODE:-full}"
DEVICE="${PLAN_A_DEVICE:-cuda}"
STEPS="${PLAN_A_STEPS:-3000}"
EVAL_EVERY="${PLAN_A_EVAL_EVERY:-1000}"
PROFILE_STEPS="${PLAN_A_PROFILE_STEPS:-50}"
DIAG_BATCHES="${PLAN_A_DIAG_BATCHES:-12}"
read -ra DIAG_STEPS <<< "${PLAN_A_DIAG_STEPS:-0 50 100 250 500}"
MODEL_1B="openbmb/MiniCPM5-1B-Base"
REV_1B="777abd79fbb0d0d60c7c7b6d69d3f2c904b2f987"

fail() { echo "ERROR: $*" >&2; exit 1; }
[[ $MODE == core || $MODE == full ]] || fail "MODE must be core or full"
[[ $DEVICE == cuda || $DEVICE == cpu ]] || fail "PLAN_A_DEVICE must be cuda or cpu"
[[ -d $DRIVE_MYDRIVE ]] || fail "Google Drive is not mounted at $DRIVE_MYDRIVE"
for value in "$STEPS" "$EVAL_EVERY" "$DIAG_BATCHES" "$PROFILE_STEPS"; do
  [[ $value =~ ^[1-9][0-9]*$ ]] || fail "Expected a positive integer, got '$value'"
done
(( ${#DIAG_STEPS[@]} > 0 )) || fail "Specify at least one diagnostic milestone"
DIAG_END=0
for value in "${DIAG_STEPS[@]}"; do
  [[ $value =~ ^(0|[1-9][0-9]*)$ ]] && (( value <= STEPS )) || fail "Invalid diagnostic milestone '$value'"
  if (( value > DIAG_END )); then DIAG_END=$value; fi
done
printf -v FINAL_SUFFIX '%06d' "$STEPS"

mkdir -p "$HF_CACHE" "$PLAN_ROOT"
exec 9>>"$PLAN_ROOT/.fjpt-plan-a.lock"
flock -n 9 || fail "Another Plan A launcher owns $PLAN_ROOT"
if [[ $DEVICE == cuda ]]; then
  flock -n /tmp/fjpt-3090-device0.lock true || fail "Another FJPT process owns the CUDA device"
else
  export CUDA_VISIBLE_DEVICES=''
fi

export CUBLAS_WORKSPACE_CONFIG=":4096:8" PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM=false HF_HOME="$HF_CACHE"
deps='import torch, pyarrow.parquet, safetensors, huggingface_hub, transformers'
if [[ $DEVICE == cuda ]]; then deps+=', accelerate, triton'; fi
if ! "$PYTHON" -c "$deps" >/dev/null 2>&1; then
  "$PYTHON" -m pip install -q transformers accelerate safetensors pyarrow huggingface-hub
  "$PYTHON" -c "$deps"
fi

FAST_MEM=(--in-memory-master --probe-batch 4)
if [[ $DEVICE == cuda ]]; then
  gpu="$("$PYTHON" -c '
import torch
if not torch.cuda.is_available():
    raise SystemExit("Plan A requires a visible CUDA GPU")
p = torch.cuda.get_device_properties(0)
print(f"{p.name}|{p.major}|{p.total_memory // 1_000_000_000}")
')"
  IFS="|" read -r gpu_name gpu_major vram_gb <<< "$gpu"
  echo "[gpu] $gpu_name, $vram_gb GB, MODE=$MODE"
  (( gpu_major >= 8 )) || [[ ${ALLOW_PRE_AMPERE:-0} == 1 ]] || fail "Select an Ampere or later BF16 GPU"
  if (( vram_gb < 20 )); then FAST_MEM=(--master-mmap-dir "$CONTENT/master_mmap_1b" --probe-batch 2); fi
fi

# Accept only one complete bank layout. The tokenizer alone may survive an interrupted extraction.
find_omni() {
  "$PYTHON" - "$OMNI_EXTRACT" "$ROOT/src/fjpt/corpus_stream.json" <<'PY'
import json, sys
from pathlib import Path
root, manifest = map(Path, sys.argv[1:])
banks = [src["path"] for src in json.loads(manifest.read_text())["sources"]]
dirs = [p.parent for p in root.rglob("tokenizer.json") if all((p.parent / b).is_file() for b in banks)]
if len(dirs) > 1:
    sys.exit(f"Multiple complete OMNI corpora in {root}: {dirs}")
if dirs:
    print(dirs[0].resolve())
PY
}
OMNI_DIR="$(find_omni)"
if [[ -z $OMNI_DIR ]]; then
  archive="$(find "$DRIVE_MYDRIVE" -type f -name OMNI_PHYSICS_CORPUS_V3_1B_50K_20261128.tar.zst -print -quit)"
  [[ -n $archive ]] || fail "OMNI V3 1B archive missing under $DRIVE_MYDRIVE"
  if ! command -v zstd >/dev/null; then apt-get -qq update && apt-get -qq install -y zstd; fi
  mkdir -p "$OMNI_EXTRACT"
  tar --zstd -xf "$archive" -C "$OMNI_EXTRACT"
  OMNI_DIR="$(find_omni)"
  [[ -n $OMNI_DIR ]] || fail "Archive has no complete OMNI bank layout"
fi
echo "[setup] OMNI=$OMNI_DIR HF cache=$HF_CACHE stream=$STREAM_CACHE"
RUNTIME=(--hf-cache-dir "$HF_CACHE" --device "$DEVICE" --allow-any-cuda)
case ${HF_HUB_OFFLINE:-0} in 1|[Yy][Ee][Ss]|[Tt][Rr][Uu][Ee]|[Oo][Nn]) RUNTIME+=(--offline);; esac
STREAM_ARGS=(--model "$MODEL_1B" --revision "$REV_1B" --omni-dir "$OMNI_DIR" --stream-cache "$STREAM_CACHE" "${RUNTIME[@]}")
stats() { "$PYTHON" -Bu "$ROOT/scripts/paired_benchmark_stats.py" "$@"; }
diagnose() { "$PYTHON" -Bu "$ROOT/scripts/run_jacobian_bp_diagnostics.py" "${STREAM_ARGS[@]}" \
  "${FAST_MEM[@]}" --target-steps "$STEPS" --diag-batches "$DIAG_BATCHES" --reuse-complete "$@"; }

format_progress() {
  "$PYTHON" -u -c '
import json, sys
for line in sys.stdin:
    try:
        r = json.loads(line)
    except ValueError:
        print(line, end="", flush=True)
        continue
    if not isinstance(r, dict) or r.get("event") != "step":
        print(line, end="", flush=True)
    elif r["step"] <= 3 or r["step"] % 50 == 0:
        print("  [{ablation}] step {step} | {seconds:.2f}s | VRAM={:.1f}GB RSS={:.1f}GB | "
              "lim={step_limit:.2f} align={vec_align:+.4f} co3={high_rank_co:+.4f} "
              "bmax={fb_blend_max:.3f} vsum={valve_sum:.1f}".format(
                  r.get("peak_reserved_bytes", 0)/1e9, r["host_rss_bytes"]/1e9, **r), flush=True)
'
}

run_ablation() {
  local stage=$1 tag=$2 ablation=$3 seed=$4
  echo "[Stage $stage] $tag"
  "$PYTHON" -Bu "$ROOT/scripts/run_ablations.py" "${STREAM_ARGS[@]}" "${FAST_MEM[@]}" \
    --ablation "$ablation" --seed "$seed" --save-dir "$PLAN_ROOT/$tag" --steps "$STEPS" \
    --eval-every "$EVAL_EVERY" --skip-step0-eval --auto-resume | format_progress
}

REFS_DIR="$PLAN_ROOT/refs_1b"
BASE_ITEMS="$REFS_DIR/minicpm5_1b/PER_ITEM_V15_000000.json"
INST_ITEMS="$REFS_DIR/references/minicpm5_1b_instruct/PER_ITEM_V15_REF.json"
echo "[Stage 1] Base and official Instruct V15"
stats eval-1b-refs --results-root "$REFS_DIR" "${RUNTIME[@]}"

EXISTING="$DRIVE_ROOT/final_minicpm5_1b_${STEPS}"
CHECKPOINT="$EXISTING/checkpoint_latest.pt"
MARKER="$EXISTING/hf-export/FJPT_EXPORT.json"
FULL_ITEMS=""
MARKER_ARGS=()
if [[ -f $MARKER || -f $CHECKPOINT ]]; then
  echo "[Stage 1b] Existing seed 20261129 at step $STEPS"
  FULL_EVAL_DIR="$PLAN_ROOT/fjpt_full_seed20261129_eval"
  FULL_ITEMS="$FULL_EVAL_DIR/PER_ITEM_V15_$FINAL_SUFFIX.json"
  if [[ -f $MARKER ]]; then
    source_args=(--model "$EXISTING/hf-export" --repo-label "$MODEL_1B" --commit "$REV_1B")
    MARKER_ARGS=(--export-marker "$MARKER")
  else
    source_args=(--model "$MODEL_1B" --revision "$REV_1B" --checkpoint "$CHECKPOINT" --checkpoint-seed 20261129)
  fi
  stats eval-model "${source_args[@]}" "${RUNTIME[@]}" --reuse-complete --step "$STEPS" \
    --label "FJPT @$STEPS (seed=20261129)" --out-eval "$FULL_EVAL_DIR/EVAL_V15_$FINAL_SUFFIX.json" \
    --out-dump "$FULL_EVAL_DIR/gsm8k_v15_$FINAL_SUFFIX.jsonl" --out-items "$FULL_ITEMS"
fi

echo "[Stage 2a] Oracle BP trajectory at steps ${DIAG_STEPS[*]}"
diagnose --save-dir "$PLAN_ROOT/diag_bp_0_$DIAG_END" --steps "$DIAG_END" \
  --diag-steps "${DIAG_STEPS[@]}" --rebuild-stale-stream-cache

if [[ ! -f $CHECKPOINT ]]; then
  run_ablation 3 abl_full_seed20261129 full 20261129
  CHECKPOINT="$PLAN_ROOT/abl_full_seed20261129/checkpoint_latest.pt"
  MARKER_ARGS=()
  if [[ -z $FULL_ITEMS ]]; then FULL_ITEMS="$PLAN_ROOT/abl_full_seed20261129/PER_ITEM_V15_$FINAL_SUFFIX.json"; fi
fi
echo "[Stage 2b] Oracle BP from $CHECKPOINT"
diagnose --save-dir "$PLAN_ROOT/diag_bp_$STEPS" --checkpoint "$CHECKPOINT" \
  --checkpoint-step "$STEPS" --checkpoint-seed 20261129 "${MARKER_ARGS[@]}"

for abl in no_jacobian random_feedback no_annealing; do
  run_ablation 3 "abl_$abl" "$abl" 20261129
done

echo "[Stage 4a] $PROFILE_STEPS-step mmap profile, 22 GB allocator cap"
# The profile measures the beginning of the full schedule, including when the smoke run is shorter.
profile_target=$(( STEPS > PROFILE_STEPS ? STEPS : PROFILE_STEPS ))
"$PYTHON" -Bu "$ROOT/scripts/run_ablations.py" "${STREAM_ARGS[@]}" \
  --ablation full --seed 20261129 --save-dir "$PLAN_ROOT/prof_mmap_22gb" --master-mmap-dir "$CONTENT/mmap_prof_scratch" \
  --steps "$PROFILE_STEPS" --target-steps "$profile_target" --eval-every "$PROFILE_STEPS" --probe-batch 2 \
  --vram-cap-gb 22 --skip-eval --auto-resume | format_progress

if [[ $MODE == full ]]; then run_ablation 4b abl_full_seed20261130 full 20261130; fi

echo "[Stage 5] Paired McNemar tests, bootstrap intervals and export"
COMP_DIR="$PLAN_ROOT/paired_comparisons"
mkdir -p "$COMP_DIR"
run_pair() {
  stats compare --items-a "$2" --items-b "$3" --output "$COMP_DIR/$1.json"
}
run_pair base_vs_fjpt_full_s1 "$BASE_ITEMS" "$FULL_ITEMS"
run_pair instruct_vs_fjpt_full_s1 "$INST_ITEMS" "$FULL_ITEMS"
run_pair base_vs_instruct "$BASE_ITEMS" "$INST_ITEMS"
for abl in no_jacobian random_feedback no_annealing; do
  items="$PLAN_ROOT/abl_${abl}/PER_ITEM_V15_$FINAL_SUFFIX.json"
  run_pair "${abl}_vs_fjpt_full_s1" "$items" "$FULL_ITEMS"
  run_pair "base_vs_${abl}" "$BASE_ITEMS" "$items"
done
if [[ $MODE == full ]]; then
  seed2_items="$PLAN_ROOT/abl_full_seed20261130/PER_ITEM_V15_$FINAL_SUFFIX.json"
  run_pair base_vs_fjpt_full_s2 "$BASE_ITEMS" "$seed2_items"
  run_pair no_jacobian_vs_fjpt_full_s2 "$PLAN_ROOT/abl_no_jacobian/PER_ITEM_V15_$FINAL_SUFFIX.json" "$seed2_items"
fi

TAR_OUT="$DRIVE_ROOT/fjpt_plan_a_results.tar.gz"
"$PYTHON" - "$PLAN_ROOT" "$TAR_OUT" "$MODE" "$EXISTING" <<'PY'
import os, sys, tarfile, tempfile
from pathlib import Path

plan, output = map(Path, sys.argv[1:3])
full = sys.argv[3] == "full"
with tempfile.TemporaryDirectory(prefix=".fjpt-export-", dir=output.parent) as staging:
    pending = Path(staging) / output.name
    with tarfile.open(pending, "w:gz", compresslevel=3) as archive:
        for p in sorted(plan.rglob("*")):
            rel = p.relative_to(plan)
            if (p.suffix not in {".json", ".jsonl"} or p.name == "stream_cache.json"
                    or any(c.startswith(".") or c in {"hf-export", "master-mmap"} for c in rel.parts)
                    or (not full and ("abl_full_seed20261130" in rel.parts or p.stem.endswith("_s2")))):
                continue
            if p.is_file():
                archive.add(p, f"fjpt_plan_a_export/plan_a/{rel}", recursive=False)
        for sub in (Path(sys.argv[4]).name, "final_k2_37b_3000", "final_qwen35_4b_3000", "v15_references"):
            directory = output.parent / sub
            for pattern in ("gsm8k_v15_*.jsonl", "EVAL_V15_*.json"):
                for p in sorted(directory.rglob(pattern)):
                    rel = p.relative_to(output.parent)
                    if p.is_file() and not any(c.startswith(".") for c in rel.parts):
                        archive.add(p, f"fjpt_plan_a_export/existing_gsm8k_dumps/{rel}", recursive=False)
    with pending.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(pending, output)
PY
echo "[complete] $TAR_OUT"
