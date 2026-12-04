#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
experiment=/mnt/experiments/FJPT_3090_20261129
exec "${FJPT_PYTHON:-/home/youthk/.local/share/venvs/llm-cu130-py312/bin/python}" -B -u "$src/forage.py" \
    --base "${FJPT_BASE:-/mnt/experiments/MINICPM5_1B_NATURAL_V22_20261125/model/777abd79fbb0d0d60c7c7b6d69d3f2c904b2f987}" \
    --stream "${FJPT_STREAM:-$experiment/data/stream_v4_3000.json}" --bench "${FJPT_BENCH:-$experiment/data/prepared-v4.json}" "$@"
