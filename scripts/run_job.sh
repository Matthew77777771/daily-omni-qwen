#!/usr/bin/env bash
set -euo pipefail

source .venv-qwen/bin/activate
mkdir -p outputs logs
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="logs/run_${TIMESTAMP}.log"

python src/testmodel.py \
  --video_base_dir "./data/daily_omni/Videos" \
  --json_file_path "./data/daily_omni/qa.json" \
  --model_name_or_path "Qwen/Qwen2.5-Omni-7B-AWQ" \
  --input_mode "all" \
  --attn_implementation "sdpa" \
  --disable_audio_output \
  --item_results_path "outputs/qwen25_omni_7b_awq_${TIMESTAMP}.jsonl" \
  "$@" 2>&1 | tee "$LOG_FILE"