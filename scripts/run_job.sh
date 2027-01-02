#!/usr/bin/env bash
# Runs the Daily-Omni test with Qwen2.5-Omni-7B-AWQ.
# Creates the environment automatically on first run. Extra args are passed to testmodel.py.
set -euo pipefail

cd "$(dirname "$0")/.."
VENV=.venv-qwen

if [ ! -d "$VENV" ]; then
  echo "No $VENV found - running setup first..."
  bash scripts/setup_env.sh
fi

if [ -f "$VENV/bin/activate" ]; then
  source "$VENV/bin/activate"
else
  source "$VENV/Scripts/activate"
fi

# Fail early with a clear message instead of deep inside the script.
python -c "import torch, transformers" 2>/dev/null || {
  echo "ERROR: packages missing in $VENV. Delete $VENV and re-run, or run scripts/setup_env.sh." >&2
  exit 1
}
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || {
  echo "ERROR: PyTorch cannot see a CUDA GPU. Check the NVIDIA driver (nvidia-smi)." >&2
  exit 1
}

VIDEO_DIR="./data/daily_omni/Videos"
QA_JSON="./data/daily_omni/qa.json"
if [ ! -d "$VIDEO_DIR" ] || [ ! -f "$QA_JSON" ]; then
  echo "ERROR: dataset not found. Expected $VIDEO_DIR and $QA_JSON (data/ is not in git - copy it over)." >&2
  exit 1
fi

# Keep the ~12 GB model on this PC's local disk: the network home quota is too small.
# Override by setting HF_HUB_CACHE. If /var/tmp gets cleaned, the model re-downloads.
if [ -z "${HF_HUB_CACHE:-}" ] && [ -z "${HF_HOME:-}" ] && [ "$(uname -s)" = "Linux" ]; then
  LOCAL_HF="/var/tmp/$(id -un)-huggingface"
  mkdir -p -m 700 "$LOCAL_HF"
  if [ ! -O "$LOCAL_HF" ]; then
    echo "ERROR: $LOCAL_HF belongs to another user. Set HF_HUB_CACHE to a folder you own." >&2
    exit 1
  fi
  export HF_HUB_CACHE="$LOCAL_HF/hub"
fi

mkdir -p outputs logs
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# Put the main settings in the filenames, e.g. 20270102_010000_r0.05_minaudio0.28_interleaved
RUN_NAME="$TIMESTAMP"
PREV=""
for ARG in "$@"; do
  case "$PREV" in
    --retention_ratio) RUN_NAME+="_r$ARG" ;;
    --min_audio) RUN_NAME+="_minaudio$ARG" ;;
    --input_mode) RUN_NAME+="_$ARG" ;;
    --max_items) RUN_NAME+="_first$ARG" ;;
  esac
  if [ "$ARG" = --interleave_av ]; then RUN_NAME+="_interleaved"; fi
  PREV="$ARG"
done
LOG_FILE="logs/run_${RUN_NAME}.log"

python src/testmodel.py \
  --video_base_dir "$VIDEO_DIR" \
  --json_file_path "$QA_JSON" \
  --model_name_or_path "Qwen/Qwen2.5-Omni-7B-AWQ" \
  --input_mode "all" \
  --attn_implementation "sdpa" \
  --disable_audio_output \
  --item_results_path "outputs/qwen25_omni_7b_awq_${RUN_NAME}.jsonl" \
  "$@" 2>&1 | tee "$LOG_FILE"
