#!/usr/bin/env bash
# Runs the full Daily-Omni test once per setting, one after another.
# Each setting is a retention ratio, or RATIO:MIN_AUDIO to use the minimum audio rule.
# "none" means no pruning (the baseline). Waits first for any test already running.
#
#   bash scripts/run_sweep.sh                    # the full list in SETTINGS below
#   bash scripts/run_sweep.sh 0.05 0.05:0.28     # only these settings
#   MAX_ITEMS=5 bash scripts/run_sweep.sh        # quick check: 5 questions per setting
set -uo pipefail

cd "$(dirname "$0")/.."

SETTINGS=("$@")
if [ ${#SETTINGS[@]} -eq 0 ]; then
  # Most important first, in case the sweep stops partway.
  SETTINGS=(none 0.05 0.05:0.28 0.25 0.45 0.10 0.10:0.28)
fi

COMMON_ARGS=(--precision fp16 --video_fps 1 --video_max_pixels 200704 --interleave_av)
if [ -n "${MAX_ITEMS:-}" ]; then
  COMMON_ARGS+=(--max_items "$MAX_ITEMS")
fi

if pgrep -f src/testmodel.py > /dev/null; then
  echo "A test is already running. Waiting for it to finish before starting the sweep..."
  while pgrep -f src/testmodel.py > /dev/null; do sleep 60; done
fi

FAILED=()
for SETTING in "${SETTINGS[@]}"; do
  echo "===== $(date '+%Y-%m-%d %H:%M:%S') Starting run: $SETTING ====="
  RUN_ARGS=("${COMMON_ARGS[@]}")
  if [ "$SETTING" != none ]; then
    RUN_ARGS+=(--retention_ratio "${SETTING%%:*}")
    if [[ "$SETTING" == *:* ]]; then
      RUN_ARGS+=(--min_audio "${SETTING#*:}")
    fi
  fi
  if ! bash scripts/run_job.sh "${RUN_ARGS[@]}"; then
    echo "Run $SETTING failed, continuing."
    FAILED+=("$SETTING")
  fi
done

echo "===== $(date '+%Y-%m-%d %H:%M:%S') Sweep finished. Failed runs: ${FAILED[*]:-none} ====="
