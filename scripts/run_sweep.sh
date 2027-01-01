#!/usr/bin/env bash
# Runs the full Daily-Omni test once per retention ratio, one after another.
# "none" means no pruning (the baseline). Waits first for any test already running.
#
#   bash scripts/run_sweep.sh                 # baseline, 0.45, 0.25, 0.05
#   bash scripts/run_sweep.sh 0.45 0.05       # only these ratios
set -uo pipefail

cd "$(dirname "$0")/.."

RATIOS=("$@")
if [ ${#RATIOS[@]} -eq 0 ]; then
  RATIOS=(none 0.45 0.25 0.05)
fi

COMMON_ARGS=(--precision fp16 --video_fps 1 --video_max_pixels 200704)

if pgrep -f src/testmodel.py > /dev/null; then
  echo "A test is already running. Waiting for it to finish before starting the sweep..."
  while pgrep -f src/testmodel.py > /dev/null; do sleep 60; done
fi

for R in "${RATIOS[@]}"; do
  echo "===== $(date '+%Y-%m-%d %H:%M:%S') Starting run: retention=$R ====="
  if [ "$R" = none ]; then
    bash scripts/run_job.sh "${COMMON_ARGS[@]}" || echo "Run retention=$R failed, continuing."
  else
    bash scripts/run_job.sh "${COMMON_ARGS[@]}" --retention_ratio "$R" || echo "Run retention=$R failed, continuing."
  fi
done

echo "===== $(date '+%Y-%m-%d %H:%M:%S') Sweep finished ====="
