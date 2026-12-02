#!/usr/bin/env bash
# Move the results of failed conditions out of the way so they can be rerun (nothing is deleted).
#   bash retire_runs.sh gpt2 new_facts 64 256
set -euo pipefail
TAG=$1; TASK=$2; shift 2
DEST=results_retired/$TAG/$(date +%Y%m%d_%H%M%S)
for R in "$@"; do
  for d in results/$TAG/*/lora_r${R}_s* results/$TAG/$TASK/train_log_lora_r${R}_s*.json; do
    case "$d" in results/$TAG/sweep/*) continue ;; esac
    [ -e "$d" ] || continue
    mkdir -p "$DEST/$(dirname "${d#results/$TAG/}")"
    mv "$d" "$DEST/${d#results/$TAG/}"
    echo "moved $d"
  done
done
echo "retired results are in $DEST"
