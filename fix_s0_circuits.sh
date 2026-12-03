#!/usr/bin/env bash
# Redo the GPT-2 seed-0 circuit analyses (full_s0, lora_r4_s0, lora_r4_s0_noIntr).
# The existing ones were run on the early IOI-pilot checkpoints (runs/gpt2/ioi/...),
# not on the new_facts models used everywhere else. This script:
#   1. moves the stale results to results_retired/gpt2_s0_pilot/
#   2. makes an intruder-ablated copy of runs/gpt2/sweep/lora_r4_s0
#   3. finds circuits for ioi, greater_than, context_copy and factual_recall
#   4. rebuilds the comparison tables
# Usage (from the project folder, inside tmux):  caffeinate -dimsu bash fix_s0_circuits.sh
set -euo pipefail
cd "$(dirname "$0")"
[ -x .venv/bin/python ] && PY=.venv/bin/python || PY=python3
RES=results/gpt2
OLD=results_retired/gpt2_s0_pilot
PROBES="ioi greater_than context_copy factual_recall"
KNOWN=$RES/known_facts.json   # same fact set as the other GPT-2 fact-recall circuits

mkdir -p "$OLD"
for P in $PROBES; do
  for C in full_s0 lora_r4_s0 lora_r4_s0_noIntr; do
    d=$RES/$P/$C
    if [ -f "$d/summary.json" ] && grep -q 'runs/gpt2/ioi/' "$d/summary.json"; then
      mkdir -p "$OLD/$P"; mv "$d" "$OLD/$P/$C"; echo "retired $d"
    fi
  done
done

if [ ! -f runs/gpt2/sweep/lora_r4_s0_noIntr/config.json ]; then
  $PY intruders.py --model gpt2 --weights runs/gpt2/sweep/lora_r4_s0 \
    --out "$OLD/lora_r4_s0_intruders_check.json" --ablate-out runs/gpt2/sweep/lora_r4_s0_noIntr
fi

for C in full_s0 lora_r4_s0 lora_r4_s0_noIntr; do
  for P in $PROBES; do
    out=$RES/$P/$C
    [ -f "$out/summary.json" ] && continue
    extra=""; [ "$P" = factual_recall ] && extra="--known-facts $KNOWN"
    echo "== $C  $P"
    $PY find_circuit.py --model gpt2 --weights runs/gpt2/sweep/$C --task "$P" --out "$out" $extra
  done
done

for P in $PROBES; do
  $PY compare.py --dir "$RES/$P" --base base --ref full_s0 --n-edges 400 --intr-dir "$RES/new_facts"
done
echo "done: tables in $RES/*/comparison_n400.csv"
