#!/usr/bin/env bash
# Layer-targeted intruder removal on existing sweep checkpoints (no training).
#   bash run_layer_test.sh Qwen/Qwen2.5-0.5B
# For each LoRA run, removes intruders only in (a) all layers, (b) early MLP layers, (c) late MLP layers,
# (d) attention only, and measures every ability. Results: results/<model>/layer_test/<cond>_<part>.json
set -euo pipefail
MODEL=${1:-Qwen/Qwen2.5-0.5B}
EARLY=${EARLY:-1-7}
LATE=${LATE:-8-23}
CONDS=${CONDS:-"lora_r4_s0 lora_r4_s1 lora_r4_s2 lora_r16_s0 lora_r16_s1 lora_r16_s2"}
TAG=$(basename "$MODEL")
OUT=results/$TAG/layer_test
KNOWN=results/$TAG/known_facts_v2.json
mkdir -p "$OUT"
for C in $CONDS; do
  W=runs/$TAG/sweep/$C
  [ -f "$W/config.json" ] || { echo "missing checkpoint $W, skipping"; continue; }
  for PART in all early_mlp late_mlp attn; do
    [ -f "$OUT/${C}_$PART.json" ] && continue
    case $PART in
      all)       EXTRA="" ;;
      early_mlp) EXTRA="--layers $EARLY --kinds mlp" ;;
      late_mlp)  EXTRA="--layers $LATE --kinds mlp" ;;
      attn)      EXTRA="--kinds attn" ;;
    esac
    echo "== $C: remove intruders in $PART"
    python sweep.py --model "$MODEL" --weights "$W" --known "$KNOWN" --scales 0 $EXTRA --out "$OUT/${C}_$PART.json"
  done
done
echo done
