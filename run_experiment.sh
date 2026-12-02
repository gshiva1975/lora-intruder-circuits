#!/usr/bin/env bash
# Full experiment for one model and one fine-tuning task.
#   bash run_experiment.sh gpt2 ioi
#   bash run_experiment.sh Qwen/Qwen2.5-0.5B ioi "factual_recall context_copy"
# Arguments: MODEL  FINE-TUNING TASK  "OFF-TASK PROBES" (space-separated, or "none")
#   off-task probes measure forgetting: greater_than (GPT-2 only), factual_recall, context_copy
# Override with env vars, e.g.  RANKS="4 64" SEEDS=0 STEPS=300 bash run_experiment.sh gpt2 ioi
# Everything is resumable: finished runs are skipped.
# CLEAN_CHECKPOINTS=1 deletes each fine-tuned checkpoint once all its analyses are done (saves disk).
set -euo pipefail
MODEL=${1:-gpt2}
TASK=${2:-ioi}
PROBES=${3:-"greater_than factual_recall context_copy"}
[ "$PROBES" = none ] && PROBES=""
RANKS=${RANKS:-"1 4 16 64 256"}
SEEDS=${SEEDS:-"0 1 2"}
STEPS=${STEPS:-500}
DEVICE=${DEVICE:-}
FULL_LR=${FULL_LR:-}      # e.g. 1e-5 (finetune.py default)
LORA_LR=${LORA_LR:-}      # e.g. 2e-4 (finetune.py default)
LORA_LRS=${LORA_LRS:-}    # per-rank override, e.g. "64:2e-4 256:5e-5" (takes precedence over LORA_LR)
lr_for () { local p; for p in $LORA_LRS; do [ "${p%%:*}" = "$1" ] && { echo "${p#*:}"; return; }; done; echo "$LORA_LR"; }
LORA_ALPHA=${LORA_ALPHA:-}  # default 2*rank
TAG=$(basename "$MODEL")
RUNS=runs/$TAG/$TASK
RES=results/$TAG
KNOWN=$RES/known_facts_v2.json

circuit () {  # $1 = condition name, $2 = weights dir or "", $3 = task
  local out=$RES/$3/$1
  [ -f "$out/summary.json" ] && return
  local extra=""
  [ "$3" = factual_recall ] && extra="--known-facts $KNOWN"
  python find_circuit.py --model "$MODEL" ${2:+--weights "$2"} --task "$3" --out "$out" $extra ${DEVICE:+--device $DEVICE} \
    || echo "WARNING: circuit for task '$3', condition '$1' failed (error above); continuing" >&2
}

all_circuits () {  # $1 = condition, $2 = weights dir or ""
  circuit "$1" "$2" "$TASK"
  for P in $PROBES; do circuit "$1" "$2" "$P"; done
  # direct forgetting count: base-model facts this model still answers correctly
  if [[ " $PROBES " == *" factual_recall "* && -n "$2" && ! -f "$RES/factual_recall/$1/still_known.json" ]]; then
    python known_facts.py --model "$MODEL" --weights "$2" --known "$KNOWN" \
      --out "$RES/factual_recall/$1/still_known.json" ${DEVICE:+--device $DEVICE}
  fi
}

done_mark () { echo "$RES/$TASK/$1/.complete"; }
finish () {  # $1 = condition, $2.. = checkpoint dirs that may be cleaned
  local c=$1; shift
  mkdir -p "$RES/$TASK/$c"; touch "$(done_mark "$c")"
  if [ "${CLEAN_CHECKPOINTS:-0}" = 1 ]; then
    for d in "$@"; do case "$d" in runs/*) rm -rf -- "$d" ;; esac; done
  fi
}

# 0. base model
if [[ " $PROBES " == *" factual_recall "* && ! -f $KNOWN ]]; then
  python known_facts.py --model "$MODEL" --out "$KNOWN" ${DEVICE:+--device $DEVICE}
fi
all_circuits base ""

for S in $SEEDS; do
  # 1. full fine-tuning
  C=full_s$S
  if [ ! -f "$(done_mark "$C")" ]; then
    [ -f "$RUNS/$C/config.json" ] || python finetune.py --model "$MODEL" --task "$TASK" --method full --steps $STEPS --seed $S --out "$RUNS/$C" ${DEVICE:+--device $DEVICE} ${FULL_LR:+--lr $FULL_LR}
    cp "$RUNS/$C/train_log.json" "$RES/$TASK/train_log_$C.json" 2>/dev/null || true
    python intruders.py --model "$MODEL" --weights "$RUNS/$C" --out "$RES/$TASK/$C/intruders.json"
    all_circuits "$C" "$RUNS/$C"
    finish "$C" "$RUNS/$C"
  fi

  # 2. LoRA rank sweep (+ intruder-ablated copy of each)
  for R in $RANKS; do
    C=lora_r${R}_s$S
    [ -f "$(done_mark "$C")" ] && continue
    [ -f "$RUNS/$C/config.json" ] || python finetune.py --model "$MODEL" --task "$TASK" --method lora --rank $R --steps $STEPS --seed $S --out "$RUNS/$C" ${DEVICE:+--device $DEVICE} $(L=$(lr_for $R); [ -n "$L" ] && echo --lr $L) ${LORA_ALPHA:+--alpha $LORA_ALPHA}
    cp "$RUNS/$C/train_log.json" "$RES/$TASK/train_log_$C.json" 2>/dev/null || true
    [ -f "$RES/$TASK/$C/intruders.json" ] || \
      python intruders.py --model "$MODEL" --weights "$RUNS/$C" --out "$RES/$TASK/$C/intruders.json" --ablate-out "$RUNS/${C}_noIntr"
    all_circuits "$C" "$RUNS/$C"
    if [ -f "$RUNS/${C}_noIntr/config.json" ]; then all_circuits "${C}_noIntr" "$RUNS/${C}_noIntr"
    else echo "no intruders in $C: skipping ${C}_noIntr"; fi
    finish "$C" "$RUNS/$C" "$RUNS/${C}_noIntr"
  done
done

# 3. tables (probe tables read intruder files from the fine-tuning task's folder)
python compare.py --dir "$RES/$TASK" --base base --ref full_s0 --n-edges 400
for P in $PROBES; do
  [ -f "$RES/$P/base/summary.json" ] || continue
  python compare.py --dir "$RES/$P" --base base --ref full_s0 --n-edges 400 --intr-dir "$RES/$TASK"
done
echo done
