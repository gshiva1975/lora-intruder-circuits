#!/usr/bin/env bash
# Retrain full FT + LoRA at each rank (per-rank learning rates) and run the intruder scaling sweep.
#   bash run_sweep.sh gpt2
#   RANKS="64 256" SEEDS=0 bash run_sweep.sh gpt2      # quick check that high ranks now learn
# Checkpoints are kept in runs/<model>/sweep (GPT-2: ~0.5 GB each). Resumable.
set -euo pipefail
MODEL=${1:-gpt2}
TASK=${TASK:-new_facts}
RANKS=${RANKS:-"1 4 16 64 256"}
SEEDS=${SEEDS:-"0 1 2"}
STEPS=${STEPS:-3000}
FULL_LR=${FULL_LR:-5e-5}
LORA_LRS=${LORA_LRS:-"1:1e-3 4:1e-3 16:1e-3 64:2e-4 256:5e-5"}   # rank:learning-rate
SCALES=${SCALES:-"1,0.7,0.5,0.3,0"}
DEVICE=${DEVICE:-}
TAG=$(basename "$MODEL")
RUNS=${RUNS:-runs/$TAG/sweep}
OUT=${OUT:-results/$TAG/sweep_v2}
KNOWN=results/$TAG/known_facts_v2.json
mkdir -p "$OUT"

lr_for () { local p; for p in $LORA_LRS; do [ "${p%%:*}" = "$1" ] && { echo "${p#*:}"; return; }; done; echo 1e-3; }

[ -f "$KNOWN" ] || python known_facts.py --model "$MODEL" --out "$KNOWN" ${DEVICE:+--device $DEVICE}

one () {  # $1 = condition, $2.. = finetune args
  local c=$1; shift
  [ -f "$OUT/$c.json" ] && return
  [ -f "$RUNS/$c/config.json" ] || python finetune.py --model "$MODEL" --task "$TASK" --steps $STEPS --out "$RUNS/$c" "$@" ${DEVICE:+--device $DEVICE}
  local acc; acc=$(python -c "import json;print(json.load(open('$RUNS/$c/train_log.json'))['curve'][-1]['acc'])")
  echo "$c: final training accuracy $acc"
  python -c "import sys; sys.exit(float('$acc') < 0.95)" || echo "WARNING: $c did not learn the task (acc $acc); adjust its learning rate"
  local scales=$SCALES; [[ $c == full_* ]] && scales=1
  python sweep.py --model "$MODEL" --weights "$RUNS/$c" --known "$KNOWN" --scales "$scales" --out "$OUT/$c.json" ${DEVICE:+--device $DEVICE}
  python - "$OUT/$c.json" "$acc" <<'EOF'
import json, sys
p = sys.argv[1]; d = json.load(open(p)); d["train_acc"] = float(sys.argv[2]); json.dump(d, open(p, "w"), indent=1)
EOF
}

for S in $SEEDS; do
  one "full_s$S" --method full --lr "$FULL_LR" --seed $S
  for R in $RANKS; do
    one "lora_r${R}_s$S" --method lora --rank $R --lr "$(lr_for $R)" --seed $S
  done
done
python sweep_table.py "$OUT"
