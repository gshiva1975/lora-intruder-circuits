#!/usr/bin/env bash
# One-stop script for running the study on an Apple-silicon Mac.
#
#   bash deploy_mac.sh setup      # create .venv, install packages, check MPS, run offline tests
#   bash deploy_mac.sh validate   # GPT-2: recover the known IOI circuit (do this before anything else)
#   bash deploy_mac.sh quick      # small pilot (1 seed, ranks 4 and 64) to time things and check results
#   bash deploy_mac.sh run        # full study in the background; safe to close the terminal
#   bash deploy_mac.sh status     # progress and last log lines
#   bash deploy_mac.sh stop       # stop a background run (resume later with `run`)
#
# Optional environment variables:
#   PHASES="gpt2 qwen05 qwen15"   which models to run in `run` (default: gpt2 qwen05)
#   CLEAN_CHECKPOINTS=1           delete each fine-tuned checkpoint once its analysis is finished (saves disk)
#   RANKS / SEEDS / STEPS         passed through to run_experiment.sh
set -euo pipefail
cd "$(dirname "$0")"
VENV=.venv
LOGDIR=logs
PIDFILE=$LOGDIR/run.pid
mkdir -p "$LOGDIR"

GPT2=${GPT2_MODEL:-gpt2}
QWEN05=${QWEN05_MODEL:-Qwen/Qwen2.5-0.5B}
QWEN15=${QWEN15_MODEL:-Qwen/Qwen2.5-1.5B}
PHASES=${PHASES:-"gpt2 qwen05"}
# fine-tuning setup (see README): learn invented facts; IOI etc. become off-task probes
export FT_TASK=${FT_TASK:-new_facts}
export STEPS=${STEPS:-3000}
export LORA_LR=${LORA_LR:-1e-3}
export FULL_LR=${FULL_LR:-5e-5}
export LORA_LRS=${LORA_LRS:-"64:2e-4 256:5e-5"}   # large ranks diverge at 1e-3

say () { printf '\n\033[1m== %s\033[0m\n' "$*"; }
die () { printf '\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }
activate () { [ -d "$VENV" ] || die "run 'bash deploy_mac.sh setup' first"; source "$VENV/bin/activate"; }
# keep the Mac awake while a command runs (caffeinate exists only on macOS)
# -d display, -i idle, -m disk, -s system (on AC power), -u user activity: the Mac will not sleep
awake () {
  if command -v caffeinate >/dev/null; then caffeinate -dimsu "$@"
  else echo "note: caffeinate not found (not macOS?); the machine may sleep" >&2; "$@"; fi
}

free_gb () { df -Pk . | awk 'NR==2 {print int($4/1024/1024)}'; }

setup () {
  say "Checking the machine"
  [ "$(uname -s)" = Darwin ] || echo "note: not macOS; MPS will not be used"
  [ "$(uname -m)" = arm64 ] || echo "note: not Apple silicon; training will be slow"
  # pick a Python >= 3.10: $PYTHON if given, else the newest Homebrew/system one found
  PY=${PYTHON:-}
  if [ -z "$PY" ]; then
    for c in python3.13 python3.12 python3.11 python3.10 \
             /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 python3; do
      if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
        PY=$c; break
      fi
    done
    PY=${PY:-python3}
  fi
  command -v "$PY" >/dev/null || die "python3 not found. Install it with: brew install python@3.12"
  "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))' \
    || die "Python 3.10+ needed (found $("$PY" --version 2>&1)). Install with: brew install python@3.12, then rerun setup"
  echo "python: $("$PY" --version)   free disk: $(free_gb) GB"

  say "Creating virtual environment and installing packages"
  [ -d "$VENV" ] || "$PY" -m venv "$VENV"
  source "$VENV/bin/activate"
  pip install --upgrade pip -q
  pip install -r requirements.txt -q

  say "Checking PyTorch and the Apple GPU (MPS)"
  python - <<'EOF'
import torch, transformer_lens, transformers, peft
from importlib.metadata import version
print("torch", torch.__version__, "| transformer_lens", version("transformer_lens"),
      "| transformers", transformers.__version__, "| peft", peft.__version__)
mps = torch.backends.mps.is_available()
print("MPS available:", mps)
if mps:
    x = torch.randn(512, 512, device="mps")
    print("MPS matmul ok:", float((x @ x).sum().cpu()) == float((x @ x).sum().cpu()))
EOF

  say "Offline self-test (attribution and patching math)"
  python -m tests.test_eap
  say "Setup complete. Next: bash deploy_mac.sh validate"
}

validate () {
  activate
  say "Finding the IOI circuit in base GPT-2 small (downloads GPT-2 on first run)"
  awake python find_circuit.py --model "$GPT2" --task ioi --out results/gpt2/ioi/base 2>&1 | tee "$LOGDIR/validate.log"
  say "Comparing with the published IOI circuit"
  python validate_ioi.py results/gpt2/ioi/base/summary.json
}

quick () {
  activate
  say "Pilot: GPT-2, 1 seed, ranks 4 and 64 (outputs go to the same folders; the full run reuses them)"
  local t0=$SECONDS
  RANKS="4 64" SEEDS=0 awake bash run_experiment.sh "$GPT2" "$FT_TASK" "ioi greater_than context_copy factual_recall" \
    2>&1 | tee "$LOGDIR/quick.log"
  say "Pilot finished in $(( (SECONDS - t0) / 60 )) min. Tables:"
  for f in results/gpt2/*/comparison_n400.csv; do echo "--- $f"; column -s, -t < "$f" | cut -c1-160; done
}

phase () {  # runs inside the background job
  case $1 in
    gpt2)   bash run_experiment.sh "$GPT2" "$FT_TASK" "ioi greater_than context_copy factual_recall" ;;
    qwen05) bash run_experiment.sh "$QWEN05" "$FT_TASK" "ioi factual_recall context_copy" ;;
    qwen15) RANKS=${RANKS:-"4 64"} SEEDS=${SEEDS:-0} bash run_experiment.sh "$QWEN15" "$FT_TASK" "ioi factual_recall context_copy" ;;
    *) die "unknown phase $1 (use gpt2, qwen05, qwen15)" ;;
  esac
}

run () {
  activate
  if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then die "already running (pid $(cat "$PIDFILE")). Use: bash deploy_mac.sh status"; fi
  [ -f results/gpt2/ioi/base/summary.json ] || echo "warning: you have not run 'validate' yet"
  local need=$(( ${CLEAN_CHECKPOINTS:-0} == 1 ? 15 : 120 ))
  [ "$(free_gb)" -ge "$need" ] || echo "warning: only $(free_gb) GB free; full run keeps ~${need} GB of checkpoints. Consider CLEAN_CHECKPOINTS=1"
  local log=$LOGDIR/run_$(date +%Y%m%d_%H%M%S).log
  say "Starting phases: $PHASES  (log: $log)"
  echo "fine-tuning task $FT_TASK, $STEPS steps, LoRA lr $LORA_LR, full lr $FULL_LR"
  export -f phase die
  export GPT2 QWEN05 QWEN15
  nohup bash -c "for P in $PHASES; do echo \"### phase \$P started \$(date)\"; phase \$P || echo \"### phase \$P FAILED\"; echo \"### phase \$P finished \$(date)\"; done; echo '### ALL DONE'" \
    > "$log" 2>&1 &
  local pid=$!
  echo $pid > "$PIDFILE"
  ln -sf "$(basename "$log")" "$LOGDIR/latest.log"
  # keep the Mac awake for as long as the job runs
  if command -v caffeinate >/dev/null; then
    nohup caffeinate -dimsu -w $pid >/dev/null 2>&1 &
    echo "caffeinate active: the Mac stays awake until the run finishes (keep it plugged in)"
  else
    echo "note: caffeinate not found; the machine may sleep during the run" >&2
  fi
  echo "running in background (pid $pid). Check progress: bash deploy_mac.sh status"
}

status () {
  if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then echo "RUNNING (pid $(cat "$PIDFILE"))"; else echo "not running"; fi
  if pgrep -x caffeinate >/dev/null 2>&1; then echo "caffeinate: active (Mac kept awake)"; else echo "caffeinate: not active"; fi
  echo "free disk: $(free_gb) GB"
  for d in results/*/; do
    [ -d "$d" ] || continue
    printf '%-24s circuits: %3s   finished conditions: %3s\n' "$(basename "$d")" \
      "$(find "$d" -name summary.json | wc -l | tr -d ' ')" "$(find "$d" -name .complete | wc -l | tr -d ' ')"
  done
  if [ -f "$LOGDIR/latest.log" ]; then
    echo "--- phases"; grep '^###' "$LOGDIR/latest.log" || true
    echo "--- last lines of $LOGDIR/latest.log"; tail -n 8 "$LOGDIR/latest.log"
  fi
}

stop () {
  [ -f "$PIDFILE" ] || die "no background run recorded"
  local pid; pid=$(cat "$PIDFILE")
  killtree () { local c; for c in $(pgrep -P "$1" 2>/dev/null); do killtree "$c"; done; kill "$1" 2>/dev/null || true; }
  killtree "$pid"
  rm -f "$PIDFILE"
  echo "stopped. Resume with: bash deploy_mac.sh run (finished work is skipped)"
}

case ${1:-help} in
  setup) setup ;;
  validate) validate ;;
  quick) quick ;;
  run) run ;;
  status) status ;;
  stop) stop ;;
  *) sed -n '2,16p' "$0" ;;
esac
