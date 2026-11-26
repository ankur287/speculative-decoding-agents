#!/usr/bin/env bash
# Unattended full run: W5 build -> phase2 -> phase3 (best k from phase2) -> phase2_sampled
# -> phase4 -> phase5 -> verify, stats, plots.
#
#   nohup ./run_all.sh > /dev/null 2>&1 &
#
# Every step logs to results/logs/run_all.log and appends start/finish/failure lines
# to PROGRESS.md. A failed phase does not stop the chain; the runner is resumable,
# so re-running this script only redoes what is missing.
set -u
cd "$(dirname "$0")"
. .venv/bin/activate
export PYTHONUNBUFFERED=1
mkdir -p results/logs
LOG=results/logs/run_all.log
PROG=PROGRESS.md

# keep the machine awake for the whole chain (macOS caffeinate / Linux systemd-inhibit)
if command -v caffeinate >/dev/null 2>&1; then
  caffeinate -dims -w $$ &
elif command -v systemd-inhibit >/dev/null 2>&1; then
  systemd-inhibit --what=sleep:idle --why="spec-decode run_all" sh -c "while kill -0 $$ 2>/dev/null; do sleep 30; done" &
fi

ts() { date '+%F %H:%M:%S'; }
note() { echo "- $(ts) run_all: $*" >> "$PROG"; echo "[$(ts)] $*" >> "$LOG"; }

step() {  # step <name> <command...>
  local name="$1"; shift
  note "START $name"
  local t0=$(date +%s)
  if "$@" >> "$LOG" 2>&1; then
    note "DONE $name ($(( ($(date +%s) - t0) / 60 )) min)"
  else
    note "FAILED/PARTIAL $name (exit $?, $(( ($(date +%s) - t0) / 60 )) min) - see $LOG; re-run run_all.sh to resume"
  fi
}

note "chain started, pid $$"

# W5 needs the pair-A target to replay BFCL multi-turn tasks (resumable).
if [ ! -s data/w5.jsonl ]; then
  step "build W5" python -m data.build_w5 --pair A
fi

step "phase2" python -m src.run_sweep --sweep phase2 --thermal-note "run_all unattended"

BEST_K=$(python - <<'EOF'
from analysis.stats import best_k_values, load_raw, speedup_table
ks = best_k_values(speedup_table(load_raw("results/raw"), n_boot=200), pair="A", n=1)
print(ks[0] if ks else 4)
EOF
)
note "phase3 uses best k from phase2: DRAFT-${BEST_K}"
step "phase3" python -m src.run_sweep --sweep phase3 \
  --configs BASE NGRAM-simple NGRAM-mod "DRAFT-${BEST_K}+NGRAM-mod" --thermal-note "run_all unattended"

step "phase2_sampled" python -m src.run_sweep --sweep phase2_sampled --thermal-note "run_all unattended"
step "phase4" python -m src.run_sweep --sweep phase4 --thermal-note "run_all unattended"
step "phase5 (MLX)" python -m src.run_sweep --sweep phase5 --thermal-note "run_all unattended"

step "verify_match" python -m src.verify_match
step "probe_mismatch (pair A)" python -m src.probe_mismatch --pair A --limit 300
step "analysis.stats" python -m analysis.stats
step "analysis.plots" python -m analysis.plots
# follow-up (phase6_cache): re-adds its SUMMARY section, which analysis.stats rewrites
[ -d results/raw_cache ] && step "analysis.cache_followup" python -m analysis.cache_followup
note "chain finished"
