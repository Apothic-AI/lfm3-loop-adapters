#!/bin/bash
# Run the ten eval configurations LOCALLY, BF16, width-batched, per-item resumable.
#
# Operator decision 2026-12-08: eval on the laptop, not Vast. This driver is the whole run; re-running
# it after any interruption resumes, because eval_score.py skips ids already carrying a finish_reason.
#
# WIDTH 4 is not arbitrary: batch 8 OOMs at 5.72 GiB on this card, and width 4 is the width the
# calibration LICENSED (b=0 c=0 over 139 common-scored items). Measured local rates on the looped arm
# (the eval's shape): 27.29 / 52.07 / 102.79 tok/s at batch 1 / 2 / 4.
#
# ONE MODEL LOAD PER PROCESS. Configs run sequentially, never concurrently: there is one 6 GB card
# here and a second load fails outright.
set -u
cd /workspace/lfm3 || exit 9

WORK="${WORK:-/workspace/.local/state/lfm3/local-eval}"
SET="${SET:-eval/lfm3-eval-v2.jsonl}"
CKPT="${CKPT:-/workspace/.local/state/lfm3/train-run-a5/pull/ckpt}"
BATCH="${BATCH:-4}"
MAXTOK="${MAXTOK:-4096}"
PY="${PY:-.venv/bin/python}"
mkdir -p "$WORK"
LOG="$WORK/run.log"

# stock = no adapter, plan None, T=1 (the comparator). a1 = the training-free looped BAR: it has no
# weights, so its PLAN is the arm. a2..a5 x 2 seeds = adapter bundles.
CONFIGS="stock a1 a2:seed-20261207 a2:seed-20261208 a3:seed-20261207 a3:seed-20261208 a4:seed-20261207 a4:seed-20261208 a5:seed-20261207 a5:seed-20261208"

say() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$LOG"; }

say "DRIVER START pid=$$ set=$SET batch=$BATCH max_tokens=$MAXTOK work=$WORK"
say "set sha256=$(sha256sum "$SET" | cut -d' ' -f1)"

for cfg in $CONFIGS; do
  NAME=$(echo "$cfg" | tr ':' '_')
  OUT="$WORK/$NAME.jsonl"
  AGG="$WORK/$NAME.aggregate.json"
  ARGS=(--backend hf --set "$SET" --out "$OUT" --aggregate "$AGG" --batch "$BATCH" --max-tokens "$MAXTOK")
  case "$cfg" in
    stock) : ;;
    a1)    ARGS+=(--arm a1) ;;
    *)     ARM="${cfg%%:*}"; SEED="${cfg##*:}"
           ARGS+=(--adapter "$CKPT/$ARM/$SEED/adapters.pt" --arm "$ARM") ;;
  esac

  START=$(date +%s)
  say "CONFIG $cfg -> $OUT"
  "$PY" scripts/eval_score.py "${ARGS[@]}" >>"$LOG" 2>&1
  RC=$?
  EL=$(( $(date +%s) - START ))
  ROWS=$(wc -l < "$OUT" 2>/dev/null || echo 0)
  LEN=$(grep -ac '"finish_reason": "length"' "$OUT" 2>/dev/null || echo 0)
  # A config is COMPLETE from its own artifact, never from the driver's index.
  say "DONE $cfg rc=$RC elapsed=${EL}s rows=$ROWS censored=$LEN"
  if [ "$RC" -ne 0 ]; then
    say "NONZERO rc on $cfg - continuing to the next config (resume will redo what is missing)"
  fi
done

say "DRIVER END"
say "per-config rows / censored:"
for cfg in $CONFIGS; do
  NAME=$(echo "$cfg" | tr ':' '_')
  OUT="$WORK/$NAME.jsonl"
  printf '  %-22s rows=%-5s censored=%s\n' "$NAME" \
    "$(wc -l < "$OUT" 2>/dev/null || echo 0)" \
    "$(grep -ac '"finish_reason": "length"' "$OUT" 2>/dev/null || echo 0)" | tee -a "$LOG"
done
