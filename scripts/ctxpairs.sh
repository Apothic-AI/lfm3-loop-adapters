#!/usr/bin/env bash
# Test "ctx:mem_frac" pairs. A config passes only if a real prompt of that length
# prefills AND generates.
set -uo pipefail
LF=/workspace/lfm3; PORT=${PORT:-30000}
mkdir -p "$LF/logs"; LOG=$LF/logs/pairs-$(date +%H%M%S).log
say(){ printf '%s\n' "$*" | tee -a "$LOG"; }
fm(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|tr -d ' '; }
gone(){ timeout "${2:-1}" tail --pid="$1" -f /dev/null >/dev/null 2>&1; }
stop(){ kill -TERM "$1" 2>/dev/null; gone "$1" 25; kill -0 "$1" 2>/dev/null && kill -KILL "$1" 2>/dev/null; }
for pair in "$@"; do
  CTX=${pair%%:*}; MF=${pair##*:}; REQ=$((CTX-512)); SLOG=$LF/logs/p-$CTX-$MF.log
  say ""; say "--- ctx=$CTX mem_frac=$MF | free $(fm) MiB"
  env CTX="$CTX" KV=fp8_e4m3 MEM_FRAC="$MF" PORT="$PORT" \
    EXTRA="--mamba-full-memory-ratio 0.1 --max-running-requests 4" \
    "$LF/scripts/serve-sglang.sh" >"$SLOG" 2>&1 &
  SRV=$!; READY=0
  # tail --pid doubles as the per-iteration delay: it blocks until the server
  # dies or the 2s elapse, so we never busy-spin past a slow model load.
  for _ in $(seq 1 150); do
    curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { READY=1; break; }
    kill -0 "$SRV" 2>/dev/null || break
    timeout 2 tail --pid="$SRV" -f /dev/null >/dev/null 2>&1
  done
  if [ "$READY" != 1 ]; then say "  START FAIL"; grep -iE "out of memory|Error|KV pool" "$SLOG"|tail -2|sed 's/^/    /'|tee -a "$LOG"; stop "$SRV"; continue; fi
  say "  $(grep -oE 'max_total_num_tokens=[0-9]+' "$SLOG"|tail -1) free=$(fm) MiB"
  if "$LF/.venv/bin/python" "$LF/scripts/probe.py" --tokens "$REQ" --port "$PORT" --api responses --max-output 16 >"$LF/logs/pp-$CTX-$MF.log" 2>&1
  then say "  RESULT ctx=$CTX mf=$MF: OK"; grep -E "^HTTP" "$LF/logs/pp-$CTX-$MF.log"|sed 's/^/    /'|tee -a "$LOG"
  else say "  RESULT ctx=$CTX mf=$MF: FAILED"; grep -iE "HTTP|error|out of memory" "$LF/logs/pp-$CTX-$MF.log"|tail -2|sed 's/^/    /'|tee -a "$LOG"; fi
  stop "$SRV"; say "  free after: $(fm) MiB"
done
say ""; say "=== done $LOG ==="
