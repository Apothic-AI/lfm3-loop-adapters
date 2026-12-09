#!/usr/bin/env bash
# Fail-fast gate chain, in the order docs/experiments/05-vast-4090-plan.md §2.7 fixes:
#   1 weights sha256 -> 2 G0 parity -> 3 one optimizer step (finite loss)
#   4 two-phase gradient liveness -> 5 VRAM headroom -> 6 short budget run
#
# The chain STOPS at the first non-zero gate. That is the property this script
# exists for: a later gate must never run to tell you something the earlier gate
# already disproved, and the box must not start a long run on a failed chain.
#
#   deploy/gates.sh [--run-dir DIR] [--up-to N] [--smoke] [--skip-weights]
#                   [--g0-perturb EPS] [--expect-tok-s RATE] [--planned-tokens N]
#
# --g0-perturb is the deliberate broken input: residual_alpha != 1.0 makes the T=1
# looped plan compute a different function, so gate 2 fails on measured parity, not
# on a fabricated exit code. Used by deploy/acceptance.sh to demonstrate fail-fast.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
RUN_DIR="${LFM3_GATES_RUN_DIR:-$ROOT/.artifacts/gates}"
UP_TO=6
# Interpreter discovery, in order: an explicit LFM3_PYTHON, the venv install.sh
# creates, the reference laptop venv, then plain python3. The last one is not
# equivalent: it has no torch, and a gate that fails because the interpreter is wrong
# is an instrument failure masquerading as a product failure — measured here
# 2026-12-06, when gate 2 "failed" with ModuleNotFoundError and the chain looked
# fail-fast for the wrong reason. So the interpreter is proven BEFORE gate 1 runs,
# and a missing torch is CANNOT MEASURE (exit 3), never a gate result.
PY="${LFM3_PYTHON:-}"
if [[ -z "$PY" ]]; then
  for cand in "${LFM3_VENV:-/opt/lfm3/.venv}/bin/python" \
              /opt/lfm3/.venv/bin/python \
              /workspace/lfm3/.venv/bin/python; do
    if [[ -x "$cand" ]]; then PY="$cand"; break; fi
  done
fi
if [[ -z "$PY" ]]; then
  # `python3` is ABSENT on a clean CUDA image (only python3.12). Falling back to it turned a
  # missing interpreter into "command not found", which the chain reported as a gate
  # failure. A missing interpreter is CANNOT MEASURE.
  if command -v python3 >/dev/null 2>&1; then PY=python3
  elif command -v python3.12 >/dev/null 2>&1; then PY=python3.12
  else echo "gates: no interpreter (no venv, no python3, no python3.12) — CANNOT MEASURE" >&2; exit 3
  fi
fi
MODEL="${LFM3_BF16:-$ROOT/.artifacts/bf16}"
SMOKE=""
SKIP_WEIGHTS=0
PERTURB=1.0
EXPECT_TOK_S="${LFM3_EXPECT_TOK_S:-}"
PLANNED_TOKENS="${LFM3_PLANNED_TOKENS:-}"
# Explicit flags, not a free-form env string: passing "--min-total-mib 6000" through
# an env var reached argparse as ONE argv element and failed with "unrecognized
# arguments", which the chain reported as a VRAM gate failure. That is an instrument
# failure wearing a product failure's clothes (measured 2026-12-06), so the knobs are
# first-class flags now.
MIN_TOTAL_MIB="${LFM3_VRAM_MIN_TOTAL_MIB:-20000}"
MIN_FREE_MIB="${LFM3_VRAM_MIN_FREE_MIB:-4000}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --up-to) UP_TO="$2"; shift 2 ;;
    --smoke) SMOKE="--smoke"; shift ;;
    --skip-weights) SKIP_WEIGHTS=1; shift ;;
    --g0-perturb) PERTURB="$2"; shift 2 ;;
    --expect-tok-s) EXPECT_TOK_S="$2"; shift 2 ;;
    --planned-tokens) PLANNED_TOKENS="$2"; shift 2 ;;
    --min-total-mib) MIN_TOTAL_MIB="$2"; shift 2 ;;
    --min-free-mib) MIN_FREE_MIB="$2"; shift 2 ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 64 ;;
  esac
done

echo "gates: python=$PY"
if ! "$PY" -c 'import torch' >/dev/null 2>&1; then
  echo "gates: CANNOT MEASURE — $PY cannot import torch; no gate was run (this is not a pass)" >&2
  exit 3
fi

mkdir -p "$RUN_DIR"
CHAIN="$RUN_DIR/gates.jsonl"
: > "$CHAIN"

run_gate() {
  local n="$1" name="$2"; shift 2
  if [[ "$n" -gt "$UP_TO" ]]; then
    return 66  # chain truncated by --up-to; not a pass
  fi
  local t0 rc
  t0=$(date +%s)
  echo "== gate $n/$UP_TO: $name =="
  "$@" 2>&1 | tee -a "$RUN_DIR/gate-$n.log"
  rc=${PIPESTATUS[0]}
  "$PY" - "$CHAIN" "$n" "$name" "$rc" "$(( $(date +%s) - t0 ))" <<'PY'
import json, sys, time
chain, n, name, rc, secs = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
rec = {"gate": n, "name": name, "rc": rc, "ok": rc == 0, "seconds": secs,
       "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
open(chain, "a").write(json.dumps(rec) + "\n")
PY
  if [[ "$rc" -ne 0 ]]; then
    echo "gates: STOP at gate $n ($name) rc=$rc — later gates NOT run" >&2
    "$PY" - "$CHAIN" "$n" "$name" "$rc" <<'PY'
import json, sys, time
chain, n, name, rc = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
open(chain, "a").write(json.dumps({"chain": "aborted", "at_gate": n, "name": name, "rc": rc,
                                   "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
PY
    exit "$rc"
  fi
}

gate1() {
  # The old body passed --bf16-path even when the target was fp8, and left the fp8 path to
  # default to weights.json's source_fp8.path - a HOST-ABSOLUTE laptop path that exists on
  # no box, so gate 1 failed on every clean box for a reason unrelated to the weights.
  # Pass the override that matches the target; refuse (CANNOT MEASURE) if neither is here.
  local target=fp8
  local args=()
  if [[ -f "$MODEL/model.safetensors" ]]; then
    target=bf16
    args+=(--bf16-path "$MODEL/model.safetensors")
  else
    local fp8="${LFM3_FP8:-${FP8_DIR:-}}"
    if [[ -z "$fp8" || ! -f "$fp8/model.safetensors" ]]; then
      echo "gates: gate 1 needs the FP8 weights; set LFM3_FP8 to the snapshot dir — CANNOT MEASURE" >&2
      return 3
    fi
    args+=(--fp8-path "$fp8/model.safetensors")
  fi
  "$PY" "$HERE/verify_weights.py" --target "$target" "${args[@]}"
}

gate2() { "$PY" "$HERE/gate_probes.py" g0 --model "$MODEL" $SMOKE --perturb "$PERTURB"; }
gate3() { "$PY" "$HERE/gate_probes.py" step --model "$MODEL"; }
gate4() { "$PY" "$HERE/gate_probes.py" grad --model "$MODEL"; }
gate5() {
  "$PY" "$HERE/gate_probes.py" vram --model "$MODEL" \
    --min-total-mib "$MIN_TOTAL_MIB" --min-free-mib "$MIN_FREE_MIB"
}
gate6() {
  local args=(budget --model "$MODEL")
  [[ -n "$EXPECT_TOK_S" ]] && args+=(--expect-tok-s "$EXPECT_TOK_S")
  [[ -n "$PLANNED_TOKENS" ]] && args+=(--planned-tokens "$PLANNED_TOKENS")
  "$PY" "$HERE/gate_probes.py" "${args[@]}"
}

if [[ "$SKIP_WEIGHTS" -eq 0 ]]; then
  run_gate 1 "weights sha256" gate1
else
  echo "gates: gate 1 SKIPPED by --skip-weights (chain result is not a pass on weights)" >&2
fi
run_gate 2 "G0 parity exact" gate2
run_gate 3 "one optimizer step, finite loss" gate3
run_gate 4 "two-phase gradient liveness" gate4
run_gate 5 "VRAM headroom" gate5
run_gate 6 "short budget run predicts long run within 10%" gate6

echo "gates: ALL PASS ($UP_TO gates)"
