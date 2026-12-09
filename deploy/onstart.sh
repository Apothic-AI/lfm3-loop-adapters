#!/usr/bin/env bash
# Boot entrypoint for a Vast instance. Verifies before it trains, and aborts
# non-zero at the FIRST failure so the instance dies instead of billing.
#
# CHOICE OF WEIGHTS (stated because the brief asks): we pull the **FP8** checkpoint
# (LiquidAI/LFM3-1.7B-FP8 at a pinned revision) and dequantise it locally, rather
# than pulling bf16. Reason: the bf16 file is a DERIVED artifact that exists only on
# this laptop (\`.artifacts/bf16/\`), so there is nothing to pull; the FP8 is the only
# vendor-served PyTorch checkpoint and its digest (9cb2a234…) is the provenance anchor
# already recorded in docs/experiments/spike-G0.md. Dequantising on the box also
# makes the box's weights a verifiable function of the published digest.
# A --source=local path exists so the same script can be exercised (and was) on the
# laptop against an already-dequantised copy, with the same checks.
#
# Usage:
#   deploy/onstart.sh [--source hf|local] [--run-dir DIR] [--skip-g0]
#                     [--g0-smoke] [--dry-run]
# Env overrides (tests use them; each one is a documented seam, not a hidden switch):
#   LFM3_ROOT, LFM3_RUN_DIR, LFM3_SOURCE (local fp8 dir), LFM3_BF16 (local bf16 dir),
#   LFM3_WEIGHTS_JSON, LFM3_DEPS_CHECK=0, LFM3_G0_CMD, LFM3_PULL=0
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${LFM3_ROOT:-$(cd "$HERE/.." && pwd)}"

# Interpreter discovery, the same chain as deploy/gates.sh and deploy/smoke_box.sh.
# Measured inside nvidia/cuda:13.0.0-devel-ubuntu24.04: `python3` is ABSENT and only
# `python3.12` exists, so a bare `python3` call dies with "command not found" after
# install.sh has already succeeded. A missing interpreter is CANNOT MEASURE (exit 3),
# never a product failure.
PY="${LFM3_PYTHON:-}"
if [[ -z "$PY" ]]; then
  for cand in "${LFM3_VENV:-/opt/lfm3/.venv}/bin/python" \
              /opt/lfm3/.venv/bin/python \
              /workspace/lfm3/.venv/bin/python; do
    if [[ -x "$cand" ]]; then PY="$cand"; break; fi
  done
fi
if [[ -z "$PY" ]]; then
  if command -v python3 >/dev/null 2>&1; then PY=python3
  elif command -v python3.12 >/dev/null 2>&1; then PY=python3.12
  else
    echo "onstart: no interpreter (no venv, no python3, no python3.12) — CANNOT MEASURE" >&2
    exit 3
  fi
fi
export LFM3_PYTHON="$PY"
echo "onstart: interpreter=$PY"
RUN_DIR="${LFM3_RUN_DIR:-$ROOT/.artifacts/onstart}"
SOURCE="${LFM3_SOURCE_MODE:-hf}"
WEIGHTS_JSON="${LFM3_WEIGHTS_JSON:-$HERE/weights.json}"
FP8_DIR="${LFM3_SOURCE:-}"
BF16_DIR="${LFM3_BF16:-$ROOT/.artifacts/bf16}"
SKIP_G0=0
G0_SMOKE=""
DRY_RUN=0
DEPS_CHECK="${LFM3_DEPS_CHECK:-auto}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source) SOURCE="$2"; shift 2 ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --skip-g0) SKIP_G0=1; shift ;;
    --g0-smoke) G0_SMOKE="--smoke"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 64 ;;
  esac
done

# Xet stalls silently (prep stream A, 2026-12-06: zero bytes in 3 min, idle, no
# error; plain HTTPS answered in 0.25 s). Disable it for every HF touch here and
# wrap the pull in deploy/pull_watchdog.py, whose rule is "bytes moved > 0 within
# --stall-seconds", never "the process is alive".
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_PROGRESS_BARS=1

mkdir -p "$RUN_DIR"
STATUS="$RUN_DIR/onstart-status.json"
LOG="$RUN_DIR/onstart.log"
: > "$LOG"

STATUS_STEPS=()
CURRENT="init"
ABORTED=""

json_escape() { "$PY" -c 'import json,sys; print(json.dumps(sys.stdin.read()))' ; }

write_status() {
  local rc="$1"
  # The EXIT trap fires on every path, including the exit-3 taken when no interpreter
  # could be found. Running "$PY" with PY empty there produced "command not found" and
  # MASKED the real exit code, so the boot's failure reason was lost.
  if [[ -z "${PY:-}" ]]; then
    return 0
  fi
  "$PY" - "$STATUS" "$RUN_DIR" "$rc" <<'PY'
import json, os, sys, time
status_path, run_dir, rc = sys.argv[1], sys.argv[2], int(sys.argv[3])
steps = []
lp = os.path.join(run_dir, "steps.jsonl")
if os.path.exists(lp):
    with open(lp) as f:
        steps = [json.loads(l) for l in f if l.strip()]
ok = rc == 0 and all(s.get("ok") for s in steps)
obj = {
    "schema": 1,
    "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "ok": ok,
    "exit_code": rc,
    "run_dir": run_dir,
    "steps": steps,
}
with open(status_path, "w") as f:
    json.dump(obj, f, indent=2)
print(json.dumps({"ok": ok, "exit_code": rc, "status": status_path}))
PY
}

step() {
  local name="$1"; shift
  CURRENT="$name"
  local t0 t1 rc
  t0=$(date +%s)
  echo "== onstart: $name (source=$SOURCE) ==" | tee -a "$LOG"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "  (dry-run) $*" | tee -a "$LOG"
    rc=0
  else
    "$@" 2>&1 | tee -a "$LOG"
    rc=${PIPESTATUS[0]}
  fi
  t1=$(date +%s)
  "$PY" - "$RUN_DIR" "$name" "$rc" "$((t1 - t0))" <<'PY'
import json, os, sys, time
run_dir, name, rc, secs = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
rec = {"step": name, "rc": rc, "ok": rc == 0, "seconds": secs,
       "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
with open(os.path.join(run_dir, "steps.jsonl"), "a") as f:
    f.write(json.dumps(rec) + "\n")
PY
  if [[ "$rc" -ne 0 ]]; then
    ABORTED="$name (rc=$rc)"
    echo "onstart: ABORT at step '$name' rc=$rc" | tee -a "$LOG" >&2
  fi
  return "$rc"
}

trap 'write_status $? >/dev/null' EXIT

# --- 0. deps (skipped on the laptop where the env is already the reference) ---
if [[ "$DEPS_CHECK" != "0" ]]; then
  step deps "$PY" "$HERE/check_env.py" --lock "$HERE/requirements.lock" --json || exit 1
fi

# --- 1. pull the FP8 checkpoint at the pinned revision ---
pull_weights() {
  if [[ "$SOURCE" == "local" ]]; then
    if [[ -z "$FP8_DIR" ]]; then
      echo "LFM3_SOURCE is empty: --source local needs a directory" >&2; return 2
    fi
    echo "source=local fp8 at $FP8_DIR"
    # Persisted for the parent shell: step() pipes through tee, so this function runs in a
    # SUBSHELL and its exports do not survive the pipeline (see do_pull below).
    printf '%s\n' "$FP8_DIR" > "$RUN_DIR/fp8_dir.txt"
    return 0
  fi
  local cache="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
  "$PY" "$HERE/pull_watchdog.py" --watch "$cache" \
    --stall-seconds "${LFM3_PULL_STALL_SECONDS:-60}" --label hf-pull -- \
    "$PY" "$HERE/hf_snapshot.py" pull "$WEIGHTS_JSON" || return $?

  # The bytes are now in the HF cache, so verify_fp8 and the dequant step must read THAT
  # copy; resolving it here is what makes --source hf work on a box at all, because
  # without it verify falls back to weights.json's HOST-ABSOLUTE path.
  #
  # The resolver MUST pass the same allow_patterns as the pull. The pull is deliberately
  # partial, and snapshot_download(local_files_only=True) without patterns asks for the
  # whole repo -> IncompleteSnapshotError (measured 2026-12-07 on a tiny repo: "9 file(s)
  # are missing"). That is what aborted the 11:39Z chain AFTER a successful pull, with
  # FP8_DIR='' and a message that pointed at the pull rather than at the resolver.
  # Both sides now call patterns() in deploy/hf_snapshot.py, so they cannot drift.
  local resolved
  if ! resolved="$("$PY" "$HERE/hf_snapshot.py" resolve "$WEIGHTS_JSON" 2>/dev/null)"; then
    echo "onstart: pull succeeded but the snapshot dir did not resolve. The cache is" >&2
    echo "onstart: incomplete, which means pull and resolve disagree about allow_patterns." >&2
    return 3
  fi
  FP8_DIR="$resolved"
  if [[ ! -f "$FP8_DIR/model.safetensors" ]]; then
    echo "onstart: resolved '$FP8_DIR' but model.safetensors is not there" >&2
    return 3
  fi
  export FP8_DIR
  # The parent shell cannot see this export: step() runs us in a pipeline subshell.
  printf '%s\n' "$FP8_DIR" > "$RUN_DIR/fp8_dir.txt"
  echo "source=hf fp8 at $FP8_DIR"
}

# --- 2. verify the FP8 digest (this is the abort that matters) ---
verify_fp8() {
  # weights.json carries a HOST-ABSOLUTE laptop path for source_fp8. Falling back to it
  # turns "the pull did not resolve" into "the weights are missing", which sends the reader
  # after the wrong thing. For --source hf, an empty FP8_DIR is CANNOT MEASURE.
  if [[ "$SOURCE" == "hf" && -z "${FP8_DIR:-}" ]]; then
    echo "onstart: verify_fp8 has no FP8_DIR for --source hf; refusing to fall back to weights.json's host path" >&2
    return 3
  fi
  local args=(--manifest "$WEIGHTS_JSON" --target fp8)
  [[ -n "$FP8_DIR" ]] && args+=(--fp8-path "$FP8_DIR/model.safetensors")
  "$PY" "$HERE/verify_weights.py" "${args[@]}"
}

# --- 3. dequantise if needed, then verify the bf16 output ---
dequantise() {
  if [[ "$SOURCE" == "hf" && -z "${FP8_DIR:-}" ]]; then
    echo "onstart: dequantise has no FP8_DIR for --source hf; refusing the host-absolute path" >&2
    return 3
  fi
  if [[ -f "$BF16_DIR/model.safetensors" ]]; then
    echo "bf16 already present at $BF16_DIR (reusing; verify decides)"
  else
    local src="${FP8_DIR:-$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["source_fp8"]["path"])' "$WEIGHTS_JSON")}"
    "$PY" "$ROOT/scripts/dequant_fp8_to_bf16.py" --src "$src" --out "$BF16_DIR"
  fi
}

verify_bf16() {
  local args=(--manifest "$WEIGHTS_JSON" --target bf16 --bf16-path "$BF16_DIR/model.safetensors")
  "$PY" "$HERE/verify_weights.py" "${args[@]}"
}

# --- 4. G0 parity; any non-zero failure metric kills the run ---
g0_parity() {
  local out="$RUN_DIR/g0.json"
  if [[ -n "${LFM3_G0_CMD:-}" ]]; then
    bash -c "$LFM3_G0_CMD"
  else
    ( cd "$ROOT" && "$PY" scripts/g0_parity.py --model "$BF16_DIR" --out "$out" $G0_SMOKE )
  fi
  # Explicit assertion, not "the script returned 0": g0_parity.py returns 0 even
  # when its gate metrics fail, so the numbers are read here and any non-zero
  # failure metric aborts the boot.
  "$PY" - "$out" <<'PY'
import json, sys
g = json.load(open(sys.argv[1]))
gate = g["G0_T1_parity"]
rep = g["control_repeat_same_path_prompt0"]
sens = g["control_sensitivity_alpha0.5"]
fails = []
if gate["top1_agreement"] != 1.0: fails.append(f"top1_agreement={gate['top1_agreement']} != 1.0")
if gate["max_abs_dlogit"] > 0.05: fails.append(f"max_abs_dlogit={gate['max_abs_dlogit']} > 0.05")
if gate["kl_stock_loop_mean"] > 1e-3: fails.append(f"kl_mean={gate['kl_stock_loop_mean']} > 1e-3")
if rep["max_abs_dlogit"] != 0.0: fails.append(f"repeat_control max_abs_dlogit={rep['max_abs_dlogit']} != 0 (same code path must be exact)")
if sens["max_abs_dlogit"] <= 0.0: fails.append("sensitivity control did not move: the instrument cannot see a change")
summary = {"G0_T1_parity": gate, "repeat": rep["max_abs_dlogit"], "sensitivity": sens["max_abs_dlogit"], "fails": fails}
open(sys.argv[1] + ".summary.json", "w").write(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
sys.exit(1 if fails else 0)
PY
}

# step() runs `"$@" 2>&1 | tee -a "$LOG"`, and a pipeline puts every element in a SUBSHELL.
# So pull_weights' `export FP8_DIR` never reached the caller, verify_fp8 fell back to
# weights.json's host-absolute path, and the boot reported "source_fp8: missing" on a box
# where it had just pulled 4.4 GB successfully. Measured 2026-12-07 12:17Z.
# Fix: the step records what it resolved, and the parent reads it back. A file survives a
# subshell; an export does not.
do_pull() {
  step pull pull_weights || return $?
  if [[ -z "${FP8_DIR:-}" && -s "$RUN_DIR/fp8_dir.txt" ]]; then
    FP8_DIR="$(cat "$RUN_DIR/fp8_dir.txt")"
    export FP8_DIR
  fi
  if [[ -z "${FP8_DIR:-}" ]]; then
    echo "onstart: pull reported success but FP8_DIR is empty; cannot verify" >&2
    return 3
  fi
  return 0
}

if [[ "$SKIP_G0" -eq 0 ]]; then
  do_pull || exit 1
  step verify_fp8 verify_fp8 || exit 1
  step dequant dequantise || exit 1
  step verify_bf16 verify_bf16 || exit 1
  step g0_parity g0_parity || exit 1
else
  do_pull || exit 1
  step verify_fp8 verify_fp8 || exit 1
  step dequant dequantise || exit 1
  step verify_bf16 verify_bf16 || exit 1
  echo "onstart: --skip-g0 set; G0 NOT RUN (this is not a green boot)" | tee -a "$LOG"
fi

echo "onstart: OK" | tee -a "$LOG"
exit 0
