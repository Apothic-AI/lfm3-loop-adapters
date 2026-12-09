#!/usr/bin/env bash
# Bounded box smoke — stage 1 of docs/experiments/06-vast-runbook.md.
#
#   deploy/smoke_box.sh --seq 2048,4096 --dph-total 0.373 --out smoke.json
#   deploy/smoke_box.sh --seq 384 --out /tmp/smoke384.json     # local shape check
#
# Measures ONE forward+backward step at accum 2 for each sequence length, reusing a
# single model load, and writes smoke.json. A row that OOMs is fits:false with the
# error; no number is emitted for a cell that was not measured, and no cost is
# computed without --dph-total.
#
# No rent, no spend: this script creates and destroys nothing. The runbook's 20-minute
# bound is the operator's destroy step, not this script's.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# The model is a local directory, but from_pretrained accepts a repo id too, and every
# HF code path in this stream runs with Xet off (measured stall: zero bytes for three
# minutes, process idle, no error). See deploy/pull_watchdog.py.
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_PROGRESS_BARS=1

# Interpreter discovery, same chain as deploy/gates.sh. A missing torch is CANNOT
# MEASURE (exit 3), never a measurement.
PY="${LFM3_PYTHON:-}"
if [[ -z "$PY" ]]; then
  for cand in "${LFM3_VENV:-/opt/lfm3/.venv}/bin/python" \
              /opt/lfm3/.venv/bin/python \
              /workspace/lfm3/.venv/bin/python; do
    if [[ -x "$cand" ]]; then PY="$cand"; break; fi
  done
fi
if [[ -z "$PY" ]]; then
  # Same reason as deploy/gates.sh: python3 is absent on a clean CUDA image.
  if command -v python3 >/dev/null 2>&1; then PY=python3
  elif command -v python3.12 >/dev/null 2>&1; then PY=python3.12
  else echo "smoke_box: no interpreter (no venv, no python3, no python3.12) — CANNOT MEASURE" >&2; exit 3
  fi
fi

if ! "$PY" -c 'import torch' >/dev/null 2>&1; then
  echo "smoke_box: CANNOT MEASURE — $PY cannot import torch" >&2
  exit 3
fi

echo "smoke_box: python=$PY" >&2
exec "$PY" "$HERE/smoke_box.py" "$@"
