#!/usr/bin/env bash
# Unattended install of the pinned deploy stack, then a read-back equality check.
# Exits non-zero on any version drift, missing package, or CUDA mismatch.
#
#   deploy/install.sh                       # create/refresh the venv and verify
#   deploy/install.sh --verify-only         # verify an existing venv, install nothing
#   deploy/install.sh --venv /opt/lfm3/.venv
#
# Why the torch split: torch==2.14.1+cu130 is a local-version wheel published only
# on the cu130 index, while the rest of the lock lives on PyPI. Installing the whole
# lock from one index either fails to resolve torch or resolves it from the wrong
# index; so the torch line is installed first from cu130 and the rest from PyPI.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${LFM3_VENV:-/opt/lfm3/.venv}"
LOCK="$HERE/requirements.lock"
VERIFY_ONLY=0
# Measured on a clean nvidia/cuda:13.0.0-devel-ubuntu24.04 image: a full install (torch
# cu130 + cuDNN + NCCL and the rest) took 838 s from an empty venv. A 900 s default was a
# coin flip that would kill a correct install on a slower box and read as a product
# failure, so the default is 1800 s. The rent's own bound still dominates: smoke-rent.sh
# passes a smaller timeout when the remaining envelope is short.
TIMEOUT=${LFM3_INSTALL_TIMEOUT:-1800}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --venv) VENV="$2"; shift 2 ;;
    --lock) LOCK="$2"; shift 2 ;;
    --verify-only) VERIFY_ONLY=1; shift ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 64 ;;
  esac
done

export DEBIAN_FRONTEND=noninteractive
export PIP_DISABLE_PIP_VERSION_CHECK=1
export UV_LINK_MODE=copy
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
# Xet's CAS path stalled at zero bytes for 3 minutes with the process idle and no
# error (measured by prep stream A, 2026-12-06; plain HTTPS answered in 0.25 s).
# Every HF touch on a billed box runs with it off, and any download is wrapped in
# deploy/pull_watchdog.py so "alive" is never accepted as "moving". install.sh
# installs from PyPI and the cu130 wheel index, not HF, but the setting is exported
# here so no child process it spawns can pick the stall path up by accident.
export HF_HUB_DISABLE_XET=1

PY="$VENV/bin/python"
start=$(date +%s)

if [[ "$VERIFY_ONLY" -eq 0 ]]; then
  # A fresh image (measured on nvidia/cuda:13.0.0-devel-ubuntu24.04) ships python3.12
  # WITHOUT ensurepip or python3.12-venv, so 'python3.12 -m venv' dies with
  # "ensurepip is not available". Bootstrap uv, which carries its own toolchain, and
  # only then fall back to the distro package. Without this the venv cannot be built
  # on any clean CUDA image, which is exactly where this script is meant to run.
  # PREFLIGHT, before anything is attempted. Measured on nvidia/cuda:13.0.0-base-ubuntu24.04:
  # curl, wget, git, pip and python3 are ALL absent; only ca-certificates is present. A silent
  # '|| true' on the bootstrap therefore turned a missing curl into a confusing python3.12
  # error several steps later. Name the missing tool at the point it is missing.
  have() { command -v "$1" >/dev/null 2>&1; }
  if ! have uv && ! have curl && ! have wget && ! have python3.12 && ! have apt-get; then
    echo "install: cannot bootstrap: none of uv/curl/wget/python3.12/apt-get present" >&2
    exit 66
  fi

  if ! have uv; then
    echo "install: uv not found; bootstrapping (fresh images have no python3.12-venv)"
    if have curl; then
      curl -LsSf https://astral.sh/uv/install.sh 2>/dev/null | sh >/dev/null 2>&1 || true
    elif have wget; then
      wget -qO- https://astral.sh/uv/install.sh 2>/dev/null | sh >/dev/null 2>&1 || true
    else
      echo "install: neither curl nor wget — cannot fetch the uv installer" >&2
    fi
    export PATH="$HOME/.local/bin:/root/.local/bin:$PATH"
  fi
  if ! have uv && [[ ! -x "$VENV/bin/pip" ]]; then
    echo "install: uv bootstrap failed; trying the distro python3.12-venv package"
    if have apt-get; then
      # python3.12-dev is REQUIRED, not optional: it is the only source of /usr/include/python3.12/
      # Python.h for a distro venv, and triton JIT-compiles its CUDA driver against it.
      # Installing only python3.12-venv produces a venv whose every triton kernel dies at
      # runtime (measured 2026-12-07: g0_parity aborted inside RoPE).
      (apt-get update -qq && apt-get install -y -qq python3.12-venv python3.12 python3.12-dev) >/dev/null 2>&1 \
        || echo "install: apt install of python3.12-venv/python3.12-dev failed" >&2
    fi
  fi
  # Last resort before the venv branch: say plainly what is missing.
  if ! have uv && ! have python3.12 && ! have python3; then
    echo "install: no interpreter and no uv — cannot create the venv (image lacks python3.12)" >&2
    exit 67
  fi
  if [[ ! -x "$PY" ]]; then
    if command -v uv >/dev/null 2>&1; then
      uv venv --python 3.12 "$VENV" </dev/null
    else
      python3.12 -m venv "$VENV"
    fi
  fi
  # A venv can exist and still be unusable: triton compiles driver.c and needs Python.h.
  # A uv-managed interpreter carries its own headers; a DISTRO venv does not unless
  # python3.12-dev is installed. Assert here, where it is fixable, instead of letting every
  # triton kernel fail later inside the model forward (measured 2026-12-07, run 5).
  if [[ -x "$PY" ]]; then
    HDR="$("$PY" -c 'import sysconfig,os;print(os.path.join(sysconfig.get_paths()["include"],"Python.h"))' 2>/dev/null || true)"
    if [[ -z "$HDR" || ! -f "$HDR" ]]; then
      echo "install: no Python.h for this venv (triton cannot JIT-compile its driver); trying python3.12-dev"
      if command -v apt-get >/dev/null 2>&1; then
        (apt-get update -qq && apt-get install -y -qq python3.12-dev) >/dev/null 2>&1 || true
      fi
      HDR="$("$PY" -c 'import sysconfig,os;print(os.path.join(sysconfig.get_paths()["include"],"Python.h"))' 2>/dev/null || true)"
      if [[ -z "$HDR" || ! -f "$HDR" ]]; then
        echo "install: Python.h still absent after python3.12-dev; triton kernels will fail at runtime" >&2
        exit 69
      fi
    fi
    echo "install: Python.h at $HDR"
  fi

  if ! command -v uv >/dev/null 2>&1 && [[ ! -x "$VENV/bin/pip" ]]; then
    # A clean CUDA image has NO `python3`, only `python3.12` (measured). The bare call here
    # died with "python3: command not found" AFTER the venv already existed, which reads as
    # a venv failure and is not one.
    PYBOOT="$(command -v python3 || command -v python3.12 || true)"
    if [[ -z "$PYBOOT" ]]; then
      echo "install: no python3 or python3.12 available for ensurepip" >&2
      exit 68
    fi
    "$PYBOOT" -m ensurepip --upgrade >/dev/null
  fi

  TORCH_PIN="$(grep -E '^torch==' "$LOCK" || true)"
  if [[ -z "$TORCH_PIN" ]]; then
    echo "lock has no torch pin: $LOCK" >&2; exit 65
  fi
  grep -vE '^torch==' "$LOCK" > /tmp/lfm3-rest.lock

  if command -v uv >/dev/null 2>&1; then
    # uv has NO --no-input flag (verified against uv 0.12.23: "unexpected argument
    # '--no-input' found"). It is a pip flag and stays on the pip branch below. stdin is
    # already closed with </dev/null, which is what --no-input was standing in for.
    timeout "$TIMEOUT" uv pip install --python "$PY" --no-progress \
      --index-url https://download.pytorch.org/whl/cu130 "$TORCH_PIN" </dev/null
    timeout "$TIMEOUT" uv pip install --python "$PY" --no-progress \
      -r /tmp/lfm3-rest.lock </dev/null
  else
    timeout "$TIMEOUT" "$PY" -m pip install --no-input --disable-pip-version-check \
      --index-url https://download.pytorch.org/whl/cu130 "$TORCH_PIN" </dev/null
    timeout "$TIMEOUT" "$PY" -m pip install --no-input --disable-pip-version-check \
      -r /tmp/lfm3-rest.lock </dev/null
  fi
fi

# The read-back is the acceptance test: an install that completed is not an
# install that matches. This is what fails on drift.
# An optional flag must be an ARRAY, not a quoted parameter expansion: the quoted form
# "${VAR:+--flag}" still expands to ONE EMPTY ARGUMENT when VAR is unset, which argparse
# rejects with "unrecognized arguments:" and exit 2. Measured 2026-12-08: rc=2 with the
# quoted expansion, rc=0 without it, on every clean box.
EXTRA=()
[[ -z "${LFM3_ALLOW_NO_GPU:-}" ]] || EXTRA+=(--allow-no-gpu)
"$PY" "$HERE/check_env.py" --lock "$LOCK" ${EXTRA[@]+"${EXTRA[@]}"}
echo "install.sh: verified $($PY -c 'import sys;print(sys.version.split()[0])') venv at $VENV in $(( $(date +%s) - start ))s"
