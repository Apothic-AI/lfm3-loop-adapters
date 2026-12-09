#!/usr/bin/env bash
# Off-rental reproduction of the rented smoke box. No Vast, no spend.
#
# Runs deploy/install.sh inside the SAME image the rent uses, with a real GPU visible,
# from a clean filesystem each time. The point is to find the eighth defect for free
# instead of at $0.40/h.
#
#   harden-install.sh [--keep] [--steps install|onstart|smoke|all]
#
# Design notes, each earned from a rental failure:
#  - the image is the one the rent uses: nvidia/cuda:13.0.0-devel-ubuntu24.04
#  - the repo is mounted at /workspace/lfm3, the same path the rent rsyncs to
#  - the venv goes to /opt/lfm3/.venv, the same path install.sh defaults to
#  - NOTHING from the host venv is mounted, so a stray PATH or PYTHONPATH cannot make a
#    broken install look healthy
#  - the container is removed unless --keep, so the next run is genuinely clean
set -uo pipefail

IMAGE="${IMAGE:-nvidia/cuda:13.0.0-devel-ubuntu24.04}"
REPO="${REPO:-/workspace/lfm3}"
NAME="${NAME:-lfm3-harden}"
STEPS="install"
KEEP=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --keep) KEEP=1; shift ;;
    --steps) STEPS="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 64 ;;
  esac
done

LOG="${LOG:-/tmp/harden-install-$(date -u +%Y%m%dT%H%M%SZ).log}"
say() { printf '[%s] %s\n' "$(date -u +%H:%M:%SZ)" "$*" | tee -a "$LOG"; }

# --- a clean box every time -------------------------------------------------------
if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  say "removing stale container $NAME (a reused container is not a clean box)"
  docker rm -f "$NAME" >/dev/null 2>&1
fi

say "image=$IMAGE repo=$REPO steps=$STEPS log=$LOG"
docker images --format '{{.Repository}}:{{.Tag}}' | grep -qx "$IMAGE" \
  || { say "FATAL: image not present locally: $IMAGE"; exit 1; }

# --- the run ----------------------------------------------------------------------
# --gpus all matters: check_env.py fails without a visible device unless
# --allow-no-gpu is passed, and the rent box has one, so a CPU-only reproduction would
# not be the same environment.
# --rm only when the container is disposable. Build the array conditionally: substituting
# "" for --rm leaves an empty argument, which docker rejects.
# The repo is mounted at /src READ-ONLY and COPIED into /workspace/lfm3 inside the
# container. Measured reason: mounting it read-only at the working path made onstart.sh
# fail with "cannot create directory '/workspace/lfm3/.artifacts': Read-only file system"
# - a harness limitation wearing the shape of a product defect. On the rent box rsync
# leaves a writable tree, so the harness must too, without letting a test write into the
# operator's checkout.
RUN_ARGS=(--name "$NAME" --gpus all
          -v "$REPO":/src:ro
          -v /tmp/lfm3-harden-work:/workspace/work
          -w /workspace)
[[ "$KEEP" -eq 0 ]] && RUN_ARGS+=(--rm)

say "starting container"
docker run -d "${RUN_ARGS[@]}" "$IMAGE" sleep infinity >/dev/null || { say "FATAL: docker run failed"; exit 1; }
CID=$(docker ps -q -f "name=^${NAME}$")
say "container $CID"

say "copying the tree to /workspace/lfm3 (writable, as rsync leaves it on the box)"
docker exec "$CID" bash -lc 'mkdir -p /workspace && cp -a /src /workspace/lfm3 && ls -d /workspace/lfm3 >/dev/null' \
  || { say "FATAL: could not copy the tree into the container"; exit 1; }

cleanup() {
  local rc=$?
  if [[ "$KEEP" -eq 1 ]]; then
    say "keeping container $NAME (--keep)"
  else
    docker rm -f "$NAME" >/dev/null 2>&1
    say "container removed"
  fi
  say "exit rc=$rc"
  exit "$rc"
}
trap cleanup EXIT INT TERM

# The repo is mounted read-only so the install cannot quietly mutate the tree under us;
# install.sh writes only to /opt/lfm3 and /tmp.
say "=== preflight: what the image actually provides ==="
docker exec "$CID" bash -lc '
  set -u
  echo "python3.12: $(command -v python3.12 || echo ABSENT)"
  echo "python3:    $(command -v python3 || echo ABSENT)"
  echo "uv:         $(command -v uv || echo ABSENT)"
  echo "pip:        $(command -v pip || command -v pip3 || echo ABSENT)"
  python3.12 -c "import ensurepip; print(\"ensurepip: present\")" 2>/dev/null || echo "ensurepip: ABSENT"
  python3.12 -m venv --help >/dev/null 2>&1 && echo "venv module: present" || echo "venv module: ABSENT"
  command -v curl >/dev/null && echo "curl: present" || echo "curl: ABSENT"
  command -v git  >/dev/null && echo "git: present"  || echo "git: ABSENT"
  nvidia-smi -L 2>/dev/null | head -1 || echo "nvidia-smi: no device"
' 2>&1 | tee -a "$LOG"

say "=== install.sh ==="
START=$(date +%s)
docker exec "$CID" bash -lc 'cd /workspace/lfm3 && bash deploy/install.sh' 2>&1 | tee -a "$LOG"
INSTALL_RC=${PIPESTATUS[0]}
say "install.sh rc=$INSTALL_RC after $(( $(date +%s) - START ))s"

# Two independent conditions for "install succeeded", because one of them was not being
# read: a run on 2026-12-08 reported PASS while install.sh had actually failed at its final
# check_env.py call, and the log contained no rc line at all. An exit code alone is not
# enough either - the success line proves the script REACHED its end instead of dying.
if ! grep -q 'install.sh: verified' "$LOG" 2>/dev/null; then
  say "HARNESS/DEFECT: install.sh never printed its success line — treating as FAILURE"
  exit 1
fi

if [[ "$INSTALL_RC" -ne 0 ]]; then
  say "INSTALL FAILED — this is the defect to fix before renting"
  exit 1
fi

# The readback is the acceptance test, run independently of install.sh's own claim.
say "=== independent readback: check_env.py ==="
docker exec "$CID" bash -lc 'cd /workspace/lfm3 && /opt/lfm3/.venv/bin/python deploy/check_env.py --lock deploy/requirements.lock' 2>&1 | tee -a "$LOG"
READBACK_RC=${PIPESTATUS[0]}
say "check_env.py rc=$READBACK_RC"

if [[ "$READBACK_RC" -ne 0 ]]; then
  say "READBACK FAILED — install reported success but the environment does not match"
  exit 1
fi

if [[ "$STEPS" == "onstart" || "$STEPS" == "all" ]]; then
  say "=== onstart.sh --source hf ==="
  docker exec "$CID" bash -lc 'cd /workspace/lfm3 && export HF_HUB_DISABLE_XET=1 && bash deploy/onstart.sh --source hf' 2>&1 | tee -a "$LOG"
  ONSTART_RC=${PIPESTATUS[0]}
  say "onstart rc=$ONSTART_RC"
  # STOP here. Running smoke after onstart aborted measures a model onstart never produced,
  # and on 2026-12-08 that produced both a confusing HF error AND a PASS.
  if [[ "$ONSTART_RC" -ne 0 ]]; then
    say "ONSTART FAILED — not running smoke against a model that was never produced"
    exit 1
  fi
fi

if [[ "$STEPS" == "smoke" || "$STEPS" == "all" ]]; then
  say "=== smoke_box.sh ==="
  docker exec "$CID" bash -lc 'cd /workspace/lfm3 && bash deploy/smoke_box.sh --seq 2048,4096 --dph-total 0.0 --out /workspace/work/smoke.json' 2>&1 | tee -a "$LOG"
  SMOKE_RC=${PIPESTATUS[0]}
  say "smoke rc=$SMOKE_RC"

  # Retrieve the artifact BEFORE this script removes the container. smoke_box.py also
  # prints its numbers, so a green is not silent - but a file that is deleted is not
  # reproducible, and a verdict is only worth what a second person can check.
  SMOKE_ARTIFACT=0
  SMOKE_JSON="${SMOKE_JSON:-/tmp/lfm3-smoke-$(date -u +%Y%m%dT%H%M%SZ).json}"
  if docker cp "$CID:/workspace/work/smoke.json" "$SMOKE_JSON" >/dev/null 2>&1 && [[ -s "$SMOKE_JSON" ]]; then
    SMOKE_ARTIFACT=1
    say "smoke artifact: $SMOKE_JSON ($(wc -c < "$SMOKE_JSON") B, sha256 $(sha256sum "$SMOKE_JSON" | cut -c1-16))"
  else
    say "smoke artifact NOT retrieved from the container (a rc alone is not evidence)"
  fi
fi

# The verdict names exactly what passed. "install.sh + readback green" while smoke failed
# was a true sentence with a false exit code on 2026-12-08, which is the shape this whole
# night has been about.
if [[ "$STEPS" == "smoke" || "$STEPS" == "all" ]]; then
  if [[ "${SMOKE_RC:-1}" -ne 0 ]]; then
    say "FAILED: smoke rc=${SMOKE_RC:-unset} (install and readback were green; smoke was not)"
    exit 1
  fi
  if [[ "${SMOKE_ARTIFACT:-0}" -ne 1 ]]; then
    say "FAILED: smoke rc=0 but smoke.json was not retrieved; the numbers exist only in the"
    say "        console log of a container that has been deleted, so nobody can check them"
    exit 1
  fi
  say "PASS: install.sh + independent readback + smoke all green (artifact $SMOKE_JSON)"
else
  say "PASS: install.sh + independent readback green (steps=$STEPS; smoke not requested)"
fi
exit 0
