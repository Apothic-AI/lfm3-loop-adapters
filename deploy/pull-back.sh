#!/usr/bin/env bash
# Pull a run's checkpoint + logs back to local storage, resumably, and verify every
# byte on arrival.
#
#   deploy/pull-back.sh <host> <run-id> [--remote-root DIR] [--dest DIR] [--reload-check]
#
# <host> is an ssh target, or the literal "local" (self-test against a local
# directory) so the same code path can be exercised with no box.
#
# Resumability: rsync --partial --append-verify keeps a truncated destination file
# and appends only missing bytes on the next attempt; --append-verify re-checks the
# appended prefix's digest, so a corrupted prefix is detected rather than trusted.
#
# Verification is two-sided: sha256sum is computed on the remote (or source) and
# locally, and the pull fails on any mismatch. A local-only check would prove the
# file matches itself.
set -euo pipefail

HOST="${1:?usage: pull-back.sh <host|local> <run-id> [opts]}"
RUN_ID="${2:?usage: pull-back.sh <host|local> <run-id> [opts]}"
shift 2

REMOTE_ROOT="/workspace/runs"
DEST_ROOT=""
RELOAD=0
FILES="adapter.pt events.jsonl heartbeat.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --remote-root) REMOTE_ROOT="$2"; shift 2 ;;
    --dest) DEST_ROOT="$2"; shift 2 ;;
    --files) FILES="$2"; shift 2 ;;
    --reload-check) RELOAD=1; shift ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 64 ;;
  esac
done

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
DEST="${DEST_ROOT:-$ROOT/.artifacts/pulled/$RUN_ID}"
mkdir -p "$DEST"

remote_cmd() { # run a command on the source and echo its stdout
  if [[ "$HOST" == "local" || "$HOST" == local:* ]]; then
    bash -c "$1"
  else
    ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 "$HOST" "$1"
  fi
}

if [[ "$HOST" == "local" || "$HOST" == local:* ]]; then
  SRC="${HOST#local:}"
  [[ "$SRC" == "$HOST" ]] && SRC="$REMOTE_ROOT/$RUN_ID"
  RSYNC_SRC="$SRC/"
  RSYNC_E=()
else
  RSYNC_SRC="$HOST:$REMOTE_ROOT/$RUN_ID/"
  RSYNC_E=(-e "ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15")
fi

echo "pull-back: $RSYNC_SRC -> $DEST (files: $FILES)"
rsync -az --partial --append-verify --protect-args --info=stats1 \
  "${RSYNC_E[@]}" --include='*/' --include='adapter.pt' --include='events.jsonl' \
  --include='heartbeat.json' --exclude='*' "$RSYNC_SRC" "$DEST/"

# --- two-sided digest verification ---
fails=0
for f in $FILES; do
  if [[ ! -f "$DEST/$f" ]]; then
    echo "pull-back: MISSING $f" >&2; fails=$((fails + 1)); continue
  fi
  if [[ "$HOST" == "local" || "$HOST" == local:* ]]; then
    want="$(sha256sum "$SRC/$f" 2>/dev/null | awk '{print $1}')"
  else
    want="$(remote_cmd "sha256sum '$REMOTE_ROOT/$RUN_ID/$f' 2>/dev/null" | awk '{print $1}')"
  fi
  have="$(sha256sum "$DEST/$f" | awk '{print $1}')"
  if [[ -z "$want" ]]; then
    # Cannot verify against an unreadable source: this is NOT a pass.
    echo "pull-back: CANNOT VERIFY $f (source digest unreadable)" >&2; fails=$((fails + 1)); continue
  fi
  if [[ "$want" != "$have" ]]; then
    echo "pull-back: DIGEST MISMATCH $f want=$want have=$have" >&2; fails=$((fails + 1))
  else
    echo "pull-back: ok $f $have"
  fi
done

python3 - "$DEST" "$RUN_ID" "$fails" <<'PY'
import json, os, sys, time
dest, run_id, fails = sys.argv[1], sys.argv[2], int(sys.argv[3])
files = {}
for name in sorted(os.listdir(dest)):
    p = os.path.join(dest, name)
    if os.path.isfile(p):
        files[name] = os.path.getsize(p)
obj = {"run_id": run_id, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
       "digest_failures": fails, "files": files, "ok": fails == 0}
with open(os.path.join(dest, "PULLBACK.json"), "w") as f:
    json.dump(obj, f, indent=2)
print(json.dumps(obj, indent=2))
PY

if [[ "$fails" -ne 0 ]]; then
  echo "pull-back: FAILED ($fails file(s))" >&2
  exit 1
fi

if [[ "$RELOAD" -eq 1 ]]; then
  if [[ ! -f "$DEST/adapter.pt" ]]; then
    echo "pull-back: --reload-check needs adapter.pt" >&2; exit 1
  fi
  python3 "$ROOT/scripts/verify_adapter_reload.py" --adapter "$DEST/adapter.pt" \
    --model "${LFM3_BF16:-$ROOT/.artifacts/bf16}" --expect \
    --ref "$ROOT/.artifacts/a2-smoke/logits_ref.json" \
    --emit-ref-if-missing
fi

echo "pull-back: OK $RUN_ID -> $DEST"
