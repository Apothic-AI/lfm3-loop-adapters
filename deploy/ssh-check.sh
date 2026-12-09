#!/usr/bin/env bash
# Key-only SSH check. Two separate claims, and they are not the same claim:
#   (a) the form returns an EXIT STATUS and never prompts — provable locally, below;
#   (b) a specific box accepts our key — needs a box, so it is PENDING.
#
#   deploy/ssh-check.sh --show-key            # print the public key to embed
#   deploy/ssh-check.sh --local-proof         # prove non-interactivity (no box)
#   deploy/ssh-check.sh <host>                # (b): PENDING until a box exists
#
# The invocation is fixed here and repeated in the README so the box run cannot be
# "an ssh that works" but a different one: BatchMode=yes (no prompt, ever),
# PreferredAuthentications=publickey + PasswordAuthentication=no (key only),
# StrictHostKeyChecking=accept-new (add the host key once, non-interactively),
# ConnectTimeout (a dead host fails instead of hanging a boot).
set -euo pipefail

KEY="${LFM3_SSH_KEY:?set LFM3_SSH_KEY to the path of your ssh private key}"
SSH_OPTS=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10
          -o PreferredAuthentications=publickey -o PasswordAuthentication=no
          -o NumberOfPasswordPrompts=0)

usage() { sed -n '2,17p' "$0"; }

case "${1:---local-proof}" in
  --show-key)
    [[ -f "$KEY.pub" ]] || { echo "no public key at $KEY.pub" >&2; exit 2; }
    stat -c 'private key %n mode=%a owner=%U' "$KEY" >&2
    cat "$KEY.pub"
    ;;
  --local-proof)
    # Non-interactivity proof that needs no box: a TEST-NET-1 address (RFC 5737,
    # guaranteed unroutable) must fail fast with an exit status, not wait for input.
    set +e
    start=$(date +%s)
    out=$(ssh "${SSH_OPTS[@]}" 192.0.2.1 'echo SSH_OK' </dev/null 2>&1)
    rc=$?
    secs=$(( $(date +%s) - start ))
    set -e
    echo "ssh exit=$rc in ${secs}s (255 expected; any value is an exit status, not a prompt)"
    echo "stderr: ${out:-<none>}"
    if printf '%s' "$out" | grep -qiE 'password:|passphrase for|Are you sure you want to continue'; then
      echo "SSH CHECK FAIL: ssh asked for input" >&2; exit 1
    fi
    if [[ "$secs" -gt 20 ]]; then
      echo "SSH CHECK FAIL: took ${secs}s — ConnectTimeout did not bound it" >&2; exit 1
    fi
    # Config read-back: the options actually resolved by ssh for that target.
    ssh -G "${SSH_OPTS[@]}" 192.0.2.1 </dev/null | grep -Ei '^(batchmode|preferredauthentications|passwordauthentication|numberofpasswordprompts|stricthostkeychecking) '
    echo "SSH CHECK OK: non-interactive form returns a status"
    ;;
  --pending|"")
    usage
    cat <<'PENDING'
PENDING (box-dependent, not run here — there is no box and none will be rented):
  deploy/ssh-check.sh <host>
  = ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 \
        -o PreferredAuthentications=publickey -o PasswordAuthentication=no \
        -o NumberOfPasswordPrompts=0 <host> 'echo SSH_OK; uname -srm; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader'
  PASS condition: exit 0, stdout begins SSH_OK, and no prompt appears even with stdin closed.
PENDING
    exit 3
    ;;
  -h|--help) usage ;;
  *)
    echo "ssh-check: host run is PENDING until a box exists; exact command above." >&2
    echo "ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -o PreferredAuthentications=publickey -o PasswordAuthentication=no -o NumberOfPasswordPrompts=0 $1 'echo SSH_OK'"
    exit 3
    ;;
esac
