#!/usr/bin/env python3
"""Print the ids of Vast instances whose label mentions a given substring, one per line.

DURABLE HOME. This file was live-only until 2026-12-07 (overlord measured: git ls-files | grep -c
find-lfm3 = 0), while the safety of the whole destroy path rested on its semantics: train-rent.sh's
EXIT/INT/TERM trap destroys every instance this prints, and the a5 chain's guard decides what counts
as a conflict the same way. A file with no durable home deciding what gets destroyed is the mirror-drift
class we keep paying for.

THE SEMANTICS ARE A SUBSTRING TEST, and that is load-bearing:
    if LABEL in (row.get("label") or "").lower():
so the default matches any label containing "lfm3", and a label such as "a5-complete" matches NOTHING.
That is precisely why the follow-up a5 rent is labelled a5-complete: it must not be collected by the
run-6 trap or by rent-watchdog.sh, which destroys any label containing "lfm3".

Exists so the shell never has to parse Vast's JSON inline: `vastai create instance` returns a
single-quoted Python dict (not JSON), which is exactly how a created instance lost its handle and kept
billing after the rent script exited.

NOTE: the copy in use at run time is /workspace/.local/state/lfm3/find-lfm3-instance.py, referenced by
absolute path from train-rent.sh. Aligning that reference with this file is part of the pending
absolute-path/venv cleanup; until then this copy is the record of what the semantics must be.
"""
import json
import subprocess
import sys

LABEL = (sys.argv[1] if len(sys.argv) > 1 else "lfm3").lower()
try:
    proc = subprocess.run(["vastai", "show instances", "--raw"],
                          capture_output=True, text=True, timeout=60)
except Exception as exc:
    print("find-lfm3-instance: CANNOT MEASURE - could not run vastai: %s" % exc, file=sys.stderr)
    sys.exit(3)

# ORDER MATTERS, and it was wrong: the old code did `json.loads(out) if out.strip() else []`, so a
# FAILED command with empty stdout became an empty list and the caller read it as "nothing to
# destroy". Status first, then emptiness, then parseability, then shape.
if proc.returncode != 0:
    print("find-lfm3-instance: CANNOT MEASURE - vastai exited %d: %s"
          % (proc.returncode, (proc.stderr or "").strip()[:200]), file=sys.stderr)
    sys.exit(3)
if not proc.stdout.strip():
    print("find-lfm3-instance: CANNOT MEASURE - vastai printed nothing, which is not the same claim "
          "as an empty instance list", file=sys.stderr)
    sys.exit(3)
try:
    rows = json.loads(proc.stdout)
except Exception as exc:
    print("find-lfm3-instance: CANNOT MEASURE - unparseable instance list: %s" % exc, file=sys.stderr)
    sys.exit(3)
if not isinstance(rows, list):
    print("find-lfm3-instance: CANNOT MEASURE - instance list is %s, not a list"
          % type(rows).__name__, file=sys.stderr)
    sys.exit(3)

for row in rows:
    if LABEL in (row.get("label") or "").lower():
        print(row.get("id"))
