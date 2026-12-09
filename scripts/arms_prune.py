#!/usr/bin/env python3
"""Drop the records of units that have no COMPLETE record, so the driver starts them FRESH.

WHY (overlord, measured 2026-12-07): a unit that fails by OOM writes NO run.json at all. train_arm.py
writes one only for a dry run, for a non-finite loss, and on a normal end; status="running" is set and
never persisted. So classify() decides from the CHECKPOINT, and a periodic save (every 50 steps) makes it
return "resume" - resuming to the exact step and batch that hit the wall, on the same card, with the same
2,134 MiB of headroom. That is not a retry, it is a rerun of the failure.

The three ways a unit can be non-complete and what each needs:
  OOM            ckpt exists, no run.json   -> prune both   -> fresh
  non-finite loss run.json status=failed    -> prune both   -> fresh (the driver would otherwise REFUSE it)
  bound cut      ckpt exists, no run.json   -> prune both   -> fresh
  complete       run.json status=complete   -> KEEP        -> driver skips it

Pruning is per (arm, seed), so it never touches another arm: the only global alternative is --force,
which would redo every unit including the ones that just finished.
"""
import argparse
import glob
import json
import os
import shutil
import sys


def is_complete(rj):
    try:
        return json.load(open(rj)).get("status") == "complete"
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--root", default=".artifacts/arms-run")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    removed, kept = [], []
    for kind in ("ckpt", "runs"):
        for d in sorted(glob.glob(os.path.join(args.root, kind, args.arm, "*"))):
            seed = os.path.basename(d)
            rj = os.path.join(args.root, "runs", args.arm, seed, "run.json")
            if is_complete(rj):
                kept.append(seed)
                continue
            removed.append(d)
            if not args.dry_run:
                shutil.rmtree(d, ignore_errors=True)

    verb = "would remove" if args.dry_run else "removed"
    print("prune %s: %s %d dir(s) [%s]; kept complete: %s" % (
        args.arm, verb, len(removed), ", ".join(removed) or "none",
        ", ".join(sorted(set(kept))) or "none"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())