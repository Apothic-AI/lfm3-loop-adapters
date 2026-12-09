#!/usr/bin/env python3
"""Run a network pull under a bytes-moved watchdog.

WHY THIS EXISTS (measured, 2026-12-06, prep stream A)
-----------------------------------------------------
hf_xet moved ZERO BYTES in three minutes with the process alive, idle and silent;
plain HTTPS to huggingface.co answered 200 in 0.25 s. A pull that is "running" is
not a pull that is moving bytes, and on a rented box the difference is billed while
it happens.

So the acceptance test for a pull is not "the process is alive": it is
**bytes moved > 0 within the stall window**. This wrapper enforces exactly that,
and the same rule applies to any future download step, not just HF.

    deploy/pull_watchdog.py --watch DIR [--stall-seconds 60] [--poll 5] -- CMD...

Exit codes: 0 child finished, 90 stalled (child killed), 65 bad usage,
otherwise the child's own exit code.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time


def dir_bytes(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", required=True, help="directory whose growth proves bytes moved")
    ap.add_argument("--stall-seconds", type=float, default=60.0)
    ap.add_argument("--poll", type=float, default=5.0)
    ap.add_argument("--label", default="pull")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        print("pull_watchdog: no command given", file=sys.stderr)
        return 65
    os.makedirs(args.watch, exist_ok=True)

    base = dir_bytes(args.watch)
    t0 = time.time()
    child = subprocess.Popen(cmd)
    moved = 0
    last = base
    last_move = t0
    while True:
        rc = child.poll()
        if rc is not None:
            moved = dir_bytes(args.watch) - base
            out = {"label": args.label, "ok": rc == 0, "child_rc": rc,
                   "bytes_moved": moved, "seconds": round(time.time() - t0, 1),
                   "watched": args.watch, "stalled": False}
            if rc == 0 and moved <= 0:
                # Legitimate case: everything was already cached, so nothing moved.
                # This is NOT the failure this watchdog exists for — that one is a
                # LIVE process that stops moving, which the loop below kills. A
                # 0-byte success is flagged and the caller's digest verification is
                # the authority on whether the bytes are actually there; returning
                # STALLED here would refuse to boot a box with warm weights.
                out["cached_or_noop"] = True
                print(json.dumps(out))
                print("pull_watchdog: child exited 0 and moved 0 bytes — cache hit or no-op; "
                      "verify the digests before trusting it", file=sys.stderr)
                return 0
            print(json.dumps(out))
            return rc
        time.sleep(args.poll)
        now = dir_bytes(args.watch)
        if now > last:
            last, last_move = now, time.time()
        elif time.time() - last_move > args.stall_seconds:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
            out = {"label": args.label, "ok": False, "child_rc": None,
                   "bytes_moved": now - base, "seconds": round(time.time() - t0, 1),
                   "watched": args.watch, "stalled": True,
                   "why": f"no byte growth for {args.stall_seconds:.0f}s"}
            print(json.dumps(out), file=sys.stderr)
            return 90


if __name__ == "__main__":
    sys.exit(main())
