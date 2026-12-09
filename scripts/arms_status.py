#!/usr/bin/env python3
"""Print units of one arm whose own record is NOT complete, one "seed=<s> status=<st>" per line.

Exists so the follow-up rent can decide with a MEASUREMENT whether resuming an arm is worth the
bound. Run 6 will reach a4 with 2,134 MiB free on a 24,080 MiB card (a3 after_train 21,948), and a4 is
the arm whose branch-and-pay is most likely to need more; if it OOMs, retrying it on the next box
would spend ~30 minutes reproducing a deterministic failure. A transient failure looks different from a
complete one only in this field, so read it rather than guess.

Prints nothing and exits 0 when every unit of the arm is complete or when the arm is absent.
"""
import argparse
import glob
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--root", default=".artifacts/arms-run")
    args = ap.parse_args()
    want = args.arm.lower()
    bad = []
    seen = 0
    for p in sorted(glob.glob(os.path.join(args.root, "**", "run.json"), recursive=True)):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        if str(d.get("arm", "")).lower() != want:
            continue
        seen += 1
        st = d.get("status")
        if st != "complete":
            seed = (d.get("config") or {}).get("seed", d.get("seed"))
            bad.append("seed=%s status=%s" % (seed, st))
    for b in bad:
        print(b)
    if not seen:
        print("arm=%s absent from %s" % (want, args.root), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())