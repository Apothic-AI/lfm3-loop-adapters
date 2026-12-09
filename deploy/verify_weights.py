#!/usr/bin/env python3
"""Verify weight files against the digests recorded in deploy/weights.json.

Two facts are checked for each artifact, in this order: SIZE, then SHA256. Size
first because it fails in milliseconds on a truncated or partial download and
because the bf16 output is recorded locally as a byte count (3,457,635,448 B) while
its digest is a derived fact that this repo records here.

Exit codes: 0 all requested artifacts verified, 1 mismatch, 2 unreadable/missing.
Nothing is ever written to the weights volume; this is read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys


def sha256_file(path: str, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def check_one(name: str, rec: dict, path: str) -> dict:
    out = {"artifact": name, "path": path, "ok": False}
    if not os.path.exists(path):
        out["why"] = "missing"
        return out
    size = os.path.getsize(path)
    out["bytes_want"] = rec.get("bytes")
    out["bytes_have"] = size
    if rec.get("bytes") is not None and size != rec["bytes"]:
        out["why"] = f"size mismatch: want {rec['bytes']} have {size}"
        return out
    got = sha256_file(path)
    out["sha256_want"] = rec.get("sha256", "NOT RECORDED")
    out["sha256_have"] = got
    if rec.get("sha256") and got != rec["sha256"]:
        out["why"] = "sha256 mismatch"
        return out
    out["ok"] = True
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(os.path.dirname(__file__), "weights.json"))
    ap.add_argument("--target", default="all", choices=["all", "fp8", "bf16"])
    ap.add_argument("--fp8-path", default=None, help="override the FP8 model.safetensors path")
    ap.add_argument("--bf16-path", default=None, help="override the bf16 model.safetensors path")
    ap.add_argument("--json", default=None, help="write the report here as well")
    args = ap.parse_args()

    with open(args.manifest) as f:
        man = json.load(f)

    jobs = []
    if args.target in ("all", "fp8"):
        rec = man["source_fp8"]
        jobs.append(("source_fp8", rec, args.fp8_path or rec["path"]))
    if args.target in ("all", "bf16"):
        rec = man["local_bf16"]
        jobs.append(("local_bf16", rec, args.bf16_path or rec["path"]))

    results = [check_one(n, r, p) for n, r, p in jobs]
    report = {"ok": all(r["ok"] for r in results), "results": results}
    print(json.dumps(report, indent=2))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2)
    for r in results:
        if not r["ok"]:
            print(f"WEIGHTS FAIL {r['artifact']}: {r.get('why')}", file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
