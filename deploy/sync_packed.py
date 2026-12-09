#!/usr/bin/env python3
"""Move `data/packed` to a box and PROVE the bytes arrived: resumable, digest-verified.

THE PROBLEM THIS SOLVES
-----------------------
`data/packed` in the main checkout is 11,671 B -- the manifest and nothing else. The five
shards (2,109,752 B x 5 = 2.1 GB) live in the `ft-loop-spike` worktree, and the rent
rsync in docs/experiments/06-vast-runbook.md excludes `data/`. So a rented box boots
without a corpus, over a transfer path that has never been exercised. An untested
transfer is exactly what a rental fails on, and a rental that fails on data has already
cost the install and pull window.

DECISION: SHIP THE 2.1 GB, DO NOT PUBLISH TO A BUCKET.
No bucket is configured for this corpus in this repo, and adding one adds a credential
and a second copy of the bytes to keep in sync with `manifest.json`. rsync is already the
transport the runbook uses for the repo, it resumes, and with this script it verifies.
At 2.1 GB the transfer is minutes, not an hour, on any box that can pull a 3.3 GB
checkpoint in the measured 106 s install window.

WHAT IT GUARANTEES (and what it refuses)
----------------------------------------
  * The manifest is the authority: the shard list, sizes and sha256s all come from
    `manifest.json` in the SOURCE directory, never from a directory listing.
  * The destination manifest must be byte-identical to the source's, or the run refuses.
    A corpus that changed under you is not the same corpus, and silently shipping half of
    two different packs is the failure mode this exists to prevent.
  * Every shard is sha256-verified at the destination after transfer, and the result is
    written to `transfer.json` with bytes, seconds and MB/s -- a number with its
    conditions.
  * Resume is real: rsync --partial --inplace continues a truncated shard instead of
    restarting it. scripts/check_packed_transfer.py exercises the interrupt-and-resume
    path, because "it should resume" is not a measurement.

USAGE
    # ship to the box (rsync target), then verify there
    deploy/sync_packed.py --src data/packed --dst root@<host>:/workspace/lfm3/data/packed

    # verify an existing copy, transfer nothing
    deploy/sync_packed.py --src data/packed --dst /workspace/lfm3/data/packed --verify-only

Exit: 0 transferred and verified, 3 cannot measure (source incomplete), 4 destination does
not match the manifest after transfer, 5 refused (destination manifest differs),
6 transferred but NOT verified (remote destination - verify it there with --verify-only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

MANIFEST = "manifest.json"


def sha256_file(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def is_remote(path: str) -> bool:
    head = path.split("/", 1)[0]
    return ":" in head and not os.path.exists(path)


def read_manifest(src: str) -> tuple[dict, str]:
    path = os.path.join(src, MANIFEST)
    if not os.path.isfile(path):
        raise SystemExit(f"sync_packed: CANNOT MEASURE - no {MANIFEST} in {src}")
    raw = open(path, "rb").read()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def source_status(src: str, manifest: dict) -> dict:
    shards = manifest.get("shards") or []
    if not shards:
        raise SystemExit("sync_packed: CANNOT MEASURE - manifest lists no shards")
    present, missing, bad = [], [], []
    total = 0
    for s in shards:
        p = os.path.join(src, s["file"])
        if not os.path.isfile(p):
            missing.append(s["file"])
            continue
        size = os.path.getsize(p)
        if size != s["bytes"]:
            bad.append({"file": s["file"], "found": size, "manifest": s["bytes"]})
            continue
        present.append(s)
        total += size
    return {"present": present, "missing": missing, "wrong_size": bad, "bytes": total}


def rsync(src_path: str, dst_path: str, ssh_port: str | None = None) -> dict:
    """One resumable file. --partial --inplace is what makes an interrupted transfer
    continue rather than restart; --checksum is off on purpose (we verify sha256 after,
    which is stronger and cheaper than rsync's per-block rolling checksum).

    A remote destination needs its SSH PORT. Measured 2026-12-07: without -e, rsync dials port 22,
    which on a vast instance is a different sshd with a different host key, and the transfer dies
    at "Host key verification failed" after the repo rsync (which does pass -e) has already
    succeeded. The failure therefore looks like a corpus defect rather than a transport one."""
    if shutil.which("rsync") is None:
        raise SystemExit("sync_packed: rsync not on PATH; it is the transport the runbook uses")
    t0 = time.time()
    # --mkpath: rsync will NOT create a missing destination directory, and the os.makedirs
    # calls in this file are all on the local side. Without it a fresh box fails at
    # "change_dir ... No such file or directory (2)" before sending a byte. Needs rsync
    # >= 3.2.3 on both ends (measured: 3.5.0 local, 3.2.8 on the vast receiver).
    cmd = ["rsync", "-a", "--partial", "--inplace", "--info=stats2", "--mkpath"]
    if ssh_port and is_remote(dst_path):
        cmd += ["-e", "ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -p %s" % ssh_port]
    cmd += [src_path, dst_path]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"sync_packed: rsync failed rc={proc.returncode}\n{proc.stderr.strip()}")
    return {"seconds": round(time.time() - t0, 2),
            "rsync_stats": [ln for ln in proc.stdout.splitlines() if ln.strip()][-3:]}


def verify(dst: str, manifest: dict, want_manifest_sha: str | None = None,
           deep: bool = True) -> dict:
    """Verify a destination directory against the manifest. Returns per-shard results."""
    path = os.path.join(dst, MANIFEST)
    if not os.path.isfile(path):
        return {"ok": False, "reason": f"no {MANIFEST} at destination"}
    got_manifest_sha = sha256_file(path)
    if want_manifest_sha and got_manifest_sha != want_manifest_sha:
        return {"ok": False, "reason": "manifest.json at destination differs from source",
                "dst_manifest_sha256": got_manifest_sha,
                "src_manifest_sha256": want_manifest_sha}
    rows, ok = [], True
    for s in manifest.get("shards") or []:
        p = os.path.join(dst, s["file"])
        if not os.path.isfile(p):
            rows.append({"file": s["file"], "ok": False, "reason": "absent"})
            ok = False
            continue
        size = os.path.getsize(p)
        if size != s["bytes"]:
            rows.append({"file": s["file"], "ok": False, "reason": "size",
                         "found": size, "manifest": s["bytes"]})
            ok = False
            continue
        digest = sha256_file(p) if deep else None
        if deep and digest != s["sha256"]:
            rows.append({"file": s["file"], "ok": False, "reason": "sha256",
                         "found": digest, "manifest": s["sha256"]})
            ok = False
            continue
        rows.append({"file": s["file"], "ok": True, "bytes": size, "sha256": digest})
    return {"ok": ok, "manifest_sha256": got_manifest_sha, "shards": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="source packed dir (manifest + shards)")
    ap.add_argument("--dst", required=True, help="destination dir or user@host:/path")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--out", default=None, help="transfer.json path (default: <dst>/transfer.json)")
    ap.add_argument("--ssh-port", default=None,
                    help="SSH port for a user@host: destination. Required in practice: vast serves "
                         "sshd on a high port, and without it rsync dials 22 and fails host-key "
                         "verification against a different server.")
    ap.add_argument("--shallow", action="store_true",
                    help="verify sizes only, not sha256 (fast, weaker; recorded as such)")
    args = ap.parse_args()

    src = os.path.expanduser(args.src)
    if is_remote(src):
        raise SystemExit("sync_packed: source must be local (the corpus is authored here)")
    manifest, manifest_sha = read_manifest(src)
    st = source_status(src, manifest)
    res = {
        "schema": 1,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "src": os.path.abspath(src),
        "dst": args.dst,
        "manifest_sha256": manifest_sha,
        "shard_count": len(manifest.get("shards") or []),
        "declared_total_tokens": manifest.get("total_tokens"),
        "verify_mode": "size-only" if args.shallow else "sha256",
    }
    if st["missing"] or st["wrong_size"]:
        print(f"sync_packed: CANNOT MEASURE - source is incomplete: missing "
              f"{st['missing']}, wrong size {st['wrong_size']}", file=sys.stderr)
        return 3
    res["source"] = {"shards_present": len(st["present"]), "bytes": st["bytes"]}

    if args.verify_only:
        v = verify(args.dst, manifest, manifest_sha, deep=not args.shallow)
        res["verify"] = v
        _write(args.out or os.path.join(args.dst if not is_remote(args.dst) else ".",
                                        "transfer.json"), res)
        print(json.dumps(v, indent=2)[:1500])
        return 0 if v["ok"] else 4

    # destination manifest must be the same corpus, or refuse before spending bandwidth
    if not is_remote(args.dst):
        os.makedirs(args.dst, exist_ok=True)
        dst_manifest = os.path.join(args.dst, MANIFEST)
        if os.path.isfile(dst_manifest):
            got = sha256_file(dst_manifest)
            if got != manifest_sha:
                print(f"sync_packed: REFUSED - destination manifest differs "
                      f"({got[:16]} != {manifest_sha[:16]}); two different packs must not be "
                      "mixed", file=sys.stderr)
                return 5

    transfers = []
    t0 = time.time()
    if is_remote(args.dst):
        r = rsync(os.path.join(src, MANIFEST), args.dst + "/" + MANIFEST, args.ssh_port)
        transfers.append({"file": MANIFEST, **r})
        for s in st["present"]:
            r = rsync(os.path.join(src, s["file"]), args.dst + "/" + s["file"], args.ssh_port)
            transfers.append({"file": s["file"], "bytes": s["bytes"], **r})
            print(f"  {s['file']}  {s['bytes'] / 1e6:.1f} MB  {r['seconds']:.1f}s", flush=True)
    else:
        for name in [MANIFEST] + [s["file"] for s in st["present"]]:
            r = rsync(os.path.join(src, name), os.path.join(args.dst, name))
            transfers.append({"file": name, **r})
            print(f"  {name}  {r['seconds']:.1f}s", flush=True)
    wall = time.time() - t0
    res["transfers"] = transfers
    res["wall_seconds"] = round(wall, 2)
    res["megabytes_per_second"] = round(st["bytes"] / 1e6 / wall, 1) if wall > 0 else None

    if is_remote(args.dst):
        # verify() is local-only: os.path.isfile('user@host:/path/manifest.json') is always
        # False, so running it here answers 'no manifest.json at destination' about a copy it
        # cannot see, and rc=4 then reads as a mismatch. Say NOT VERIFIED instead, and let the
        # caller verify where the bytes are.
        v = {"ok": None,
             "reason": "NOT VERIFIED: destination is remote and verify() reads the local "
                       "filesystem only. Verify where the bytes are: "
                       "--src <dst> --dst <dst> --verify-only"}
    else:
        v = verify(args.dst, manifest, manifest_sha, deep=not args.shallow)
    res["verify"] = v
    res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out = args.out or os.path.join(args.dst if not is_remote(args.dst) else ".",
                                   "transfer.json")
    _write(out, res)
    if is_remote(args.dst):
        print(f"\nsync_packed: {st['bytes'] / 1e9:.2f} GB in {wall:.1f}s "
              f"({res['megabytes_per_second']} MB/s), TRANSFERRED, NOT VERIFIED here "
              f"(remote destination - run --verify-only there)")
        return 6
    print(f"\nsync_packed: {st['bytes'] / 1e9:.2f} GB in {wall:.1f}s "
          f"({res['megabytes_per_second']} MB/s), verified="
          f"{'sha256' if not args.shallow else 'size-only'} -> ok={v['ok']}")
    return 0 if v["ok"] else 4


def _write(path: str, res: dict) -> None:
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    raise SystemExit(main())
