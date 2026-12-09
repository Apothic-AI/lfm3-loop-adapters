#!/usr/bin/env python3
"""Test the corpus transfer path: copy, resume, verify, and refuse -- on real bytes.

deploy/sync_packed.py claims three things a rental depends on: it moves 2.1 GB, it
resumes a truncated shard instead of restarting it, and it refuses a destination whose
manifest is not the source's. Claims are cheap; this runs each one against the real
shards in the ft-loop-spike worktree.

  C1  full copy of all five shards -> sha256-verified, MB/s recorded
  C2  resume: truncate one destination shard to 40 %, re-run -> completes, verified
  C3  corrupt one byte in the destination -> --verify-only must FAIL (rc 4)
  C4  destination manifest from a different pack -> REFUSED (rc 5)
  C5  source missing a declared shard -> CANNOT MEASURE (rc 3), checked on a mini corpus
      so it does not need a second 2.1 GB copy
  C6  the trainer accepts the transferred copy: train_arm.py --dry-run against it reports
      the same manifest digest and five shards, i.e. the bytes that arrived are the bytes
      the trainer will read

The destination is a temporary directory that is removed at the end -- the local disk is
93 % full and this must not leave 2.1 GB behind. Nothing here touches the GPU.

USAGE
    scripts/check_packed_transfer.py [--src <packed dir>] [--keep]
Exit: 0 all cases behaved, 1 a case misbehaved, 3 cannot measure (source absent).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYNC = os.path.join(ROOT, "deploy", "sync_packed.py")
TRAINER = os.path.join(ROOT, "scripts", "train_arm.py")
DEFAULT_SRC = "/workspace/.herdr/worktrees/lfm3/ft-loop-spike/data/packed"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list) -> tuple[int, str]:
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr)


class Case:
    def __init__(self):
        self.rows, self.bad, self.skipped = [], [], []

    def check(self, name, ok, detail):
        self.rows.append({"case": name, "ok": bool(ok), "detail": detail})
        if not ok:
            self.bad.append(name)
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")

    def cannot(self, name, detail):
        """Not a pass and not a failure: the instrument could not measure this case. A case that
        reports FAIL because its own environment lacks a dependency accuses the code under test."""
        self.rows.append({"case": name, "ok": None, "cannot_measure": True, "detail": detail})
        self.skipped.append(name)
        print(f"CANNOT MEASURE  {name}: {detail}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--dst", default="/tmp/lfm3-packed-transfer-test")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()

    src = os.path.expanduser(args.src)
    if not os.path.isfile(os.path.join(src, "manifest.json")):
        print(f"check_packed_transfer: CANNOT MEASURE - no packed corpus at {src}",
              file=sys.stderr)
        return 3
    manifest = json.load(open(os.path.join(src, "manifest.json")))
    src_manifest_sha = sha256_file(os.path.join(src, "manifest.json"))
    total_bytes = sum(s["bytes"] for s in manifest["shards"])
    free = shutil.disk_usage("/tmp").free
    if free < total_bytes * 1.6:
        print(f"check_packed_transfer: CANNOT MEASURE - {free / 1e9:.1f} GB free at /tmp, "
              f"need {total_bytes * 1.6 / 1e9:.1f} GB", file=sys.stderr)
        return 3

    shutil.rmtree(args.dst, ignore_errors=True)
    c = Case()

    # C1: the real transfer
    t0 = time.time()
    rc, out = run([sys.executable, SYNC, "--src", src, "--dst", args.dst])
    wall = time.time() - t0
    tr = os.path.join(args.dst, "transfer.json")
    art = json.load(open(tr)) if os.path.isfile(tr) else {}
    verified = all(r["ok"] for r in art.get("verify", {}).get("shards", []))
    c.check("C1_full_copy_verified", rc == 0 and verified
            and len(art.get("verify", {}).get("shards", [])) == len(manifest["shards"]),
            f"rc={rc}, {total_bytes / 1e9:.2f} GB in {wall:.1f}s "
            f"({art.get('megabytes_per_second')} MB/s), "
            f"{len(art.get('verify', {}).get('shards', []))} shards sha256-verified")

    # C2: resume a truncated shard
    victim = os.path.join(args.dst, manifest["shards"][3]["file"])
    keep = int(os.path.getsize(victim) * 0.4)
    with open(victim, "rb") as f:
        head = f.read(keep)
    with open(victim, "wb") as f:
        f.write(head)
    t0 = time.time()
    rc, out = run([sys.executable, SYNC, "--src", src, "--dst", args.dst])
    resume_wall = time.time() - t0
    art2 = json.load(open(tr)) if os.path.isfile(tr) else {}
    ok2 = rc == 0 and all(r["ok"] for r in art2.get("verify", {}).get("shards", []))
    c.check("C2_resume_after_truncation", ok2,
            f"rc={rc}, truncated {manifest['shards'][3]['file']} to {keep / 1e6:.0f} MB, "
            f"re-run took {resume_wall:.1f}s (full copy was {wall:.1f}s) and verified")

    # C3: a corrupted byte must be caught
    with open(victim, "r+b") as f:
        f.seek(1000)
        b = f.read(1)
        f.seek(1000)
        f.write(bytes([b[0] ^ 0xFF]))
    rc, out = run([sys.executable, SYNC, "--src", src, "--dst", args.dst, "--verify-only"])
    c.check("C3_verify_catches_corruption", rc == 4 and "sha256" in out,
            f"rc={rc} (4 = destination does not match the manifest), "
            f"said: {out.strip().splitlines()[-1][:90] if out.strip() else ''}")

    # C4: a destination from a different pack is refused
    other = os.path.join(args.dst, "other-pack")
    os.makedirs(other, exist_ok=True)
    fake = dict(manifest, total_tokens=1, note="a different pack")
    json.dump(fake, open(os.path.join(other, "manifest.json"), "w"))
    rc, out = run([sys.executable, SYNC, "--src", src, "--dst", other])
    c.check("C4_refuses_different_destination_pack", rc == 5,
            f"rc={rc} (5 = refused), said: "
            f"{out.strip().splitlines()[-1][:90] if out.strip() else ''}")

    # C5: incomplete source is CANNOT MEASURE, on a small corpus (no second 2.1 GB copy)
    mini = os.path.join(args.dst, "mini-src")
    os.makedirs(mini, exist_ok=True)
    shutil.copy(os.path.join(src, "manifest.json"), mini)
    for s in manifest["shards"][:2]:
        shutil.copy(os.path.join(src, s["file"]), mini)
    rc, out = run([sys.executable, SYNC, "--src", mini, "--dst",
                   os.path.join(args.dst, "mini-dst")])
    c.check("C5_incomplete_source_refused", rc == 3 and "incomplete" in out,
            f"rc={rc} (3 = cannot measure), said: "
            f"{out.strip().splitlines()[-1][:90] if out.strip() else ''}")

    # C6: the trainer reads the transferred copy.
    # Through the VENV interpreter, never sys.executable: train_arm.py imports torch at module scope,
    # so under a system python this case dies on the import before argparse sees --dry-run and then
    # reports a TRAINER fault while measuring the host's interpreter (measured 2026-12-07). The venv is
    # also what the box runs, so it is the faithful double. Missing torch is CANNOT MEASURE: it is the
    # environment's defect, not the trainer's, and a permanently red case teaches readers that 7/8 is
    # fine.
    venv_py = os.path.join(ROOT, ".venv", "bin", "python")
    if not os.path.isfile(venv_py):
        c.cannot("C6_trainer_reads_transferred_copy",
                 f"no venv interpreter at {venv_py}; the trainer imports torch at module scope")
    elif subprocess.run([venv_py, "-c", "import torch"],
                        capture_output=True).returncode != 0:
        c.cannot("C6_trainer_reads_transferred_copy",
                 f"{venv_py} cannot import torch; running it anyway would measure the host python, "
                 f"not the trainer")
    else:
        rc, out = run([venv_py, TRAINER, "--arm", "a2", "--data", args.dst,
                       "--dry-run", "--out-dir", os.path.join(args.dst, "trainer-probe")])
        probe = os.path.join(args.dst, "trainer-probe", "run.json")
        prov = json.load(open(probe))["corpus"] if os.path.isfile(probe) else {}
        c.check("C6_trainer_reads_transferred_copy", rc == 0
                and prov.get("manifest_sha256") == src_manifest_sha
                and len(prov.get("shards", [])) == len(manifest["shards"]),
                f"rc={rc} via {os.path.basename(venv_py)}, trainer sees manifest "
                f"{str(prov.get('manifest_sha256'))[:16]} (source {src_manifest_sha[:16]}), "
                f"{len(prov.get('shards', []))} shards")

    # C7: a remote destination is TRANSFERRED, NOT VERIFIED - never a verification FAILURE.
    # Faked rsync on PATH so the transfer succeeds without a network; the destination is in remote
    # form, which verify() cannot read. The old tool answered rc=4 here for a copy it never saw.
    fake = tempfile.mkdtemp(prefix="fakersync-")
    fake_rsync = os.path.join(fake, "rsync")
    with open(fake_rsync, "w") as f:
        f.write("#!/bin/sh\nexit 0\n")
    os.chmod(fake_rsync, 0o755)
    env = dict(os.environ, PATH=fake + os.pathsep + os.environ.get("PATH", ""))
    p = subprocess.run([sys.executable, SYNC, "--src", src, "--dst", "user@host:/tmp/packed",
                        "--ssh-port", "2222", "--out", os.path.join(fake, "t.json")],
                       capture_output=True, text=True, env=env)
    blob = p.stdout + p.stderr
    c.check("C7_remote_dst_is_not_a_verify_failure",
            p.returncode == 6 and "NOT VERIFIED" in blob,
            f"rc={p.returncode} (4 = the old false failure), said NOT VERIFIED: "
            f"{'NOT VERIFIED' in blob}")
    fake_json = os.path.join(fake, "t.json")
    if os.path.isfile(fake_json):
        art = json.load(open(fake_json))
        c.check("C7b_artifact_says_why", (art.get("verify") or {}).get("ok") is None
                and "remote" in str((art.get("verify") or {}).get("reason", "")),
                f"verify.ok={(art.get('verify') or {}).get('ok')} "
                f"reason={str((art.get('verify') or {}).get('reason'))[:60]}")
    shutil.rmtree(fake, ignore_errors=True)

    out_path = os.path.join(ROOT, ".artifacts", "check-transfer", "check_packed_transfer.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump({"schema": 1, "src": src, "dst": args.dst, "cases": c.rows,
               "failed": c.bad, "src_manifest_sha256": src_manifest_sha,
               "total_bytes": total_bytes}, open(out_path, "w"), indent=2)

    if not args.keep:
        shutil.rmtree(args.dst, ignore_errors=True)
        print(f"\ncheck_packed_transfer: removed {args.dst} (disk is tight)")
    measured = len(c.rows) - len(c.bad) - len(c.skipped)
    print(f"check_packed_transfer: {measured}/{len(c.rows)} cases behaved"
          + (f", {len(c.skipped)} CANNOT MEASURE ({', '.join(c.skipped)})" if c.skipped else "")
          + f"; wrote {out_path}")
    # 3 is the repo's cannot-measure code: refusing to call a skipped case green is the point.
    if c.bad:
        return 1
    return 3 if c.skipped else 0


if __name__ == "__main__":
    raise SystemExit(main())
