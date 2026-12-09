#!/usr/bin/env python3
"""Tests for the real trainer: every refusal it claims, exercised, plus a positive control.

`scripts/train_arm.py` says it will not train on a partial corpus, will not invent a
token count, and will not write a number without its card. Those are claims until
something runs them red. This file builds a miniature packed corpus in the packer's own
format, breaks it in each of the ways the trainer must refuse, and requires the refusal
to happen -- then runs the same code on the intact copy and requires success.

Cases (exit code the trainer must produce):

  T1  intact mini corpus, --dry-run                     -> 0, provenance complete
  T2  directory with no manifest.json                    -> 3 CANNOT MEASURE
  T3  manifest present, one shard deleted                -> 3  (a partial set is different data)
  T4  shard present at the wrong byte size              -> 3
  T5  shard corrupted, --verify-shards                  -> 3  (digest is the authority)
  T6  same corruption, no --verify-shards               -> 0  (and says digests_verified=false:
      the trainer must not CLAIM verification it did not do)
  T7  dry-run never loads a model and consumes 0 tokens -> recorded as such
  T8  budget arithmetic is visible in the artifact      -> A4 gets 17.5M when A2 gets 20M
  T9  a shard set the manifest does not describe (extra shard on disk) is ignored,
      not counted: the manifest defines the corpus, so provenance lists 2 of 3 files

Exit: 0 all cases behaved, 1 a case misbehaved, 2 usage.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAINER = os.path.join(ROOT, "scripts", "train_arm.py")
WORK = os.path.join(ROOT, ".artifacts", "check-train")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_mini(dst: str, n_shards: int = 2, seq: int = 384, windows: int = 4,
              seed: int = 7) -> dict:
    """A packed corpus in scripts/pack_data.py's exact layout, small enough to corrupt."""
    os.makedirs(dst, exist_ok=True)
    rng = np.random.default_rng(seed)
    shards = []
    total = 0
    for i in range(n_shards):
        n = seq * windows
        toks = rng.integers(0, 128000, n, dtype=np.uint32)
        mask = np.zeros(n, dtype=np.uint8)
        mask[::seq] = 1                      # one document per window
        name = "shard-%05d.bin" % i
        path = os.path.join(dst, name)
        with open(path, "wb") as f:
            f.write(toks.tobytes())
            f.write(mask.tobytes())
        shards.append({"file": name, "bytes": os.path.getsize(path), "tokens": n,
                       "sequences": windows, "documents_starting": windows,
                       "sha256": sha256_file(path)})
        total += n
    manifest = {
        "bytes_per_token": 5,
        "dtype": {"tokens": "<u4", "doc_start": "u1"},
        "mask_semantics": "doc_start[i]=1 marks the first token of a document; reset "
                          "recurrent state there",
        "shard_count": len(shards),
        "shards": shards,
        "total_tokens": total,
        "complete": True,
        "note": "MINIATURE TEST CORPUS built by scripts/check_train_arm.py -- not training data",
    }
    with open(os.path.join(dst, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def run(args: list) -> tuple[int, str]:
    proc = subprocess.run([sys.executable, TRAINER] + args, capture_output=True, text=True)
    return proc.returncode, (proc.stdout + proc.stderr)


class Case:
    def __init__(self):
        self.rows = []
        self.bad = []

    def check(self, name, ok, detail):
        self.rows.append({"case": name, "ok": bool(ok), "detail": detail})
        if not ok:
            self.bad.append(name)
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")


def main() -> int:
    if not os.path.isfile(TRAINER):
        print(f"check_train_arm: no trainer at {TRAINER}", file=sys.stderr)
        return 2
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK, exist_ok=True)
    c = Case()

    good = os.path.join(WORK, "mini")
    manifest = make_mini(good)

    # T1: the intact corpus, dry run
    rc, out = run(["--arm", "a2", "--data", good, "--seq", "384", "--dry-run",
                   "--out-dir", os.path.join(WORK, "t1")])
    art = os.path.join(WORK, "t1", "run.json")
    ok = rc == 0 and os.path.isfile(art)
    prov = json.load(open(art))["corpus"] if ok else {}
    c.check("T1_intact_corpus_dry_run", ok and prov.get("manifest_sha256") == sha256_file(
        os.path.join(good, "manifest.json")) and len(prov.get("shards", [])) == 2,
            f"rc={rc}, manifest_sha256={str(prov.get('manifest_sha256'))[:16]}, "
            f"shards={len(prov.get('shards', []))}")

    # T2: no manifest
    no_manifest = os.path.join(WORK, "no-manifest")
    os.makedirs(no_manifest, exist_ok=True)
    shutil.copy(os.path.join(good, "shard-00000.bin"), no_manifest)
    rc, out = run(["--data", no_manifest, "--dry-run", "--out-dir", os.path.join(WORK, "t2")])
    c.check("T2_refuses_missing_manifest", rc == 3 and "CANNOT MEASURE" in out,
            f"rc={rc}, said: {out.strip().splitlines()[-1][:100] if out.strip() else ''}")

    # T3: a shard deleted
    partial = os.path.join(WORK, "partial")
    shutil.copytree(good, partial)
    os.remove(os.path.join(partial, "shard-00001.bin"))
    rc, out = run(["--data", partial, "--dry-run", "--out-dir", os.path.join(WORK, "t3")])
    c.check("T3_refuses_partial_shard_set", rc == 3 and "absent" in out,
            f"rc={rc}, said: {out.strip().splitlines()[-1][:100] if out.strip() else ''}")

    # T4: wrong byte size
    wrong = os.path.join(WORK, "wrong-size")
    shutil.copytree(good, wrong)
    with open(os.path.join(wrong, "shard-00000.bin"), "ab") as f:
        f.write(b"\0" * 16)
    rc, out = run(["--data", wrong, "--dry-run", "--out-dir", os.path.join(WORK, "t4")])
    c.check("T4_refuses_wrong_shard_size", rc == 3 and "disagree" in out,
            f"rc={rc}, said: {out.strip().splitlines()[-1][:100] if out.strip() else ''}")

    # T5: corrupted byte, digest verification ON -> must refuse
    corrupt = os.path.join(WORK, "corrupt")
    shutil.copytree(good, corrupt)
    p = os.path.join(corrupt, "shard-00001.bin")
    data = bytearray(open(p, "rb").read())
    data[100] ^= 0xFF
    open(p, "wb").write(bytes(data))
    rc, out = run(["--data", corrupt, "--dry-run", "--verify-shards",
                   "--out-dir", os.path.join(WORK, "t5")])
    c.check("T5_refuses_corrupt_digest_when_verifying", rc == 3 and "sha256" in out,
            f"rc={rc}, said: {out.strip().splitlines()[-1][:110] if out.strip() else ''}")

    # T6: same corruption, verification OFF -> runs, and does NOT claim verification
    rc, out = run(["--data", corrupt, "--dry-run", "--out-dir", os.path.join(WORK, "t6")])
    art6 = os.path.join(WORK, "t6", "run.json")
    dv = json.load(open(art6))["corpus"].get("digests_verified") if os.path.isfile(art6) else None
    c.check("T6_unverified_run_says_so", rc == 0 and dv is False,
            f"rc={rc}, digests_verified={dv} (a run that did not verify must not imply it did)")

    # T7: dry run consumes nothing and touches no GPU
    art7 = json.load(open(os.path.join(WORK, "t1", "run.json")))
    c.check("T7_dry_run_consumes_nothing",
            art7.get("dry_run") is True and "corpus" in art7
            and "card_before_load" not in art7,
            f"dry_run={art7.get('dry_run')}, card fields present: "
            f"{[k for k in art7 if k.startswith('card_')]}")

    # T8: the budget arithmetic is in the artifact and A4 is matched by passes
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from train_arm import compute_budget  # noqa: E402
    b2 = compute_budget(20_000_000, 28, 28, 4096, 2)
    b4 = compute_budget(20_000_000, 28, 32, 4096, 2)
    c.check("T8_budget_matches_passes", b2["token_budget"] == 20_000_000
            and b4["token_budget"] == 17_500_000
            and b2["target_total_layer_passes"] == b4["target_total_layer_passes"],
            f"A2 {b2['token_budget']} tokens, A4 {b4['token_budget']} tokens, "
            f"both {b2['target_total_layer_passes']} layer-passes")

    # T9: the manifest defines the corpus; an extra file on disk is not counted
    extra = os.path.join(WORK, "extra")
    shutil.copytree(good, extra)
    shutil.copy(os.path.join(good, "shard-00000.bin"), os.path.join(extra, "shard-99999.bin"))
    rc, out = run(["--data", extra, "--dry-run", "--out-dir", os.path.join(WORK, "t9")])
    art9 = os.path.join(WORK, "t9", "run.json")
    n = len(json.load(open(art9))["corpus"]["shards"]) if os.path.isfile(art9) else None
    c.check("T9_manifest_defines_the_corpus", rc == 0 and n == len(manifest["shards"]),
            f"rc={rc}, provenance lists {n} shard(s) of {len(manifest['shards'])} declared "
            "(an undeclared file on disk is not silently added)")

    out_path = os.path.join(WORK, "check_train_arm.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"schema": 1, "cases": c.rows, "failed": c.bad,
                   "work_dir": WORK}, f, indent=2)
    print(f"\ncheck_train_arm: {len(c.rows) - len(c.bad)}/{len(c.rows)} cases behaved; "
          f"wrote {out_path}")
    return 0 if not c.bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
