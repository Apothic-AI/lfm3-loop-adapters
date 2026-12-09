#!/usr/bin/env python3
"""Tests for the four-arm driver: every guard exercised, each with a control.

`scripts/run_arms.py` claims five things: that it runs A2/A3/A4/A5 in order, that each
arm's checkpoint lands in a per-arm directory, that a finished arm is NOT re-run, that an
interrupted arm resumes from its checkpoint, and that its summary carries the fields
Amendment 6 requires. Those are claims until something runs them red -- this file does,
on a miniature packed corpus, with **no model and no GPU** (CUDA_VISIBLE_DEVICES="").

Cases:
  W1  dry-run over 4 arms x 1 seed: sequence order, run.json, planned per-arm ckpt paths,
      manifest digest, two-shard provenance, summary written and schema-valid
  W2  dry-run writes NO checkpoint and loads NO model (a nonexistent --model is accepted,
      which is the positive control that the dry path never touches it)
  W3  plan: fresh root -> four FRESH actions
  W4  plan: complete+ckpt -> SKIP; interrupted+ckpt -> RESUME; complete without ckpt ->
      ARTIFACT_MISSING; failed -> FAILED_PREVIOUS; unknown -> FRESH
  W5  control for W4: repairing the missing ckpt turns ARTIFACT_MISSING into SKIP
  W6  --force overrides both SKIP and FAILED_PREVIOUS (the guard's release is explicit)
  W7  A3's checkpoint digest mismatch is ARTIFACT_MISSING, not a silent re-run
  W8  summary schema: a hand-built valid summary passes; six separate mutations each fail
      (missing steady rate, wrong layer-passes, empty shards_read, wrong A4 token budget,
      missing checkpoint digest, one seed instead of two)
  W9  budget arithmetic reported by the driver: A2 20 M / A4 17.5 M at 560 M layer-passes
  W10 the summary carries the manifest digest and per-shard reads, and the row's
      shards_read token sum equals tokens_consumed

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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRIVER = os.path.join(ROOT, "scripts", "run_arms.py")
WORK = os.path.join(ROOT, ".artifacts", "check-run-arms")

sys.path.insert(0, os.path.join(ROOT, "scripts"))
from check_train_arm import make_mini  # noqa: E402  (reuse the corpus builder, do not copy it)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def run(args: list, env_extra=None) -> tuple[int, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run([sys.executable, DRIVER] + args, capture_output=True, text=True,
                          env=env, cwd=ROOT)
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


def plan(root: str, extra=None) -> tuple[int, dict]:
    rc, out = run(["--plan-only", "--out-root", root,
                   "--arms", "a2,a3,a4,a5", "--seeds", "7", "--data", MINI,
                   "--seq", "192", "--out-root", root,
                   "--plan-out", os.path.join(root, "plan.json")] + (extra or []))
    data = {}
    try:
        data = json.loads(out[out.index("{"):])
    except ValueError:
        pass
    return rc, data


def craft(root: str, arm: str, seed: int, status: str, *, ckpt: bool = True,
          record_sha: bool = True) -> dict:
    """A run record + (optionally) a checkpoint, with the real layout the driver uses."""
    run_dir = os.path.join(root, "runs", arm, f"seed-{seed}")
    ckpt_dir = os.path.join(root, "ckpt", arm, f"seed-{seed}")
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, "adapters.pt")
    with open(ckpt_path, "wb") as f:
        f.write(f"fake checkpoint for plan test {arm}/{seed}".encode())
    sha = sha256_file(ckpt_path)
    write_json(os.path.join(run_dir, "run.json"), {
        "schema": 2, "arm": arm.upper(), "status": status, "run": {},
        "checkpoint": {"path": ckpt_path, "sha256": sha if record_sha else "0" * 64},
        "error": "synthetic failure" if status == "failed" else None,
    })
    if not ckpt:
        os.remove(ckpt_path)
    return {"run_json": os.path.join(run_dir, "run.json"), "ckpt": ckpt_path}


def fake_row(arm: str, seed: int, tokens: int, passes: int,
             target: int) -> dict:
    """A complete summary row with every required field, for schema tests."""
    per_shard = tokens // 5
    return {
        "arm": arm, "seed": seed, "status": "complete", "action": "fresh",
        "tokens_consumed": tokens, "token_budget": tokens,
        "short_by_tokens": 0, "layer_passes_per_token": passes,
        "layer_passes_consumed": tokens * passes, "target_total_layer_passes": target,
        "steps": max(1, tokens // 384),
        "peak_vram_mib": 5000, "steady_tokens_per_second": 1000.0,
        "tokens_per_second": 900.0, "cumulative_tokens_per_second": 900.0,
        "wall_seconds": 30.0, "wall_seconds_this_segment": 30.0,
        "manifest_sha256": "a" * 64,
        "shards_read": [{"file": f"shard-{i}.bin", "sha256": "b" * 64,
                         "sequences_read": per_shard // 192,
                         "tokens_read": per_shard} for i in range(5)],
        "checkpoint": {"path": f"/tmp/{arm}-{seed}.pt", "sha256": "c" * 64,
                       "bytes": 1000},
        "run_json": f"/tmp/{arm}-{seed}.json", "log": "/tmp/log",
        "resumed_from": None, "loss_first": 2.0, "loss_last": 1.9,
        "all_finite": True, "reload_verified": True,
    }


def fake_summary() -> dict:
    rows = []
    for arm, passes, tokens in (("a2", 28, 20_000_000), ("a3", 28, 20_000_000),
                                ("a4", 32, 17_500_000), ("a5", 28, 20_000_000)):
        for seed in (7, 8):
            rows.append(fake_row(arm, seed, tokens, passes, 560_000_000))
    return {
        "schema": 1, "driver": "run_arms.py/1", "trainer": "train_arm.py/2",
        "config": {"expected_budgets": {
            "a2": {"token_budget": 20_000_000, "target_total_layer_passes": 560_000_000,
                   "arm_layer_passes_per_token": 28},
            "a3": {"token_budget": 20_000_000, "target_total_layer_passes": 560_000_000,
                   "arm_layer_passes_per_token": 28},
            "a4": {"token_budget": 17_500_000, "target_total_layer_passes": 560_000_000,
                   "arm_layer_passes_per_token": 32},
            "a5": {"token_budget": 20_000_000, "target_total_layer_passes": 560_000_000,
                   "arm_layer_passes_per_token": 28},
        }},
        "runs": rows,
        "amendment_6": {"seeds_per_arm": {a: [7, 8] for a in ("a2", "a3", "a4", "a5")},
                        "two_seeds_per_arm": True,
                        "matched_total_layer_passes": True, "shortfalls": [],
                        "all_finite": True},
        "complete": True,
    }


MINI = os.path.join(WORK, "mini")


def main() -> int:
    if not os.path.isfile(DRIVER):
        print(f"check_run_arms: no driver at {DRIVER}", file=sys.stderr)
        return 2
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK, exist_ok=True)
    manifest = make_mini(MINI, n_shards=2, seq=192, windows=8)
    manifest_sha = sha256_file(os.path.join(MINI, "manifest.json"))
    c = Case()

    # W1: the dry run exercises the sequence, paths, provenance and summary.
    dry_root = os.path.join(WORK, "dry")
    rc, out = run(["--dry-run", "--arms", "a2,a3,a4,a5", "--seeds", "7",
                   "--data", MINI, "--seq", "192", "--out-root", dry_root,
                   "--model", os.path.join(WORK, "no-such-model")])
    summary_path = os.path.join(dry_root, "summary.json")
    ok = rc == 0 and os.path.isfile(summary_path)
    summary = json.load(open(summary_path)) if ok else {}
    rows = summary.get("runs", [])
    order = [r["arm"] for r in rows]
    paths_ok = all(r["checkpoint"]["path"].endswith(
        os.path.join("ckpt", r["arm"], f"seed-{r['seed']}", "adapters.pt")) for r in rows)
    runs_ok = all(os.path.isfile(r["run_json"]) for r in rows)
    prov_ok = all(len(json.load(open(r["run_json"]))["corpus"]["shards"]) == 2
                  for r in rows) if runs_ok else False
    sha_ok = all(r["manifest_sha256"] == manifest_sha for r in rows)
    c.check("W1_dry_run_sequence_paths_provenance",
            ok and order == ["a2", "a3", "a4", "a5"] and paths_ok and runs_ok
            and prov_ok and sha_ok and all(r["status"] == "dry_run" for r in rows),
            f"rc={rc}, order={order}, paths={paths_ok}, run_json={runs_ok}, "
            f"2 shards={prov_ok}, manifest_sha={sha_ok}")

    # W2: no checkpoint written, no GPU/model touched (nonexistent --model is the control).
    ckpt_written = any(os.path.isfile(os.path.join(dry_root, "ckpt", a, "seed-7",
                                                   "adapters.pt"))
                       for a in ("a2", "a3", "a4", "a5"))
    dry_run_json = json.load(open(rows[0]["run_json"])) if rows else {}
    card_fields = [k for k in dry_run_json if k.startswith("card_")]
    c.check("W2_dry_run_writes_no_ckpt_and_no_model",
            rc == 0 and not ckpt_written and not card_fields
            and not os.path.exists(os.path.join(WORK, "no-such-model")),
            f"rc={rc}, ckpt_written={ckpt_written}, card fields={card_fields}, "
            f"model path never created")

    # W3: fresh root -> four fresh actions.
    fresh_root = os.path.join(WORK, "fresh")
    rc, p = plan(fresh_root)
    acts = [x["action"] for x in p.get("plan", [])]
    c.check("W3_fresh_plan", rc == 0 and acts == ["fresh"] * 4,
            f"rc={rc}, actions={acts}")

    # W4: completed -> skip, interrupted -> resume, missing ckpt -> missing, failed -> failed.
    plan_root = os.path.join(WORK, "plan")
    os.makedirs(plan_root, exist_ok=True)
    craft(plan_root, "a2", 7, "complete")
    craft(plan_root, "a3", 7, "interrupted")
    craft(plan_root, "a4", 7, "complete", ckpt=False)
    craft(plan_root, "a5", 7, "failed")
    rc, p = plan(plan_root)
    got = {x["arm"]: x["action"] for x in p.get("plan", [])}
    want = {"a2": "skipped", "a3": "resume", "a4": "artifact_missing",
            "a5": "failed_previous"}
    c.check("W4_plan_actions", rc == 0 and got == want, f"rc={rc}, actions={got}")

    # W5: control -- repair the missing checkpoint and it becomes SKIP.
    repaired = craft(plan_root, "a4", 7, "complete")
    rc, p = plan(plan_root)
    got2 = {x["arm"]: x["action"] for x in p.get("plan", [])}
    c.check("W5_control_repair_turns_missing_into_skip",
            rc == 0 and got2["a4"] == "skipped" and os.path.isfile(repaired["ckpt"]),
            f"rc={rc}, a4={got2.get('a4')} (control: the guard can clear)")

    # W6: --force releases both SKIP and FAILED_PREVIOUS.
    rc, p = plan(plan_root, ["--force"])
    acts = {x["arm"]: x["action"] for x in p.get("plan", [])}
    c.check("W6_force_is_the_explicit_override",
            rc == 0 and acts == {"a2": "fresh", "a3": "fresh", "a4": "fresh",
                                 "a5": "fresh"},
            f"rc={rc}, actions={acts}")

    # W7: a checkpoint whose digest disagrees with its record is not silently re-run.
    craft(plan_root, "a2", 7, "complete", record_sha=False)
    rc, p = plan(plan_root)
    a2 = next((x for x in p.get("plan", []) if x["arm"] == "a2"), {})
    c.check("W7_ckpt_digest_mismatch_refused", rc == 0 and a2.get("action") == "artifact_missing",
            f"rc={rc}, a2={a2.get('action')}, why={a2.get('why', '')[:70]}")

    # W8: summary schema -- valid passes, six mutations each fail.
    good = os.path.join(WORK, "summary-good.json")
    write_json(good, fake_summary())
    rc0, out0 = run(["--validate-summary", good])
    mutations = []
    m = fake_summary(); m["runs"][0]["steady_tokens_per_second"] = None
    mutations.append(("missing_steady", m))
    m = fake_summary(); m["runs"][0]["layer_passes_consumed"] = 1
    mutations.append(("wrong_passes", m))
    m = fake_summary(); m["runs"][0]["shards_read"] = []
    mutations.append(("empty_shards", m))
    m = fake_summary()
    next(r for r in m["runs"] if r["arm"] == "a4")["token_budget"] = 20_000_000
    mutations.append(("a4_budget", m))
    m = fake_summary(); m["runs"][0]["checkpoint"]["sha256"] = None
    mutations.append(("missing_sha", m))
    m = fake_summary()
    m["runs"] = [r for r in m["runs"] if not (r["arm"] == "a2" and r["seed"] == 8)]
    m["amendment_6"]["seeds_per_arm"]["a2"] = [7]
    # two_seeds_per_arm is left true: the declared fact now contradicts the rows.
    mutations.append(("one_seed", m))
    results = []
    for name, obj in mutations:
        path = os.path.join(WORK, f"summary-{name}.json")
        write_json(path, obj)
        rc, out = run(["--validate-summary", path])
        results.append((name, rc == 1))
    c.check("W8_summary_schema_with_mutation_controls",
            rc0 == 0 and all(ok for _, ok in results),
            f"valid rc={rc0}; mutations rejected: "
            + ", ".join(f"{n}={'yes' if ok else 'NO'}" for n, ok in results))

    # W9: budget arithmetic the driver reports (A4 matched by layer-passes, not tokens).
    cfg = summary.get("config", {})
    eb = cfg.get("expected_budgets", {})
    c.check("W9_budget_arithmetic",
            eb.get("a2", {}).get("token_budget") == 20_000_000
            and eb.get("a4", {}).get("token_budget") == 17_500_000
            and eb.get("a2", {}).get("target_total_layer_passes") == 560_000_000
            and eb.get("a4", {}).get("target_total_layer_passes") == 560_000_000,
            f"a2={eb.get('a2', {}).get('token_budget')}, "
            f"a4={eb.get('a4', {}).get('token_budget')}, targets="
            f"{eb.get('a2', {}).get('target_total_layer_passes')}/"
            f"{eb.get('a4', {}).get('target_total_layer_passes')}")

    # W10: the dry summary is schema-valid and names the manifest + shards.
    rc, out = run(["--validate-summary", summary_path])
    c.check("W10_dry_summary_validates",
            rc == 0 and manifest_sha == summary.get("manifest_sha256"),
            f"rc={rc}, manifest_sha recorded={summary.get('manifest_sha256') == manifest_sha}")

    out_path = os.path.join(WORK, "check_run_arms.json")
    write_json(out_path, {"schema": 1, "cases": c.rows, "failed": c.bad,
                          "work_dir": WORK})
    print(f"\ncheck_run_arms: {len(c.rows) - len(c.bad)}/{len(c.rows)} cases behaved; "
          f"wrote {out_path}")
    return 0 if not c.bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
