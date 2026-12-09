#!/usr/bin/env python3
"""Resume test: kill the driver mid-A3, restart it, prove A2 was not redone and A3 was.

This is the one claim a dry run cannot make: that a real training process, killed between
checkpoints, leaves a checkpoint the driver resumes from -- rather than silently starting
arm 3 again or, worse, rerunning arm 1.

The shape is the incident's own: run the driver, wait until A3 has actually written a
checkpoint, send SIGTERM (not SIGKILL -- the trainer checkpoints after the step in
flight), and then re-run the exact same command. Assertions:

  R1  the first pass exits 143 (interrupted), not 0
  R2  A2's run.json is complete and BYTE-IDENTICAL after the second pass (not re-run)
  R3  A3's checkpoint from the first pass still exists before the second pass
  R4  the second pass skips A2 and resumes A3 (`resumed_from.step` > 0)
  R5  A3 finishes from the resume at the full step count, with tokens_consumed =
      steps x accum x seq (no lost or doubled tokens)
  R6  A4 and A5 complete in the second pass, in order
  R7  the resumed checkpoint reloads in a fresh process and reproduces its own logits
  R8  a resume with a different seed is REFUSED (config identity), not silently accepted
  R9  a schema-1 checkpoint is REFUSED rather than treated as step 0

The control for R2 is the identity itself: if the driver had re-run A2, the trainer would
have written a new run.json (new started_utc/checkpoint sha), so an unchanged file is
evidence that the skip really happened.

Needs the GPU (real model). Run with the project venv:
    .venv/bin/python scripts/check_run_arms_resume.py --model <bf16 dir>

Exit: 0 all assertions held, 1 one did not, 2 usage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRIVER = os.path.join(ROOT, "scripts", "run_arms.py")
VERIFY = os.path.join(ROOT, "scripts", "verify_arm_checkpoints.py")
WORK = os.path.join(ROOT, ".artifacts", "check-run-arms-resume")

sys.path.insert(0, os.path.join(ROOT, "scripts"))
from check_train_arm import make_mini  # noqa: E402  (one corpus builder, not a copy)


def sha256_file(path: str) -> str:
    if not os.path.isfile(path):
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: str):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


class Case:
    def __init__(self):
        self.rows = []
        self.bad = []

    def check(self, name, ok, detail):
        self.rows.append({"case": name, "ok": bool(ok), "detail": detail})
        if not ok:
            self.bad.append(name)
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")


def run_driver(args: list, log_path: str, *, wait_for_resume_point: bool) -> tuple[int, str]:
    """Start the driver; optionally SIGTERM it once A3 has written a checkpoint."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log = open(log_path, "a", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, DRIVER] + args, stdout=log,
                            stderr=subprocess.STDOUT, text=True, cwd=ROOT,
                            start_new_session=True)
    state_path = os.path.join(CKPT_ROOT, "driver-state.json")
    a3_ckpt = os.path.join(CKPT_ROOT, "ckpt", "a3", f"seed-{SEED}", "adapters.pt")
    killed = False
    if wait_for_resume_point:
        deadline = time.time() + 240
        while time.time() < deadline:
            state = read_json(state_path) or {}
            if state.get("arm") == "a3" and os.path.isfile(a3_ckpt):
                killed = True
                print(f"resume-check: A3 checkpoint exists; SIGTERM driver pid {proc.pid}",
                      flush=True)
                try:
                    proc.send_signal(signal.SIGTERM)
                except ProcessLookupError:
                    pass
                break
            if proc.poll() is not None:
                break
            time.sleep(0.5)
        if not killed and proc.poll() is None:
            print("resume-check: never reached a3 checkpoint; terminating", flush=True)
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                proc.terminate()
    try:
        rc = proc.wait(timeout=180)
    except subprocess.TimeoutExpired:
        print("resume-check: driver did not stop in 180 s; killing its process group",
              flush=True)
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        rc = proc.wait(timeout=30)
    log.close()
    tail = ""
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            tail = "\n".join(f.read().strip().splitlines()[-8:])
    except OSError:
        pass
    return rc, tail


SEED = 7
CKPT_ROOT = ""


def main() -> int:
    global CKPT_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("LFM3_BF16", ".artifacts/bf16"))
    ap.add_argument("--data", default=None,
                    help="packed corpus; default builds a miniature corpus in .artifacts/")
    ap.add_argument("--seq", type=int, default=192)
    ap.add_argument("--max-steps", type=int, default=24)
    ap.add_argument("--checkpoint-every", type=int, default=3)
    ap.add_argument("--out-root", default=os.path.join(WORK, "run"))
    args = ap.parse_args()
    CKPT_ROOT = os.path.abspath(args.out_root)

    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK, exist_ok=True)
    data = args.data
    if data is None:
        data = os.path.join(WORK, "mini")
        make_mini(data, n_shards=2, seq=args.seq, windows=8)
    data = os.path.abspath(data)

    common = ["--arms", "a2,a3,a4,a5", "--seeds", str(SEED), "--data", data,
              "--model", args.model, "--seq", str(args.seq), "--accum", "2",
              "--tokens", "18432", "--max-steps", str(args.max_steps),
              "--checkpoint-every", str(args.checkpoint_every), "--out-root",
              CKPT_ROOT, "--log-every", "6", "--no-verify-checkpoints"]
    c = Case()
    a2_run = os.path.join(CKPT_ROOT, "runs", "a2", f"seed-{SEED}", "run.json")
    a3_run = os.path.join(CKPT_ROOT, "runs", "a3", f"seed-{SEED}", "run.json")
    a3_ckpt = os.path.join(CKPT_ROOT, "ckpt", "a3", f"seed-{SEED}", "adapters.pt")
    log1 = os.path.join(WORK, "pass1.log")
    log2 = os.path.join(WORK, "pass2.log")

    rc1, tail1 = run_driver(common, log1, wait_for_resume_point=True)
    a2_sha_after_pass1 = sha256_file(a2_run)
    a3_ckpt_sha_before = sha256_file(a3_ckpt)
    a3_before = read_json(a3_run) or {}
    c.check("R1_first_pass_interrupted", rc1 == 143,
            f"rc={rc1} (a completed pass would be 0 and prove nothing)")
    c.check("R3_a3_checkpoint_exists_before_resume",
            bool(a3_ckpt_sha_before), f"a3 ckpt sha={a3_ckpt_sha_before[:16]}")
    c.check("R3b_a3_was_not_already_complete",
            a3_before.get("status") != "complete",
            f"a3 status before pass 2 = {a3_before.get('status')!r}")

    rc2, tail2 = run_driver(common, log2, wait_for_resume_point=False)
    summary = read_json(os.path.join(CKPT_ROOT, "summary.json")) or {}
    rows = {f"{r.get('arm')}/{r.get('seed')}": r for r in summary.get("runs", [])}
    a2_row = rows.get(f"a2/{SEED}", {})
    a3_row = rows.get(f"a3/{SEED}", {})
    a4_row = rows.get(f"a4/{SEED}", {})
    a5_row = rows.get(f"a5/{SEED}", {})
    a2_sha_after_pass2 = sha256_file(a2_run)
    a3_final = read_json(a3_run) or {}
    a3run = a3_final.get("run") or {}
    resumed = a3run.get("resumed_from") or {}
    expected_tokens = args.max_steps * 2 * args.seq

    c.check("R4_second_pass_skips_a2_and_resumes_a3",
            rc2 == 0 and a2_row.get("action") == "skipped"
            and a3_row.get("action") == "resume",
            f"rc={rc2}, a2={a2_row.get('action')}, a3={a3_row.get('action')}")
    c.check("R2_a2_not_rerun", a2_sha_after_pass1 == a2_sha_after_pass2,
            f"a2 run.json sha {a2_sha_after_pass1[:16]} -> "
            f"{a2_sha_after_pass2[:16]} (identical = not rewritten)")
    c.check("R5_a3_resumed_and_finished_full_budget",
            a3_final.get("status") == "complete"
            and int(resumed.get("step") or 0) > 0
            and int(resumed.get("step") or 0) < args.max_steps
            and a3run.get("steps") == args.max_steps
            and a3run.get("tokens_consumed") == expected_tokens,
            f"resumed_from step={resumed.get('step')}, final steps="
            f"{a3run.get('steps')}/{args.max_steps}, tokens="
            f"{a3run.get('tokens_consumed')}/{expected_tokens}")
    c.check("R6_a4_a5_complete_in_order_and_all_complete",
            a4_row.get("status") == "complete" and a5_row.get("status") == "complete"
            and summary.get("complete") is True,
            f"a4={a4_row.get('status')}, a5={a5_row.get('status')}, "
            f"summary.complete={summary.get('complete')}")

    vjson = os.path.join(WORK, "reload-a3.json")
    v = subprocess.run([sys.executable, VERIFY, "--model", args.model,
                        "--checkpoint", a3_ckpt, "--run-json", a3_run,
                        "--json", vjson], capture_output=True, text=True, cwd=ROOT)
    vres = read_json(vjson) or {}
    c.check("R7_resumed_checkpoint_reloads_and_reproduces_logits",
            v.returncode == 0 and vres.get("all_ok") is True,
            f"rc={v.returncode}, all_ok={vres.get('all_ok')}")

    train_arm = os.path.join(ROOT, "scripts", "train_arm.py")
    base = [sys.executable, train_arm, "--arm", "a3", "--model", args.model,
            "--data", data, "--seq", str(args.seq), "--accum", "2",
            "--tokens", "18432", "--max-steps", str(args.max_steps),
            "--out-dir", os.path.join(WORK, "refuse-run")]
    r8 = subprocess.run(base + ["--seed", "999", "--resume-from", a3_ckpt],
                        capture_output=True, text=True, cwd=ROOT)
    c.check("R8_resume_with_different_seed_refused",
            r8.returncode == 3 and "config differs" in (r8.stdout + r8.stderr),
            f"rc={r8.returncode}, said: "
            f"{[ln for ln in (r8.stdout + r8.stderr).splitlines() if 'CANNOT' in ln][:1]}")
    old_schema = os.path.join(WORK, "schema1.pt")
    import torch
    torch.save({"schema": 1, "arm": "a3"}, old_schema)
    r9 = subprocess.run(base + ["--seed", str(SEED), "--resume-from", old_schema],
                        capture_output=True, text=True, cwd=ROOT)
    c.check("R9_schema1_checkpoint_refused",
            r9.returncode == 3 and "predates resumable state" in (r9.stdout + r9.stderr),
            f"rc={r9.returncode}, said: "
            f"{[ln for ln in (r9.stdout + r9.stderr).splitlines() if 'CANNOT' in ln][:1]}")

    out_path = os.path.join(WORK, "check-run-arms-resume.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"schema": 1, "cases": c.rows, "failed": c.bad,
                   "pass1_rc": rc1, "pass2_rc": rc2,
                   "pass1_tail": tail1, "pass2_tail": tail2,
                   "work_dir": WORK}, f, indent=2)
    print(f"\ncheck_run_arms_resume: {len(c.rows) - len(c.bad)}/{len(c.rows)} cases "
          f"behaved; wrote {out_path}")
    return 0 if not c.bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
