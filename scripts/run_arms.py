#!/usr/bin/env python3
"""Four-arm run driver: A2, A3, A4, A5 in sequence, per-arm checkpoints, resumable.

WHAT THIS IS FOR
----------------
`swarm-a5w9.3.1`. The trainer (`scripts/train_arm.py`) can run one arm; the box rental is
one approved ~4 h window. This driver is what runs inside that window: it walks the arms
in order, keeps each arm's checkpoint in its own directory, records the numbers Amendment 6
requires, and -- the part that makes a rental survivable -- **resumes an arm from its last
checkpoint without redoing an arm that already finished**.

It never trains anything itself. Every step is `scripts/train_arm.py` in a subprocess, so a
crash in one arm cannot leave the driver holding a half-built model, and the trainer's own
refusals (partial corpus, non-finite loss, budget arithmetic) are the authority.

THE CONTRACT, per arm x seed
----------------------------
1. checkpoint written under `ckpt/<arm>/seed-<seed>/adapters.pt` (trainer schema 2);
2. `tokens_consumed`, `layer_passes_consumed`, `seed`, `peak_vram_mib`,
   `steady_tokens_per_second`, `wall_seconds` recorded in the row;
3. `corpus.manifest_sha256` and the per-shard reads recorded -- the CONSUMED prefix,
   never the planned one;
4. a resume continues from the checkpoint, and a finished (arm, seed) is SKIPPED;
5. one `summary.json` at the root, which is the artifact to scp back.

BUDGETS ARE NOT DECIDED HERE
----------------------------
`--tokens` is the reference arm's budget (Amendment 6 §5: 20 M). The trainer derives each
arm's own token budget from layer-passes, so A4 gets 17.5 M at the same 560,000,000 total
layer-passes. This driver only checks that the trainer's artifact says so. A run that
cannot reach its budget is reported with `short_by_tokens`, never rescaled.

SEEDS
-----
Two seeds per arm are mandatory (Amendment 6 §6), declared before the first training step
with the arm. `DEFAULT_SEEDS` fixes them here; `--seeds` overrides for a local proof, and
the summary records which seeds the run used. A one-seed run is reported as exactly that --
it is not a pre-registered result.

EXIT CODES
----------
0    every (arm, seed) completed or was skipped as already complete
1    at least one arm failed or a finished artifact was missing/mismatched
2    usage / validation error
143  interrupted by SIGTERM/SIGINT; finished arms are intact and a re-run resumes
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_arm import (  # noqa: E402
    PROBE_LEN,
    REFERENCE_ARM,
    TRAINER,
    PackedCorpus,
    compute_budget,
)

DRIVER = "run_arms.py/1"
DEFAULT_ARMS = ("a2", "a3", "a4", "a5")
DEFAULT_SEEDS = (20261207, 20261208)   # Amendment 6 §6: declared with the arm, not chosen later

# Amendment 3 (corrected: 24 layers + a 4-layer block, so a T=2 loop is 28 passes).
# These are checked against the trainer's own `budget.arm_layer_passes_per_token` on
# every run; if the arm layer changes, the driver refuses the artifact rather than
# quote a budget from a stale constant.
ARM_PASSES = {"a2": 28, "a3": 28, "a4": 32, "a5": 28}
RENDERED_BUDGET = {"ref_tokens": 20_000_000, "ref_passes": 28,
                   "target_total_layer_passes": 560_000_000}

REQUIRED_ROW_FIELDS = (
    "arm", "seed", "status", "tokens_consumed", "token_budget", "short_by_tokens",
    "layer_passes_per_token", "layer_passes_consumed", "target_total_layer_passes",
    "peak_vram_mib", "steady_tokens_per_second", "wall_seconds",
    "manifest_sha256", "shards_read", "checkpoint", "run_json",
)

STOP = {"flag": False}
_current = {"proc": None}


def _on_signal(signum, _frame) -> None:
    """Stop the child first, then let the driver write an honest summary.

    The trainer handles SIGTERM by checkpointing after the step in flight (see
    train_arm._on_signal), so this is the path that keeps a kill from costing an arm.
    SIGKILL cannot be caught; the trainer's periodic checkpoint is the guarantee there.
    """
    STOP["flag"] = True
    proc = _current.get("proc")
    if proc is not None and proc.poll() is None:
        print(f"run_arms: signal {signum}; stopping trainer pid {proc.pid}", flush=True)
        try:
            proc.send_signal(signal.SIGTERM)
        except ProcessLookupError:
            pass
    else:
        print(f"run_arms: signal {signum}; no child running", flush=True)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: str):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def paths_for(root: str, arm: str, seed: int) -> dict:
    return {
        "run_dir": os.path.join(root, "runs", arm, f"seed-{seed}"),
        "run_json": os.path.join(root, "runs", arm, f"seed-{seed}", "run.json"),
        "ckpt_dir": os.path.join(root, "ckpt", arm, f"seed-{seed}"),
        "ckpt": os.path.join(root, "ckpt", arm, f"seed-{seed}", "adapters.pt"),
        "log": os.path.join(root, "logs", f"{arm}-seed{seed}.log"),
    }


# ---------------------------------------------------------------------------
# action decision: the guard that stops a re-run from redoing finished arms
# ---------------------------------------------------------------------------


def classify(arm: str, seed: int, paths: dict, force: bool = False) -> dict:
    """FRESH / RESUME / SKIP / ARTIFACT_MISSING / FAILED_PREVIOUS, and why.

    The record (run.json) decides, not the presence of a checkpoint: an arm whose
    run.json says complete must not be trained again because a checkpoint happened to
    be deletable, and an arm whose run.json says failed must not silently burn the
    rental retrying the same NaN. `--force` is the explicit override for both.
    """
    rj = read_json(paths["run_json"])
    ckpt_exists = os.path.isfile(paths["ckpt"])
    if force:
        return {"action": "fresh", "why": "--force given; existing artifacts are replaced"}
    if rj is None:
        if ckpt_exists:
            return {"action": "resume",
                    "why": "checkpoint exists but run.json does not (killed between the "
                           "final save and the record); resume and let the trainer finalise"}
        return {"action": "fresh", "why": "no run.json and no checkpoint"}
    status = rj.get("status")
    if status == "complete":
        ck = rj.get("checkpoint") or {}
        if not ckpt_exists:
            return {"action": "artifact_missing",
                    "why": f"run.json says complete but {paths['ckpt']} is absent; "
                           "refusing to silently retrain a finished arm (use --force)"}
        got = sha256_file(paths["ckpt"])
        if got != ck.get("sha256"):
            return {"action": "artifact_missing",
                    "why": f"checkpoint sha256 {got[:16]} != recorded "
                           f"{str(ck.get('sha256'))[:16]}; the artifact is not the one the "
                           "record describes (use --force)"}
        return {"action": "skipped", "why": "run.json complete and checkpoint digest matches"}
    if status == "failed":
        return {"action": "failed_previous",
                "why": f"previous run failed: {rj.get('error')!r}; refusing to retry a "
                       "failure without --force"}
    if status in ("interrupted", "running", "partial"):
        if ckpt_exists:
            return {"action": "resume", "why": f"run.json status={status}, checkpoint present"}
        return {"action": "fresh", "why": f"run.json status={status} but no checkpoint"}
    if status == "dry_run":
        return {"action": "fresh", "why": "previous artifact is a dry run, not training"}
    # unknown status: treat as resumable if there is a checkpoint, else fresh
    if ckpt_exists:
        return {"action": "resume", "why": f"run.json status={status!r}, checkpoint present"}
    return {"action": "fresh", "why": f"run.json status={status!r}, no checkpoint"}


# ---------------------------------------------------------------------------
# artifact -> summary row
# ---------------------------------------------------------------------------


def row_from_run(arm: str, seed: int, res: dict, paths: dict, action: str,
                 log: str, ckpt_info=None) -> dict:
    run = res.get("run") or {}
    corpus = res.get("corpus") or {}
    ck = ckpt_info or res.get("checkpoint") or {}
    shards = [
        {"file": s.get("file"), "sha256": s.get("sha256"),
         "sequences_read": s.get("sequences_read"), "tokens_read": s.get("tokens_read")}
        for s in corpus.get("shards", [])
    ]
    return {
        "arm": arm,
        "seed": seed,
        "status": res.get("status"),
        "action": action,
        "tokens_consumed": run.get("tokens_consumed"),
        "token_budget": run.get("token_budget", (res.get("budget") or {}).get("token_budget")),
        "short_by_tokens": run.get("short_by_tokens"),
        "layer_passes_per_token": (res.get("budget") or {}).get("arm_layer_passes_per_token"),
        "layer_passes_consumed": run.get("layer_passes_consumed"),
        "target_total_layer_passes": run.get("target_total_layer_passes",
                                             (res.get("budget") or {}).get(
                                                 "target_total_layer_passes")),
        "steps": run.get("steps"),
        "peak_vram_mib": res.get("peak_vram_mib"),
        "steady_tokens_per_second": run.get("steady_tokens_per_second"),
        "tokens_per_second": run.get("tokens_per_second"),
        "cumulative_tokens_per_second": run.get("cumulative_tokens_per_second"),
        "wall_seconds": run.get("wall_seconds"),
        "wall_seconds_this_segment": run.get("wall_seconds_this_segment"),
        "manifest_sha256": corpus.get("manifest_sha256"),
        "shards_read": shards,
        "checkpoint": {
            "path": ck.get("path") or paths["ckpt"],
            "sha256": ck.get("sha256"),
            "bytes": ck.get("bytes"),
        },
        "run_json": paths["run_json"],
        "log": log,
        "resumed_from": run.get("resumed_from"),
        "loss_first": run.get("loss_first"),
        "loss_last": run.get("loss_last"),
        "all_finite": run.get("all_finite"),
        "card_before_load": res.get("card_before_load"),
        "card_after_train": res.get("card_after_train"),
        "reload_verified": None,
    }


def validate_row(row: dict, expected: dict) -> list:
    """Every required field present and not None; the budget cross-checks hold.

    `expected` is `cfg["expected_budgets"][arm]`, derived by the trainer's own
    `compute_budget`, so the check follows `--tokens` instead of quoting 560 M from a
    constant that only holds for the 20 M default.
    """
    bad = []
    for k in REQUIRED_ROW_FIELDS:
        if k not in row:
            bad.append(f"missing {k}")
        elif row[k] is None and not (k == "checkpoint" and row.get("status") == "dry_run"):
            bad.append(f"{k} is null")
    if row.get("status") in ("complete", "skipped"):
        arm = row.get("arm")
        passes = ARM_PASSES.get(arm)
        if passes is None:
            bad.append(f"unknown arm {arm!r}")
        elif row.get("layer_passes_per_token") != passes:
            bad.append(f"layer_passes_per_token {row.get('layer_passes_per_token')} != "
                       f"declared {passes} (Amendment 3)")
        want = expected.get(arm) or {}
        if row.get("target_total_layer_passes") != want.get("target_total_layer_passes"):
            bad.append(f"target_total_layer_passes "
                       f"{row.get('target_total_layer_passes')} != "
                       f"{want.get('target_total_layer_passes')} -- arms are not "
                       "being compared at matched compute")
        if row.get("token_budget") != want.get("token_budget"):
            bad.append(f"token_budget {row.get('token_budget')} != the trainer's derived "
                       f"{want.get('token_budget')} for this arm at --tokens")
        tok = row.get("tokens_consumed")
        lp = row.get("layer_passes_consumed")
        if isinstance(tok, int) and isinstance(passes, int) and lp != tok * passes:
            bad.append(f"layer_passes_consumed {lp} != tokens {tok} x passes {passes}")
        if row.get("manifest_sha256") in (None, ""):
            bad.append("manifest_sha256 absent; Amendment 6 §8 requires it")
        if not row.get("shards_read"):
            bad.append("shards_read is empty; the run must say which shards it read")
        if sum(int(s.get("tokens_read") or 0) for s in row["shards_read"]) != tok:
            bad.append("sum(shards_read.tokens_read) != tokens_consumed")
        if not (row.get("checkpoint") or {}).get("sha256"):
            bad.append("checkpoint.sha256 absent on a complete row")
    return bad


# ---------------------------------------------------------------------------
# trainer invocation
# ---------------------------------------------------------------------------


def trainer_argv(args, arm: str, seed: int, paths: dict, action: str) -> list:
    argv = [
        sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "train_arm.py"),
        "--arm", arm,
        "--model", args.model,
        "--data", args.data,
        "--seq", str(args.seq),
        "--accum", str(args.accum),
        "--tokens", str(args.tokens),
        "--seed", str(seed),
        "--lr", str(args.lr),
        "--rank", str(args.rank),
        "--delta-rank", str(args.delta_rank),
        "--alpha-init", str(args.alpha_init),
        "--block", args.block,
        "--out-dir", paths["run_dir"],
        "--ckpt-dir", paths["ckpt_dir"],
        "--checkpoint-every", str(args.checkpoint_every),
        "--log-every", str(args.log_every),
    ]
    if args.max_steps is not None:
        argv += ["--max-steps", str(args.max_steps)]
    if args.verify_shards:
        argv.append("--verify-shards")
    if args.grad_checkpointing:
        argv.append("--grad-checkpointing")
    if action == "resume":
        argv += ["--resume-from", paths["ckpt"]]
    if args.dry_run:
        argv.append("--dry-run")
    return argv


def spawn_trainer(argv: list, log_path: str, dry_run: bool) -> tuple[int, str]:
    """Run the trainer, stream to a log, and return (rc, tail).

    The driver is not a model server; keeping the trainer in its own process is what
    lets a resume start from a clean interpreter (no half-built arm, no GPU context).
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n===== {utcnow()} {' '.join(argv)}\n")
        log.flush()
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        _current["proc"] = proc
        tail = []
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                log.write(line)
                log.flush()
                print(line.rstrip(), flush=True)
                tail.append(line.rstrip())
                if len(tail) > 12:
                    tail.pop(0)
            rc = proc.wait()
        finally:
            _current["proc"] = None
    return rc, "\n".join(tail)


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------


def build_summary(cfg: dict, rows: list, started: str, dry_run: bool) -> dict:
    expected = cfg["expected_budgets"]
    target = next(iter(expected.values()))["target_total_layer_passes"]
    by_arm: dict = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r["seed"])
    shortfalls = [
        {"arm": r["arm"], "seed": r["seed"], "tokens_consumed": r["tokens_consumed"],
         "token_budget": r["token_budget"], "short_by_tokens": r["short_by_tokens"]}
        for r in rows
        if r.get("status") in ("complete", "skipped")
        and isinstance(r.get("short_by_tokens"), int) and r["short_by_tokens"] > 0
    ]
    targets = {r.get("target_total_layer_passes") for r in rows
               if r.get("status") in ("complete", "skipped")}
    if not targets:
        targets = {target}
    eval_path = os.path.join(os.getcwd(), "eval", "lfm3-eval-v2.jsonl")
    eval_sha = sha256_file(eval_path) if os.path.isfile(eval_path) else None
    complete = bool(rows) and all(r.get("status") in ("complete", "skipped", "dry_run")
                                  for r in rows) \
        and all(not validate_row(r, expected) for r in rows if r.get("status") != "dry_run")
    return {
        "schema": 1,
        "driver": DRIVER,
        "trainer": TRAINER,
        "started_utc": started,
        "finished_utc": utcnow(),
        "host": os.uname().nodename,
        "dry_run": bool(dry_run),
        "config": cfg,
        "manifest_sha256": cfg.get("manifest_sha256"),
        "budget_rule": (f"token_budget = {REFERENCE_ARM.upper()} reference tokens x "
                        f"{RENDERED_BUDGET['ref_passes']} passes / arm passes; every arm "
                        f"targets {target:,} total "
                        "layer-passes (Amendment 6 §3)"),
        "runs": rows,
        "amendment_6": {
            "eval_set": {
                "path": "eval/lfm3-eval-v2.jsonl",
                "sha256_declared": "e9876ab806bc84fd281f71b31475da7284f2a4b51ed730bc2505cd33a0a3bdda",
                "sha256_measured": eval_sha,
                "matches_declared": (eval_sha ==
                                     "e9876ab806bc84fd281f71b31475da7284f2a4b51ed730bc2505cd33a0a3bdda"
                                     if eval_sha else None),
            },
            "seeds_per_arm": {a: sorted(s) for a, s in by_arm.items()},
            "two_seeds_per_arm": all(len(set(s)) >= 2 for s in by_arm.values()),
            "matched_total_layer_passes": len(targets) == 1 and target in targets,
            "shortfalls": shortfalls,
            "all_finite": all(r.get("all_finite") is not False
                              for r in rows if r.get("status") in ("complete", "skipped")),
        },
        "complete": complete,
    }


def print_summary_table(summary: dict) -> None:
    print("\n%-4s %-12s %-10s %-10s %12s %10s %10s %9s" %
          ("arm", "seed", "status", "action", "tokens", "passes", "steady", "wall_s"))
    for r in summary["runs"]:
        print("%-4s %-12d %-10s %-10s %12s %10s %10s %9s" % (
            r["arm"], r["seed"], str(r["status"]), str(r["action"]),
            r.get("tokens_consumed"), r.get("layer_passes_consumed"),
            r.get("steady_tokens_per_second"), r.get("wall_seconds")))
    if summary["amendment_6"]["shortfalls"]:
        print("\nshortfalls (reported, never rescaled):")
        for s in summary["amendment_6"]["shortfalls"]:
            print(f"  {s['arm']} seed {s['seed']}: {s['tokens_consumed']} of "
                  f"{s['token_budget']} tokens, short by {s['short_by_tokens']}")
    print(f"\ncomplete: {summary['complete']}")


def validate_summary(path: str) -> int:
    s = read_json(path)
    if s is None:
        print(f"run_arms: --validate-summary {path}: not readable", file=sys.stderr)
        return 2
    bad = []
    for k in ("schema", "driver", "trainer", "config", "runs", "amendment_6", "complete"):
        if k not in s:
            bad.append(f"summary missing {k}")
    if not isinstance(s.get("runs"), list) or not s["runs"]:
        bad.append("summary has no run rows")
    expected = (s.get("config") or {}).get("expected_budgets") or {}
    for i, r in enumerate(s.get("runs") or []):
        if r.get("status") == "dry_run":
            for k in ("arm", "seed", "status", "action", "manifest_sha256",
                      "checkpoint", "run_json"):
                if r.get(k) is None:
                    bad.append(f"row {i}: {k} is null")
            continue
        for msg in validate_row(r, expected):
            bad.append(f"row {i} ({r.get('arm')}/{r.get('seed')}): {msg}")
    a6 = s.get("amendment_6") or {}
    if not a6.get("seeds_per_arm"):
        bad.append("amendment_6.seeds_per_arm absent")
    seeds_rows: dict = {}
    for r in s.get("runs") or []:
        seeds_rows.setdefault(r.get("arm"), set()).add(r.get("seed"))
    seeds_rows = {a: sorted(v) for a, v in seeds_rows.items()}
    if a6.get("seeds_per_arm") != seeds_rows:
        bad.append(f"amendment_6.seeds_per_arm {a6.get('seeds_per_arm')} does not match "
                   f"the rows {seeds_rows}")
    actual_two = all(len(v) >= 2 for v in seeds_rows.values())
    if a6.get("two_seeds_per_arm") is not actual_two:
        bad.append(f"amendment_6.two_seeds_per_arm is {a6.get('two_seeds_per_arm')} but "
                   f"the rows give {actual_two}")
    if a6.get("matched_total_layer_passes") is not True and s.get("runs"):
        bad.append("amendment_6.matched_total_layer_passes is not true")
    reload_check = s.get("reload_check")
    if reload_check and not reload_check.get("all_verified"):
        bad.append("reload_check.all_verified is false: at least one checkpoint did not "
                   "reproduce its own logits")
    if bad:
        for b in bad:
            print(f"INVALID  {b}")
        print(f"run_arms: summary {path} INVALID ({len(bad)} problem(s))")
        return 1
    print(f"run_arms: summary {path} valid ({len(s['runs'])} row(s))")
    return 0


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS),
                    help="comma-separated subset of a2,a3,a4,a5")
    ap.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS),
                    help="comma-separated seeds; Amendment 6 §6 requires two per arm on "
                         "a pre-registered run")
    ap.add_argument("--model", default=os.environ.get("LFM3_BF16", ".artifacts/bf16"))
    ap.add_argument("--data", default="data/packed")
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=RENDERED_BUDGET["ref_tokens"],
                    help="reference-arm token budget (Amendment 6 §5: 20 M)")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="step cap per (arm, seed); a capped run is reported as short")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--delta-rank", type=int, default=16)
    ap.add_argument("--alpha-init", type=float, default=0.5)
    ap.add_argument("--block", default="8-11")
    ap.add_argument("--out-root", default=".artifacts/arms-run")
    ap.add_argument("--checkpoint-every", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--verify-shards", action="store_true")
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--verify-checkpoints", dest="verify_checkpoints",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="after the sequence, reload every checkpoint in a fresh process "
                         "and reproduce its own probe logits (default: on)")
    ap.add_argument("--force", action="store_true",
                    help="re-run even a finished or failed (arm, seed)")
    ap.add_argument("--dry-run", action="store_true",
                    help="exercise sequence, paths, provenance and summary without "
                         "loading a model")
    ap.add_argument("--plan-only", action="store_true",
                    help="print the FRESH/RESUME/SKIP plan for the current artifacts and "
                         "exit; no training, no writes")
    ap.add_argument("--plan-out", default=None, help="write the plan JSON here")
    ap.add_argument("--validate-summary", default=None)
    args = ap.parse_args()

    if args.validate_summary:
        return validate_summary(args.validate_summary)

    arms = tuple(a.strip().lower() for a in args.arms.split(",") if a.strip())
    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    bad_arms = [a for a in arms if a not in DEFAULT_ARMS]
    if bad_arms or not arms:
        print(f"run_arms: --arms must be a non-empty subset of {DEFAULT_ARMS}; "
              f"got {arms}", file=sys.stderr)
        return 2
    if not seeds:
        print("run_arms: --seeds is empty", file=sys.stderr)
        return 2

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    started = utcnow()
    root = os.path.abspath(os.path.expanduser(args.out_root))
    corpus = PackedCorpus(args.data, seq=args.seq)
    cfg = {
        "arms": list(arms), "seeds": list(seeds), "model": os.path.abspath(args.model),
        "data": corpus.dir, "manifest_sha256": corpus.manifest_sha256,
        "manifest_declared_total_tokens": corpus.manifest.get("total_tokens"),
        "seq": args.seq, "accum": args.accum, "ref_tokens": args.tokens,
        "max_steps": args.max_steps, "lr": args.lr, "rank": args.rank,
        "delta_rank": args.delta_rank, "alpha_init": args.alpha_init,
        "block": args.block, "checkpoint_every": args.checkpoint_every,
        "verify_shards": bool(args.verify_shards),
        "grad_checkpointing": bool(args.grad_checkpointing),
        "out_root": root, "probe_len": PROBE_LEN,
        "dry_run": bool(args.dry_run),
        "arm_passes_declared": ARM_PASSES,
        "expected_budgets": {
            a: compute_budget(args.tokens, RENDERED_BUDGET["ref_passes"], ARM_PASSES[a],
                              args.seq, args.accum) for a in arms},
    }
    for a in arms:
        got = cfg["expected_budgets"][a]["arm_layer_passes_per_token"]
        if got != ARM_PASSES[a]:
            print(f"run_arms: ARM_PASSES[{a}]={ARM_PASSES[a]} but budget says {got}",
                  file=sys.stderr)
            return 2

    plan = []
    for arm in arms:
        for seed in seeds:
            p = paths_for(root, arm, seed)
            plan.append({"arm": arm, "seed": seed, **p,
                         **classify(arm, seed, p, force=args.force)})

    if args.plan_only:
        obj = {"driver": DRIVER, "config": cfg, "plan": plan}
        print(json.dumps(obj, indent=2))
        if args.plan_out:
            write_json(args.plan_out, obj)
        return 0

    os.makedirs(root, exist_ok=True)
    write_json(os.path.join(root, "run-config.json"), cfg)
    state_path = os.path.join(root, "driver-state.json")
    rows: list = []

    for i, item in enumerate(plan):
        arm, seed, action = item["arm"], item["seed"], item["action"]
        p = paths_for(root, arm, seed)
        print(f"\n=== [{i + 1}/{len(plan)}] {arm} seed {seed}: {action} ({item['why']})",
              flush=True)
        state = {"driver": DRIVER, "pid": os.getpid(), "updated_utc": utcnow(),
                 "index": i + 1, "total": len(plan), "arm": arm, "seed": seed,
                 "action": action, "why": item["why"]}
        write_json(state_path, state)

        if action == "skipped":
            res = read_json(p["run_json"]) or {}
            row = row_from_run(arm, seed, res, p, "skipped", p["log"])
            row["status"] = "complete"
            rows.append(row)
            print(f"    skipped: {item['why']}")
            continue
        if action in ("artifact_missing", "failed_previous"):
            res = read_json(p["run_json"]) or {}
            row = row_from_run(arm, seed, res, p, action, p["log"])
            row["status"] = action
            row["error"] = item["why"]
            rows.append(row)
            print(f"    REFUSED: {item['why']}", file=sys.stderr)
            continue

        argv = trainer_argv(args, arm, seed, p, action)
        state.update({"trainer_pid": None, "argv": argv, "started_utc": utcnow()})
        write_json(state_path, state)
        rc, tail = spawn_trainer(argv, p["log"], args.dry_run)
        res = read_json(p["run_json"]) or {}
        status = res.get("status")
        if args.dry_run:
            row = row_from_run(arm, seed, res, p, "dry_run", p["log"],
                               ckpt_info={"path": p["ckpt"], "sha256": None, "bytes": None})
            row["status"] = "dry_run"
            row["checkpoint"]["planned"] = True
            rows.append(row)
            print(f"    dry-run row: rc={rc}, status={status}")
            continue
        if rc != 0:
            row = row_from_run(arm, seed, res, p, action, p["log"])
            # Only rc 143 is an interruption the trainer wrote a record for. A refusal
            # (rc 3 CANNOT MEASURE) is a FAILED arm, even when a stale run.json from the
            # interrupted pass says "interrupted" -- reading that field would report a
            # hard refusal as resumable and the driver would exit 143 as if it had been
            # signalled. The resume test caught this with a real rc-3 refusal.
            if rc == 143:
                row["status"] = "interrupted"
            elif rc == 4:
                row["status"] = "failed"
            else:
                row["status"] = "failed"
            row["error"] = (res.get("error") or tail or f"trainer rc={rc}")
            rows.append(row)
            print(f"    trainer rc={rc}; recorded status={row['status']}", file=sys.stderr)
            if STOP["flag"] or rc == 143:
                break
            continue
        row = row_from_run(arm, seed, res, p, action, p["log"])
        problems = validate_row(row, cfg["expected_budgets"])
        if problems:
            row["status"] = "invalid"
            row["error"] = "; ".join(problems)
            rows.append(row)
            print(f"    INVALID ARTIFACT: {row['error']}", file=sys.stderr)
            continue
        rows.append(row)
        print(f"    complete: {row['tokens_consumed']} tokens, "
              f"{row['layer_passes_consumed']} passes, "
              f"{row['steady_tokens_per_second']} tok/s steady, "
              f"{row['wall_seconds']} s, peak {row['peak_vram_mib']} MiB")

    # A killed pass must still leave a resume-shaped summary behind.
    interrupted = STOP["flag"] or any(r.get("status") == "interrupted" for r in rows)
    summary = build_summary(cfg, rows, started, args.dry_run)
    if interrupted:
        summary["interrupted"] = True
    summary_path = os.path.join(root, "summary.json")
    write_json(summary_path, summary)
    state.update({"updated_utc": utcnow(), "finished": True,
                  "summary": summary_path})
    write_json(state_path, state)

    if (args.verify_checkpoints and not args.dry_run and rows
            and not interrupted):
        wanted = [r for r in rows if r.get("status") in ("complete", "skipped")
                  and (r.get("checkpoint") or {}).get("sha256")]
        if wanted:
            print(f"\n=== reload verification: {len(wanted)} checkpoint(s)", flush=True)
            verify = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "verify_arm_checkpoints.py")
            vargv = [sys.executable, verify, "--model", args.model,
                     "--json", os.path.join(root, "reload-check.json")]
            for r in wanted:
                vargv += ["--checkpoint", r["checkpoint"]["path"],
                          "--run-json", r["run_json"]]
            rrc, vtail = spawn_trainer(vargv, os.path.join(root, "logs", "reload-check.log"),
                                       dry_run=False)
            vres = read_json(os.path.join(root, "reload-check.json")) or {}
            by_ckpt = {os.path.abspath(x.get("checkpoint", "")): x
                       for x in vres.get("checkpoints", [])}
            for r in wanted:
                got = by_ckpt.get(os.path.abspath(r["checkpoint"]["path"]))
                r["reload_verified"] = bool(got and got.get("ok"))
            summary["reload_check"] = {"rc": rrc, "tail": vtail,
                                       "all_verified": all(r["reload_verified"]
                                                           for r in wanted)}
            write_json(summary_path, summary)
            print(f"    reload check rc={rrc}, "
                  f"all_verified={summary['reload_check']['all_verified']}")

    write_json(summary_path, summary)
    print_summary_table(summary)
    print(f"\nrun_arms: wrote {summary_path}")

    if interrupted:
        return 143
    reload_ok = (summary.get("reload_check") or {}).get("all_verified", True)
    return 0 if summary["complete"] and reload_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
