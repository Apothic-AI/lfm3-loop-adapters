#!/usr/bin/env python3
"""Bounded box smoke: measure seq 2048 / 4096 at the arm config, and nothing else.

Stage 1 of docs/experiments/06-vast-runbook.md. Its only job is to replace the
runtime estimate in 05-vast-4090-plan.md §3 with a measured number, so the rules are
all about not letting an unmeasured cell look measured:

  * ONE model load, reused for every row. A row that reloads the model measures a
    different machine state than the row before it (and on 24 GB, a second load while
    one is resident is not even possible).
  * A row that OOMs is `fits: false` WITH the error text. Its numbers are null —
    never 0, never an extrapolation. The live allocation at the moment of failure is
    recorded separately as `vram_live_at_failure_mib`, because it is a measurement of
    the failure, not of the configuration.
  * The projection is emitted only from a measured `tok_s`. No fitted row means no
    projection: `hours = tokens / tok_s / 3600` with no tok_s is arithmetic on a
    guess.
  * Cost is emitted only when `--dph-total` is supplied. This script never invents a
    price, and never quotes the runbook's planning figure as if it were current.
  * Each row's data is random token ids under a fixed seed: this measures memory and
    time, not quality, and the JSON says so.

Exit codes: 0 at least one row fitted, 3 no row fitted (CANNOT MEASURE), 2 model or
usage error.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import torch  # noqa: E402

HAS_A2_HELPERS = True
try:
    from loop_model import PlanEntry, forward_looped, looped_plan  # noqa: E402
    from train_a2 import GatedWorkspaceAdapter, lm_loss  # noqa: E402
except Exception:  # noqa: BLE001 - the box may only need the plain arm
    HAS_A2_HELPERS = False

MODEL_LOADS = 0


def gpu_mib() -> dict:
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    return {
        "name": props.name,
        "total_mib": round(props.total_memory / 2**20),
        "free_mib": round(free / 2**20),
        "torch_reported_total_mib": round(total / 2**20),
    }


def load_model_once(path: str) -> tuple[object, float]:
    """Load the model exactly once. A second call is a bug, not a retry."""
    global MODEL_LOADS
    if MODEL_LOADS:
        raise RuntimeError(
            "smoke_box: refusing a second model load while one is resident — "
            "rows must reuse the loaded model or the measurement is not comparable"
        )
    # A missing directory must be named as such. Measured 2026-12-08: an absent path was
    # passed to from_pretrained, which treated it as an HF repo id and failed with
    # "Repo id must be in the form 'repo_name' or 'namespace/repo_name'" - an error naming
    # neither the cause (onstart had not produced the model) nor the fix.
    resolved = os.path.expanduser(path)
    if not os.path.isdir(resolved):
        print(
            "smoke_box: CANNOT MEASURE - model dir absent: %s\n"
            "  this measurement needs the bf16 model that onstart.sh produces; "
            "an absent dir is not a repo id and not a zero." % resolved,
            file=sys.stderr,
        )
        raise SystemExit(3)

    from transformers import AutoModelForCausalLM

    t0 = time.time()
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa"
        )
        .eval()
        .to("cuda:0")
    )
    MODEL_LOADS += 1
    return model, time.time() - t0


def build_arm(model, block=(8, 11), rank: int = 16, alpha_init: float = 0.5):
    """Build the A2 arm (T=2 looped block, per-pass conv, gated low-rank adapters).

    No plain/no-adapter mode: the box smoke measures the ARM config, and an untested
    second path through this file would be a way to measure something else by accident.
    """
    if not HAS_A2_HELPERS:
        raise RuntimeError("smoke_box needs scripts/loop_model.py and scripts/train_a2.py")
    # ONE implementation of the arm: scripts/arms.build_arm. Before this, the A2 arm was
    # built here and again in the trainer, and a change to either would have measured a
    # different arm than the run reported. The box smoke keeps its own guard above (no
    # plain mode) because that is about this measurement, not about the arm.
    from arms import build_arm as _build_arm

    bundle = _build_arm(model, arm="a2", block=block, rank=rank,
                        alpha_init=alpha_init, device="cuda:0")
    return bundle.plan, bundle.modules


def enable_checkpointing(model) -> None:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


def one_step(model, plan, adapters, seq: int, accum: int, seed: int, lr: float) -> dict:
    """Exactly one optimizer step over `accum` micro-batches of [1, seq].

    Micro-batches are sliced as separate [1, seq] rows, never as one [accum, seq]
    tensor: stage 2a measured that the latter measures batch-doubling, not
    accumulation (docs/experiments/stage2a-config.md §4).
    """
    params = [p for ad in adapters for p in ad.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("smoke_box: the arm produced no trainable parameters; "
                           "a forward-only pass would not be the configured step")
    opt = torch.optim.AdamW(params, lr=lr)
    vocab = model.config.vocab_size
    gen = torch.Generator(device="cpu").manual_seed(seed)
    batches = [
        torch.randint(0, vocab, (1, seq), generator=gen).to("cuda:0") for _ in range(accum)
    ]

    def timed_step() -> float:
        opt.zero_grad(set_to_none=True)
        t0 = time.time()
        for batch in batches:
            logits, _ = forward_looped(model, batch, plan, use_cache=False, enable_grad=True)
            loss = lm_loss(logits, batch) / accum
            loss.backward()
            del logits, loss
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        return time.time() - t0

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    # Step 1 is the step the runbook asks for. It includes first-step kernel autotune
    # for these shapes, which is not the training rate — measured locally at seq 384:
    # 662 tok/s on step 1 against 2,163 tok/s from stage 1's warm loop, a 3.3x gap that
    # would inflate a cost projection by the same factor. So step 2 is measured too,
    # both numbers are reported, and the projection uses the steady one.
    step_s = timed_step()
    steady_s = timed_step()
    peak = torch.cuda.max_memory_allocated() / 2**20
    tokens = seq * accum
    for batch in batches:
        del batch
    return {
        "fits": True,
        "step_s": round(step_s, 4),
        "tokens_per_step": tokens,
        "tok_s": round(tokens / step_s, 1) if step_s > 0 else None,
        "steady_step_s": round(steady_s, 4),
        "steady_tok_s": round(tokens / steady_s, 1) if steady_s > 0 else None,
        "step_basis": "step_s/tok_s = first step (as specified, includes first-step autotune); "
                      "steady_* = second, back-to-back step; the projection uses steady_*",
        "vram_peak_mib": round(peak),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("LFM3_BF16", os.path.join(ROOT, ".artifacts/bf16")))
    ap.add_argument("--seq", default="2048,4096", help="comma-separated sequence lengths")
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--grad-checkpointing", action="store_true",
                    help="the arm config is off; a rescue run must say so in the JSON")
    ap.add_argument("--out", default="smoke.json")
    ap.add_argument("--dph-total", type=float, default=None,
                    help="the offer's dph_total; without it no cost is computed")
    ap.add_argument("--plan-tokens", type=int, default=20_000_000,
                    help="tokens per arm, from the plan (05 §3)")
    ap.add_argument("--arms", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--json-only", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("smoke_box: CANNOT MEASURE — no CUDA device", file=sys.stderr)
        return 3
    seqs = [int(x) for x in args.seq.split(",") if x.strip()]

    card_before = gpu_mib()
    model, load_s = load_model_once(os.path.expanduser(args.model))
    card_after = gpu_mib()
    plan, adapters = build_arm(model)
    if args.grad_checkpointing:
        enable_checkpointing(model)
    card_armed = gpu_mib()

    rows = []
    for seq in seqs:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        row = {"seq": seq, "fits": False, "step_s": None, "tok_s": None,
               "vram_peak_mib": None, "vram_live_at_failure_mib": None,
               "vram_free_after_load_mib": card_armed["free_mib"], "error": None}
        try:
            measured = one_step(model, plan, adapters, seq, args.accum, args.seed + seq, args.lr)
            row.update(measured)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            msg = str(exc).strip().splitlines()
            text = msg[0] if msg else type(exc).__name__
            if "out of memory" not in text.lower() and not isinstance(exc, torch.cuda.OutOfMemoryError):
                # A non-OOM failure is still a failed row, and must not be silently
                # reported as "does not fit" as if it were a memory result.
                row["error"] = f"{type(exc).__name__}: {text}"
                row["failure_kind"] = "error"
            else:
                row["error"] = text
                row["failure_kind"] = "oom"
            if torch.cuda.is_available():
                row["vram_live_at_failure_mib"] = round(torch.cuda.memory_allocated() / 2**20)
            gc.collect()
            torch.cuda.empty_cache()
        rows.append(row)

    measured_rows = [r for r in rows if r["fits"]]
    projection = None
    if measured_rows and args.dph_total is not None:
        projection = []
        for r in measured_rows:
            # Prefer the steady rate: a first-step rate measures kernel autotune.
            basis = "steady_tok_s" if r.get("steady_tok_s") else "tok_s"
            rate = r[basis]
            arm_hours = args.plan_tokens / rate / 3600
            projection.append({
                "seq": r["seq"],
                "basis": basis,
                "tok_s": rate,
                "arm_hours": round(arm_hours, 4),
                "arm_cost_usd": round(arm_hours * args.dph_total, 4),
                "arms": args.arms,
                "total_hours": round(arm_hours * args.arms, 4),
                "total_cost_usd": round(arm_hours * args.arms * args.dph_total, 4),
            })

    out = {
        "schema": 1,
        "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": os.uname().nodename,
        "scope": ("this host only — box numbers require running this script on the box; "
                  "nothing here is a 4090 measurement unless card.name says so"),
        "card": {"name": card_after["name"], "total_mib": card_after["total_mib"],
                 "free_before_load_mib": card_before["free_mib"],
                 "free_after_load_mib": card_after["free_mib"]},
        "model": {"path": os.path.abspath(os.path.expanduser(args.model)),
                  "load_s": round(load_s, 2), "loads": MODEL_LOADS},
        "config": {"arm": "A2 (T=2, block 8-11, per_pass conv, gated low-rank adapters)",
                   "accum": args.accum, "dtype": "bfloat16",
                   "grad_checkpointing": bool(args.grad_checkpointing),
                   "data": f"random token ids, seed {args.seed} — memory/timing only, not a quality run"},
        "dph_total": args.dph_total,
        "plan": {"tokens_per_arm": args.plan_tokens, "arms": args.arms},
        "rows": rows,
        "projection": projection,
    }
    if not measured_rows:
        out["no_projection_reason"] = (
            f"0 of {len(rows)} row(s) fitted — an unmeasured cell is not a zero and "
            "cannot be extrapolated from"
        )
    if args.dph_total is None:
        out["no_cost_reason"] = "no --dph-total supplied; a price was not invented"

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

    if not args.json_only:
        print("\nseq | fits | peak MiB | free-after-load MiB | step s | tok/s | steady tok/s")
        for r in rows:
            print(f"{r['seq']:>5} | {str(r['fits']):>5} | {r['vram_peak_mib']!s:>8} | "
                  f"{r['vram_free_after_load_mib']!s:>19} | {r['step_s']!s:>6} | {r['tok_s']!s:>8} | {r.get('steady_tok_s')!s:>14}"
                  + ("" if r["fits"] else f"  [{r.get('failure_kind')}: {r['error']}"))
        if projection:
            print(f"\nprojection: {args.plan_tokens:,} tokens/arm × {args.arms} arm(s), "
                  f"dph_total ${args.dph_total:.4f}/h")
            for p in projection:
                print(f"  seq {p['seq']}: {p['tok_s']} tok/s → {p['total_hours']} h, "
                      f"${p['total_cost_usd']}")
        else:
            print("\nprojection: NONE — " + out.get("no_projection_reason",
                                                   "no dph_total supplied; cost not computed"))

    return 0 if measured_rows else 3


if __name__ == "__main__":
    sys.exit(main())
