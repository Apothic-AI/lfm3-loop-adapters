#!/usr/bin/env python3
"""The individual probes behind deploy/gates.sh. Each exits non-zero on failure.

Kept in Python (rather than inline bash) because every probe needs the same model
load and the same helpers stage 1 already proved, and because a probe that raises
must be a failure, not a traceback that a shell reads as "some error, carry on".

Subcommands
  g0      G0 parity gate. --perturb EPS deliberately mis-scales the block residual
          so the gate MUST fail: that is the broken input the fail-fast demo feeds
          at gate 2, and it is a real parity failure rather than a fabricated exit.
  step    One optimizer step; loss must be finite and the parameters must move.
  grad    Two-phase gradient liveness: step-0 zero on the low-rank 'down' factors is
          EXPECTED (up is zero-initialised), then all parameters must be live.
  vram    VRAM headroom after load.
  budget  Short budget run: measured tok/s must predict the stated rate within 10%.
          With no stated rate it exits 3 (UNPINNED) rather than passing.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import torch  # noqa: E402

import g0_parity as g0  # noqa: E402
import train_a2 as a2  # noqa: E402
from loop_model import PlanEntry, forward_looped, looped_plan  # noqa: E402


def load(model_dir: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa"
        ).eval().to("cuda:0")
    )
    return tok, model


def build_adapter_plan(model, lo=8, hi=11, rank=16, alpha_init=0.5, T=2, conv_mode="per_pass"):
    for p in model.parameters():
        p.requires_grad_(False)
    plan = looped_plan(model, block=(lo, hi), T=T, conv_mode=conv_mode)
    adapters = []
    hidden = model.config.hidden_size
    for entry in plan:
        if isinstance(entry, PlanEntry):
            ad = a2.GatedWorkspaceAdapter(hidden, rank=rank, alpha_init=alpha_init).to("cuda:0")
            entry.adapter = ad
            adapters.append(ad)
    return plan, adapters


def probe_g0(args) -> int:
    tok, model = load(args.model)
    rows = [r.to("cuda:0") for r in g0.build_inputs(tok, 16 if args.smoke else g0.N_POSITIONS,
                                                  1 if args.smoke else None)]
    gate = g0.new_acc()
    repeat = g0.new_acc()
    sens = g0.new_acc()
    with torch.no_grad():
        for i, ids in enumerate(rows):
            stock = model(input_ids=ids, use_cache=False).logits
            stock2 = model(input_ids=ids, use_cache=False).logits
            # residual_alpha 1.0 == stock computation for this plan at T=1; any
            # other value is a deliberately wrong model.
            plan = looped_plan(model, T=1, conv_mode="per_pass", residual_alpha=args.perturb)
            loop_t1, _ = forward_looped(model, ids, plan, use_cache=False)
            plan_s = looped_plan(model, T=1, conv_mode="per_pass", residual_alpha=0.5)
            c, _ = forward_looped(model, ids, plan_s, use_cache=False)
            g0.acc_add(gate, stock, loop_t1)
            g0.acc_add(sens, stock, c)
            if i == 0:
                g0.acc_add(repeat, stock, stock2)
            del stock, stock2, loop_t1, c
    g, rep, se = g0.acc_final(gate), g0.acc_final(repeat), g0.acc_final(sens)
    fails = []
    if g["top1_agreement"] != 1.0:
        fails.append(f"top1_agreement={g['top1_agreement']} != 1.0")
    if g["max_abs_dlogit"] > 0.05:
        fails.append(f"max_abs_dlogit={g['max_abs_dlogit']} > 0.05")
    if g["kl_stock_loop_mean"] > 1e-3:
        fails.append(f"kl_mean={g['kl_stock_loop_mean']} > 1e-3")
    if rep["max_abs_dlogit"] != 0.0:
        fails.append(f"repeat control moved: {rep['max_abs_dlogit']} != 0")
    if se["max_abs_dlogit"] <= 0.0:
        fails.append("sensitivity control did not move: instrument cannot see a change")
    out = {"probe": "g0", "perturb_residual_alpha": args.perturb, "gate": g, "repeat": rep,
           "sensitivity": se, "fails": fails, "ok": not fails}
    print(json.dumps(out, indent=2))
    return 0 if not fails else 1


def probe_step(args) -> int:
    tok, model = load(args.model)
    plan, adapters = build_adapter_plan(model)
    trainable = [p for ad in adapters for p in ad.parameters() if p.requires_grad]
    data = a2.build_smoke_sequences(tok, n_seq=4, seq_len=args.seq_len, seed=a2.SMOKE_DATA_SEED)
    batch = data[0:1].to("cuda:0")
    opt = torch.optim.AdamW(trainable, lr=args.lr)
    before = [p.detach().float().clone() for p in trainable]
    logits, _ = forward_looped(model, batch, plan, use_cache=False, enable_grad=True)
    loss = a2.lm_loss(logits, batch)
    loss_val = float(loss.detach())
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    moved = sum(int((p.detach().float() - b).abs().sum().item() > 0) for p, b in zip(trainable, before))
    finite = math.isfinite(loss_val)
    out = {"probe": "step", "loss": loss_val, "finite": finite, "params_total": len(trainable),
           "params_changed": moved, "ok": finite and moved > 0}
    print(json.dumps(out, indent=2))
    return 0 if out["ok"] else 1


def probe_grad(args) -> int:
    tok, model = load(args.model)
    plan, adapters = build_adapter_plan(model)
    trainable = [p for ad in adapters for p in ad.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr)
    data = a2.build_smoke_sequences(tok, n_seq=4, seq_len=args.seq_len, seed=a2.SMOKE_DATA_SEED)
    first = data[0:1].to("cuda:0")

    def presence():
        for ad in adapters:
            for p in ad.parameters():
                p.grad = None
        lg, _ = forward_looped(model, first, plan, use_cache=False, enable_grad=True)
        ls = a2.lm_loss(lg, first)
        ls.backward()
        return {f"a{i}.{n}": bool(p.grad is not None and float(p.grad.abs().sum()) > 0)
                for i, ad in enumerate(adapters) for n, p in ad.named_parameters()}

    s0 = presence()
    opt.step()
    opt.zero_grad(set_to_none=True)
    s1 = presence()
    opt.zero_grad(set_to_none=True)
    # Phase A: at step 0 exactly the low-rank 'down' factors are dead, by init.
    expected_dead = {n for n in s0 if n.endswith("down.weight")}
    actual_dead = {n for n, live in s0.items() if not live}
    phase_a = actual_dead == expected_dead
    phase_b = all(s1.values())
    out = {"probe": "grad", "phase_a_expected_dead_by_init": sorted(expected_dead),
           "phase_a_actual_dead": sorted(actual_dead), "phase_a_ok": phase_a,
           "phase_b_all_live_after_one_step": phase_b,
           "dead_after_step": [n for n, ok in s1.items() if not ok], "ok": phase_a and phase_b}
    print(json.dumps(out, indent=2))
    return 0 if out["ok"] else 1


def probe_vram(args) -> int:
    tok, model = load(args.model)
    total = torch.cuda.get_device_properties(0).total_memory / 2**20
    free = torch.cuda.mem_get_info()[0] / 2**20
    fails = []
    if total < args.min_total_mib:
        fails.append(f"total VRAM {total:.0f} MiB < required {args.min_total_mib}")
    if free < args.min_free_mib:
        fails.append(f"free VRAM after load {free:.0f} MiB < required {args.min_free_mib}")
    out = {"probe": "vram", "total_mib": round(total), "free_after_load_mib": round(free),
           "min_total_mib": args.min_total_mib, "min_free_mib": args.min_free_mib,
           "fails": fails, "ok": not fails}
    print(json.dumps(out, indent=2))
    return 0 if not fails else 1


def probe_budget(args) -> int:
    tok, model = load(args.model)
    plan, adapters = build_adapter_plan(model)
    trainable = [p for ad in adapters for p in ad.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr)
    data = a2.build_smoke_sequences(tok, n_seq=args.steps + 2, seq_len=args.seq_len,
                                    seed=a2.SMOKE_DATA_SEED)
    # one warmup step so kernel autotune is not billed to the measurement
    for step in range(args.steps):
        batch = data[step:step + 1].to("cuda:0")
        logits, _ = forward_looped(model, batch, plan, use_cache=False, enable_grad=True)
        loss = a2.lm_loss(logits, batch)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step == 0:
            torch.cuda.synchronize()
            t0 = time.time()
    torch.cuda.synchronize()
    wall = time.time() - t0
    tokens = (args.steps - 1) * args.seq_len
    rate = tokens / wall if wall > 0 else 0.0
    if args.expect_tok_s is None:
        out = {"probe": "budget", "tok_s": round(rate, 1), "steps": args.steps,
               "verdict": "UNPINNED", "why": "no --expect-tok-s; a rate with no reference is not a prediction check"}
        print(json.dumps(out, indent=2))
        return 3
    ratio = rate / args.expect_tok_s
    ok = abs(ratio - 1.0) <= args.tolerance
    out = {"probe": "budget", "tok_s": round(rate, 1), "expected_tok_s": args.expect_tok_s,
           "ratio": round(ratio, 3), "tolerance": args.tolerance, "steps": args.steps,
           "projected_seconds_for_budget": None, "ok": ok}
    if args.planned_tokens:
        out["projected_seconds_for_budget"] = round(args.planned_tokens / rate, 1)
        out["measured_seconds_for_budget"] = None
    print(json.dumps(out, indent=2))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("probe", choices=["g0", "step", "grad", "vram", "budget"])
    ap.add_argument("--model", default=os.path.join(ROOT, ".artifacts/bf16"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--perturb", type=float, default=1.0,
                    help="residual_alpha for the G0 probe; 1.0 is the real computation")
    ap.add_argument("--seq-len", type=int, default=384)
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-total-mib", type=int, default=20000)
    ap.add_argument("--min-free-mib", type=int, default=4000)
    ap.add_argument("--expect-tok-s", type=float, default=None)
    ap.add_argument("--planned-tokens", type=int, default=None)
    ap.add_argument("--tolerance", type=float, default=0.10)
    args = ap.parse_args()
    return {"g0": probe_g0, "step": probe_step, "grad": probe_grad,
            "vram": probe_vram, "budget": probe_budget}[args.probe](args)


if __name__ == "__main__":
    sys.exit(main())
