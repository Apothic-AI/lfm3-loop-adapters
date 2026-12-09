#!/usr/bin/env python3
"""Stage-1 A2 smoke run: prove the TRAINING LOOP, not the model.

Scope, per the stage-1 brief and the leader's confirmation: arm **A2** = frozen
base + gated-workspace adapter re-running layers 8-11 at T=2 with **per-pass conv
state**, a few hundred steps at most, a checkpoint that reloads and reproduces its
own logits, measured throughput, card state. This is not a training run and no
capability claim may be made from it.

WHY THE SHAPE IS WHAT IT IS
---------------------------
* **Per-pass conv state** is structural (Amendment 3, spike-G0 §4): the plan
  duplicates the block modules with fresh `layer_idx`, so pass 2 owns its own conv
  window and KV slots rather than re-entering pass 1's. A shared conv module is
  invalid -- `slow_forward` branches on cache state, so pass 2 of a prefill would
  take the decode branch.
* **Adapter at init == the training-free bar.** `alpha` inits to 0.5 (vaultpls
  half-step) and the gate inits to 1.0, with the low-rank mixer zero-initialised.
  So at step 0 this arm computes the A1 training-free looped variant, which is the
  arm A2 has to beat at equal layer-passes; anything A2 gains later is measured
  from that starting point rather than from stock.
* **A3 separation.** The trainable parameters are gates and a low-rank mixer *at
  the block boundary*, never deltas on the block's own linear weights. Arm A3 is
  the matched d1 LoRA control; if A2's gains came from weight-delta LoRA the
  comparison would be measuring the same thing twice.

CONTROLS THIS SCRIPT ASSERTS (a smoke that cannot fail proves nothing)
---------------------------------------------------------------------
  1. exactly the adapter parameters require grad -- the base really is frozen;
  2. every adapter parameter receives a non-zero gradient -- a silent zero-grad
     would make every loss number below meaningless;
  3. the loss moves (start vs end reported, not asserted);
  4. the saved adapter reloads into a fresh module and reproduces its own logits.

TRAINING DATA IS DELIBERATELY TRIVIAL AND DELIBERATELY NOT THE EVAL SET
---------------------------------------------------------------------
Synthetic template items, seed 99991, disjoint from the frozen eval set (seed
20261206). Its only job is to make a loss go down so the plumbing is exercised; it
is labelled SMOKE_ONLY in the manifest and must never be described as training data
for a real arm.

OUTPUTS (all on local disk; the weights volume is read-only)
    .artifacts/a2-smoke/adapter.pt
    .artifacts/a2-smoke/smoke.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from loop_model import BLOCK_START, BLOCK_END, PlanEntry, forward_looped, looped_plan

SMOKE_DATA_SEED = 99991
EVAL_SET_SEED = 20261206  # recorded in eval/lfm3-eval-v1.manifest.json; must differ


# ---------------------------------------------------------------------------
# adapter
# ---------------------------------------------------------------------------


class GatedWorkspaceAdapter(nn.Module):
    """Per-pass gate around the looped block.

        h_out = h_in + alpha * g(x) * (block(h_in) - h_in) + up(down(h_in))

    * `alpha`   scalar, init 0.5  -> the vaultpls half-step at step 0
    * `gate`    = 2*sigmoid(theta), theta init 0 -> gate exactly 1.0 at step 0
    * `mixer`   low-rank, `up` zero-init -> contributes nothing at step 0

    So the initialised arm IS the training-free looped variant (A1). Held in
    float32 and cast back to the base dtype, so BF16 base weights are untouched.
    """

    def __init__(self, hidden: int, rank: int = 16, alpha_init: float = 0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        self.gate_theta = nn.Parameter(torch.zeros(hidden))
        self.down = nn.Linear(hidden, rank, bias=False)
        self.up = nn.Linear(rank, hidden, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, h_in: torch.Tensor, h_block: torch.Tensor) -> torch.Tensor:
        """h_out = h_in + (alpha*g) * (h_block - h_in) + up(down(h_in)).

        THE RESIDUAL TERM IS COMPUTED IN THE BASE DTYPE, ON PURPOSE. The first version
        upcast the whole expression to float32 and cast back, which is arithmetically
        the same function but NOT the same float result as the A1 reference path
        (loop_model's residual_alpha branch, which adds in bf16). Measured on the 8 G0
        prompts: top-1 0.9785, max|dlogit| 0.5, KL 0.0113 -- i.e. the arm's "off" state
        failed the pre-registered dynamic control (Amendment 6 §2) by float arithmetic
        alone. Written as bf16 residual + float32 low-rank mixer, the off state is
        BIT-EXACT with A1 (measured 0.0 after the change), so the control can be the
        exact test Amendment 3 §2 says the thresholds must be read as.

        The mixer stays float32: it is zero-initialised, so it contributes exactly 0 at
        init and its own precision is a training question, not a parity question.
        """
        dtype = h_in.dtype
        d = h_block - h_in
        coef = (self.alpha * (2.0 * torch.sigmoid(self.gate_theta))).to(dtype)
        out = h_in + coef * d
        return out + self.up(self.down(h_in.float())).to(dtype)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def card_state() -> dict:
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.free,memory.used,clocks.current.sm,clocks.max.sm,power.draw,temperature.gpu",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
    ).stdout.strip()
    p = [x.strip() for x in out.split(",")]
    return {
        "raw": out,
        "mem_free_mib": p[0],
        "mem_used_mib": p[1],
        "clock_sm": p[2],
        "clock_max": p[3],
        "power_w": p[4],
        "temp_c": p[5],
    }


def require_idle_gpu(min_free_mib: int = 4600) -> dict:
    st = card_state()
    free = int(str(st["mem_free_mib"]).split()[0])
    used = int(str(st["mem_used_mib"]).split()[0])
    if used > 700:
        raise SystemExit(f"GPU busy ({used} MiB used); refusing to load a second model")
    if free < min_free_mib:
        raise SystemExit(f"only {free} MiB free, need >= {min_free_mib}")
    return st


def build_smoke_sequences(tok, n_seq: int, seq_len: int, seed: int) -> torch.Tensor:
    """Deterministic synthetic items, disjoint from the eval set by construction."""
    rng = random.Random(seed)
    rows = []
    while len(rows) < n_seq:
        a, b = rng.randint(11, 99), rng.randint(11, 99)
        op = rng.choice(["+", "-", "*"])
        val = {"+": a + b, "-": a - b, "*": a * b}[op]
        text = (
            f"Question: what is {a} {op} {b}?\n"
            f"Reasoning: the operation is {op} over two two-digit numbers.\n"
            f"Answer: {val}\n\n"
        )
        ids = tok(text, add_special_tokens=True).input_ids
        if len(ids) < 16:
            continue
        rows.append(ids)
    # pack into fixed-length rows by repetition + truncation (a real batching pass
    # belongs in stage 2; this only needs to produce steady-state token traffic)
    packed = []
    i = 0
    while len(packed) < n_seq:
        buf: list[int] = []
        while len(buf) < seq_len:
            buf.extend(rows[i % len(rows)])
            i += 1
        packed.append(buf[:seq_len])
    return torch.tensor(packed, dtype=torch.long)


def lm_loss(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].float()
    shift_labels = input_ids[:, 1:]
    return nn.functional.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1)
    )


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=".artifacts/bf16")
    ap.add_argument("--out-dir", default=".artifacts/a2-smoke")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seq-len", type=int, default=384)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--alpha-init", type=float, default=0.5)
    ap.add_argument("--block", default=f"{BLOCK_START}-{BLOCK_END}")
    args = ap.parse_args()

    lo, hi = (int(x) for x in args.block.split("-"))
    res: dict = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    res["labelled"] = "SMOKE_ONLY — proves the training loop; no capability claim"
    res["card_before_load"] = require_idle_gpu()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    t0 = time.time()
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa"
        )
        .eval()
        .to("cuda:0")
    )
    res["load_seconds"] = round(time.time() - t0, 1)
    res["card_after_load"] = card_state()

    # 1. freeze the base BEFORE building the plan, so duplicated block modules are
    #    frozen too (deepcopy preserves requires_grad).
    for p in model.parameters():
        p.requires_grad_(False)

    # 2. loop plan: T=2, per-pass conv state = duplicated block, fresh layer_idx.
    plan = looped_plan(model, block=(lo, hi), T=2, conv_mode="per_pass")

    # 3. one adapter per loop pass, attached to the plan entry.
    hidden = model.config.hidden_size
    adapters = []
    for entry in plan:
        if isinstance(entry, PlanEntry):
            ad = GatedWorkspaceAdapter(hidden, rank=args.rank, alpha_init=args.alpha_init).to("cuda:0")
            entry.adapter = ad
            adapters.append(ad)

    trainable = [p for ad in adapters for p in ad.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    base_total = sum(p.numel() for p in model.parameters())
    unfrozen = [n for n, p in model.named_parameters() if p.requires_grad]
    res["structure"] = {
        "arm": "A2",
        "T": 2,
        "block": [lo, hi],
        "block_layer_types": [model.model.layers[i].layer_type for i in range(lo, hi + 1)],
        "conv_state": "per_pass (duplicated block modules, fresh layer_idx)",
        "layer_passes_per_token": sum(
            1 if not isinstance(e, PlanEntry) else len(e.modules) for e in plan
        ),
        "n_adapters": len(adapters),
        "trainable_params": n_trainable,
        "base_params_total": base_total,
        "base_unfrozen_params": len(unfrozen),
        "adapter_shape": (
            "alpha(1) + gate(hidden) + low-rank mixer(hidden->rank->hidden), per pass; "
            "no deltas on block linear weights (that is arm A3's LoRA control)"
        ),
        "init_property": "alpha=%.2f, gate=1.0, mixer=0 => step 0 equals A1 training-free looped"
        % args.alpha_init,
    }
    if unfrozen:
        raise SystemExit(f"base is not fully frozen: {unfrozen[:5]}")

    # 4. data
    data = build_smoke_sequences(tok, n_seq=args.steps + 4, seq_len=args.seq_len, seed=SMOKE_DATA_SEED)
    res["data"] = {
        "kind": "SMOKE_ONLY synthetic arithmetic templates",
        "seed": SMOKE_DATA_SEED,
        "distinct_from_eval_set_seed": EVAL_SET_SEED,
        "sequences": int(data.shape[0]),
        "seq_len": args.seq_len,
        "note": "not the stage-2 SFT mix; must never be described as training data for a real arm",
    }

    opt = torch.optim.AdamW(trainable, lr=args.lr)

    # ---- 5. gradient controls (two-phase on purpose) ----
    # A standard low-rank init zeroes one factor (`up`), so on the very first
    # backward the OTHER factor (`down`) has identically zero gradient:
    # d(loss)/d(down) is proportional to `up`, and `up` is 0. That is the init, not
    # a broken path, and asserting all-nonzero at step 0 fails on a perfectly good
    # adapter -- which is exactly what the first version of this control did.
    # What must hold is that after ONE optimizer step every parameter receives
    # gradient, which also proves the low-rank branch is live rather than skipped.
    def grad_presence() -> tuple[dict, float]:
        for ad in adapters:
            for p in ad.parameters():
                p.grad = None
        lg, _ = forward_looped(model, first, plan, use_cache=False, enable_grad=True)
        ls = lm_loss(lg, first)
        ls.backward()
        out = {}
        for i, ad in enumerate(adapters):
            for n, p in ad.named_parameters():
                out[f"a{i}.{n}"] = p.grad is not None and float(p.grad.abs().sum()) > 0
        return out, float(ls.detach())

    first = data[0:1].to("cuda:0")
    g_step0, loss_step0 = grad_presence()
    opt.step()  # one real optimizer step; counted in optimizer_steps_total below
    opt.zero_grad(set_to_none=True)
    g_after, _ = grad_presence()
    opt.zero_grad(set_to_none=True)

    zero_after = [n for n, ok in g_after.items() if not ok]
    res["control_grads"] = {
        "adapter_params_total": len(g_after),
        "loss_at_step0_forward": loss_step0,
        "zero_grad_at_step0_by_init": [n for n, ok in g_step0.items() if not ok],
        "zero_grad_after_one_step": zero_after,
        "all_params_live_after_one_step": not zero_after,
        "why_step0_has_a_zero": (
            "low-rank mixer has up zero-initialised, so d(loss)/d(down) = grad_up @ up = 0 "
            "at step 0; expected, and resolved by the first optimizer step"
        ),
    }
    if zero_after:
        raise SystemExit(f"adapter params still have no gradient after one step: {zero_after[:5]}")

    # ---- 6. smoke training ----
    torch.cuda.reset_peak_memory_stats()
    losses: list[float] = []
    t_train = time.time()
    for step in range(args.steps):
        batch = data[step : step + 1].to("cuda:0")
        logits, _ = forward_looped(model, batch, plan, use_cache=False, enable_grad=True)
        loss = lm_loss(logits, batch)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        if step == 0 or (step + 1) % 25 == 0:
            print(f"step {step+1}/{args.steps} loss {losses[-1]:.4f}", flush=True)
    wall = time.time() - t_train
    tokens = args.steps * args.seq_len
    res["smoke_run"] = {
        "steps": args.steps,
        "optimizer_steps_total": args.steps + 1,  # incl. the instrumented control step
        "seq_len": args.seq_len,
        "tokens": tokens,
        "wall_seconds": round(wall, 1),
        "tokens_per_second": round(tokens / wall, 2),
        "loss_start": losses[0],
        "loss_end": losses[-1],
        "loss_mean_first10": sum(losses[:10]) / min(10, len(losses)),
        "loss_mean_last10": sum(losses[-10:]) / min(10, len(losses)),
        "loss_monotone_check": "reported, not asserted (a smoke need not converge)",
    }
    res["card_after_train"] = card_state()
    res["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)

    # ---- 7. checkpoint round-trip (control 4) ----
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = {
        "adapters": [ad.state_dict() for ad in adapters],
        "config": {
            "rank": args.rank,
            "hidden": hidden,
            "alpha_init": args.alpha_init,
            "block": [lo, hi],
            "T": 2,
            "conv_mode": "per_pass",
        },
        "step": args.steps,
    }
    ckpt_path = os.path.join(args.out_dir, "adapter.pt")
    torch.save(ckpt, ckpt_path)

    eval_batch = data[0:1].to("cuda:0")
    with torch.no_grad():
        logits_saved, _ = forward_looped(model, eval_batch, plan, use_cache=False)
    del plan, adapters
    torch.cuda.empty_cache()

    plan2 = looped_plan(model, block=(lo, hi), T=2, conv_mode="per_pass")
    reloaded = []
    for entry in plan2:
        if isinstance(entry, PlanEntry):
            ad = GatedWorkspaceAdapter(hidden, rank=args.rank, alpha_init=args.alpha_init).to("cuda:0")
            entry.adapter = ad
            reloaded.append(ad)
    payload = torch.load(ckpt_path, map_location="cuda:0", weights_only=False)
    for ad, sd in zip(reloaded, payload["adapters"]):
        ad.load_state_dict(sd)
    with torch.no_grad():
        logits_reload, _ = forward_looped(model, eval_batch, plan2, use_cache=False)

    max_d = float((logits_saved.float() - logits_reload.float()).abs().max())
    top1 = float(
        (logits_saved.argmax(-1) == logits_reload.argmax(-1)).float().mean()
    )
    res["checkpoint_roundtrip"] = {
        "path": ckpt_path,
        "bytes": os.path.getsize(ckpt_path),
        "max_abs_dlogit": max_d,
        "top1_agreement": top1,
        "exact": max_d == 0.0,
        "step": payload["step"],
    }
    res["smoke_run"]["tokens"] = tokens
    res["card_after_run"] = card_state()
    res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    with open(os.path.join(args.out_dir, "smoke.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    return 0 if res["checkpoint_roundtrip"]["exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
