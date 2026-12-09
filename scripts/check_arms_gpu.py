#!/usr/bin/env python3
"""The dynamic half of Amendment 6 §2, on the real model: zeroing the adapters must
reproduce A1 -- and the instrument must be able to say otherwise.

PRE-REGISTRATION Amendment 6 §2 fixes two tests for A3, both required:

  structural  zero trainable parameters inside the looped block's own Linear modules
              -> scripts/check_arms.py (meta device, no GPU)
  dynamic     zeroing the adapters reproduces A1's logits within G0's tolerances
              (100 % top-1, max|dlogit| <= 0.05, KL <= 1e-3)
              -> this file, on the bf16 checkpoint

It is run for every arm that has an "off" state, not only A3, because the same
question -- "is this arm's difference from A1 carried by its trained parameters, or by
its structure?" -- is what makes any of the arms' comparisons interpretable.

EVERY MEASUREMENT IS PAIRED WITH A PERTURBATION THAT MUST MOVE IT
----------------------------------------------------------------
A parity number of 0.0 is evidence only if the same instrument can produce non-zero on
a variant that should differ. So each parity case is followed by a control in which one
trained parameter is set to a value that MUST change the logits:

    a2_zeroed       -> expect PASS (alpha 0.5, gate 1, mixer 0 == A1)
    a2_alpha_1.0    -> expect FAIL (the block is run at full weight, not half-step)
    a3_zeroed       -> expect EXACT 0.0 (lora_B = 0; same arithmetic as A1)
    a3_nonzero_lora -> expect FAIL (a rank-4 weight delta is applied)
    a4_init         -> expect PASS (delta = 0, mix = 0.5 => one effective branch)
    a4_nonzero_delta-> expect FAIL (the second branch input moves)
    a5_init         -> expect PASS (alpha = 1e-4, delta = 0 => h1_in = h1)
    a5_alpha_1.0    -> expect FAIL (the persistent state enters at full strength)

Reference is always A1 rebuilt from scratch (`a1_reference`), never the arm's own plan
with a flag flipped, so a wiring error in an arm cannot be hidden by sharing it.

ONE GPU, ONE LOAD. seq 128 x 8 prompts (G0's own frozen prompts, imported from
scripts/g0_parity.py so this is the same instrument, not a lookalike). Plans are built
one at a time and freed, because A4's plan duplicates the block twice on a 6 GB card.

USAGE
    scripts/check_arms_gpu.py --model .artifacts/bf16 --json .artifacts/check-arms/gpu.json
Exit: 0 all cases behaved as declared, 1 a case or a control misbehaved, 3 cannot measure.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from arms import (  # noqa: E402
    BranchedOffset,
    LoRALinear,
    PersistentState,
    a1_reference,
    build_arm,
    zero_to_a1,
)
from g0_parity import N_POSITIONS, PROMPTS, acc_add, acc_final, new_acc  # noqa: E402
from loop_model import forward_looped  # noqa: E402
from train_a2 import card_state, require_idle_gpu  # noqa: E402

G0_TOP1 = 1.0
G0_MAX_DLOGIT = 0.05
G0_KL = 1e-3


def load_model(path: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa"
        )
        .eval()
        .to("cuda:0")
    )
    return model, tok


def build_rows(tok, limit=None):
    rows = []
    for i, p in enumerate(PROMPTS[:limit] if limit else PROMPTS):
        ids = tok(p, return_tensors="pt", add_special_tokens=True).input_ids
        if ids.shape[1] < N_POSITIONS:
            raise SystemExit(f"prompt {i} tokenizes to {ids.shape[1]} < {N_POSITIONS}")
        rows.append(ids[:, :N_POSITIONS])
    return rows


@torch.no_grad()
def logits_for(model, plan, rows):
    """Per-prompt logits, kept on CPU in float16 (8 x 128 x 128000 = 262 MB)."""
    out = []
    for ids in rows:
        ids = ids.to("cuda:0")
        logits, _ = forward_looped(model, ids, plan, use_cache=False)
        out.append(logits.detach().to("cpu", torch.float16))
        del logits
    torch.cuda.empty_cache()
    return out


def compare(ref_logits, cand_logits) -> dict:
    acc = new_acc()
    for a, b in zip(ref_logits, cand_logits):
        acc = acc_add(acc, a, b)
    res = acc_final(acc)
    res["passes_g0"] = (res["top1_agreement"] >= G0_TOP1
                        and res["max_abs_dlogit"] <= G0_MAX_DLOGIT
                        and res["kl_stock_loop_max"] <= G0_KL)
    return res


def free(bundle):
    """Drop a plan and UNDO its in-place mutations (A3 wraps block Linears in the model)."""
    for entry in bundle.plan:
        if hasattr(entry, "adapter"):
            entry.adapter = None
        if hasattr(entry, "pre_hook"):
            entry.pre_hook = None
    restored = bundle.restore()
    del bundle
    gc.collect()
    torch.cuda.empty_cache()
    return restored


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("LFM3_BF16", ".artifacts/bf16"))
    ap.add_argument("--json", default=".artifacts/check-arms/gpu.json")
    ap.add_argument("--prompts", type=int, default=None, help="limit prompts (default: all 8)")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("check_arms_gpu: CANNOT MEASURE - no CUDA device", file=sys.stderr)
        return 3
    if not os.path.isdir(os.path.expanduser(args.model)):
        print(f"check_arms_gpu: CANNOT MEASURE - model dir absent: {args.model}",
              file=sys.stderr)
        return 3

    card_before = require_idle_gpu()
    res = {"schema": 1, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "host": os.uname().nodename, "card_before_load": card_before,
           "positions_per_prompt": N_POSITIONS, "prompts": args.prompts or len(PROMPTS),
           "thresholds": {"top1_agreement": G0_TOP1, "max_abs_dlogit": G0_MAX_DLOGIT,
                          "kl_stock_loop_max": G0_KL},
           "note": ("G0's own fixed prompts and metrics, imported from scripts/g0_parity.py "
                    "so this is the same instrument G0 used")}

    model, tok = load_model(os.path.expanduser(args.model))
    res["card_after_load"] = card_state()
    rows = build_rows(tok, args.prompts)

    # reference: A1, built from scratch
    torch.cuda.reset_peak_memory_stats()
    ref_plan = a1_reference(model)
    res["a1_reference"] = {"layer_passes": 28}
    ref = logits_for(model, ref_plan, rows)
    del ref_plan
    gc.collect()
    torch.cuda.empty_cache()

    cases = []

    def measure(tag, arm, mutate=None, expect_pass=True, note=""):
        torch.cuda.reset_peak_memory_stats()
        bundle = build_arm(model, arm=arm, device="cuda:0")
        zeroed = zero_to_a1(arm, bundle.modules) if arm != "a1" else {}
        extra = mutate(bundle) if mutate else {}
        logits = logits_for(model, bundle.plan, rows)
        m = compare(ref, logits)
        m.update({"case": tag, "arm": arm, "zeroed": zeroed, "mutation": extra,
                  "expect_pass": expect_pass,
                  "behaved": (m["passes_g0"] is expect_pass),
                  "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20),
                  "note": note})
        del logits
        free(bundle)
        gc.collect()
        torch.cuda.empty_cache()
        cases.append(m)
        print(f"{'OK  ' if m['behaved'] else 'BAD '} {tag}: top1={m['top1_agreement']:.4f} "
              f"max|dlogit|={m['max_abs_dlogit']:.6g} kl_max={m['kl_stock_loop_max']:.6g} "
              f"pass={m['passes_g0']} expect_pass={expect_pass}", flush=True)
        return m

    # --- A2: the dynamic control Amendment 6 §2 requires ---------------------
    measure("a2_zeroed_vs_a1", "a2", expect_pass=True,
            note="alpha=0.5, gate=1.0, mixer up=0 -- the arm's own off-state")

    def a2_full_alpha(bundle):
        with torch.no_grad():
            for m in bundle.modules:
                m.alpha.fill_(1.0)
        return {"alpha": 1.0, "why": "the block runs at full weight instead of the half-step"}

    measure("a2_control_alpha_1.0", "a2", mutate=a2_full_alpha, expect_pass=False)

    # --- A3: zeroing LoRA must be EXACT, not merely within tolerance ---------
    measure("a3_zeroed_vs_a1", "a3", expect_pass=True,
            note="lora_B=0 -> identical arithmetic to A1, so 0.0 is the expected value")

    def a3_nonzero(bundle):
        with torch.no_grad():
            for m in bundle.modules:
                if isinstance(m, LoRALinear):
                    m.lora_B.normal_(0, 1e-3)
        return {"lora_B": "N(0, 1e-3)", "why": "a rank-r weight delta is actually applied"}

    measure("a3_control_nonzero_lora", "a3", mutate=a3_nonzero, expect_pass=False)

    # --- A4: branched, at init and with the branch actually used ------------
    measure("a4_init_vs_a1", "a4", expect_pass=True,
            note="delta=0 and mix=0.5, so the two branches coincide")

    def a4_delta(bundle):
        with torch.no_grad():
            for m in bundle.modules:
                if isinstance(m, BranchedOffset):
                    m.up.weight.normal_(0, 0.02)
        return {"delta_up": "N(0, 0.02)", "why": "the second branch input is offset"}

    measure("a4_control_nonzero_delta", "a4", mutate=a4_delta, expect_pass=False)

    # --- A5: persistent, at init and with the state at full strength --------
    measure("a5_init_vs_a1", "a5", expect_pass=True,
            note="alpha=1e-4, delta=0 -> h1_in = h1, so the arm starts at A1")

    def a5_alpha(bundle):
        with torch.no_grad():
            for m in bundle.modules:
                if isinstance(m, PersistentState):
                    m.alpha.fill_(1.0)
        return {"alpha": 1.0, "why": "the carried state enters at full strength"}

    measure("a5_control_alpha_1.0", "a5", mutate=a5_alpha, expect_pass=False)

    bad = [c["case"] for c in cases if not c["behaved"]]
    res["cases"] = cases
    res["misbehaved"] = bad
    res["card_after_run"] = card_state()
    res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    os.makedirs(os.path.dirname(os.path.abspath(args.json)) or ".", exist_ok=True)
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\ncheck_arms_gpu: {len(cases) - len(bad)}/{len(cases)} cases behaved as declared; "
          f"wrote {args.json}")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
