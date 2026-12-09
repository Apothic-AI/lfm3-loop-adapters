#!/usr/bin/env python3
"""Structural gate for the A1..A5 arm layer. No GPU, no weights: meta-device model.

Every check here is paired with a control that must FAIL, because a check that cannot
fail is not a check. The pairing is explicit in the output: each gate row prints the
case that should pass and the case that should trip it, and the script exits non-zero
if either side behaves unexpectedly.

Gates (PRE-REGISTRATION Amendment 6 is the authority for each):

  S1  A2 has ZERO trainable parameters inside the looped block's own Linear modules
      (Amendment 6 §2, structural). Control: A3, whose whole point is LoRA deltas
      there, must be SEEN -- otherwise the detector is blind and S1 passes for free.
  S2  Unfreezing one block linear on an otherwise-A2 model must be caught by the same
      detector (the red case: proof S1 is not reading an empty set).
  S3  A3's trainable count is within ±5 % of A2's, and A2's computed count still
      equals the stage-1 measured 135,170 (so the target is not a stale constant).
      Control: a 10x target must make the matcher REFUSE (ParamMatchError).
  S4  Equal-compute accounting: A1/A2/A3/A5 = 28 layer-passes/token, A4 = 32, and the
      budget arithmetic turns 20 M reference tokens into 17.5 M for A4 (Amendment 6
      §3: matched total layer-passes, not matched steps). Control: a T=3 plan must
      report 32, i.e. the counter reads the plan and not a table.
  S5  A4 at init is A1's arithmetic: delta(h1) == 0 so both branches see one input,
      and combine(v1 == v2) == h1 + 0.5*(v - h1). Control: a non-zero delta must move
      the result (the branch is wired, not stubbed).
  S6  A5 at init is A1's arithmetic, and its state handling honours both fixed rules:
      the state is ZERO at a document start, and the gradient through it is CUT at the
      256-token window boundary (Amendment 6 §4). Control: without the doc mask the
      same position carries state -- i.e. the reset is doing work.

USAGE
    scripts/check_arms.py [--json .artifacts/check-arms/check_arms.json]
Exit: 0 all gates passed with their controls, 1 a gate or a control misbehaved, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from arms import (  # noqa: E402
    A2_REFERENCE_TRAINABLE,
    A5_PERSIST_WINDOW,
    PARAM_MATCH_TOL,
    BranchedOffset,
    LoRALinear,
    ParamMatchError,
    PersistentState,
    _a2_trainable_count,
    block_layer_params,
    block_linear_trainables,
    build_arm,
    layer_passes_per_token,
    match_lora_config,
    structural_control,
)
from loop_model import PlanEntry, looped_plan  # noqa: E402

MODEL = os.environ.get("LFM3_BF16", ".artifacts/bf16")


def meta_model(path: str):
    """A model with real module shapes and no bytes: enough for every structural check."""
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    with torch.device("meta"):
        return AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)


class Gate:
    def __init__(self):
        self.rows = []
        self.failed = []

    def row(self, name, ok, detail):
        self.rows.append({"gate": name, "ok": bool(ok), "detail": detail})
        if not ok:
            self.failed.append(name)
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")

    def require(self, name, ok, detail):
        self.row(name, ok, detail)
        return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=".artifacts/check-arms/check_arms.json")
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()
    model_path = args.model

    if not os.path.isdir(model_path):
        print(f"check_arms: CANNOT MEASURE - model dir absent: {model_path}", file=sys.stderr)
        return 3

    g = Gate()
    m = meta_model(model_path)

    # ---- S1: A2 structural control --------------------------------------------
    a2 = build_arm(m, "a2", device="meta")
    s_a2 = structural_control(a2.plan)
    g.require("S1_a2_zero_trainable_in_block_linears", s_a2["passes"],
              f"block layer params {s_a2['block_layer_params_total']}, "
              f"trainable inside block {s_a2['block_layer_trainable']}, "
              f"block-linear trainables {s_a2['block_linear_trainable_names']}")

    a3 = build_arm(m, "a3", device="meta")
    s_a3 = structural_control(a3.plan)
    g.require("S1_control_detector_sees_a3", not s_a3["passes"] and len(
        s_a3["block_linear_trainable_names"]) > 0,
              f"A3 block-linear trainables: {len(s_a3['block_linear_trainable_names'])} "
              f"(first: {s_a3['block_linear_trainable_names'][:2]}) -- a detector that "
              "reports zero here is blind, and S1 would pass for free")

    # ---- S2: red case ---------------------------------------------------------
    a2_broken = build_arm(m, "a2", device="meta")
    victim = None
    for entry in a2_broken.plan:
        if isinstance(entry, PlanEntry):
            for p in entry.modules[0].parameters():
                victim = p
                break
            break
    if victim is None:
        g.row("S2_unfreeze_is_detected", False, "no block parameter found to unfreeze")
    else:
        victim.requires_grad_(True)
        s_broken = structural_control(a2_broken.plan)
        victim.requires_grad_(False)
        g.require("S2_unfreeze_is_detected", not s_broken["passes"],
                  f"unfreezing 1 block parameter made the detector report "
                  f"{s_broken['block_layer_trainable']} trainable inside the block")

    # ---- S3: parameter matching ----------------------------------------------
    computed = _a2_trainable_count(m, (8, 11))
    g.require("S3_a2_count_matches_stage1", computed == A2_REFERENCE_TRAINABLE,
              f"computed A2 trainable {computed} vs measured {A2_REFERENCE_TRAINABLE}")
    rel = abs(a3.n_trainable - a2.n_trainable) / a2.n_trainable
    g.require("S3_a3_within_5pct", rel <= PARAM_MATCH_TOL,
              f"A3 {a3.n_trainable} vs A2 {a2.n_trainable} = {rel * 100:.2f}% "
              f"(tol {PARAM_MATCH_TOL * 100:.0f}%; config {a3.meta.get('lora_targets')} "
              f"rank {a3.meta.get('lora_rank')})")
    # The matcher must refuse a target it CANNOT reach. Note what is not a valid
    # control: 10x A2's count is reachable by scaling rank, so a matcher that accepted
    # it would be right -- the first version of this control used 10x and "failed"
    # against correct behaviour. Two genuinely unreachable targets instead, measured on
    # a FRESH unwrapped plan (a3.plan has its Linears already wrapped by LoRA).
    fresh = looped_plan(m, block=(8, 11), T=2, conv_mode="per_pass", residual_alpha=0.5)
    refusals = []
    for label, target, max_rank in (("below_minimum", 1_000, 32),
                                    ("rank_capped_at_1", a2.n_trainable, 1)):
        try:
            got = match_lora_config(fresh, target, max_rank=max_rank)
            refusals.append(f"{label}: ACCEPTED {got['chosen']} -- control broken")
        except ParamMatchError as exc:
            refusals.append(f"{label}: refused ({str(exc)[:70]}...)")
    g.require("S3_control_matcher_refuses_unreachable",
              all("ACCEPTED" not in r for r in refusals), "; ".join(refusals))

    # Building A3 twice in one process must give the same arm: the first build wraps
    # block Linears IN THE MODEL, so without restore() the second build sees a
    # half-wrapped block (measured as a spurious 6.06 % match failure on the GPU).
    a3.restore()
    a3_again = build_arm(m, "a3", device="meta")
    same = (a3_again.n_trainable == a3.n_trainable
            and a3_again.meta["lora_targets"] == a3.meta["lora_targets"]
            and a3_again.meta["lora_rank"] == a3.meta["lora_rank"])
    g.require("S3_control_rebuild_is_idempotent", same,
              f"rebuild after restore(): {a3_again.n_trainable} params, "
              f"{a3_again.meta['lora_targets']} rank {a3_again.meta['lora_rank']} "
              f"(first build {a3.n_trainable}, {a3.meta['lora_targets']} "
              f"rank {a3.meta['lora_rank']})")
    a3 = a3_again

    # ---- S4: equal-compute accounting ---------------------------------------
    a1 = build_arm(m, "a1", device="meta")
    a4 = build_arm(m, "a4", device="meta")
    a5 = build_arm(m, "a5", device="meta")
    passes = {b.arm: b.meta["layer_passes_per_token"] for b in (a1, a2, a3, a4, a5)}
    g.require("S4_pass_counts", passes == {"a1": 28, "a2": 28, "a3": 28, "a4": 32, "a5": 28},
              f"layer-passes/token {passes} (stock 24; A4 pays 12 block passes, not 8)")
    from train_arm import compute_budget
    b_a2 = compute_budget(20_000_000, 28, 28, 4096, 2)
    b_a4 = compute_budget(20_000_000, 28, 32, 4096, 2)
    same_passes = (b_a2["target_total_layer_passes"] == b_a4["target_total_layer_passes"])
    g.require("S4_a4_matched_by_passes", same_passes
              and b_a4["token_budget"] == 17_500_000 and b_a2["token_budget"] == 20_000_000,
              f"A2 {b_a2['token_budget']} tokens, A4 {b_a4['token_budget']} tokens, "
              f"both {b_a2['target_total_layer_passes']} layer-passes")
    t3 = looped_plan(m, block=(8, 11), T=3, conv_mode="per_pass")
    g.require("S4_control_counter_reads_plan", layer_passes_per_token(t3) == 32,
              f"a T=3 plan counts {layer_passes_per_token(t3)} passes/token -- the counter "
              "reads the plan, so it would notice a plan change")

    # ---- S5: A4 init is A1's arithmetic -------------------------------------
    torch.manual_seed(0)
    hidden, bsz, seqlen = 32, 1, 5
    off = BranchedOffset(hidden, rank=4, delta_rank=4)
    h_in = torch.randn(bsz, seqlen, hidden)
    h_block = torch.randn(bsz, seqlen, hidden)
    ret = off.capture(h_in, h_block)
    h1 = h_in + 0.5 * (h_block - h_in)          # A1's pass-0 output
    capture_is_a1 = float((ret - h1).abs().max())
    capture_not_raw = float((ret - h_block).abs().max())
    delta_zero = float(off.delta(h1).detach().abs().max())
    u2_is_h1 = float((off._u2 - h1).abs().max())
    v = torch.randn(bsz, seqlen, hidden)
    off.store_v1(h_in, v)
    out = off.combine(h_in, v)  # v1 == v2 at init
    expect = h1 + 0.5 * (v - h1)
    err = float((out - expect).abs().max())
    g.require("S5_a4_init_is_a1", capture_is_a1 < 1e-6 and delta_zero == 0.0
              and u2_is_h1 == 0.0 and err < 1e-6,
              f"capture vs A1 half-step {capture_is_a1:.2e}, delta(h1) max {delta_zero}, "
              f"u2-h1 max {u2_is_h1}, combine vs A1 arithmetic {err:.2e}")
    # The bug this control exists for: an earlier capture() returned the RAW block
    # output, so pass 0 had no half-step at all (max|dlogit| 4.55 against A1).
    g.require("S5_control_capture_is_not_raw", capture_not_raw > 1e-3,
              f"capture differs from the raw block output by {capture_not_raw:.3e} -- "
              "the half-step is applied, not skipped")
    with torch.no_grad():
        off.up.weight.normal_(0, 0.05)
    off.capture(h_in, h_block)
    moved = float((off._u2 - off._h1).abs().max())
    g.require("S5_control_branch_is_wired", moved > 0.0,
              f"a non-zero delta moved the second branch input by {moved:.3e} -- "
              "the branch is connected, not stubbed")

    # ---- S6: A5 state rules --------------------------------------------------
    st = PersistentState(hidden, delta_rank=4)
    h = torch.randn(1, 8, hidden, requires_grad=True)
    doc = torch.zeros(1, 8, dtype=torch.uint8)
    doc[0, 4] = 1  # a document starts at position 4
    prev = st.shift_prev(h, doc)
    zero_at_doc = float(prev[0, 4].abs().max())
    nonzero_elsewhere = float(prev[0, 3].abs().max())
    prev_nodoc = st.shift_prev(h, None)
    carries_without_mask = float(prev_nodoc[0, 4].abs().max())
    g.require("S6_a5_doc_reset", zero_at_doc == 0.0 and nonzero_elsewhere > 0.0
              and carries_without_mask > 0.0,
              f"state at doc start {zero_at_doc}, one position earlier {nonzero_elsewhere:.3e}, "
              f"same position without the mask {carries_without_mask:.3e}")

    # gradient must not cross the 256-token window boundary
    S = A5_PERSIST_WINDOW * 2
    h2 = torch.ones(1, S, hidden, requires_grad=True)
    prev2 = st.shift_prev(h2, None)
    prev2[0, -1].sum().backward()  # last position reads position S-1
    grad_idx = [i for i in range(S) if float(h2.grad[0, i].abs().sum()) > 0]
    inside_window = all(i >= A5_PERSIST_WINDOW for i in grad_idx)
    g.require("S6_a5_truncated_bptt", inside_window and len(grad_idx) == 1,
              f"gradient from position {S - 1} reached {grad_idx} only -- cut at the "
              f"{A5_PERSIST_WINDOW}-token boundary, so BPTT depth is {A5_PERSIST_WINDOW}")

    # A5 init is A1's arithmetic
    st2 = PersistentState(hidden, delta_rank=4)
    st2.ctx = {}
    ret5 = st2.capture(h_in, h_block)
    capture5 = float((ret5 - h1).abs().max())
    capture5_raw = float((ret5 - h_block).abs().max())
    p2 = st2.pass2_input(h_in)
    init_err = float((p2 - h1).abs().max())
    out5 = st2.combine(h_in, v)
    err5 = float((out5 - (h1 + 0.5 * (v - h1))).abs().max())
    g.require("S6_a5_init_is_a1", capture5 < 1e-6 and capture5_raw > 1e-3
              and init_err < 1e-3 and err5 < 1e-6,
              f"capture vs A1 half-step {capture5:.2e} (raw block output differs by "
              f"{capture5_raw:.3e}), pass-2 input vs h1 {init_err:.2e} "
              f"(alpha={float(st2.alpha):.0e}, delta=0), combine vs A1 {err5:.2e}")

    out = {
        "schema": 1,
        "model": os.path.abspath(model_path),
        "device": "meta (shapes only, no weights, no GPU)",
        "gates": g.rows,
        "failed": g.failed,
        "arm_summary": {b.arm: {"trainable": b.n_trainable,
                                "passes": b.meta["layer_passes_per_token"],
                                "structure": b.meta.get("structure")}
                        for b in (a1, a2, a3, a4, a5)},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.json)) or ".", exist_ok=True)
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\ncheck_arms: {len(g.rows) - len(g.failed)}/{len(g.rows)} gates passed; "
          f"wrote {args.json}")
    return 0 if not g.failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
