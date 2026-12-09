#!/usr/bin/env python3
"""G0 parity harness for the LFM3 looped-block spike.

THE GATE (fixed in docs/experiments/PRE-REGISTRATION.md, not negotiable here):
    adapter off, T=1, 128 positions x 8 fixed prompts
    -> 100% top-1 agreement
    -> max |dlogit| <= 0.05
    -> KL(stock || loop) <= 1e-3

"Adapter off" is satisfied trivially in this spike: no adapter is built at all,
so the only difference between stock and the looped path at T=1 is the layer
plan.

WHAT IS BEING TESTED
--------------------
`scripts/loop_model.py` re-implements `Lfm3Model.forward` so the layer loop can
re-enter a block. At T=1 that plan is the stock 24-layer order, so a mismatch is a
bug in my transcription -- that is the point, and it is why the comparison is
against the *vendor* forward rather than a second call of my own code.

A zero result is only evidence if the instrument could have shown non-zero, so
three controls run beside the gate:

  * repeat control: stock forward twice -> must be exactly 0 (same code path).
  * sensitivity control: block residual scaled by 0.5 -> metrics MUST move.
  * bf16 kernel noise floor: stock under sdpa vs under eager -- the scale at
    which bf16 kernels alone move logits, i.e. what the 0.05 tolerance means.

THE VENDOR DECODE BUG, AND WHY IT IS MEASURED HERE
--------------------------------------------------
Stock decode under this transformers version raises
`RuntimeError: size of tensor a (8) must match b (7)` inside the checkpoint's own
`Lfm3ShortConv.slow_forward`, with no loop code involved (see
`scripts/compat.py`). The harness therefore runs stock decode *before* patching
and records the raise, then patches, then proves patched stock decode agrees with
stock prefill. Only after that agreement is established can any decode-based
conv number be trusted.

CONV VARIANTS
-------------
Scored on prefill-vs-decode agreement: full prefill of N tokens must agree with
prefill of c tokens plus one decode step. Stock has this property and a looped
model must keep it. A variant that raises is reported as raising -- a variant
that cannot run is a result, not an omission.

USAGE
    g0_parity.py --model .artifacts/bf16 --out .artifacts/g0.json [--smoke]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from compat import apply_conv_state_return_fix, conv_state_fix_applied
from loop_model import (
    BLOCK_END,
    BLOCK_START,
    PlanEntry,
    clone_block,
    forward_looped,
    looped_plan,
    stock_plan,
)

N_POSITIONS = 128

# ---------------------------------------------------------------------------
# the gate, as fixed in docs/experiments/PRE-REGISTRATION.md
# ---------------------------------------------------------------------------
#
# These thresholds apply to the G0 PARITY metric only. They deliberately do NOT apply to
# the controls: the sensitivity control (residual scaled by 0.5) is SUPPOSED to move the
# metrics, and the bf16 kernel floor is the scale at which the kernels alone move them.
# A gate that scored its own controls as failures would be red on a healthy run.
G0_GATE = {
    "top1_agreement": 1.0,     # must equal 1.0: all 1024 positions agree on the argmax
    "max_abs_dlogit": 0.05,    # must be <=
    "kl_stock_loop_max": 1e-3, # must be <=; the max is the stricter of the two recorded KLs
}


def evaluate_g0(res: dict):
    """Judge a completed result against the pre-registered G0 thresholds.

    Reads the numbers the run already prints; returns (ok, failures) where each failure
    names the metric, its value and the threshold. Missing metrics are failures, not
    passes: a gate that cannot read its subject has not measured it.
    """
    block = res.get("G0_T1_parity")
    if not isinstance(block, dict):
        return False, ["G0_T1_parity missing from the result: there is no parity metric to judge"]
    if block.get("error"):
        return False, ["G0_T1_parity raised: %s" % block["error"]]
    failures = []
    for key, tol in G0_GATE.items():
        if key not in block:
            failures.append("%s missing from G0_T1_parity" % key)
            continue
        try:
            value = float(block[key])
        except (TypeError, ValueError):
            failures.append("%s is not numeric: %r" % (key, block[key]))
            continue
        if key == "top1_agreement":
            if value != tol:
                failures.append("top1_agreement = %r, must equal %r" % (value, tol))
        elif value > tol:
            failures.append("%s = %r, must be <= %r" % (key, value, tol))
    return (not failures), failures


def report_gate(ok: bool, failures: list) -> None:
    """Verdict goes to stderr so the JSON on stdout stays byte-identical."""
    if ok:
        print("[G0 GATE] PASS: top1=1.0, max|dlogit| <= 0.05, KL <= 1e-3", file=sys.stderr)
        return
    for f in failures:
        print("[G0 GATE] FAIL: " + f, file=sys.stderr)


# ---------------------------------------------------------------------------
# environment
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
    parts = [p.strip() for p in out.split(",")]
    return {
        "raw": out,
        "mem_free_mib": parts[0] if len(parts) > 0 else None,
        "mem_used_mib": parts[1] if len(parts) > 1 else None,
        "clock_sm": parts[2] if len(parts) > 2 else None,
        "clock_max": parts[3] if len(parts) > 3 else None,
        "power_w": parts[4] if len(parts) > 4 else None,
        "temp_c": parts[5] if len(parts) > 5 else None,
    }


def require_idle_gpu(min_free_mib: int = 4300) -> dict:
    st = card_state()
    free = int(str(st["mem_free_mib"]).split()[0])
    used = int(str(st["mem_used_mib"]).split()[0])
    if used > 700:
        raise SystemExit(f"GPU already busy ({used} MiB used); refusing to load a second model")
    if free < min_free_mib:
        raise SystemExit(f"only {free} MiB free, need >= {min_free_mib}; refusing to load")
    return st


def load_model(path: str, attn: str):
    """Load on CPU then move to the GPU.

    `device_map=` is deliberately unused: it needs `accelerate`, which this venv
    does not have, and the whole 3.46 GB fits in one move.
    """
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, trust_remote_code=True, attn_implementation=attn
    ).eval()
    return model.to("cuda:0")


# ---------------------------------------------------------------------------
# the 8 fixed prompts (frozen; digest of the token ids is recorded)
# ---------------------------------------------------------------------------

PROMPTS = [
    "The harbour at Stornoway empties twice a day, and the fishing boats that "
    "work out of it have learned to plan their runs around the tide rather than "
    "the clock. A skipper leaving on the ebb will ride the current out past the "
    "point, set his gear in the deeper water beyond, and come home on the flood "
    "with a hold full of haddock and a following sea. The economics of this are "
    "brutal and simple: fuel burned against a running tide is fuel not spent on "
    "distance covered, so the tide table is a budget document as much as a "
    "nautical one. Skippers talk about this in terms of weather windows rather "
    "than hours, and a young hand who has not yet learned to read the ground "
    "swell will find the old men watching the water rather than the forecast, "
    "because the forecast describes the wind and the water describes what the "
    "wind has already done to it.",
    "Consider a function that walks a binary tree and returns the sum of its "
    "leaves. Written recursively it is four lines and reads like the definition "
    "it implements. Written iteratively it needs an explicit stack, a loop, and a "
    "way to distinguish a node that has been visited from one that has not, and "
    "the result is longer, faster, and far harder to convince yourself is correct. "
    "Most of the engineering literature on this trade-off is really about which "
    "kind of mistake you would rather make: a stack overflow you can see, or an "
    "invariant you cannot. The same argument appears wherever a definition is "
    "easier to state than its implementation, and the practical consequence is "
    "that recursive code is usually right first and slow later, while iterative "
    "code is usually fast first and wrong later, and those two failure modes are "
    "diagnosed by entirely different people.",
    "In the winter of 1887 the northern plains lost most of their cattle to a "
    "series of blizzards that arrived early and stayed late. The ranchers who "
    "survived had, almost without exception, put up hay in the summer instead of "
    "gambling on an open winter, and the ones who did not spent the following "
    "decade rebuilding herds from stock they had to buy at panic prices. The "
    "lesson was not that weather is unpredictable. It was that the cost of "
    "preparation is bounded and known, while the cost of being unprepared is "
    "neither, and the difference compounds. Ranchers who had moved to the "
    "territory from the east often assumed the winters they remembered, and the "
    "ones who had been there longest were the ones who laid in the most hay, "
    "which is a pattern that repeats wherever the historical record is short and "
    "the consequences of being wrong are not.",
    "A memory allocator has to answer three questions quickly: where is there "
    "room, how much room is there, and who owns it. Simple bump allocation "
    "answers the first two in constant time and the third not at all. A "
    "free-list allocator answers all three but pays for it in fragmentation, "
    "because the gaps it leaves behind are sized by history rather than by need. "
    "Modern allocators spend most of their complexity on making the gaps "
    "reusable, which is why the fastest path through malloc is the one that was "
    "tuned against a real workload. Alignment rules make this worse, because a "
    "block that is large enough in bytes may still be unusable if it does not "
    "begin at the right address, and the allocators that handle this well do so "
    "by keeping several free lists for different size classes rather than one "
    "list sorted by address.",
    "The recipe calls for the onions to be cooked until they are translucent, "
    "which is a description of an appearance rather than an instruction about "
    "heat or time, and this is the single most common place where an otherwise "
    "careful cook goes wrong. Translucent means the fibres have softened enough "
    "that light passes through them, which happens somewhere between six and "
    "twenty minutes depending on the pan, the fat, and how crowded the onions "
    "are. Watching the pan is the only reliable method, and it cannot be "
    "replaced by a timer. Professional kitchens solve it by preparing the "
    "onions in advance and cooking them in batches, so that the person watching "
    "the pan is not also the person chopping, and the same division of labour is "
    "what separates a recipe that scales from one that only works for a single "
    "dish at a time.",
    "When the survey team reached the ridge they found the markers from the "
    "previous expedition still standing, though two of them had been pushed "
    "several metres downhill by frost heave. Reoccupying a station whose mark has "
    "moved is worse than occupying a new one, because the old coordinates carry an "
    "authority the new ones have not yet earned, and a network built on displaced "
    "points will close on itself in a way that looks like success. They reset the "
    "two markers, recorded the displacement, and started the traverse again. "
    "The traverse closed within the tolerance they had set, which was not the "
    "same as being right, and the report they filed distinguished between the "
    "two: closure measures internal consistency, while accuracy requires an "
    "independent check against a known point, and the two are routinely "
    "confused by readers who consult the summary rather than the method.",
    "A compiler front end does not need to understand the program it is reading. "
    "It needs to know the shape of every construct it might encounter, the "
    "precedence that binds them, and the error message to emit when the shape is "
    "wrong. Understanding, in the sense of knowing what the program does, is a "
    "property of the optimiser and the person reading the output, and the "
    "separation is what allows a single parser to serve a language whose "
    "semantics change every few years while its grammar does not. This is why a "
    "grammar that is easy to parse is worth more than one that is elegant, and "
    "why language designers who care about tooling will bend the syntax before "
    "they bend the parser, because the parser is written once and the tools that "
    "depend on it are written for as long as the language survives.",
    "The lighthouse was automated in 1988 and the keeper's cottage has been let "
    "to holidaymakers ever since, which means that for most of the year the only "
    "light on the point comes from the windows of a building whose original "
    "purpose was to warn ships away from it. The fog signal still runs, though it "
    "is now triggered by a sensor rather than a hand, and on still nights it can "
    "be heard inland for several miles, a low moan that the villagers have long "
    "since stopped noticing and that visitors find deeply unsettling. The "
    "automation was not popular with the keepers, who had spent their working "
    "lives on the point and who understood the light in a way the sensor does "
    "not: they knew which nights the fog would come in low and which would lift "
    "by dawn, and the men who installed the equipment wrote in the log that the "
    "machine would learn none of it.",
]


def build_inputs(tok, n_positions: int, limit: int | None = None):
    prompts = PROMPTS[:limit] if limit else PROMPTS
    rows = []
    for i, p in enumerate(prompts):
        ids = tok(p, return_tensors="pt", add_special_tokens=True).input_ids
        if ids.shape[1] < n_positions:
            raise SystemExit(
                f"prompt {i} tokenizes to {ids.shape[1]} < {n_positions}; the eval set "
                "must supply the full position count, not be padded"
            )
        rows.append(ids[:, :n_positions])
    return rows


# ---------------------------------------------------------------------------
# metrics, accumulated per prompt so one 128x128000 tensor is live at a time
# ---------------------------------------------------------------------------


def new_acc() -> dict:
    return {"positions": 0, "top1_hits": 0, "max_abs": 0.0, "kl_sum": 0.0, "kl_max": 0.0}


def acc_add(acc: dict, a: torch.Tensor, b: torch.Tensor) -> dict:
    a = a.float()
    b = b.float()
    acc["top1_hits"] += int((a.argmax(-1) == b.argmax(-1)).sum())
    acc["positions"] += a.shape[0] * a.shape[1]
    acc["max_abs"] = max(acc["max_abs"], (a - b).abs().max().item())
    logp = torch.log_softmax(a, dim=-1)
    logq = torch.log_softmax(b, dim=-1)
    kl = (logp.exp() * (logp - logq)).sum(-1)
    acc["kl_sum"] += kl.sum().item()
    acc["kl_max"] = max(acc["kl_max"], kl.max().item())
    return acc


def acc_final(acc: dict) -> dict:
    n = max(1, acc["positions"])
    return {
        "top1_agreement": acc["top1_hits"] / n,
        "max_abs_dlogit": acc["max_abs"],
        "kl_stock_loop_mean": acc["kl_sum"] / n,
        "kl_stock_loop_max": acc["kl_max"],
        "positions": acc["positions"],
    }


def compare(a: torch.Tensor, b: torch.Tensor) -> dict:
    return acc_final(acc_add(new_acc(), a, b))


# ---------------------------------------------------------------------------
# phases
# ---------------------------------------------------------------------------


def gate_parity(model, rows) -> dict:
    """G0 at T=1, plus repeat and sensitivity controls.

    `cloned_t1` is a second, independent parity run: build the T=1 plan with the
    block already CLONED and re-indexed (the machinery T=2 depends on), then demand
    it still match stock. With `use_cache=False` a clone's different `layer_idx` is
    never read, so an exact 0 here proves `clone_block` copies weights faithfully
    rather than silently re-wiring a module.
    """
    plan_t1 = looped_plan(model, T=1, conv_mode="per_pass")
    plan_ctrl = looped_plan(model, T=1, conv_mode="per_pass", residual_alpha=0.5)

    # clone the block into pass 0 so the clone path is exercised at T=1.
    # NOTE: slice the STOCK plan (bare module list), not the T=1 plan -- in the
    # latter index BLOCK_START holds a PlanEntry, not a decoder layer.
    base = stock_plan(model)
    pre, mid, post = base[:BLOCK_START], base[BLOCK_START : BLOCK_END + 1], base[BLOCK_END + 1 :]
    plan_cloned_t1 = (
        list(pre) + [PlanEntry(clone_block(list(mid), len(base)), 0, 1.0)] + list(post)
    )

    g0, repeat, ctrl, cl = new_acc(), new_acc(), new_acc(), new_acc()
    for i, ids in enumerate(rows):
        with torch.no_grad():
            stock = model(input_ids=ids, use_cache=False).logits
            stock2 = model(input_ids=ids, use_cache=False).logits
            loop_t1, _ = forward_looped(model, ids, plan_t1, use_cache=False)
            c, _ = forward_looped(model, ids, plan_ctrl, use_cache=False)
            cl_out, _ = forward_looped(model, ids, plan_cloned_t1, use_cache=False)
        acc_add(g0, stock, loop_t1)
        acc_add(ctrl, stock, c)
        acc_add(cl, stock, cl_out)
        if i == 0:
            acc_add(repeat, stock, stock2)
        del stock, stock2, loop_t1, c, cl_out
    return {
        "G0_T1_parity": acc_final(g0),
        "control_T1_cloned_block": acc_final(cl),
        "control_repeat_same_path_prompt0": acc_final(repeat),
        "control_sensitivity_alpha0.5": acc_final(ctrl),
    }


def t2_divergence(model, rows) -> dict:
    """Not a gate: recorded so the loop's effect is visible next to its parity."""
    plan_t2 = looped_plan(model, T=2, conv_mode="per_pass")
    plan_t2_half = looped_plan(model, T=2, conv_mode="per_pass", residual_alpha=0.5)
    out, half = new_acc(), new_acc()
    for ids in rows:
        with torch.no_grad():
            stock = model(input_ids=ids, use_cache=False).logits
            l2, _ = forward_looped(model, ids, plan_t2, use_cache=False)
            l2h, _ = forward_looped(model, ids, plan_t2_half, use_cache=False)
        acc_add(out, stock, l2)
        acc_add(half, stock, l2h)
        del stock, l2, l2h
    return {
        "T2_per_pass_alpha1.0_vs_stock": acc_final(out),
        "T2_per_pass_alpha0.5_vs_stock": acc_final(half),
    }


def vendor_decode_control(model, ids) -> dict:
    """Prove the vendor bug exists, then prove the patch suffices."""
    rec = {"patched": conv_state_fix_applied()}
    cut = ids.shape[1] // 2
    cp = torch.arange(cut, device=ids.device)

    rec["pretend_unpatched"] = _try_decode(model, ids, cut, cp)

    apply_conv_state_return_fix()
    rec["patched"] = conv_state_fix_applied()
    rec["after_patch_stock_decode"] = _try_decode(model, ids, cut, cp)
    return rec


def _try_decode(model, ids, cut, cp) -> dict:
    try:
        with torch.no_grad():
            out = model(input_ids=ids[:, :cut], use_cache=True, cache_position=cp)
            step = model(
                input_ids=ids[:, cut : cut + 1],
                past_key_values=out.past_key_values,
                use_cache=True,
                cache_position=torch.tensor([cut], device=ids.device),
            ).logits
            full = model(input_ids=ids, use_cache=False).logits
        return {
            "ok": True,
            "max_abs_dlogit_vs_prefill": (full[:, cut].float() - step[:, -1].float())
            .abs()
            .max()
            .item(),
            "top1_match_vs_prefill": bool(
                (full[:, cut].argmax(-1) == step[:, -1].argmax(-1)).all()
            ),
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def conv_consistency(model, rows) -> dict:
    """Prefill-vs-decode agreement per variant (requires the patch)."""
    variants = {
        "stock": lambda m: stock_plan(m),
        "T2_per_pass": lambda m: looped_plan(m, T=2, conv_mode="per_pass"),
        "T2_per_pass_half_step": lambda m: looped_plan(
            m, T=2, conv_mode="per_pass", residual_alpha=0.5
        ),
        "T2_shared": lambda m: looped_plan(m, T=2, conv_mode="shared"),
        "T2_exclude_conv": lambda m: looped_plan(m, T=2, conv_mode="exclude"),
    }
    out = {}
    for name, make in variants.items():
        rec = {"per_prompt": [], "error": None}
        try:
            plan = make(model)
            for ids in rows:
                n = ids.shape[1]
                for c in (n // 2, (3 * n) // 4, n - 1):
                    with torch.no_grad():
                        full, _ = forward_looped(model, ids, plan, use_cache=False)
                        _, cache = forward_looped(
                            model,
                            ids[:, :c],
                            plan,
                            use_cache=True,
                            cache_position=torch.arange(c, device=ids.device),
                        )
                        step, _ = forward_looped(
                            model,
                            ids[:, c : c + 1],
                            plan,
                            past_key_values=cache,
                            use_cache=True,
                            cache_position=torch.tensor([c], device=ids.device),
                        )
                    m = compare(full[:, c : c + 1], step)
                    rec["per_prompt"].append({"cutoff": c, **m})
                    del full, step, cache
            rec["max_abs_dlogit"] = max(p["max_abs_dlogit"] for p in rec["per_prompt"])
            rec["min_top1_agreement"] = min(p["top1_agreement"] for p in rec["per_prompt"])
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["traceback"] = traceback.format_exc()[-1200:]
        out[name] = rec
    return out


def cache_write_consistency(model, rows) -> dict:
    """prefill WITHOUT cache vs prefill WITH cache: writing state must not change
    the forward pass.

    This isolates two mechanisms that a decode-only measurement confounds:
      (a) the cache WRITE path perturbing prefill, and
      (b) decode advancing the rolling window twice.
    Stock and the per-pass variants only ever write (a no-op for output); a shared
    conv module takes the layer's decode branch on the second pass of a
    multi-token prefill, which is (a) and is a defect in its own right.
    """
    variants = {
        "stock": lambda m: stock_plan(m),
        "T2_per_pass": lambda m: looped_plan(m, T=2, conv_mode="per_pass"),
        "T2_per_pass_half_step": lambda m: looped_plan(
            m, T=2, conv_mode="per_pass", residual_alpha=0.5
        ),
        "T2_shared": lambda m: looped_plan(m, T=2, conv_mode="shared"),
        "T2_exclude_conv": lambda m: looped_plan(m, T=2, conv_mode="exclude"),
    }
    out = {}
    for name, make in variants.items():
        acc = new_acc()
        rec: dict = {"error": None}
        try:
            plan = make(model)
            for ids in rows:
                with torch.no_grad():
                    no_cache, _ = forward_looped(model, ids, plan, use_cache=False)
                    with_cache, _ = forward_looped(
                        model,
                        ids,
                        plan,
                        use_cache=True,
                        cache_position=torch.arange(ids.shape[1], device=ids.device),
                    )
                acc_add(acc, no_cache, with_cache)
                del no_cache, with_cache
            rec.update(acc_final(acc))
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {exc}"
        out[name] = rec
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=".artifacts/bf16")
    ap.add_argument("--out", default=".artifacts/g0.json")
    ap.add_argument("--smoke", action="store_true", help="1 prompt, 16 positions")
    ap.add_argument("--skip-eager", action="store_true")
    ap.add_argument(
        "--recheck-json",
        default=None,
        help="judge the gate on a saved result and exit 0/1; loads no model and writes nothing",
    )
    args = ap.parse_args()

    if args.recheck_json:
        with open(args.recheck_json) as f:
            saved = json.load(f)
        ok, failures = evaluate_g0(saved)
        report_gate(ok, failures)
        block = saved.get("G0_T1_parity") or {}
        print(
            "[G0 GATE] read from %s: top1=%r max|dlogit|=%r kl_max=%r"
            % (
                args.recheck_json,
                block.get("top1_agreement"),
                block.get("max_abs_dlogit"),
                block.get("kl_stock_loop_max"),
            ),
            file=sys.stderr,
        )
        return 0 if ok else 1

    res: dict = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    n_positions = 16 if args.smoke else N_POSITIONS
    limit = 1 if args.smoke else None
    res["card_before_load"] = require_idle_gpu()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    rows = build_inputs(tok, n_positions, limit)
    all_ids = torch.cat(rows, dim=0)
    res["eval_set"] = {
        "prompts": len(rows),
        "positions": n_positions,
        "block": [BLOCK_START, BLOCK_END],
        "token_ids_sha256": hashlib.sha256(all_ids.numpy().tobytes()).hexdigest(),
        "smoke": args.smoke,
    }
    rows = [r.to("cuda:0") for r in rows]

    t0 = time.time()
    model = load_model(args.model, "sdpa")
    res["load_seconds"] = round(time.time() - t0, 1)
    res["card_after_load"] = card_state()

    # An abort must still leave an artifact. Measured 2026-12-07: g0_parity raised inside
    # RoPE's triton kernel (missing Python.h) BEFORE reaching its write, so g0.json was
    # absent and the caller's assertion reported FileNotFoundError - which reads as 'a
    # producer step did not run' and sends the reader after the wrong thing. Write what we
    # have, with the exception, then re-raise so the exit code is unchanged.
    try:
        res.update(gate_parity(model, rows))
        res["card_after_gate"] = card_state()
        res.update(t2_divergence(model, rows))
        res["card_after_t2"] = card_state()

        res["vendor_decode_control"] = vendor_decode_control(model, rows[0])
        res["cache_write_consistency"] = cache_write_consistency(model, rows)
        res["conv_consistency"] = conv_consistency(model, rows)
        res["card_after_conv"] = card_state()

        if not args.skip_eager and not args.smoke:
            with torch.no_grad():
                stock_sdpa = [model(input_ids=ids, use_cache=False).logits.to(torch.bfloat16).cpu() for ids in rows]
            del model
            torch.cuda.empty_cache()
            try:
                model_e = load_model(args.model, "eager")
                res["card_after_eager_load"] = card_state()
                acc = new_acc()
                for ids, s in zip(rows, stock_sdpa):
                    with torch.no_grad():
                        e = model_e(input_ids=ids, use_cache=False).logits
                    acc_add(acc, s.to("cuda:0"), e)
                    del e
                res["control_bf16_kernel_noise_sdpa_vs_eager"] = acc_final(acc)
                del model_e
                torch.cuda.empty_cache()
            except Exception as exc:  # noqa: BLE001
                res["control_bf16_kernel_noise_sdpa_vs_eager"] = {
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()[-1200:],
                }

        res["card_after_run"] = card_state()
        res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    except Exception as exc:
        res["error"] = "%s: %s" % (type(exc).__name__, exc)
        res["traceback"] = traceback.format_exc()[-4000:]
        res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
        print(json.dumps({"error": res["error"], "out": args.out}), file=sys.stderr)
        raise


    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))

    ok, failures = evaluate_g0(res)
    report_gate(ok, failures)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
