#!/usr/bin/env python3
"""Reload a saved adapter into fresh modules and reproduce its own logits.

This is stage 1's round-trip control, reused as the pull-back acceptance test: the
file that arrived over rsync is only a checkpoint if fresh modules loaded from it
produce the same logits the local copy produced.

Two modes:
  --emit-ref REF   compute logits from --adapter, store digests + a sample in REF
  --ref REF        recompute and compare: full-tensor sha256 must match, and the
                   stored sample is compared numerically so a digest mismatch is
                   reported with a magnitude rather than as a bare "different".

The sample exists because a full-tensor digest is all-or-nothing evidence; the
sample says HOW wrong a mismatch is (bit noise vs a different checkpoint).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import torch  # noqa: E402

from loop_model import PlanEntry, forward_looped, looped_plan  # noqa: E402
from train_a2 import (  # noqa: E402
    EVAL_SET_SEED,
    GatedWorkspaceAdapter,
    SMOKE_DATA_SEED,
    build_smoke_sequences,
)

SAMPLE_POSITIONS = 8


def tensor_digest(t: torch.Tensor) -> str:
    a = t.detach().to(torch.float32).contiguous()
    return hashlib.sha256(a.cpu().numpy().tobytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--model", default=".artifacts/bf16")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--emit-ref", dest="emit_ref", default=None)
    ap.add_argument("--emit-ref-if-missing", action="store_true")
    ap.add_argument("--expect", action="store_true", help="fail if --ref is absent")
    ap.add_argument("--seq-len", type=int, default=384)
    ap.add_argument("--steps-for-data", type=int, default=200,
                    help="reproduce train_a2's data build so row 0 is the same batch")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.cuda.init()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    payload = torch.load(args.adapter, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    lo, hi = cfg["block"]
    rank = cfg["rank"]
    alpha_init = cfg["alpha_init"]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa"
        ).eval().to("cuda:0")
    )
    for p in model.parameters():
        p.requires_grad_(False)
    hidden = model.config.hidden_size

    data = build_smoke_sequences(tok, n_seq=args.steps_for_data + 4, seq_len=args.seq_len,
                                 seed=SMOKE_DATA_SEED)
    batch = data[0:1].to("cuda:0")

    plan = looped_plan(model, block=(lo, hi), T=cfg.get("T", 2),
                       conv_mode=cfg.get("conv_mode", "per_pass"))
    adapters = []
    for entry in plan:
        if isinstance(entry, PlanEntry):
            ad = GatedWorkspaceAdapter(hidden, rank=rank, alpha_init=alpha_init).to("cuda:0")
            entry.adapter = ad
            adapters.append(ad)
    for ad, sd in zip(adapters, payload["adapters"]):
        ad.load_state_dict(sd)

    with torch.no_grad():
        logits, _ = forward_looped(model, batch, plan, use_cache=False)

    digest = tensor_digest(logits)
    flat = logits[0].to(torch.float32)
    pos = torch.linspace(0, flat.shape[0] - 1, SAMPLE_POSITIONS).long()
    sample = flat[pos].cpu()
    top1 = logits.argmax(-1)[0].cpu().tolist()

    res = {
        "adapter": os.path.abspath(args.adapter),
        "adapter_bytes": os.path.getsize(args.adapter),
        "adapter_step": payload.get("step"),
        "model": os.path.abspath(args.model),
        "eval_seed": EVAL_SET_SEED,
        "logits_shape": list(logits.shape),
        "logits_sha256": digest,
        "sample_positions": pos.tolist(),
        "top1": top1,
    }

    emit = args.emit_ref
    if emit is None and args.emit_ref_if_missing and args.ref and not os.path.exists(args.ref):
        emit = args.ref
    if emit:
        os.makedirs(os.path.dirname(os.path.abspath(emit)), exist_ok=True)
        torch.save({"sample": sample, "meta": res}, emit.replace(".json", ".pt") if emit.endswith(".json") else emit + ".pt")
        with open(emit, "w") as f:
            json.dump(res, f, indent=2)
        print(json.dumps({**res, "emitted_ref": emit}, indent=2))
        return 0

    if not args.ref or not os.path.exists(args.ref):
        msg = {"ok": False, "why": "--ref not found and not emitted; cannot reproduce a reference"}
        print(json.dumps(msg, indent=2))
        return 2
    with open(args.ref) as f:
        ref = json.load(f)
    ref_pt = args.ref.replace(".json", ".pt") if args.ref.endswith(".json") else args.ref + ".pt"
    max_abs = None
    if os.path.exists(ref_pt):
        ref_sample = torch.load(ref_pt, map_location="cpu")["sample"].to(torch.float32)
        max_abs = float((sample.to(torch.float32) - ref_sample).abs().max())

    ok = res["logits_sha256"] == ref["logits_sha256"]
    out = {
        "ok": ok,
        "adapter": res["adapter"],
        "digest_match": ok,
        "logits_sha256": res["logits_sha256"],
        "ref_sha256": ref["logits_sha256"],
        "max_abs_dlogit_sample": max_abs,
        "adapter_step": res["adapter_step"],
        "ref_step": ref.get("adapter_step"),
        "logits_shape": res["logits_shape"],
    }
    print(json.dumps(out, indent=2))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)
    if not ok:
        print("RELOAD FAIL: pulled adapter does not reproduce the reference logits", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
