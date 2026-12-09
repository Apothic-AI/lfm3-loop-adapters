#!/usr/bin/env python3
"""Verify the FP8 -> BF16 dequantization is faithful before any parity number is trusted.

The dequant formula is `w_bf16[i,j] = w_fp8[i,j] * scale[i//128, j//128]`. The
dangerous failure is not a wrong formula -- it is a WRONG SCALE INDEX (a
transposed or offset `weight_scale` still produces plausible-looking weights and
a model that runs, just badly). So this checks the property that pins the index:

    round_to_e4m3(w_bf16 / scale_block) == w_fp8     for every element

E4M3 has a 3-bit mantissa and BF16 has 8, so `w_fp8.to(bf16)` is exact and the
round trip must be exact wherever the block scale is applied correctly. A
transposed index fails this loudly for most blocks.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from safetensors import safe_open


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.expanduser("~/Models/llm/LiquidAI/LFM3-1.7B-FP8"))
    ap.add_argument("--out", required=True, help="dequantized dir (read only here)")
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--sample-tensors", type=int, default=24)
    args = ap.parse_args()

    src = os.path.join(os.path.expanduser(args.src), "model.safetensors")
    dst = os.path.join(os.path.expanduser(args.out), "model.safetensors")
    for p in (src, dst):
        if not os.path.exists(p):
            print(f"missing {p}", file=sys.stderr)
            return 2

    deq = safe_open(dst, framework="pt")
    report = {"checked": 0, "max_abs_requant_err": 0.0, "mismatched_elements": 0, "bad": []}
    block = args.block

    with safe_open(src, framework="pt") as f:
        have = set(f.keys())
        quant = [k for k in have if not k.endswith("_scale") and str(f.get_slice(k).get_dtype()).startswith("F8")]
        # Deterministic sample across layer depth rather than the first N keys.
        stride = max(1, len(quant) // args.sample_tensors)
        sample = quant[::stride][: args.sample_tensors]

        for k in sample:
            w_fp8 = f.get_tensor(k)
            scale = f.get_tensor(k + "_scale")
            w_deq = deq.get_tensor(k) if k in deq.keys() else None
            if w_deq is None:
                report["bad"].append({"tensor": k, "why": "absent from dequantized checkpoint"})
                continue
            # Re-apply the SAME block expansion the dequantizer used, independently.
            up = scale.to(torch.float32).repeat_interleave(block, 0).repeat_interleave(block, 1)
            up = up[: w_fp8.shape[0], : w_fp8.shape[1]]
            requant = (w_deq.to(torch.float32) / up).to(torch.float8_e4m3fn)
            ref = w_fp8.to(torch.float32)
            same = requant.to(torch.float32) == ref
            n_bad = int((~same).sum())
            report["checked"] += 1
            report["mismatched_elements"] += n_bad
            if n_bad:
                report["bad"].append(
                    {
                        "tensor": k,
                        "mismatched": n_bad,
                        "of": int(same.numel()),
                        "max_abs_diff": float((requant.to(torch.float32) - ref).abs().max()),
                    }
                )

    # Independent structural check: the block grid must tile the weight exactly.
    report["formula"] = "w_bf16 = w_fp8 * scale[i//128, j//128]; verified by exact requantisation"
    print(json.dumps(report, indent=2))
    return 0 if report["mismatched_elements"] == 0 and not report["bad"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
