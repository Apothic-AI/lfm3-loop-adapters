#!/usr/bin/env python3
"""Dequantize the local FP8 block-quantized LFM3-1.7B checkpoint to a plain BF16
`transformers` checkpoint.

WHY THIS EXISTS
---------------
The only PyTorch-format LFM3-1.7B checkpoint on this machine is
`~/Models/llm/LiquidAI/LFM3-1.7B-FP8` (compressed-tensors, block FP8, 128x128
blocks, BF16 scales). The BF16 weights ship only as llama.cpp GGUF, which
`transformers` cannot load. So the parity baseline for the G0 spike is a
**dequantized FP8 base**, not the vendor BF16 release. That is a valid baseline
provided the reader knows it -- see docs/experiments/spike-G0.md.

Dequant math (symmetric, no zero point):
    w_bf16[i, j] = w_fp8[i, j] * scale[i // 128, j // 128]

Non-quantized tensors (conv, embeddings, norms, gates) are BF16 already and are
copied unchanged. The `weight_scale` side tensors are dropped because the
dequantized checkpoint has no quantization config.

Reads only from the external volume; writes only under the given --out path,
which must be on the local disk (the external volume has ~14 GB free and is
declared off-limits for writes).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


DEQ_DTYPES = {"F8_E4M3", "F8_E5M2"}
COPY_SUFFIXES = (
    "config.json",
    "configuration_lfm3.py",
    "modeling_lfm3.py",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
)


def dequant_block_fp8(w: torch.Tensor, scale: torch.Tensor, block: int = 128) -> torch.Tensor:
    """Expand a block-quantized 2-D FP8 weight to BF16."""
    if w.dim() != 2:
        raise ValueError(f"expected 2-D weight, got shape {tuple(w.shape)}")
    out, inp = w.shape
    need_out = (out + block - 1) // block
    need_inp = (inp + block - 1) // block
    if tuple(scale.shape) != (need_out, need_inp):
        raise ValueError(
            f"scale shape {tuple(scale.shape)} does not match weight {tuple(w.shape)} "
            f"for {block}x{block} blocks (expected {(need_out, need_inp)})"
        )
    up = scale.to(torch.bfloat16).repeat_interleave(block, dim=0).repeat_interleave(block, dim=1)
    up = up[:out, :inp]
    return w.to(torch.bfloat16) * up


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.expanduser("~/Models/llm/LiquidAI/LFM3-1.7B-FP8"))
    ap.add_argument("--out", required=True, help="destination dir (local disk only)")
    ap.add_argument("--block", type=int, default=128)
    args = ap.parse_args()

    src = Path(args.src).resolve()
    out = Path(args.out).resolve()
    if str(out).startswith(os.path.expanduser("~/Models")):
        print("refusing to write into the external weights volume", file=sys.stderr)
        return 2
    weights = src / "model.safetensors"
    if not weights.exists():
        print(f"missing {weights}", file=sys.stderr)
        return 2

    out.mkdir(parents=True, exist_ok=True)
    for name in COPY_SUFFIXES:
        s = src / name
        if s.exists():
            shutil.copy2(s, out / name)

    cfg = json.loads((src / "config.json").read_text())
    had_quant = "quantization_config" in cfg
    cfg.pop("quantization_config", None)
    cfg["dtype"] = "bfloat16"
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    # transformers resolves custom code from auto_map against files in the dir,
    # so the two modelling files copied above are enough.
    tensors: dict[str, torch.Tensor] = {}
    n_deq = n_copy = 0
    with safe_open(str(weights), framework="pt") as f:
        keys = list(f.keys())
        have = set(keys)
        for k in keys:
            if k.endswith(".weight_scale"):
                continue  # side tensor, consumed below
            sl = f.get_slice(k)
            dtype = str(sl.get_dtype())
            if dtype in DEQ_DTYPES:
                sk = k + "_scale"
                if sk not in have:
                    raise KeyError(f"{k} is {dtype} but has no {sk}")
                t = dequant_block_fp8(f.get_tensor(k), f.get_tensor(sk), args.block)
                n_deq += 1
            else:
                t = f.get_tensor(k)
                n_copy += 1
            tensors[k] = t.contiguous()

    if "lm_head.weight" not in tensors:
        # tie_word_embeddings: transformers re-ties at load; nothing to do.
        pass

    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})

    meta = {
        "source_checkpoint": str(src / "model.safetensors"),
        "source_sha256": os.environ.get("SOURCE_SHA256", "UNRECORDED"),
        "dequant": {
            "scheme": "compressed-tensors float-quantized, block FP8 (E4M3), symmetric",
            "block": [args.block, args.block],
            "formula": "w_bf16[i,j] = w_fp8[i,j] * scale[i//128, j//128]",
            "tensors_dequantized": n_deq,
            "tensors_copied_bf16": n_copy,
            "source_had_quantization_config": had_quant,
        },
        "output_bytes": os.path.getsize(out / "model.safetensors"),
    }
    (out / "dequant_manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
