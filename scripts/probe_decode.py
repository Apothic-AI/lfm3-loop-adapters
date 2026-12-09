#!/usr/bin/env python3
"""Probe: is the checkpoint's pure-torch decode path broken under transformers 5.19?

`Lfm3ShortConv.slow_forward` decode branch does

    conv_state = past_key_values.update_conv_state(conv_in, self.layer_idx)
    conv_out = torch.sum(conv_state * self.conv.weight[:, 0, :], dim=-1)

so it expects `update_conv_state` to return a L_cache-wide window. transformers
5.19's `LinearAttentionLayer.update_conv_state` returns
`full_conv_states = cat([cached_window, conv_in])`, i.e. L_cache+1 wide for a
single decode token. The multiplication is then 8 vs 7 and raises.

If that is so, the failure is in the VENDOR path and appears with no loop code
involved at all -- which this probe establishes by running the stock forward
with a cache and no monkey business. It then checks that truncating the return
to `conv_kernel_size` makes stock decode work AND agree with stock prefill,
which is what licenses using the same cache for the conv-variant experiment.

Also checks whether DynamicCache(config=shim) honours a rewritten
`layer_types` list, which the looped plans depend on.
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import DynamicCache, LinearAttentionCacheLayerMixin

    model = (
        AutoModelForCausalLM.from_pretrained(
            ".artifacts/bf16", dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa"
        )
        .eval()
        .to("cuda:0")
    )
    tok = AutoTokenizer.from_pretrained(".artifacts/bf16", trust_remote_code=True)
    ids = tok(
        "The harbour at Stornoway empties twice a day, and the fishing boats that work out of it "
        "have learned to plan their runs around the tide rather than the clock.",
        return_tensors="pt",
    ).input_ids.to("cuda:0")[:, :32]
    n = ids.shape[1]
    print(f"tokens={n}")

    # 1) vendor stock prefill, no cache -> the reference
    with torch.no_grad():
        ref = model(input_ids=ids, use_cache=False).logits
    print(f"prefill ok, logits {tuple(ref.shape)} tail-norm={ref[:, -1].norm().item():.3f}")

    # 2) vendor stock decode WITHOUT any patch
    cut = n // 2
    try:
        with torch.no_grad():
            _, cache = model(
                input_ids=ids[:, :cut],
                use_cache=True,
                cache_position=torch.arange(cut, device=ids.device),
            )
            step, _ = model(
                input_ids=ids[:, cut : cut + 1],
                past_key_values=cache,
                use_cache=True,
                cache_position=torch.tensor([cut], device=ids.device),
            )
        d = (step[:, -1].float() - ref[:, cut].float()).abs().max().item()
        print(f"UNPATCHED vendor decode: NO ERROR, max|dlogit| vs prefill = {d:.5f}")
    except Exception as exc:  # noqa: BLE001
        print(f"UNPATCHED vendor decode RAISES: {type(exc).__name__}: {exc}")

    # 3) patch: return the truncated window the vendor code actually wants
    orig = LinearAttentionCacheLayerMixin.update_conv_state

    def truncated(self, conv_states, state_idx=0, conv_kernel_size=None, **kw):
        full = orig(self, conv_states, state_idx, conv_kernel_size, **kw)
        k = self.conv_kernel_size.get(state_idx)
        if k is not None and full.shape[-1] > k:
            return full[..., -k:]
        return full

    LinearAttentionCacheLayerMixin.update_conv_state = truncated
    torch.cuda.empty_cache()

    try:
        with torch.no_grad():
            _, cache = model(
                input_ids=ids[:, :cut],
                use_cache=True,
                cache_position=torch.arange(cut, device=ids.device),
            )
            step, _ = model(
                input_ids=ids[:, cut : cut + 1],
                past_key_values=cache,
                use_cache=True,
                cache_position=torch.tensor([cut], device=ids.device),
            )
        d = (step[:, -1].float() - ref[:, cut].float()).abs().max().item()
        top1 = (step[:, -1].argmax(-1) == ref[:, cut].argmax(-1)).all().item()
        print(f"PATCHED vendor decode: max|dlogit| vs prefill = {d:.6f}  top1_match={top1}")
    except Exception as exc:  # noqa: BLE001
        print(f"PATCHED vendor decode RAISES: {type(exc).__name__}: {exc}")

    # 4) does DynamicCache honour a rewritten layer_types?
    import copy

    shim = copy.copy(model.config)
    shim.layer_types = ["conv", "sliding_attention", "full_attention", "conv"]
    shim.num_hidden_layers = 4
    try:
        c = DynamicCache(config=shim)
        kinds = [type(l).__name__ for l in c.layers]
        print(f"SHIM cache layers ({len(kinds)}): {kinds}")
    except Exception as exc:  # noqa: BLE001
        print(f"SHIM cache RAISES: {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
