#!/usr/bin/env python3
"""Loop-a-middle-block forward for LFM3-1.7B, plus the conv-in-loop variants.

WHAT THIS IS
------------
`forward_looped` transcribes `Lfm3Model.forward` from the checkpoint's own
`modeling_lfm3.py` and replaces the single pass over `self.layers` with a layer
plan that can re-enter a block. At T=1 the plan is the stock 24-layer order, so
G0 parity is a real test of this transcription rather than a tautology: any
deviation is a bug here, not a property of the model.

WHY THE CONV QUESTION IS NOT A PREFILL QUESTION
-----------------------------------------------
`Lfm3ShortConv.slow_forward` has two branches:

  * decode (`past_key_values.has_previous_state(idx)`): reads the cached rolling
    window, `update_conv_state` rolls it left and appends `conv_in`, output is a
    dot of the window with the kernel. State advances one step per call.
  * prefill: output is `self.conv(conv_in)` -- a plain causal depthwise conv
    over the whole sequence. The *incoming* state is not read at all; a padded
    copy of `conv_in` is written for later decode.

So on a 128-position prefill, `shared` and `per_pass` conv state give
**identical** logits, and the conv-in-loop decision has no prefill signature
whatsoever. It only becomes observable token-by-token, where a second pass
advances the rolling window twice. That is why the conv experiment is run in
decode and scored on prefill-vs-decode agreement: a model must give the same
answer however it is evaluated, and stock does.

VARIANTS (conv handling only; attention is per-pass in all of them)
------------------------------------------------------------------
  per_pass : duplicated block modules, so pass 2 has its own conv state and its
             own KV slots. This is the vaultpls construction (a static
             28-layer model), and the only one that needs no new state rules.
  shared   : attention duplicated per pass, conv layers SHARED -- pass 2 calls
             the same conv module, so its window advances twice per token.
  exclude  : pass 2 runs the block's attention layers only; conv runs once.
  residual_alpha: `h = h_in + alpha * (block(h_in) - h_in)` per pass. This is a
             RESIDUAL MAGNITUDE knob (the vaultpls "half-step"), not a conv-state
             rule, and it is orthogonal to the three above -- vaultpls uses it
             together with `per_pass`, not instead of it.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

BLOCK_START = 8
BLOCK_END = 11  # inclusive -> block is layers 8,9,10,11 = sliding, conv, full, conv


# ---------------------------------------------------------------------------
# layer plan
# ---------------------------------------------------------------------------


@dataclass
class PlanEntry:
    """A group of block layers run as one loop pass.

    `adapter`, when set, is called as `adapter(h_in, h_block)` and owns the
    combination of the pass input with the pass output. It therefore REPLACES
    `residual_alpha` for that pass -- the trainable arm needs one learned gate,
    not a fixed scalar plus a separate hook that could disagree with it.
    """

    modules: list
    pass_index: int
    residual_alpha: float = 1.0
    adapter: object = None
    pre_hook: object = None


def stock_plan(model):
    return list(model.model.layers)


def clone_block(modules, base_idx: int):
    """Deep-copy block layers and give each a fresh layer_idx, so the duplicate
    writes to its own conv-state / KV slot instead of colliding with the
    original. This is faithful to the vaultpls static 28-layer construction."""
    out = []
    for j, m in enumerate(modules):
        c = copy.deepcopy(m)
        new_idx = base_idx + j
        if m.is_attention_layer:
            c.self_attn.layer_idx = new_idx
        else:
            c.conv.layer_idx = new_idx
        out.append(c)
    return out


def looped_plan(model, block=(BLOCK_START, BLOCK_END), T=2, conv_mode="per_pass", residual_alpha=1.0):
    """Build the layer plan: bare modules run stock-style, PlanEntry runs a pass."""
    lo, hi = block
    layers = list(model.model.layers)
    pre, mid, post = layers[:lo], layers[lo : hi + 1], layers[hi + 1 :]
    next_idx = len(layers)

    if conv_mode == "per_pass":
        plan = list(pre)
        plan.append(PlanEntry(list(mid), 0, residual_alpha))
        for p in range(1, T):
            dup = clone_block(mid, base_idx=next_idx)
            next_idx += len(mid)
            plan.append(PlanEntry(dup, p, residual_alpha))
        plan.extend(post)
        return plan

    if conv_mode == "shared":
        # attention re-runs on its own copies; conv re-runs on the SAME modules,
        # so the rolling window is advanced twice per token.
        plan = list(pre)
        plan.append(PlanEntry(list(mid), 0, residual_alpha))
        second = []
        for m in mid:
            if m.is_attention_layer:
                second.extend(clone_block([m], base_idx=next_idx))
                next_idx += 1
            else:
                second.append(m)  # shared conv module
        plan.append(PlanEntry(second, 1, residual_alpha))
        plan.extend(post)
        return plan

    if conv_mode == "exclude":
        # pass 2 = attention layers only; conv runs once.
        plan = list(pre)
        plan.append(PlanEntry(list(mid), 0, residual_alpha))
        attn_only = []
        for m in mid:
            if m.is_attention_layer:
                attn_only.extend(clone_block([m], base_idx=next_idx))
                next_idx += 1
        plan.append(PlanEntry(attn_only, 1, residual_alpha))
        plan.extend(post)
        return plan

    raise ValueError(f"unknown conv_mode {conv_mode!r}")


def _module_layer_idx(m):
    return m.self_attn.layer_idx if m.is_attention_layer else m.conv.layer_idx


def cache_types_by_layer_idx(plan):
    """layer_types list indexed by each module's own `layer_idx`.

    The cache is addressed by `layer_idx`, NOT by position in the plan: a cloned
    block module carries the fresh index it was given (e.g. 24..27), so the type
    table must have an entry at that index or the cache hands back the wrong
    slot class. Getting this wrong is what produced
    `'LinearAttentionLayer' object has no attribute 'update'` -- an attention
    layer addressed a conv-state slot.

    Unused indices are filled with `full_attention` (a plain DynamicLayer); they
    are never read.
    """
    slots: dict = {}
    for e in plan:
        mods = e.modules if isinstance(e, PlanEntry) else [e]
        for m in mods:
            idx = _module_layer_idx(m)
            prev = slots.get(idx)
            if prev is not None and prev != m.layer_type:
                raise ValueError(
                    f"layer_idx {idx} is used by both {prev!r} and {m.layer_type!r}; "
                    "a shared slot must share one layer type"
                )
            slots[idx] = m.layer_type
    n = max(slots) + 1
    return [slots.get(i, "full_attention") for i in range(n)]


def build_cache_for(cfg, plan):
    """DynamicCache sized for the plan.

    `DynamicCache(config)` builds one cache object per `config.layer_types` entry
    and indexes it by layer_idx, so a plan that re-enters a block needs a table at
    least as long as the largest layer_idx it touches.
    """
    types = cache_types_by_layer_idx(plan)
    shim = copy.copy(cfg)
    shim.layer_types = types
    shim.num_hidden_layers = len(types)
    return DynamicCache(config=shim)


# ---------------------------------------------------------------------------
# forward
# ---------------------------------------------------------------------------


def forward_looped(
    model,
    input_ids: torch.LongTensor,
    plan,
    attention_mask: Optional[torch.Tensor] = None,
    past_key_values=None,
    use_cache: bool = False,
    cache_position: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.Tensor] = None,
    return_hidden: bool = False,
    enable_grad: bool = False,
):
    """Entry point. Gradient tracking is OFF by default and must be asked for.

    The inference callers (G0 harness) always want no_grad; the training harness
    wants autograd through the block so the adapter's gates receive gradients. A
    hard `@torch.no_grad()` decorator would make the training loss silently
    untrainable, so the guard is explicit instead.
    """
    with torch.set_grad_enabled(enable_grad):
        return _forward_looped(
            model,
            input_ids,
            plan,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_ids=position_ids,
            return_hidden=return_hidden,
        )


def _forward_looped(
    model,
    input_ids: torch.LongTensor,
    plan,
    attention_mask: Optional[torch.Tensor] = None,
    past_key_values=None,
    use_cache: bool = False,
    cache_position: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.Tensor] = None,
    return_hidden: bool = False,
):
    """Transcription of `Lfm3Model.forward` with a plan-driven layer loop.

    The checkpoint's own `lm_head` (tied to the embeddings) and final
    `embedding_norm` are reused unchanged, so parity covers the head path too.
    """
    m = model.model
    cfg = m.config

    inputs_embeds = m.embed_tokens(input_ids)

    if use_cache and past_key_values is None:
        past_key_values = build_cache_for(cfg, plan)

    if cache_position is None:
        past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
        cache_position = torch.arange(
            past_seen, past_seen + inputs_embeds.shape[1], device=inputs_embeds.device
        )
    if position_ids is None:
        position_ids = cache_position.unsqueeze(0)

    seq_idx = None
    if inputs_embeds.shape[1] > 1:
        doc_id = (position_ids == 0).cumsum(-1) - 1
        if doc_id[..., -1].max() > 0:
            seq_idx = doc_id.to(torch.int32)

    mask_kwargs = {
        "config": cfg,
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "past_key_values": past_key_values,
        "position_ids": position_ids,
    }
    types_present = {
        lt for lt in cache_types_by_layer_idx(plan) if lt in cfg._attention_layer_types
    }
    causal_masks: dict = {}
    if "full_attention" in types_present:
        causal_masks["full_attention"] = create_causal_mask(**mask_kwargs)
    if "sliding_attention" in types_present:
        causal_masks["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
    conv_mask = attention_mask if inputs_embeds.shape[1] != 1 else None

    pos_emb_by_type = {
        lt: m.rotary_emb(inputs_embeds, position_ids, layer_type=lt) for lt in m.rotary_emb.rope_type
    }

    hidden = inputs_embeds

    def run_one(layer, h):
        layer_mask = causal_masks.get(layer.layer_type) if layer.is_attention_layer else conv_mask
        return layer(
            h,
            attention_mask=layer_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            cache_position=cache_position,
            position_embeddings=pos_emb_by_type.get(layer.layer_type),
            seq_idx=seq_idx,
        )

    for entry in plan:
        if isinstance(entry, PlanEntry):
            h_in = hidden
            # A pre_hook may rewrite the PASS INPUT before the modules run (A5's
            # persistent state, A4's second-branch input). Post-processing alone cannot
            # express "the second pass reads a different input". `h_in` below is the
            # pre-hook output -- what the modules actually saw -- so the adapter's
            # combination stays well defined.
            if entry.pre_hook is not None:
                h_in = entry.pre_hook(h_in)
                hidden = h_in
            for layer in entry.modules:
                hidden = run_one(layer, hidden)
            if entry.adapter is not None:
                hidden = entry.adapter(h_in, hidden)
            elif entry.residual_alpha != 1.0:
                hidden = h_in + entry.residual_alpha * (hidden - h_in)
        else:
            hidden = run_one(entry, hidden)

    hidden = m.embedding_norm(hidden)
    logits = model.lm_head(hidden)

    if return_hidden:
        return logits, hidden, past_key_values
    return logits, past_key_values
