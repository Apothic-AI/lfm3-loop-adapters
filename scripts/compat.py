#!/usr/bin/env python3
"""Compatibility shims for running LFM3-1.7B under transformers 5.19.

THE VENDOR DECODE BUG
---------------------
`Lfm3ShortConv.slow_forward` (in the checkpoint's own modelling file) does, on the
decode branch:

    conv_state = past_key_values.update_conv_state(conv_in, self.layer_idx)
    conv_out = torch.sum(conv_state.to(conv_in.device) * self.conv.weight[:, 0, :], dim=-1)

`self.conv.weight[:, 0, :]` is `L_cache` (=7) wide, so that multiply needs a 7-wide
window. transformers 5.19's `LinearAttentionLayer.update_conv_state` ends with

    # Return full states no matter what
    return full_conv_states

where `full_conv_states` is `cat([cached_window, conv_in])` -- 7+1 = 8 wide for a
single decode token. The multiply is then 8 vs 7 and raises:

    RuntimeError: The size of tensor a (8) must match the size of tensor b (7)

This reproduces with **stock weights and no loop code of any kind**
(`scripts/probe_decode.py`), so it is an incompatibility between the checkpoint's
modelling file and this transformers version, not something the spike introduced.
The `causal_conv1d` fast path would not hit it, but `causal_conv1d` is not
installed here, so `slow_forward` is always taken.

WHERE THE PATCH MUST GO (measured, not assumed)
-----------------------------------------------
`update_conv_state` appears in BOTH `LinearAttentionCacheLayerMixin` (abstract) and
`LinearAttentionLayer` (concrete, and the only subclass that defines its own). A
first attempt patched the mixin and changed nothing -- the concrete override
shadowed it and stock decode kept raising, which is why the harness asserts the
post-patch decode rather than trusting the patch call.

The fix restores what the modelling file expects: in the non-`record_past` case the
cache has already stored exactly the last `conv_kernel_size` steps
(`self.conv_states[state_idx].copy_(full[..., -k:])`), so returning that tail is
lossless. `record_past=True` (rollback support, unused here) is left untouched.

VALIDATION: the patch is only acceptable if **stock decode then agrees with stock
prefill**. `scripts/g0_parity.py` records the pre-patch raise, applies the patch,
and measures that agreement; without it a patched decode path would be an
unverified instrument.
"""

from __future__ import annotations

_ATTR = "_lfm3_conv_state_fix_applied"


def _classes_defining(method_name: str):
    """Every class in the LinearAttentionLayer hierarchy that defines the method
    in its OWN __dict__ -- the ones that actually run, abstract bases excluded."""
    from transformers.cache_utils import LinearAttentionLayer

    def walk(c):
        for s in c.__subclasses__():
            yield s
            yield from walk(s)

    for c in [LinearAttentionLayer, *walk(LinearAttentionLayer)]:
        if method_name in c.__dict__:
            yield c


def apply_conv_state_return_fix() -> bool:
    """Make `update_conv_state` return the truncated window the model expects.

    Idempotent. Returns True if every concrete definer is patched.
    """
    any_patched = False
    for cls in _classes_defining("update_conv_state"):
        if getattr(cls, _ATTR, False):
            any_patched = True
            continue
        original = cls.__dict__["update_conv_state"]

        def make(original):
            def update_conv_state(self, conv_states, state_idx=0, conv_kernel_size=None, **kw):
                full = original(self, conv_states, state_idx, conv_kernel_size, **kw)
                if getattr(self, "record_past", False):
                    return full  # rollback path keeps the untruncated history
                k = self.conv_kernel_size.get(state_idx)
                if k is not None and full.shape[-1] > k:
                    return full[..., -k:]
                return full

            return update_conv_state

        setattr(cls, "update_conv_state", make(original))
        setattr(cls, _ATTR, True)
        any_patched = True
    return any_patched


def conv_state_fix_applied() -> bool:
    return all(getattr(c, _ATTR, False) for c in _classes_defining("update_conv_state"))
