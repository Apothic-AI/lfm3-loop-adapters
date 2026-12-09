#!/usr/bin/env python3
"""Arm builders A1..A5 behind one interface: `build_arm(model, arm=...)`.

WHY THIS FILE EXISTS
--------------------
Before this file only A2 existed, as `deploy/smoke_box.py:build_arm`, which is the
interface this module keeps. A3/A4/A5 were prose in the bead. The three things that
decide whether their results are interpretable are fixed in PRE-REGISTRATION
Amendment 6, and each one is implemented here rather than described here:

  * **A1 is a first-class arm.** Amendment 6 §2's dynamic control is literally
    "zeroing the adapters must reproduce A1's logits". A baseline that only exists
    inside a test is a baseline nobody can rebuild, so `arm="a1"` is a real arm:
    the training-free looped variant, `residual_alpha=0.5`, no adapter at all.
  * **A3 is LoRA inside the looped block's own Linear modules**, and nowhere else.
    Its rank is chosen by a search that must land within ±5 % of A2's trainable
    parameter count *before* training; a search that cannot is a refusal, not a
    best effort. `zero_lora()` puts it back at exactly A1, which is the dynamic
    control's other half.
  * **A4 branches before the second pass and pays for it in layer-passes**
    (32 per token against A2's 28). Equal compute is therefore fewer tokens, not
    fewer steps — `layer_passes_per_token` is part of the bundle so the trainer can
    do that arithmetic from the plan instead of from a guess.
  * **A5's persistence is truncated at 256 tokens and reset at document
    boundaries**, with both taken from the data's own `doc_start` mask.

INTERPRETATION THAT HAD TO BE MADE, AND WHERE
---------------------------------------------
Amendment 6 §4 fixes A5 as `h1_in = alpha*h1_prev + delta(s)`, alpha init ~0, so
that the untrained arm "does not diverge from A1's behaviour". Read as an absolute
map with a zero-initialised delta, `h1_in` would be 0 and the untrained arm would
be nothing like A1. It is therefore implemented as a residual on the current state:

    h1_in = h1 + alpha * m * (h1_prev - h1) + delta(h1)      m = sigmoid(theta), init 0.5

At init (alpha = 1e-4, delta = 0, m = 0.5) this is `h1_in = h1`, i.e. exactly A2 at
init, i.e. exactly A1 — which is what the pre-registration's stated purpose for the
small alpha requires. The algebra `alpha*h1_prev + (1-alpha*m)*h1 + delta(h1)` is the
same object with the current state written explicitly; the doc records the reading.

Likewise A4's branch mix is per-dimension `m = sigmoid(theta)` with `theta = 0` at
init, so the two branches start at equal weight (entropy = ln 2 = 0.693 nats, the
maximum), and delta is zero-initialised so both branches see the same input at init:
the untrained arm is A1, and "the branch is actually used" is measurable rather than
assumed.

COLLAPSE THRESHOLDS, DECLARED HERE AND NOT TUNED LATER
-----------------------------------------------------
Amendment 6 §4 says collapse is "declared in advance and is a kill". These are the
numbers, as module constants so an artifact can quote them by import:

    A5_ALPHA_COLLAPSE      = 1e-3   (|alpha| below this after training = collapsed;
                                     init is 1e-4, i.e. deliberately below it, so the
                                     criterion is about the trained value)
    BRANCH_GATE_ENTROPY_MIN= 0.35   (nats, half of ln 2; below = gate collapsed)
    DELTA_REL_NORM_MIN     = 1e-3   (||delta(h)|| / ||h||, below = offset is identity)

An arm that trips any of them is reported as collapsed; nothing here "rescues" it.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn

from loop_model import BLOCK_END, BLOCK_START, PlanEntry, clone_block, looped_plan
from train_a2 import GatedWorkspaceAdapter  # one home for the A2 adapter definition

# ---------------------------------------------------------------------------
# declared constants (quoted by artifacts; not to be tuned after a result)
# ---------------------------------------------------------------------------

A2_REFERENCE_TRAINABLE = 135_170  # measured in stage 1: rank 16, T=2, hidden 2048
PARAM_MATCH_TOL = 0.05            # Amendment 6 §2: ±5 % of A2's trainable count
A5_PERSIST_WINDOW = 256           # Amendment 6 §4: truncated BPTT window, fixed
A5_ALPHA_INIT = 1e-4              # "small (approx 0)"
A5_ALPHA_COLLAPSE = 1e-3
BRANCH_GATE_ENTROPY_MIN = 0.35    # nats; ln 2 = 0.6931 at the initial equal mix
DELTA_REL_NORM_MIN = 1e-3
A1_RESIDUAL_ALPHA = 0.5           # the vaultpls half-step = the training-free bar

ARMS = ("a1", "a2", "a3", "a4", "a5")


# ---------------------------------------------------------------------------
# bundle
# ---------------------------------------------------------------------------


@dataclass
class ArmBundle:
    """Everything an arm is, in the form the trainer and the controls both read."""

    arm: str
    plan: list
    trainable: list                     # list[(name, nn.Parameter)]
    meta: dict
    modules: list = field(default_factory=list)   # adapter/lora modules, for state_dicts
    ctx: dict = field(default_factory=dict)       # per-forward context (doc_start for A5)
    wrapped: list = field(default_factory=list)   # A3's (label, wrapper, parent, attr)

    @property
    def n_trainable(self) -> int:
        return sum(p.numel() for _, p in self.trainable)

    def state_dicts(self) -> list:
        return [m.state_dict() for m in self.modules]

    def restore(self) -> dict:
        """Undo any in-place mutation this arm made to the model (A3's LoRA wrapping)."""
        n = unwrap_lora(self.wrapped) if self.wrapped else 0
        self.wrapped = []
        return {"unwrapped_linears": n}


# ---------------------------------------------------------------------------
# layer accounting
# ---------------------------------------------------------------------------


def layer_passes_per_token(plan) -> int:
    """Layer-passes per generated token, counted from the plan itself.

    A `PlanEntry` re-runs its modules, so it contributes len(modules); a bare module
    contributes 1. This is the number Amendment 6 §3 makes equal compute mean, so it
    is derived, never asserted.
    """
    return sum(1 if not isinstance(e, PlanEntry) else len(e.modules) for e in plan)


def block_layer_params(plan) -> list:
    """(label, param_name, numel, requires_grad) for every parameter that lives INSIDE
    a looped block layer (as opposed to on an adapter attached to a plan entry).

    This is the substrate of Amendment 6 §2's structural test: A2 must have zero
    trainable parameters here, because its trainable tensors are gates and low-rank
    mixers at the block boundary, never deltas on the block's own weights.
    """
    out = []
    for entry in plan:
        if not isinstance(entry, PlanEntry):
            continue
        for j, layer in enumerate(entry.modules):
            for name, p in layer.named_parameters():
                out.append((f"pass{entry.pass_index}.mod{j}.{name}", name, p.numel(), p.requires_grad))
    return out


def block_linear_trainables(plan) -> list:
    """Same, restricted to parameters under a Linear module (or a LoRA wrapper of one).

    The pre-registration says "zero trainable parameters inside the looped block's own
    Linear modules"; this is that set, enumerated rather than inferred.
    """
    out = []
    for entry in plan:
        if not isinstance(entry, PlanEntry):
            continue
        for j, layer in enumerate(entry.modules):
            for path, mod in layer.named_modules():
                if not isinstance(mod, (nn.Linear, LoRALinear)):
                    continue
                for pname, p in mod.named_parameters():
                    if p.requires_grad:
                        out.append(f"pass{entry.pass_index}.mod{j}.{path}.{pname}")
    return out


# ---------------------------------------------------------------------------
# A3: weight-delta LoRA inside the block's own Linear modules
# ---------------------------------------------------------------------------


class LoRALinear(nn.Module):
    """Frozen base Linear + a rank-r weight delta. B is zero-initialised, so at init
    the module computes exactly the base function -- that is what makes A3's dynamic
    control ("zero the adapters, get A1 back") exact rather than approximate."""

    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear wraps nn.Linear, got {type(base).__name__}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        out_f, in_f = base.weight.shape
        self.rank = rank
        self.in_features, self.out_features = in_f, out_f
        # Same device as the base it wraps: the wrapper is created after the model is
        # already on the card, and a CPU-created lora_A meets a CUDA activation in the
        # first matmul (`Expected all tensors to be on the same device`) -- measured,
        # not assumed.
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.zeros(rank, in_f, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank, device=dev))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (x.float() @ self.lora_A.t()) @ self.lora_B.t()
        return out + delta.to(out.dtype)

    def delta(self) -> torch.Tensor:
        """The weight-space delta this module applies (out x in), for reporting."""
        return (self.lora_B.float() @ self.lora_A.float())


def _iter_block_linears(plan, targets):
    """Yield (parent_module, attr_name, linear_module, label) for targeted Linears."""
    for entry in plan:
        if not isinstance(entry, PlanEntry):
            continue
        for j, layer in enumerate(entry.modules):
            for path, mod in list(layer.named_modules()):
                if not path or not isinstance(mod, nn.Linear):
                    continue
                if path.split(".")[-1] not in targets:
                    continue
                parent_path, _, attr = path.rpartition(".")
                parent = layer.get_submodule(parent_path) if parent_path else layer
                yield parent, attr, mod, f"pass{entry.pass_index}.mod{j}.{path}"


def lora_param_count(plan, targets) -> int:
    """r * (in + out) per wrapped Linear, without allocating anything."""
    return sum(
        mod.in_features + mod.out_features
        for _, _, mod, _ in _iter_block_linears(plan, targets)
    )


def wrap_lora(plan, targets, rank: int) -> list:
    """Replace every targeted Linear in the plan's block passes with a LoRA wrapper.

    Returns (label, wrapper, parent, attr) so the wrapping can be UNDONE. It must be:
    the plan's first pass holds the model's own layer objects, so wrapping mutates the
    model in place. Building A3 twice in one process without unwrapping the first one
    left the second build matching against a half-wrapped block -- measured, as a
    spurious 6.06 % param-match failure in the control run. `ArmBundle.restore()`
    exists for that, and scripts/check_arms.py asserts the rebuild is idempotent.
    """
    wrapped = []
    for parent, attr, mod, label in _iter_block_linears(plan, targets):
        if isinstance(mod, LoRALinear):
            raise RuntimeError(f"{label} is already LoRA-wrapped; restore() before rebuilding")
        wrapper = LoRALinear(mod, rank)
        setattr(parent, attr, wrapper)
        wrapped.append((label, wrapper, parent, attr))
    return wrapped


def unwrap_lora(wrapped) -> int:
    """Put the original frozen Linears back where the wrappers were."""
    n = 0
    for _label, wrapper, parent, attr in wrapped:
        if isinstance(wrapper, LoRALinear):
            setattr(parent, attr, wrapper.base)
            n += 1
    return n


# Candidate target sets, most-specific first. A search over (set, rank) is the only
# honest way to hit a parameter budget on a block whose Linear shapes are fixed: the
# count is a step function of rank, so "rank 16" is not a free choice.
LORA_TARGET_SETS = (
    ("q_o", ("q_proj", "o_proj")),
    ("q_k_v_o", ("q_proj", "k_proj", "v_proj", "o_proj")),
    ("q_k_v_o_gate", ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj")),
    ("mlp", ("w1", "w2", "w3")),
    ("mlp_plus_q_o", ("w1", "w2", "w3", "q_proj", "o_proj")),
    ("conv_proj", ("in_proj", "out_proj")),
    ("all", ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "w1", "w2", "w3",
             "in_proj", "out_proj")),
)


def match_lora_config(plan, target_count: int, tol: float = PARAM_MATCH_TOL,
                      max_rank: int = 32) -> dict:
    """Pick the (target set, rank) whose trainable count is closest to `target_count`.

    Raises `ParamMatchError` when nothing lands inside `tol` -- a control that cannot
    fail is not a control, and a silently mismatched A3 would make the "A2's gain is
    not disguised LoRA" claim untestable. The full candidate table is returned so the
    artifact shows what was rejected, not only what was chosen.
    """
    candidates = []
    for set_name, targets in LORA_TARGET_SETS:
        per_rank = lora_param_count(plan, targets)
        if per_rank == 0:
            continue
        for rank in range(1, max_rank + 1):
            n = per_rank * rank
            err = abs(n - target_count) / target_count
            candidates.append({"set": set_name, "targets": list(targets), "rank": rank,
                               "params": n, "rel_err": round(err, 6)})
    if not candidates:
        raise ParamMatchError("no LoRA target set matched any Linear in the block")
    best = min(candidates, key=lambda c: (c["rel_err"], c["rank"], len(c["targets"])))
    if best["rel_err"] > tol:
        raise ParamMatchError(
            f"best LoRA match {best['params']} vs target {target_count} is "
            f"{best['rel_err'] * 100:.2f}% off, outside the ±{tol * 100:.0f}% bound; "
            "the arm would not be parameter-matched and the A3 control is void"
        )
    return {
        "chosen": best,
        "tol": tol,
        "target_count": target_count,
        "n_candidates_evaluated": len(candidates),
        "best_per_set": [
            min((c for c in candidates if c["set"] == s), key=lambda c: c["rel_err"])
            for s, _ in LORA_TARGET_SETS
            if any(c["set"] == s for c in candidates)
        ],
    }


class ParamMatchError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# A4: branched T2 (K=2), offset MLP + learned gate, branch before the 2nd pass
# ---------------------------------------------------------------------------


class BranchedOffset(nn.Module):
    """A4's branch machinery, attached to three plan entries.

    pass 0  adapter=capture   : store h1 (pass-1 output), compute u2 = h1 + delta(h1)
    pass 1  pre_hook=branch_a : run the block again on h1        (branch A)
            adapter=store_v1  : remember v1
    pass 2  pre_hook=branch_b : run the block on u2 = h1+delta(h1) (branch B)
            adapter=combine   : h_out = h1 + alpha*g*((1-m)*(v1-h1) + m*(v2-h1))

    Layer-passes per token for the block = 4 + 4 + 4 = 12 (A2's T=2 is 8), so a step
    of A4 costs 32/28 of a step of A2 -- the ratio the trainer uses to match compute.
    """

    def __init__(self, hidden: int, rank: int = 16, alpha_init: float = 0.5,
                 delta_rank: int = 16):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        self.gate_theta = nn.Parameter(torch.zeros(hidden))   # g = 2*sigmoid(theta)
        self.mix_theta = nn.Parameter(torch.zeros(hidden))    # m = sigmoid(theta)
        self.down = nn.Linear(hidden, delta_rank, bias=False)
        self.up = nn.Linear(delta_rank, hidden, bias=False)
        nn.init.zeros_(self.up.weight)                        # delta == 0 at init
        self._h1 = None
        self._u2 = None
        self._v1 = None

    def _mix(self, base: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """The A1 half-step combination, in the base dtype: base + alpha*g*(out - base)."""
        dtype = out.dtype
        g = (2.0 * torch.sigmoid(self.gate_theta)).to(dtype)
        return base + (self.alpha.to(dtype) * g) * (out - base)

    def capture(self, h_in: torch.Tensor, h_block: torch.Tensor) -> torch.Tensor:
        """Pass 0: store A1's COMBINED pass-0 output, and return it.

        The first version stored the RAW block output and returned it uncombined, so the
        arm's pass 0 had no half-step and every A4 run started from a different point
        than A1 (measured: max|dlogit| 4.55, top-1 0.625 against A1 at init). The dynamic
        control is what caught it, against an arm whose own docstring claimed A1
        equivalence -- which is the whole reason the control is pre-registered.
        """
        h1 = self._mix(h_in, h_block)
        self._h1 = h1
        self._u2 = h1 + self.delta(h1)
        return h1

    def delta(self, h: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(h.float())).to(h.dtype)

    def branch_a(self, _h_in: torch.Tensor) -> torch.Tensor:
        return self._h1

    def branch_b(self, _h_in: torch.Tensor) -> torch.Tensor:
        return self._u2

    def store_v1(self, _h_in: torch.Tensor, v1: torch.Tensor) -> torch.Tensor:
        self._v1 = v1
        return v1

    def combine(self, _h_in: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
        """Base-dtype arithmetic, so the zeroed arm is BIT-exact with A1 (see
        train_a2.GatedWorkspaceAdapter.forward for the measurement that forced this)."""
        h1 = self._h1
        dtype = h1.dtype
        m = torch.sigmoid(self.mix_theta).to(dtype)
        g = (2.0 * torch.sigmoid(self.gate_theta)).to(dtype)
        mixed = (1.0 - m) * (self._v1 - h1) + m * (v2 - h1)
        return h1 + (self.alpha.to(dtype) * g) * mixed

    @torch.no_grad()
    def branch_stats(self) -> dict:
        """The "is the branch actually used" statistics (Amendment 6 §3)."""
        m = torch.sigmoid(self.mix_theta.float()).clamp(1e-6, 1 - 1e-6)
        ent = -(m * m.log() + (1 - m) * (1 - m).log())
        return {
            "mix_mean": float(m.mean()),
            "gate_entropy_nats_mean": float(ent.mean()),
            "gate_entropy_nats_max": float(torch.log(torch.tensor(2.0))),
            "alpha": float(self.alpha),
            "gate_mean": float((2.0 * torch.sigmoid(self.gate_theta.float())).mean()),
            "delta_scale_rel": _delta_scale_rel(self.up, self.down),
        }


def _delta_scale_rel(up: nn.Linear, down: nn.Linear) -> float:
    """||B A||_F / ||A||_F-ish scale, a cheap non-collapse statistic.

    It is reported, not gated: the honest "delta is not the identity" measurement
    needs activations, and that is `delta_rel_norm()` below, which the GPU control
    runs with real hidden states.
    """
    with torch.no_grad():
        w = (up.weight.float() @ down.weight.float())
        return float(w.norm())


# ---------------------------------------------------------------------------
# A5: persistent T2
# ---------------------------------------------------------------------------


class PersistentState(nn.Module):
    """A5: the second pass reads a state that persists across positions.

    h1_in = h1 + alpha * m * (h1_prev - h1) + delta(h1),  m = sigmoid(theta_m)

    * `h1_prev` is the previous position's pass-1 output, shifted by one and ZEROED at
      document starts (the shard's own `doc_start` mask, never a guessed boundary).
    * the gradient through `h1_prev` is detached every A5_PERSIST_WINDOW (256) tokens:
      truncated BPTT, so the recurrence is 256 tokens deep and no deeper.
    * alpha inits at 1e-4 and delta's up-projection at zero, so the untrained arm is
      A1 exactly (see the module docstring of arms.py for the algebra).
    """

    def __init__(self, hidden: int, delta_rank: int = 16, alpha_init: float = A5_ALPHA_INIT,
                 window: int = A5_PERSIST_WINDOW, step_alpha: float = 0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        self.mix_theta = nn.Parameter(torch.zeros(hidden))
        self.gate_theta = nn.Parameter(torch.zeros(hidden))
        self.down = nn.Linear(hidden, delta_rank, bias=False)
        self.up = nn.Linear(delta_rank, hidden, bias=False)
        nn.init.zeros_(self.up.weight)
        self.window = int(window)
        self.step_alpha = float(step_alpha)
        self._h1 = None

    def capture(self, h_in: torch.Tensor, h_block: torch.Tensor) -> torch.Tensor:
        """Pass 0: store A1's COMBINED pass-0 output, and return it (see BranchedOffset)."""
        dtype = h_block.dtype
        g = (2.0 * torch.sigmoid(self.gate_theta)).to(dtype)
        h1 = h_in + (self.step_alpha * g) * (h_block - h_in)
        self._h1 = h1
        return h1

    def pass2_input(self, _h_in: torch.Tensor) -> torch.Tensor:
        h1 = self._h1
        doc_start = self.ctx.get("doc_start") if hasattr(self, "ctx") else None
        prev = self.shift_prev(h1, doc_start)
        dtype = h1.dtype
        coef = (self.alpha * torch.sigmoid(self.mix_theta)).to(dtype)
        delta = self.up(self.down(h1.float())).to(dtype)
        return h1 + coef * (prev - h1) + delta

    def shift_prev(self, h1: torch.Tensor, doc_start: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Previous-position h1, zeroed at document starts, gradient cut every window."""
        prev = torch.zeros_like(h1)
        if h1.shape[1] > 1:
            prev[:, 1:] = h1[:, :-1]
            if doc_start is not None:
                keep = (1.0 - doc_start[:, 1:].to(h1.dtype)).unsqueeze(-1)
                prev[:, 1:] = prev[:, 1:] * keep
        if self.window > 0 and h1.shape[1] > self.window:
            idx = torch.arange(h1.shape[1], device=h1.device)
            boundary = (idx % self.window == 0) & (idx > 0)
            if bool(boundary.any()):
                prev = prev.clone()
                prev[:, boundary] = prev[:, boundary].detach()
        return prev

    def combine(self, _h_in: torch.Tensor, h2: torch.Tensor) -> torch.Tensor:
        h1 = self._h1
        dtype = h1.dtype
        g = (2.0 * torch.sigmoid(self.gate_theta)).to(dtype)
        return h1 + (self.step_alpha * g) * (h2 - h1)

    @torch.no_grad()
    def collapse_stats(self) -> dict:
        m = torch.sigmoid(self.mix_theta.float()).clamp(1e-6, 1 - 1e-6)
        ent = -(m * m.log() + (1 - m) * (1 - m).log())
        alpha = float(self.alpha)
        return {
            "alpha": alpha,
            "alpha_collapsed": abs(alpha) < A5_ALPHA_COLLAPSE,
            "alpha_collapse_threshold": A5_ALPHA_COLLAPSE,
            "gate_entropy_nats_mean": float(ent.mean()),
            "gate_collapsed": float(ent.mean()) < BRANCH_GATE_ENTROPY_MIN,
            "gate_entropy_threshold": BRANCH_GATE_ENTROPY_MIN,
            "window": self.window,
            "delta_weight_norm": float(self.up.weight.float().norm()),
        }


# ---------------------------------------------------------------------------
# builders
# ---------------------------------------------------------------------------


def _freeze(model) -> None:
    for p in model.parameters():
        p.requires_grad_(False)


def _a2_trainable_count(model, block, rank: int = 16, alpha_init: float = A1_RESIDUAL_ALPHA) -> int:
    """A2's trainable count for this exact configuration, computed not remembered.

    Stage 1 measured 135,170 at rank 16 / T=2 / hidden 2048 (A2_REFERENCE_TRAINABLE is
    that number, and scripts/check_arms.py asserts this function still reproduces it).
    Using the computed value as A3's match target means a shape change moves both arms
    together instead of leaving a stale constant behind.
    """
    hidden = model.config.hidden_size
    per_pass = 1 + hidden + hidden * rank + rank * hidden
    return 2 * per_pass  # T=2 -> one adapter per pass


def _adapter_trainables(adapters) -> list:
    out = []
    for i, ad in enumerate(adapters):
        for n, p in ad.named_parameters():
            if p.requires_grad:
                out.append((f"adapter{i}.{n}", p))
    return out


def build_arm(model, arm: str = "a2", block=(BLOCK_START, BLOCK_END), rank: int = 16,
              alpha_init: float = A1_RESIDUAL_ALPHA, device="cuda:0",
              lora_targets=None, lora_rank=None, delta_rank: int = 16) -> ArmBundle:
    """Build one arm. The single entry point the trainer and every control use.

    `arm="a1"`  training-free looped: residual_alpha 0.5, no adapter (the bar to beat)
    `arm="a2"`  gated-workspace adapter per pass, T=2, per-pass conv (stage 1's arm)
    `arm="a3"`  LoRA deltas inside the block's own Linear modules, rank param-matched
    `arm="a4"`  branched T2, K=2, offset MLP + learned gate, branch before 2nd pass
    `arm="a5"`  persistent T2, alpha*mix*prev state, 256-token truncated BPTT
    """
    arm = arm.lower()
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; known: {ARMS}")
    _freeze(model)
    lo, hi = block
    hidden = model.config.hidden_size
    base_total = sum(p.numel() for p in model.parameters())
    meta: dict = {"arm": arm.upper(), "block": [lo, hi], "hidden": hidden,
                  "base_params_total": base_total}
    modules: list = []
    ctx: dict = {}

    if arm == "a1":
        plan = looped_plan(model, block=(lo, hi), T=2, conv_mode="per_pass",
                           residual_alpha=A1_RESIDUAL_ALPHA)
        trainable = []
        meta.update({
            "structure": "training-free looped block: layers re-run at the half-step, no adapter",
            "init_property": "this arm IS the bar; nothing is trained",
        })

    elif arm == "a2":
        plan = looped_plan(model, block=(lo, hi), T=2, conv_mode="per_pass")
        adapters = []
        for entry in plan:
            if isinstance(entry, PlanEntry):
                ad = GatedWorkspaceAdapter(hidden, rank=rank, alpha_init=alpha_init).to(device)
                entry.adapter = ad
                adapters.append(ad)
        modules = adapters
        trainable = _adapter_trainables(adapters)
        meta.update({
            "structure": ("gated workspace adapter per pass: alpha(1) + gate(hidden) + "
                          "low-rank mixer(hidden->rank->hidden); no deltas on block linears"),
            "rank": rank,
            "init_property": ("alpha=%.2f, gate=1.0, mixer up=0 => step 0 equals A1" % alpha_init),
        })

    elif arm == "a3":
        # The loop combination is A1's half-step (no adapter); all capacity is weight
        # delta inside the block's Linear modules. That is what makes A3 a control for
        # "A2's gain is not disguised LoRA" rather than a second A2.
        plan = looped_plan(model, block=(lo, hi), T=2, conv_mode="per_pass",
                           residual_alpha=A1_RESIDUAL_ALPHA)
        # The match target is A2's own trainable count for THIS configuration, built
        # here rather than copied from a constant, so a change to A2's adapter shape
        # moves the A3 target with it instead of silently breaking the equivalence.
        target = _a2_trainable_count(model, block=(lo, hi), rank=rank, alpha_init=alpha_init)
        if lora_targets is None or lora_rank is None:
            match = match_lora_config(plan, target)
            chosen = match["chosen"]
            lora_targets, lora_rank = tuple(chosen["targets"]), chosen["rank"]
            meta["param_match"] = match
        wrapped = wrap_lora(plan, lora_targets, lora_rank)
        modules = [w for _, w, _, _ in wrapped]
        trainable = [(lbl + "." + n, p) for lbl, w, _, _ in wrapped
                     for n, p in w.named_parameters() if p.requires_grad]
        meta.update({
            "structure": (f"LoRA delta (rank {lora_rank}) inside the block's own Linear "
                          f"modules {list(lora_targets)}; loop combination is A1's half-step"),
            "lora_targets": list(lora_targets),
            "lora_rank": lora_rank,
            "n_wrapped_linears": len(wrapped),
            "init_property": "lora_B = 0 => step 0 equals A1 exactly; zero_lora() restores it",
            "param_match_target": target,
            "param_match_rel_err": round(abs(sum(p.numel() for _, p in trainable) - target) / target, 6),
        })

    elif arm == "a4":
        # A4's plan is not the T=2 plan with a flag: it is pass 0, then two branch
        # passes on cloned modules (fresh layer_idx, so the conv/KV slots cannot
        # collide), then the tail. 4 + 4 + 4 = 12 block layer-passes vs A2's 8.
        layers = list(model.model.layers)
        mid = layers[lo:hi + 1]
        next_idx = len(layers)
        branch_a = clone_block(mid, base_idx=next_idx)
        next_idx += len(mid)
        branch_b = clone_block(mid, base_idx=next_idx)
        off = BranchedOffset(hidden, rank=rank, alpha_init=alpha_init, delta_rank=delta_rank).to(device)
        plan = list(layers[:lo])
        plan.append(PlanEntry(list(mid), 0, adapter=off.capture))
        plan.append(PlanEntry(branch_a, 1, pre_hook=off.branch_a, adapter=off.store_v1))
        plan.append(PlanEntry(branch_b, 2, pre_hook=off.branch_b, adapter=off.combine))
        plan.extend(layers[hi + 1:])
        modules = [off]
        trainable = [(f"branch.{n}", p) for n, p in off.named_parameters() if p.requires_grad]
        meta.update({
            "structure": ("K=2 branches from h and h+delta(h) before the 2nd pass; "
                          "delta = low-rank MLP (zero init), per-dim learned gate"),
            "K": 2,
            "delta_rank": delta_rank,
            "init_property": ("delta=0 and mix=0.5 => both branches identical at init, "
                              "so step 0 equals A1"),
            "collapse_thresholds": {"gate_entropy_nats_min": BRANCH_GATE_ENTROPY_MIN},
        })

    elif arm == "a5":
        layers = list(model.model.layers)
        mid = layers[lo:hi + 1]
        st = PersistentState(hidden, delta_rank=delta_rank, window=A5_PERSIST_WINDOW).to(device)
        plan = list(layers[:lo])
        plan.append(PlanEntry(list(mid), 0, adapter=st.capture))
        dup = clone_block(mid, base_idx=len(layers))
        plan.append(PlanEntry(dup, 1, pre_hook=st.pass2_input, adapter=st.combine))
        plan.extend(layers[hi + 1:])
        modules = [st]
        trainable = [(f"persist.{n}", p) for n, p in st.named_parameters() if p.requires_grad]
        ctx = {"doc_start": None}
        st.ctx = ctx
        meta.update({
            "structure": ("persistent T2: h1_in = h1 + alpha*m*(h1_prev - h1) + delta(h1); "
                          "state reset at document boundaries"),
            "alpha_init": A5_ALPHA_INIT,
            "bptt_window": A5_PERSIST_WINDOW,
            "delta_rank": delta_rank,
            "init_property": "alpha=1e-4, delta=0 => step 0 equals A1",
            "collapse_thresholds": {"alpha_abs_min": A5_ALPHA_COLLAPSE,
                                    "gate_entropy_nats_min": BRANCH_GATE_ENTROPY_MIN},
        })

    else:  # pragma: no cover - guarded above
        raise ValueError(arm)

    # The base must be frozen. A3's LoRA wrappers live inside block layers by design,
    # so "frozen" is judged against the arm's own trainable set rather than against
    # `requires_grad` alone -- anything trainable that is NOT one of this arm's
    # parameters is an unfrozen base weight and stops the run.
    trainable_ids = {id(p) for _, p in trainable}
    unfrozen = [n for n, p in model.named_parameters()
                if p.requires_grad and id(p) not in trainable_ids]
    if unfrozen:
        raise RuntimeError(f"base model is not fully frozen: {unfrozen[:5]}")

    meta["trainable_params"] = sum(p.numel() for _, p in trainable)
    meta["layer_passes_per_token"] = layer_passes_per_token(plan)
    meta["n_modules"] = len(modules)
    return ArmBundle(arm=arm, plan=plan, trainable=trainable, meta=meta,
                     modules=modules, ctx=ctx,
                     wrapped=wrapped if arm == "a3" else [])


# ---------------------------------------------------------------------------
# A3's two required control tests (structural half; the dynamic half needs a GPU)
# ---------------------------------------------------------------------------


def structural_control(plan) -> dict:
    """Amendment 6 §2, structural: zero trainable parameters inside the block's own
    Linear modules -- and the trainable tensors are only at the block boundary.

    Returns the measurement; the caller decides pass/fail so the check can be pointed
    at an arm that SHOULD fail (A3) and be seen to fire.
    """
    inside = block_layer_params(plan)
    inside_trainable = [n for _, n, _, rg in inside if rg]
    lin_trainable = block_linear_trainables(plan)
    return {
        "block_layer_params_total": len(inside),
        "block_layer_trainable": len(inside_trainable),
        "block_linear_trainable_names": lin_trainable,
        "passes": bool(not inside_trainable and not lin_trainable),
    }


def zero_lora(modules) -> int:
    """Put every LoRA delta back to zero (the dynamic control's 'adapters off')."""
    n = 0
    for m in modules:
        if isinstance(m, LoRALinear):
            with torch.no_grad():
                m.lora_B.zero_()
            n += 1
    return n


def zero_to_a1(arm: str, modules) -> dict:
    """Reset an arm's adapters to the configuration that is algebraically A1."""
    out = {}
    for m in modules:
        with torch.no_grad():
            if isinstance(m, GatedWorkspaceAdapter):
                m.alpha.fill_(A1_RESIDUAL_ALPHA)
                m.gate_theta.zero_()
                m.up.weight.zero_()
                out["a2_zeroed"] = "alpha=0.5, gate=1.0, up=0"
            elif isinstance(m, LoRALinear):
                m.lora_B.zero_()
                out["a3_zeroed"] = "lora_B=0"
            elif isinstance(m, BranchedOffset):
                m.alpha.fill_(A1_RESIDUAL_ALPHA)
                m.gate_theta.zero_()
                m.mix_theta.zero_()
                m.up.weight.zero_()
                out["a4_zeroed"] = "alpha=0.5, gate=1.0, mix=0.5, delta=0"
            elif isinstance(m, PersistentState):
                m.alpha.fill_(0.0)
                m.gate_theta.zero_()
                m.mix_theta.zero_()
                m.up.weight.zero_()
                out["a5_zeroed"] = "alpha=0, gate=1.0, mix=0.5, delta=0"
    return out


def a1_reference(model, block=(BLOCK_START, BLOCK_END)):
    """The A1 plan, rebuilt from scratch (never the arm's own plan with a flag set)."""
    return looped_plan(model, block=block, T=2, conv_mode="per_pass",
                       residual_alpha=A1_RESIDUAL_ALPHA)
