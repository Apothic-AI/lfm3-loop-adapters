# Applicable Methods for LFM3-1.7B

Source: Model Training chat research, Dec 3-6, 2026. Method evidence at
1.7B scale; not substitutes for Bonsai/Qwen4 agentic-coding proof bars.
License: LFM Open License (not Apache) — check before publishing derivatives.

## FWSP / geometric weight-space editing
Forward-only weight-space programming (arXiv:2611.34612): probe/localise,
protected subspace, closed-form compile, verify/rollback. LFM3 is a $0
local proof target: BF16 fits VRAM, probing cheap, overlay edits reversible.
Caveat: hybrid conv layers — write-vector localisation must handle conv
blocks; attention-only edits first.

## Ghost Rows habit edits
~94 KB removable per-agent edit files on a shared model; 10-degree turn of
114 write vectors cut reasoning tokens 17.7% on Qwen3.5-9B
(bennylabs.org/ghost-rows). Finder license-only; turn/controls testable.
LFM3: dose-response curve for rotation angle, composition of habit files.

## Refusal-direction ablation
Arditi et al.: refusal mediated by single direction, rank-one weight edit.
Sibling evidence: hierophant LoRA for LFM3-Omni-2B. LFM3-1.7B: extract
direction, overlay edit, gates refusal/over-refusal/capability regression.

## Quantization-recovery overlay
Probe BF16, compile recovery edit, apply as separate overlay on quantized
base (never merged — continuous edits round away). Measure Q6_K/Q4 vs BF16
gap first; recovery target well-defined. Overlay VRAM: KB-MB scale.

## Branching / persistent latent branches
See 01-loop-adapter-plan.md. Branching arXiv:2612.04683; persistent
branches Tom's expansion Dec 6, 2026. LFM3 = $0 prototype before Qwen4
spend ($60-90 ladder). Conv state per branch is the key unknown.
