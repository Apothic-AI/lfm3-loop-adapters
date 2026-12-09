# LFM3-1.7B Loop Adapter — Training Plan

Status: planning only, Dec 6, 2026. No run authorised yet.
Target: LiquidAI LFM3-1.7B (fleet workspace lfm3 w29, repo ~/Code/lfm3 on vici).
Cost: $0 — trains on vici RTX 4050 6 GB or Kaggle T4. No GPU rental.

## Why this target
- BF16 base ~3.4 GB; frozen base + small adapter fits 6 GB VRAM.
- Training-free looped variant exists (vaultpls/LFM3-1.7B-Looped: layers 8-11
  twice at half-step, plain 28-layer GGUF) — architecture tolerates looping,
  and layers 8-11 is a starting hint for the looped block.
- Fast local eval: 89 tok/s Q6_K on vici; hundreds of problems in hours.
- Tests whether loop adapters scale down (Titus gains were at 27B).

## Method
- Titus recipe adapted: freeze 100% of base, train gated-workspace adapter
  re-running middle block (start layers 8-11) 2-3 passes per token.
- Port to PyTorch against Lfm3ForCausalLM; Titus train_loop.py is MLX/Qwen-shaped.
- Open unknown: conv layers inside looped block (state updated twice/token) —
  half-step damping (vaultpls) or exclude conv from loop; decide by smoke test.
- Data: v3-style SFT mix scaled down, reasoning traces (thinking always on).
- Eval budgets generous max_tokens; truncation is not capability.

## Gates
- G0 smoke: looped forward pass runs; T=1 / adapter-off parity near-exact vs stock.
- G1: paired eval vs stock Q6_K and vs training-free looped variant,
  equal layer-pass budget.
- G2: branched-last-pass arm at equal compute (arXiv:2612.04683).
- Kill: parity failure, or no gain over training-free looped at equal compute
  after first training stage — the training-free variant is the bar to beat,
  not just stock.

## Also suitable for (same model, other experiments)
FWSP small-model proof, Ghost Rows habit edits, refusal-direction ablation,
quantization-recovery overlay, branching/persistent-branch prototypes —
all local/Kaggle, $0. Limits: hybrid conv architecture, LFM Open License,
capability ceiling far below agentic-coding proof targets; results are
method evidence, not Bonsai/Qwen4 substitutes.

## Briefing from Loop Adapters chat (Dec 6, 2026)
- Final-loop branching (arXiv:2612.04683): branch from h and h+delta(h), learned offset MLP + learned gate mixing distributions per token; offset+gate must be learned (frozen random loses); branch right before last loop best. LFM3 branched arm: branch before 2nd pass over layers 8-11, K=2, equal-compute vs T=3.
- Persistent latent branches: branch states carry across positions unmerged, single token stream; K=2, h1_in = alpha*h1_prev + delta(s), alpha learned init small (paper = alpha 0), truncated BPTT detach 128-512, reset at doc boundaries. Collapse mitigations: per-branch aux loss, gate entropy reg. Failure: alpha->0, gate collapse, persist <= branched. LFM3 ideal $0 prototype before Qwen4 spend. Conv state per branch = key unknown.
- Qwen4 persistent branch plan: space qwen4-persistent-branch-plan, loop core L12-27, ~58M trainable, phases A/B/C, 7 eval arms, budget $60-90 ladder, open decisions deploy order/budget/HC/publish. LFM3 de-risks alpha/gate/collapse.
- Bonsai adapter: fine-tune Titus v3.1, dataset built 8,305 items zero contamination, deploy pending Tom, T=2 optimum (T3 flat, T4 collapse ternary), LoopCD omega 0/0.15/0.25.
- Eval discipline: T=1 parity, matched d1 LoRA control, equal-compute mandatory, bar = training-free looped, track thinking tokens/gate stats/alpha/hard-token loss, pre-registered criteria.
- Ladder: LFM3 $0 method proof -> Bonsai dense recalibration -> Qwen4 MoE persistent branching.
