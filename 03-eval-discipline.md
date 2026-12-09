# Eval Discipline for LFM3 Experiments

- T=1 / adapter-off parity first; no gain claim without it.
- Matched d1 LoRA control arm (gains must not be disguised LoRA).
- Equal-compute framing mandatory: branched/persistent vs T=3, and vs
  training-free looped variant at equal layer-pass budget — not just stock.
- Pre-register success/failure criteria before training.
- Track: thinking tokens, gate stats, alpha trajectory, hard-token loss
  deciles, card state (clocks/power/temp/VRAM) with every number.
- Thinking always on: generous max_tokens; truncation is not capability.
- One GPU, shared: serialize all GPU work; never two servers/loads at once.
- A single cell cannot establish a direction (space AGENTS.md).
- Failure identical across candidates = measurement failure, not finding.
- Long work detached (setsid nohup) — reloads kill background children.
- Weights on external drive ~/Models (97% full, may not auto-mount):
  check mount before suspecting repo; write nothing to that volume.

## Isolation rule (Tom, Dec 6, 2026)
Small model, unproven tool behaviour: anytime LFM3 is given tools that
could harm the system, the agent harness runs in isolation (Docker
container). Model itself need not be in Docker; harness/tool execution
must be. Benchmarks with built-in isolation/containers satisfy this.
No tool access to host filesystem/shell/network outside container.
Applies to agentic/agentic-coding evals and any tool-use testing.
