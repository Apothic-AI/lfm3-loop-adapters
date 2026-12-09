
# Max Uplift Ladder — LFM3-1.7B

Directive (Tom, Dec 6, 2026, fleet chat): uplift LFM3-1.7B as far as
possible — intelligence, agentic capability, agentic coding. Coordinate
with docs/beads/leader brief already done (epic swarm-a5w9).

## Ladder (each rung gated, equal-compute controls throughout)
1. Loop adapter arms: T2, branched T2, persistent T2 vs d1 LoRA control,
   stock, training-free looped (swarm-a5w9.2-.4).
2. Capability edits (FWSP overlay): agentic coding, tool use, stopping/
   recovery directions probed on BF16, compiled as removable overlays.
   Faint-trace test first; multi-edit program, one capability at a time,
   G0 probe AUROC / G1 behavioural / G2 subset gates, keep/rollback.
3. Ghost Rows habit edits per role (terseness, caution, tool discipline).
4. Quantization-recovery overlay so uplift survives Q6_K/Q4 serving.
5. Distillation/SFT from stronger teacher only if edits plateau — separate
   decision, data + licence check (LFM Open License).
6. Ratchet: re-probe after each kept edit; stop when paired eval CI
   includes zero or regression gate trips.

## Eval gates
- Intelligence: GPQA Diamond, AIME, MATH-500, MMLU-Pro subsets, paired.
- Agentic: tool-call success, multi-turn task completion, stopping.
- Agentic coding: small frozen coding subset (HumanEval+/LiveCodeBench
  style), paired bootstrap, gross-loss cap.
- No regression: IFEval/IFBench drop cap; thinking-token budget tracked.
- Equal-compute: every gain claim vs matched-compute control, not stock.
