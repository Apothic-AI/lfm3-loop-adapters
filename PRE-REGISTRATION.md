# Pre-registration — LFM3 loop-adapter and weight-space experiments

**Written 2026-12-06, before any training run.** This file is frozen at its first commit. Any change
after results are seen is an **appended, dated amendment** with the reason — the original text stays.
That rule is what makes the criteria evidence rather than a post-hoc story.

Program: `swarm-a5w9`. Plan: `01-loop-adapter-plan.md`. Discipline: `03-eval-discipline.md`.

## Arms (identities fixed here, before training)

| id | arm | what differs from stock |
|---|---|---|
| A0 | **stock** | none — BF16 base, thinking on |
| A1 | **training-free looped** | vaultpls layers 8–11 twice at half-step, no training. **This is the bar to beat**, not A0. |
| A2 | loop T2 | frozen base + gated-workspace adapter re-running layers 8–11, T=2 |
| A3 | d1 LoRA control | same data, same steps, matched trainable-parameter count; **gains must not be disguised LoRA** |
| A4 | branched T2 | K=2 branches from `h` and `h+δ(h)`, learned offset MLP + learned gate, branch before the 2nd pass |
| A5 | persistent T2 | `h1_in = α·h1_prev + δ(s)`, α learned init small (≈0), truncated BPTT 128, reset at document boundaries |

## Compute budget — declared, not inferred

Layer-passes per generated token, with 28 layers and a 4-layer loop block:

- A0 = **28**
- A1, A2, A5 at T=2 = **32**
- A2 at T=3 = **36**
- A4 (branch K=2) = **32**

**Every claim compares arms at equal layer-pass count**: A2/A4/A5 vs **A1 (32 vs 32)**, and A4 vs
**A2 at T=3 (32 vs 36 is not equal — A4 must be run at the pass count that matches T=3, i.e. K=2
plus the shared first pass, and the exact accounting is recorded per run)**. Equal compute is **not**
equal latency: decode tok/s is reported beside every accuracy number, and a slower arm at equal
compute is stated as such.

## Gates and criteria (falsifiable, fixed now)

**G0 — parity (stop-gate).** With the adapter off and T=1, the looped implementation must reproduce
stock: **100 % top-1 agreement** over 128 positions × 8 fixed prompts, **max |Δ logit| ≤ 0.05**,
**KL(stock‖loop) ≤ 1×10⁻³**. Failure stops the program at the spike — it is an implementation bug,
not a finding. The conv-state question is decided here too: if conv state cannot be made
parity-exact under re-entry, the loop block is **excluded from conv layers** and that exclusion is
recorded as a scope limit.

**G1 — gain over the training-free bar.** Primary decision: **paired bootstrap 95 % CI on
(A2 − A1) accuracy excludes zero** over the same items, with a practical floor of **+2.0 absolute
points**. Anything inside ±2.0 is reported as **"no detectable difference"**, never as a win.

**G2 — branching at equal compute.** A4 vs A2 at the matched pass count, same paired test. Branching
wins only if its CI excludes zero *and* its gate/offset statistics show the branch is actually used
(gate entropy above the collapse threshold declared at run time, α/δ norms non-trivial).

**Kill criteria (any one ends the arm, recorded, not argued away):**
1. G0 parity fails.
2. A2 ≤ A1 at equal compute after the first training stage — the training-free variant is the bar.
3. A5 collapse: α → 0, or gate entropy → 0, or persist ≤ branched.
4. No reproduction across **two seeds** — a one-seed gain is reported as unreproduced.

## Measurement rules (inherited, non-negotiable)

- **Eval set frozen before training.** The item file, its item count and its `sha256` are recorded in
  `swarm-a5w9.3` **before the first training step**; every arm uses that exact file. No arm may be
  scored on items another arm did not see.
- **Power is stated, not assumed.** With N≈200 items the paired test can only resolve differences of
  roughly 5 points; a null result means **"no large effect detected"**, not "no effect".
- **Thinking always on, budgets generous.** Truncation is not capability; a `finish_reason: length`
  with empty content is a **length-limited** result and is excluded from scoring, not counted wrong.
- **Card state travels with every number**: free VRAM before/after load, clocks, power, temperature.
  A number without its conditions is not reproducible.
- **A single cell cannot establish a direction.** Every claimed trade-off needs its sign checked on
  more than one item or context length.
- **A failure identical across every candidate is an instrument failure.** If all arms fail an item
  the same way, the item, the prompt or the budget is the subject.
- **One GPU, serialized.** No two loads or servers at once; nothing else in this space may hold the
  GPU during a run.

## What a null result means here

If A2 does not beat A1, the honest conclusion is **"a trained Titus-style loop adapter does not beat
the training-free looped variant at 1.7B on this eval, at equal compute"** — a method datum for the
ladder to Qwen4, not a failure of the run. It is written up the same way a win would be.

---

## AMENDMENT 1 — 2026-12-06, written before any training run

**Reason.** Tom's Dec 6 uplift directive added `04-max-uplift-ladder.md` and bead `swarm-a5w9.6`
(epic `swarm-a5w9`). This is folded in **before the first training step**, so the criteria below
remain pre-registered rather than reconstructed after a result. The original text above is unchanged.

**Added arm.** **A6 — LoopCD sweep** (ω = 0 / 0.15 / 0.25), run and reported as an arm under
`swarm-a5w9.3` with the same parity, control and equal-compute rules as A2–A5. It is a sweep, not a
single cell: a direction may not be claimed from one ω.

**Added ladder rungs (order fixed, each gated).** After the loop arms conclude:

1. **FWSP capability edits** — agentic-coding / tool-use / stopping-recovery directions probed on
   BF16, compiled as removable overlays; faint-trace test first; one capability at a time; G0 probe
   AUROC, G1 behavioural, G2 subset gates; keep or roll back each edit.
2. **Ghost Rows habit edits** per role (terseness, caution, tool discipline).
3. **Quantization-recovery overlay** so any uplift survives Q6_K/Q4 serving.
4. **Distillation / SFT from a stronger teacher only if the edits plateau** — a **separate
   decision** (data provenance and LFM Open License check) that is not implied by this plan.

**Ratchet stop rule (applies to every rung).** Re-probe after each kept edit; **stop when the paired
eval CI includes zero or a regression gate trips.** A rung that does not clear its own gate does not
license the next one.

**Added eval gates** (from `04`), all paired and equal-compute:

- *Intelligence*: GPQA Diamond, AIME, MATH-500, MMLU-Pro subsets.
- *Agentic*: tool-call success, multi-turn task completion, stopping behaviour.
- *Agentic coding*: a small frozen coding subset (HumanEval+/LiveCodeBench style), paired bootstrap,
  with a gross-loss cap.
- *No-regression*: IFEval / IFBench drop cap; thinking-token budget tracked.

**Unchanged.** G0 / G1 / G2 numeric criteria, the four kill criteria, the ±2.0 practical floor, the
paired-CI decision rule, the frozen-eval-set hash requirement, and the equal-compute accounting.

---

## AMENDMENT 2 — 2026-12-06, before any training or tool-access eval

**Reason.** Tom's isolation rule, added to `03-eval-discipline.md` ("## Isolation rule") and tracked as
`swarm-a5w9.7`. Folded in before any tool-access evaluation runs, so the rule is part of the
pre-registered design rather than a patch applied after a result looked alarming.

**The rule.** Any time LFM3 is given tools that could harm the system — shell, filesystem, network,
code execution — **the agent harness and the tool execution run inside a Docker container**. The model
itself need not be containerized; it is served over loopback and is not the actor. **No tool access to
the host filesystem, host shell or host network from outside the container.** Benchmarks that supply
their own isolation (a containerized harness) satisfy this and are preferred where they exist.

**What it constrains in this programme:**

- **Agentic and agentic-coding eval rungs** (ladder rungs 2–3 in `04`, and the coding subset in the
  eval gates) are **container-scoped**. A tool-call success rate measured with host tool access is not
  a valid measurement and is not reported as one.
- **The container is the workspace**: only the task directory is mounted, network is disabled by
  default, and results leave as files collected by the harness — not by asking the model's tools to
  fetch anything.
- **Leak tests are separate from capability tests.** "The model called the tool successfully" and "the
  harness could not reach the host" are different claims. The second needs its own deliberate attempt
  to reach a host path / host network that must fail, and it is recorded as a gate, not inferred.
- **Non-tool evals are unaffected** — GPQA/AIME/MATH-500/MMLU-Pro and IFEval/IFBench are single-turn
  text with no tools.
- **Anything measured before this amendment that involved host tool access is declared out of scope**
  and re-run under isolation if it is to be quoted.

**Unchanged.** G0/G1/G2 criteria, kill criteria, equal-compute accounting, the frozen eval set.

---

## AMENDMENT 3 — 2026-12-06, after G0, before any training

**Reason.** The G0 spike (`ea62917ab5`, merged `7d4aa8a5d4`, report
`docs/experiments/spike-G0.md`) measured the model and corrected two premises in this document, plus
one inherited constraint. Recorded before the first training step so the compute accounting is right
when a claim is made.

**1. The model has 24 layers, not 28 — corrected budget.** `config.json` gives
`num_hidden_layers: 24`; vaultpls's "28-layer" figure is the *duplicated* looped model (24 + 4). The
corrected layer-passes per generated token:

| arm | corrected | earlier (wrong) |
|---|---|---|
| A0 stock | **24** | 28 |
| A1 / A2 / A4 / A5 at T=2 | **28** | 32 |
| A2 at T=3 | **32** | 36 |

Pairings that compared like with like remain valid, but the baseline row above is the one to quote.
**Any equal-compute claim made against the old numbers is void** — none was made.

**2. The G0 tolerance is tighter than the instrument, and that is now stated.** The stock
sdpa-vs-eager bf16 floor measured **max|Δ logit| 1.31** and **KL 0.0019** — 26× and ~2× the
pre-registered thresholds. G0 passed because T=1 is *bit-identical* (0.0), not because 0.05 is a
generous band. Read the thresholds as **"must be exact"**; a future non-zero difference inside 0.05
would not be evidence of correctness.

**3. Per-pass conv state is mandatory for every trained arm.** The decision and its two independent
measurements are in `spike-G0.md` §4. In short: a shared conv module is **structurally** invalid
(`slow_forward` branches on cache state, so pass 2 of a prefill takes the decode branch), `exclude`
is consistent but an unnecessary scope reduction, and `half_step` is residual scaling that composes
with per-pass rather than replacing it. A trained adapter must therefore duplicate the block's state
slots with distinct `layer_idx`, or add an explicit pass dimension to the cache.

**4. Baseline provenance is part of the number.** The parity base is the local **FP8 checkpoint
dequantized to bf16** (source sha256 `9cb2a234…`, exact E4M3 requantisation round-trip, 0
mismatches) — **not** the vendor BF16 release, which exists here only as GGUF. An arm that compares
against a vendor BF16 baseline is comparing different weights, not a different method.

## AMENDMENT 4 — 2026-12-07, before any training run

**1. Contamination is defined as an exact n-gram, not a similarity ratio.** The corpus-vs-eval
criterion in the original text ("overlap must be 0") was implemented with a 13-word shingle
**Jaccard ≥ 0.80** detector, and that detector cannot fire on short prompts **by construction**: a
shared run of N words out of two prompts of length L each scores at most N/(2L−N), so a 17-word
verbatim overlap between two ~40-word prompts is ~0.27. The rule is now:

> **A corpus document is contaminated if it contains any 13-word verbatim run from an eval prompt**
> (normalised: lowercased, whitespace collapsed). Jaccard remains a reported secondary statistic,
> never the gate.

**2. The threshold change is caused by a measurement, not by a worry.** An independent check (not
the dedup code: normalised corpus written one document per line, then `grep -F -f` over eval n-grams,
with a positive control in the same run) found **6 eval items** sharing a ≥13-word run with the
corpus, **3** at ≥16 words and **1** at ≥20 words — while **0** of 150 full prompts appeared
verbatim. The worst case is `math500:test/precalculus/1201.json`, whose equation setup shares
**17 identical words** with a corpus document.

**3. What this changes in practice:** affected corpus documents are dropped, the packed shards and
their digests are regenerated, and the residual is re-verified as 0 under the n-gram rule. The eval
set is untouched (`sha256 28194a6d…aab`), and no arm, gate, threshold or floor in this document
changes.

**4. The general lesson, recorded because it will recur:** a detector that reports 0 has told you
about itself until a positive control proves it could have reported otherwise. The first version of
the independent check *failed its own control* (lowercased needles against raw JSON), which is the
only reason the second version's `0 full prompts` is worth anything.

## AMENDMENT 5 — 2026-12-07, before any training run

**1. The box evaluation set is `eval/lfm3-eval-v2.jsonl`, frozen at N = 1,041.** All 500 MATH-500
items and all 541 IFEval items, no sampling; `sha256 e9876ab8…a3bdda`, 429,060 bytes; sources pinned
(`HuggingFaceH4/MATH-500 @ 6e4ed1a2…`, `google/IFEval @ 966cd895…`). The 200-item v1 set is
**unchanged and still frozen** (`28194a6d…aab`) and every v1 item id is present in v2 (200/200, 0
missing), so v1 remains the comparable baseline for work already measured.

**2. Why: the instrument could not see the floor.** A paired test at two-sided α = 0.05 and 80 %
power resolves `delta = 2.8016 · σ_d / √N`. At N = 200 the plan's own statement was "~5 points"; at
N = 1,041 the same σ_d gives **2.19 points**, a 2.28× improvement. **σ_d is not measured anywhere in
this repo** — the ratio is the honest statement, and the formula is there so a measured σ_d replaces
it.

**3. The margin is thin and is recorded as thin.** +2.0 is only **~9 % inside** the detection
threshold at N = 1,041; ~1,250 items would put +2.0 exactly at the threshold, and a paired-difference
variance 10 % worse than implied makes the detectable difference 2.41, at which point +2.0 is
invisible again. v2 removes the *known* limit; it does not buy margin. Any result between 2.0 and
2.5 points is therefore reported as "at the edge of resolution", never as a clean win.

**4. v2's task mix differs from v1's: 48 % math (500/1,041) against v1's 70 % (140/200).** Paired
arm comparisons *within* v2 are unaffected — both arms see the same mix. But a v1-total against a
v2-total comparison confounds mix with capability, so: **score v2 totals against v2**, and use the
v1 subset *inside* v2 when a like-for-like number is needed.

**5. Training data may not contain any v2 item text either.** Amendment 4's 13-word rule now runs
against **v1 ∪ v2**, on the union rather than on v2 alone, so the rule holds whichever file a reader
points at.

## AMENDMENT 6 — 2026-12-07, before the first training step of any arm

**Reason.** `swarm-a5w9.3` says "pre-register criteria first". A0–A5 have identities, G0/G1/G2 and
kill criteria, but A3's *control equivalence*, A4's *equal-compute definition* and A5's *truncation
window and collapse thresholds* were still prose in the bead. Those three decide whether a result is
interpretable, so they are fixed here before any training step. Nothing above is changed: G0, G1,
G2, the kill criteria and the ±2.0 floor all stand.

**1. The eval set for every arm is `eval/lfm3-eval-v2.jsonl`, N = 1,041,
`sha256 e9876ab806bc84fd281f71b31475da7284f2a4b51ed730bc2505cd33a0a3bdda`.** Declared here, before
the first training step, per the measurement rule. No arm may be scored on a different file, and the
v1 subset inside v2 is used only for the like-for-like comparisons Amendment 5 §4 describes. The
power caveat is unchanged: +2.0 is ~9 % inside the detection threshold at this N, so a result in
2.0–2.5 points is reported as "at the edge of resolution".

**2. A3 (d1 LoRA control) — equivalence, and what it is a control FOR.** Trainable-parameter count
matched to A2 within **±5 %**, same data, same step count, same optimiser, same schedule; the
matched count is recorded before training, not after. A3 is a control for one specific claim: that
A2's gain is not disguised weight-delta LoRA. So two tests, both required:
  - **Structural:** A2's trainable tensors are gates and low-rank mixers *at the block boundary*
    only. A static check asserts **zero trainable parameters inside the looped block's own Linear
    modules**. If that check fails, the arm is mislabelled and the run is void.
  - **Dynamic:** zeroing the adapters must reproduce A1's logits within G0's tolerances
    (100 % top-1, max|Δlogit| ≤ 0.05, KL ≤ 1e-3). This is the same test G0 already applies, run at
    the end of training rather than at the start.
**Reporting rule:** if A3 gains as much as A2, the A2 result is reported as "gain available via
weight-delta LoRA at matched parameters", never as a loop-adapter effect.

**3. A4 (branched T2) — learned offset and gate, and the equal-compute definition.** The branch is
`h` and `h + δ(h)` with δ a learned MLP and a learned gate mixing the two; branch occurs before the
second pass. **Equal compute is matched total layer-passes, not matched steps**: a step of A4 costs
strictly more than a step of A2, so A4's step count is reduced by its own measured branch factor
until total layer-passes match A2's. The branch factor is measured on the box and recorded with the
run; a sweep entry point that ran unmatched passes is void.
**Use tests (all three required before G2 is read):** gate entropy above the threshold declared at
run time, δ norm non-trivial (not collapsed to the identity), and G2's paired test excluding zero
at the ±2.0 floor. A4 losing to A2 at matched passes is a **finding** and is reported as such.

**4. A5 (persistent T2) — what is fixed now.** `h1_in = α·h1_prev + δ(s)`, α learned with a small
init (≈0, so the untrained arm does not diverge from A1's behaviour), **truncated BPTT window fixed
at 256 tokens** (the bead's 128–512 range, decided here so it cannot be tuned after a result), reset
at **document boundaries** — never mid-document, because a state carried across documents is a
different experiment. Collapse is declared in advance and is a kill, not a discussion: α → 0 within
tolerance, gate entropy → 0, or persistence ≤ branched at matched compute.

**5. Training budget, declared, at the conditions actually measured.** seq **4096**, accum 2, bf16,
**20 M tokens per arm**, full fine-tune of adapters only. Measured on the rented RTX 4090 at
$0.4167/hr: **0.506 h and $0.2109 per arm**; four arms ≈ 2.02 h and ≈ $0.844, inside a ~$2/4 h
envelope. seq 4096 peaks at 17,411 MiB of 24,083, leaving ~6.6 GiB for optimiser state — so the
budget is a measurement, not a hope. If an arm cannot reach 20 M tokens inside the envelope, the
arm is reported as **short by the recorded token count**, not silently rescaled.

**6. Two seeds per arm, mandatory.** A one-seed gain is reported as **unreproduced** (kill
criterion 4). Seeds are declared with the arm, not chosen after the first result.

**7. An arm that fails identically across every candidate is an instrument failure.** If all arms
fail the same eval items in the same way, the subject is the harness, the prompt or the budget, and
the comparison is void until that is fixed. This is the rule that already caught `format 0/2`
scoring 0 for all four quants.

**8. The trainer must consume the packed corpus, and must say so.** `train_a2.py` is `SMOKE_ONLY`
by its own label and generates synthetic arithmetic sequences; it may not produce a number quoted
against these criteria. A run is admissible only if its artifact records which shard set was read,
the token count consumed, and a digest of the manifest.
