# Spike G0 — looped layers 8–11 on LFM3-1.7B, and the conv-state decision

Bead: `swarm-a5w9.2` (gate G0 of `swarm-a5w9`). Branch `ft/loop-spike`.
Run date 2026-12-06. All numbers below were produced by the scripts committed
beside this file and are reproduced from one command (§6).

---

## 1. Verdict

**G0 passes, exactly, and the conv question is settled: use per-pass conv state
(duplicated block modules).** Sharing a conv module across loop passes is not
merely inaccurate — the second pass takes the layer's *decode* branch, so a
shared-conv model cannot be evaluated at all consistently. Excluding conv from the
loop is unnecessary, because per-pass duplication already reaches the stock
bit-identical floor.

| G0 criterion (pre-registered) | required | measured |
|---|---|---|
| top-1 agreement | 100 % | **100 %** (1024/1024) |
| max abs Δ logit | ≤ 0.05 | **0.0** |
| KL(stock ‖ loop) | ≤ 1×10⁻³ | **0.0** (mean and max) |

Positions: 128 × 8 fixed prompts = 1024. T=1, adapter off (no adapter exists in
this spike, so "adapter off" is trivially satisfied).

---

## 2. What was actually built, and what the parity number means

`scripts/loop_model.py` transcribes `Lfm3Model.forward` from the checkpoint's own
`modeling_lfm3.py` and replaces the single pass over `self.layers` with a **layer
plan** that can re-enter a block (default layers 8–11, `BLOCK_START=8`,
`BLOCK_END=11`). A plan entry may carry `residual_alpha`, giving the vaultpls
"half residual step" as a knob orthogonal to state handling.

At T=1 the plan is the stock 24-layer order, so **0.0 is the correct answer, not a
lucky one**: the same modules run in the same order with the same masks, so the
computation is bit-identical. The parity claim is therefore about the
implementation, as the brief required — not about bf16 determinism.

That distinction is load-bearing here, because the instrument's own noise floor is
**larger than the gate's tolerance**:

| control | top-1 | max abs Δ logit | KL mean |
|---|---|---|---|
| stock vs stock, repeated (same path) | 1.000 | 0.0 | 0.0 |
| T=1 with the block **cloned** and re-indexed | 1.000 | 0.0 | 0.0 |
| block residual scaled ×0.5 (must move) | 0.804 | 9.94 | 0.136 |
| stock under sdpa vs under eager (bf16 kernel floor) | 0.973 | **1.31** | **0.0019** |

The bf16 kernel floor is **26× the 0.05 tolerance** on max Δ logit and ~2× the
KL tolerance. So a looped path that differed from stock by any non-zero amount
would have failed this gate for reasons that have nothing to do with the loop. The
gate is passable only because the T=1 plan is exactly the stock computation, which
is precisely the property G0 is supposed to certify. Recorded so nobody later reads
"0.05" as "a tolerance bf16 noise could hide in" — it is stricter than that.

The ×0.5 sensitivity control demonstrates the harness can move when the model
moves, so the exact zeros above are measurements, not a broken comparison.

---

## 3. Checkpoint provenance — which bytes the baseline came from

The only PyTorch-format LFM3-1.7B on this machine is the **FP8** checkpoint; the
vendor BF16 weights exist only as llama.cpp GGUF, which `transformers` cannot load.

- Source: `~/Models/llm/LiquidAI/LFM3-1.7B-FP8/model.safetensors`
  sha256 `9cb2a2341b4fcd625978a9f7bac4e02f86a7ac75d7f07345eff95fe02bf3b2cc`
- Scheme: compressed-tensors `float-quantized`, block FP8 (E4M3), symmetric,
  128×128 blocks, BF16 scales; `Linear` targets only (conv/embeddings/norms/gates
  already BF16).
- Conversion: `scripts/dequant_fp8_to_bf16.py` →
  `w_bf16[i,j] = w_fp8[i,j] * scale[i//128, j//128]`; 116 tensors dequantized,
  170 copied. Output 3,457,635,448 B, written to `.artifacts/bf16/` (local disk;
  nothing was written to the external weights volume).
- **Verification**: `scripts/verify_dequant.py` requantises the dequantized weight
  back to E4M3 and demands exact equality with the stored FP8 values. E4M3 has a
  3-bit mantissa and BF16 has 8, so `w_fp8.to(bf16)` is exact and the round trip
  must be exact *iff* the block-scale index is right. This is what catches a
  transposed or offset scale table, which would otherwise produce a model that
  loads and runs and is simply wrong. Result: 0 mismatched elements.

**So the parity baseline is a dequantized FP8 base, not the vendor BF16 release.**
That is valid for a parity claim — both sides of every comparison use the same
weights — but it is not the same bytes the vendor ships, and a later arm comparing
against a vendor BF16 GGUF is comparing against different weights.

---

## 4. The conv-state question

### 4.1 Why this is not a prefill question (and why that matters)

`Lfm3ShortConv.slow_forward` has two branches. On **decode** it reads the cached
rolling window and appends `conv_in` — state advances one step per call. On
**prefill** it computes `self.conv(conv_in)` over the whole sequence and does not
read incoming state at all; it only *writes* a window for later decode.

Consequence: on a 128-position prefill, shared and per-pass conv state give
**identical logits**, and a prefill-only harness (such as G0 itself) cannot see the
conv question at all. It only becomes observable token-by-token. This is why the
conv experiment is run in decode and scored on consistency properties.

### 4.2 Two independent consistency measurements

**(a) Cache-write consistency** — prefill with `use_cache=False` vs
`use_cache=True` over the full sequence. Writing state must not change the forward.
This separates "the cache write path perturbs prefill" from "decode advances the
window twice".

**(b) Prefill-vs-decode agreement** — full prefill of N tokens vs prefill of c
tokens plus one decode step, at c ∈ {64, 96, 127}, over all 8 prompts. Stock has
this property; a looped model must keep it.

| variant | (a) cache-write Δ | (a) top-1 | (b) prefill↔decode max Δ |
|---|---|---|---|
| stock (reference floor) | 0.0 | 1.000 | 1.06 |
| **T=2 per-pass** | **0.0** | **1.000** | **0.88** |
| T=2 per-pass + half-step (α=0.5) | 0.0 | 1.000 | 1.19 |
| T=2 exclude conv from loop | 0.0 | 1.000 | 0.75 |
| T=2 **shared** conv module | **11.34** | **0.744** | **4.43** |

Reading it:

- `shared` fails **both** tests and fails (a) catastrophically. The mechanism is
  structural, not numerical: `slow_forward` chooses its branch on
  `past_key_values.has_previous_state(layer_idx)`, which pass 1 has just set, so
  pass 2 of a *prefill* enters the decode branch with a multi-token tensor. The
  conv layer has no notion of "which loop pass am I", so a shared conv module
  cannot be re-entered correctly at all with the stock layer implementation.
- `per_pass`, `half_step` and `exclude` sit **at the stock floor** (0.75–1.19 vs
  1.06). The stock row is the instrument's bf16 floor for comparing a multi-token
  prefill against a single-token decode step, so all three are indistinguishable
  from the reference — none of them breaks prefill↔decode agreement.

### 4.3 Decision

**Recommend per-pass conv state** (block layers duplicated with fresh `layer_idx`,
so each pass owns its own conv window and KV slots — the static 28-layer
construction vaultpls actually ships).

Reasons, in order:

1. It is the only variant that is consistent on both measurements while keeping
   the conv layers inside the loop.
2. `exclude` is consistent too, but it changes the model: the block's conv layers
   run once. That is a scope reduction, and §4.2 shows it is *not needed* to keep
   consistency, so there is no reason to accept the reduction.
3. `shared` is disqualified outright — not marginal, 4.2× the floor on decode and
   an outright broken prefill.
4. `half_step` is **not an alternative to any of these**. It is residual-magnitude
   scaling (α per pass), orthogonal to state handling; vaultpls uses it *together
   with* per-pass duplication. Anyone reading the three options as a menu should
   note that two of them compose and one is invalid.

### 4.4 What the trained arms inherit as a constraint

- **Per-pass state is mandatory, and it means duplicating modules with distinct
  `layer_idx`.** A gated-workspace adapter that re-runs the block must therefore
  either (i) duplicate the block's state slots while keeping one weight set, or
  (ii) implement an explicit "pass" dimension in the cache. Silently re-entering
  one module is wrong for conv *and* would double-append KV for the attention
  layers (`past_key_values.update` appends per call).
- The loop block **must not be specified as "the last 4 of 28 layers"** — see §5.

---

## 5. Two factual corrections the downstream arms depend on

1. **The model has 24 layers, not 28.** `config.json` gives
   `num_hidden_layers: 24`; vaultpls's "28-layer model" is the *duplicated* looped
   model (24 + 4). `PRE-REGISTRATION.md`'s compute budget ("28 layers and a
   4-layer loop block", A0 = 28 layer-passes) is therefore wrong at the base: stock
   is **24** layer-passes, T=2 is **28**, T=3 is **32**. The equal-compute
   comparisons (A1 32 vs 32 etc.) stay internally consistent, but A0 = 28 would
   overstate stock by 4 passes.
2. **Block 8–11 is `[sliding_attention, conv, full_attention, conv]`** — half the
   block is conv, which is why this question was load-bearing rather than academic.
   Layer 8 = sliding-window attention, 9 = short conv, 10 = full attention,
   11 = short conv.

---

## 6. Reproducing, card state, and one vendor defect

```
.venv: /workspace/lfm3/.venv   (torch 2.14.1+cu130, transformers 5.19.0)

python scripts/dequant_fp8_to_bf16.py --out .artifacts/bf16        # ~3.4 GB, local disk
python scripts/verify_dequant.py --out .artifacts/bf16             # exits 0 = faithful
python scripts/g0_parity.py --out .artifacts/g0.json               # writes every number above
```

Eval set digest (sha256 of the 8×128 token ids): `8d529264cfea89b5a168858010019ba12d4b8becda221f9be8f14901d299b079`.

**Card state** (RTX 4050 Laptop, 6 GB; one GPU, no server on 30000/30001):

| point | free / used MiB | SM clock | temp |
|---|---|---|---|
| before load | 5675 / 179 | 210 MHz | 45 °C |
| after load (bf16, 3.46 GB) | 2254 / 3600 | 2130 MHz | 47 °C |
| after run | 5538 / 316 | 2565 MHz | 62 °C |

Cards state is quoted from the same `.artifacts/g0.json` run as every other
number here; the ambient temperature moves a few degrees between runs, so rows from
different runs are not interchangeable.

**Vendor defect found while building the decode path** (`scripts/compat.py`,
probe in `scripts/probe_decode.py`): stock decode under transformers 5.19 **raises**
with no loop code involved —

```
RuntimeError: The size of tensor a (8) must match the size of tensor b (7)
  in Lfm3ShortConv.slow_forward
```

`update_conv_state` returns `cat([window, conv_in])` (8 wide) while
`slow_forward` multiplies it by the 7-wide conv kernel. It does not bite when
`causal_conv1d` is installed (fast path), but it is not installed here, so
`slow_forward` is always taken. The shim truncates the return to
`conv_kernel_size` in the non-`record_past` case, which is lossless because the
cache has already stored exactly that tail. Two things are worth carrying:

- the patch **must** target `LinearAttentionLayer`, not
  `LinearAttentionCacheLayerMixin` — the concrete class defines its own
  `update_conv_state` and shadows a patch on the mixin. A first attempt patched the
  base class, silently did nothing, and stock decode kept raising; the harness now
  measures the post-patch result instead of trusting the patch call.
- after patching, **stock decode agrees with stock prefill** (max Δ 0.56, top-1
  match), which is the condition that licenses every decode number in §4.

---

## 7. What this spike did not establish

- No generation quality, no benchmark, no capability claim. G0 is a parity and
  plumbing gate; T=2 divergence from stock (top-1 0.740, max Δ 13.1, KL 0.246 at
  α=1.0; top-1 0.862, max Δ 8.08, KL 0.067 at α=0.5) says the loop *changes* the
  model, not that it improves it. The bar for that is G1 against arm A1.
- The conv decision is established for this block (8–11) on this checkpoint. A
  different block or a trained adapter could in principle change the picture, but
  the mechanism in §4.2(a) is structural and would apply to any block containing a
  conv layer.
- Numbers are one seed, 8 prompts, 128 positions. Per the space rule, no direction
  is claimed from a single cell; the conv conclusion rests on 24 decode cells per
  variant (8 prompts × 3 cutoffs) plus the independent cache-write measurement.
