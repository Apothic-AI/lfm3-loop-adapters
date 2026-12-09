# Stage 1 — eval set frozen, A2 training loop proven

Bead `swarm-a5w9.3`, arm **A2** (loop T2, per-pass conv state). Run date 2026-12-06.
**This is a smoke run, not a training run, and no capability claim may be made from it.**
Base commit for this work: `cac5d7c4bc` (Amendment 3).

---

## 1. Eval set frozen BEFORE any training step

Required by `PRE-REGISTRATION.md`: the item file, its count and its `sha256` are recorded
before the first training step, and every arm is scored on that exact file. A dataset *name*
is not a frozen set — it resolves to whatever the hub serves that day — so the set is
materialised in the repo and its bytes are its identity.

| field | value |
|---|---|
| file | `eval/lfm3-eval-v1.jsonl` |
| items | **200** = 140 MATH-500 (reasoning) + 60 IFEval (instruction-following) |
| seed | **20261206** (IFEval used seed+1), proportional stratified sample without replacement |
| sha256 | **`28194a6d8fb2b67c6b962798428f6ace824d6756e13fea3d1c025052ce369aab`** |
| bytes | 81200 |
| manifest | `eval/lfm3-eval-v1.manifest.json` |
| commit | `d30522da99` |

Re-running the freeze reproduces the identical `sha256` (checked, not assumed), so the sample
depends only on the seed and the pinned revisions.

**Sources pinned by revision, licence evidence rather than label:**

| component | split | population → sampled | revision | licence |
|---|---|---|---|---|
| `HuggingFaceH4/MATH-500` | test | 500 → 140 | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` | MIT via upstream `hendrycks/competition_math` (`71b758ec`) |
| `google/IFEval` | train | 541 → 60 | `966cd89545d6b6acfd7638bc708b98261ca58e84` | apache-2.0 (declared) |

The MATH-500 mirror declares **no** licence field. That silence is recorded as silence with the
upstream MIT cited — not upgraded into a grant — because redistribution of the item text rests on
the upstream terms, not on a grant from the mirror.

Stratified by MATH subject and by IFEval instruction family; achieved vs population composition is
in the manifest (e.g. Algebra 35/140 sampled against 124/500 population). No substitution was made
or needed.

**Docker isolation rule** (`03-eval-discipline.md`): it governs agentic/tool-use evals. Neither
task here is agentic, so it does not apply — recorded as a scoping decision, not an omission.

The scorer is a stage-2 deliverable and **may not change the item set**.

---

## 2. What "A2" is here, and the three design choices that matter

`scripts/train_a2.py`, reusing `scripts/loop_model.py` unchanged in behaviour.

| property | value |
|---|---|
| arm | A2: frozen base + gated-workspace adapter, block re-run T=2 |
| block | layers **8–11** = `[sliding_attention, conv, full_attention, conv]` |
| conv state | **per_pass** — duplicated block modules with fresh `layer_idx` |
| layer-passes per token | **28** (Amendment 3's corrected figure; stock is 24) |
| trainable parameters | **135,170** |
| base parameters | 1,728,801,536, **all frozen** (0 with `requires_grad`) |

Three choices worth stating because they decide what the smoke can and cannot show:

1. **Per-pass conv state is structural.** The plan duplicates the block modules with distinct
   `layer_idx`, so pass 2 owns its own conv window and KV slots. A shared conv module is invalid,
   not merely inaccurate (spike-G0 §4): `slow_forward` branches on cache state, so pass 2 of a
   prefill would take the decode branch.
2. **The adapter initialises to the training-free bar.** `alpha` starts at 0.5 (the vaultpls
   half-step), the gate starts at exactly 1.0, and the low-rank mixer is zero-initialised. So
   step 0 computes arm **A1**, the training-free looped variant — which is the arm A2 has to beat
   at equal layer-passes. Any later gain is measured from that point, not from stock.
3. **A2 is kept separable from A3.** The trainable parameters are gates and a low-rank mixer *at
   the block boundary* — never deltas on the block's own linear weights. A3 is the matched d1 LoRA
   control; if A2's gains came from weight-delta LoRA the two arms would be measuring the same
   mechanism.

`forward_looped` was changed and the change matters: it carried a hard `@torch.no_grad()`
decorator, which would have made the adapter silently untrainable. Gradient tracking is now an
explicit `enable_grad` argument, off by default, so inference callers are unaffected.
**Regression check after that change: G0 still 0.0 on all three metrics** (`.artifacts/g0-regress.json`),
so the merged G0 result is not disturbed. **[SCOPE CORRECTED 2026-12-06: that re-check ran 1 prompt ×
16 positions = 16 positions, not the full 128 × 8 = 1024 gate. See §9.]**

---

## 3. Controls — including one that caught a real mistake

| control | result |
|---|---|
| base really frozen | 0 of 1,728,801,536 params require grad |
| adapter gradients live | 8 adapter params; **all 8 non-zero after one optimizer step** |
| checkpoint reload | **exact**, max abs Δ logit 0.0, top-1 1.000 |
| loss moves | 1.005 → 0.382 (reported, not asserted) |

**The gradient control initially failed, and the failure was mine, not the code's.**
It asserted all-nonzero gradients at step 0 and reported `a0.down.weight` and `a1.down.weight`
as dead. The cause is the standard low-rank init: `up` is zero-initialised, so
`d(loss)/d(down) ∝ up = 0` on the very first backward. That is the init, not a broken path — an
all-nonzero-at-step-0 assertion fails on a perfectly good adapter. The control is now
**two-phase**: it records the expected step-0 zero, takes one optimizer step, and then demands
every parameter be live. That is a stronger check than the original, because it also proves the
low-rank branch is actually wired rather than skipped.

---

## 4. Smoke run numbers

200 steps plus the one instrumented control step = **201 optimizer steps**, batch 1, seq_len 384,
AdamW lr 1e-3 on the adapter only.

| metric | value |
|---|---|
| tokens | 76,800 |
| wall clock | **34.9 s** (training loop only) |
| throughput | **2,199 tokens/s** |
| loss start | 1.0050 |
| loss end | 0.3820 |
| loss mean first 10 → last 10 | 0.750 → 0.358 |
| peak VRAM allocated | **5,065 MiB** |
| free VRAM after training | **262 MiB** |

**What the loss drop does and does not mean.** The training data is deliberately trivial synthetic
arithmetic (seed 99991, disjoint from the eval seed) whose only job is to make a loss move so the
plumbing is exercised. A drop from 1.0 to 0.38 on template repetition is **memorisation of a
template**, not learning, and it says nothing about A1 or G1.

---

## 5. Card state (one GPU; nothing else loaded)

| point | free / used MiB | SM clock | power | temp |
|---|---|---|---|---|
| before load | 5675 / 179 | 210 MHz | 4.09 W | 52 °C |
| after load (bf16 base, 3.46 GB) | 2253 / 3601 | 2130 MHz | 22.26 W | 53 °C |
| after training | 262 / 5592 | 2160 MHz | 57.66 W | 72 °C |
| after run | 852 / 5002 | 2160 MHz | 64.09 W | 72 °C |

**The VRAM ceiling is now the binding constraint for stage 2.** Batch 1 at seq 384 with the
duplicated block peaks at 5,065 MiB and leaves ~262 MiB free. There is no room for batch > 1 or a
longer sequence without a mitigation. Options, in order of preference: shorter sequences with more
steps, gradient accumulation to keep the effective batch, or gradient checkpointing on the frozen
base (which trades ~2× compute for activations). This is a planning number, and it is the reason
stage 2's configuration should be decided against a measured ceiling rather than assumed.

---

## 6. Checkpoint round-trip

Saved to `.artifacts/a2-smoke/adapter.pt` (544,141 B): per-pass adapter state dicts plus the
config needed to rebuild them (`rank`, `hidden`, `alpha_init`, block, T, conv_mode).

Reload path: build a **fresh** plan and fresh adapter modules, load the saved state dicts, forward
the same batch — **max abs Δ logit 0.0, top-1 agreement 1.000**. A saved adapter that cannot be
loaded is not a checkpoint, so this is asserted rather than reported.

Note the checkpoint contains the adapter only. The base is a frozen, identified artifact
(`spike-G0.md` §3 provenance) and is not duplicated into every checkpoint.

---

## 7. Throughput → stage-2 wall clock (arithmetic, not a promise)

At the measured 2,199 tokens/s (fwd+bwd, batch 1, seq 384, looped T=2):

| token budget | estimated wall clock |
|---|---|
| 1 M | ~7.6 min |
| 5 M | ~38 min |
| 10 M | ~76 min |

Four arms (A2, A3, A4, A5) plus the A6 LoopCD sweep at ω = 0 / 0.15 / 0.25 is therefore a
multi-hour serial commitment on one GPU, before any eval. Stated so stage 2 can be scoped against
a measurement instead of a guess — and note throughput was measured at batch 1, so the estimate has
no batching headroom in it.

---

## 8. Non-claims

- No capability, quality or benchmark claim. Not for A2, not for the loop, not against A1.
- The loss figures are a plumbing indicator on synthetic data.
- G1 is untouched: the paired CI against **A1 at equal layer-passes** with the ±2.0 practical
  floor remains the gate, and the four kill criteria apply.
- One seed, one configuration, 200 steps. Nothing here reproduces.

---

## 9. Amendment — 2026-12-06, scope of the G0 regression re-check

§2 records that the post-`enable_grad` regression check left "G0 still 0.0 on all three metrics".
True of the artifact, but the **scope was 1 prompt × 16 positions = 16 positions**, not the
pre-registered 128 × 8 = 1024. The sentence as first written reads as a full-gate repeat to anyone
who does not open the JSON, so the original text is kept above with a dated marker rather than
rewritten.

What the check supports: the `enable_grad` change is numerically inert on the path exercised, and
its zeros are exact. What it does **not** support: a full 1024-position re-run of G0 after that
change — none was performed. The merged G0 result stands on its own full-gate run (Amendment 3,
`7d4aa8a5d4`); this re-check is a smoke-scope instrument check, not a replacement for it.

Raised by `lfm3-leader` on landing (merge `7bd4deb3fb`), which independently recorded it as a
16-position re-check.
