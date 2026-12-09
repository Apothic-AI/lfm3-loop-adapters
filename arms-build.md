# The arm layer, the real trainer, and the corpus transfer — what was built

**Written 2026-12-07 on `ft/arms-build`, before any rented run.** This records what
`swarm-a5w9.3` asked for, what now exists, what the gates measured, and — the part that
matters most for a rental decision — what is still unverified.

Authority for every criterion below is `PRE-REGISTRATION.md`; Amendment 6 in particular
fixes A3's control equivalence, A4's equal-compute definition, A5's window and collapse
criteria, the eval file, and the token budget. Nothing in this document overrides it.

## What exists now

| file | what it is |
|---|---|
| `scripts/arms.py` | A1–A5 behind one interface: `build_arm(model, arm=...)` returns plan + trainable params + metadata + collapse/branch statistics |
| `scripts/train_arm.py` | the real trainer: memory-maps `data/packed`, records shard set, manifest digest, tokens consumed, layer-passes, card state |
| `deploy/sync_packed.py` | resumable, sha256-verified transfer of the 2.1 GB corpus |
| `scripts/check_arms.py` | structural gate (meta device, no GPU): 16 checks, each paired with a control |
| `scripts/check_arms_gpu.py` | dynamic gate (real bf16 checkpoint): zeroed adapters vs A1, 8 cases |
| `scripts/check_train_arm.py` | the trainer's refusals, exercised: 9 cases |
| `scripts/check_packed_transfer.py` | transfer copy/resume/verify/refuse on the real shards: 6 cases |
| `docs/experiments/arms-build.md` | this file |

Changed: `scripts/loop_model.py` (a `PlanEntry.pre_hook` — a pass can now read a
different input, which A4 and A5 both require), `scripts/train_a2.py` (the adapter's
residual is computed in the base dtype — see "defects the controls caught", D1),
`deploy/smoke_box.py` (`build_arm` delegates to `scripts/arms.py`, so the box smoke and
the trainer build the same arm).

## The arm layer, and the readings that had to be made explicit

`arm="a1"` is a first-class arm, not a flag: the training-free looped variant
(`residual_alpha=0.5`, no adapter). Amendment 6 §2's dynamic control is literally
"zeroing the adapters must reproduce A1", and a baseline that exists only inside a test
is a baseline nobody can rebuild.

A5's spec (`h1_in = alpha*h1_prev + delta(s)`, alpha ≈ 0) is implemented as a residual
on the current state:

    h1_in = h1 + alpha * m * (h1_prev - h1) + delta(h1)      m = sigmoid(theta), init 0.5

Read as an absolute map with a zero-initialised delta, `h1_in` would be **0** and the
untrained arm would be nothing like A1 — the opposite of what the pre-registration says
the small alpha is for. The algebra `alpha*h1_prev + (1 - alpha*m)*h1 + delta(h1)` is the
same object with the current state written out. This reading is a decision, not a
deduction: it is recorded here so a reader can reject it deliberately.

Declared collapse thresholds (module constants in `scripts/arms.py`, quoted by every
artifact; not tuned after a result):

| constant | value | meaning |
|---|---|---|
| `A5_ALPHA_COLLAPSE` | 1e-3 | `abs(alpha)` below this after training = collapsed (init is 1e-4, deliberately below it) |
| `BRANCH_GATE_ENTROPY_MIN` | 0.35 nats | half of ln 2; below = branch gate collapsed |
| `A4/A5` window | 256 tokens | truncated BPTT, fixed by Amendment 6 §4 |
| `PARAM_MATCH_TOL` | 5 % | A3 against A2's computed trainable count |

## Gates as measured

**Structural, `scripts/check_arms.py` — 16/16** (meta device, no weights, no GPU):

- A2 has **zero** trainable parameters inside the looped block's own Linear modules
  (96 block-layer parameters, 0 trainable). Controls: A3 shows 16 block-linear trainables
  (a detector that reported zero there would be blind), and unfreezing one block
  parameter is caught.
- A3's count is **131,072** against A2's **135,170** = **3.03 %** (LoRA on `q_proj` and
  `o_proj` of both passes, rank 4, chosen from 224 candidates). A2's computed count
  reproduces stage 1's measured 135,170 exactly.
- Refusal control: targets of 1,000 and a rank-capped 135,170 are both rejected.
- Rebuild is idempotent after `restore()`.
- Layer-passes/token: A1 28, A2 28, A3 28, A5 28, **A4 32**. Budget arithmetic turns
  20 M reference tokens into 20 M for A2 and **17.5 M for A4** at equal total
  layer-passes (560 M).
- A4 init == A1's half-step exactly; a nonzero delta moves the branch. A5 state is zero
  at a document start and its gradient is cut at the 256-token window.

**Dynamic, `scripts/check_arms_gpu.py` on the bf16 checkpoint — 8/8 cases behaved.**
G0's own 8 frozen prompts × 128 positions, imported from `scripts/g0_parity.py`.

| case | top-1 | max abs dlogit | max KL | expected | measured |
|---|---|---|---|---|---|
| A2 zeroed vs A1 | 1.0000 | 0 | 0 | pass | **exact** |
| A2 alpha=1.0 (control) | 0.7754 | 10.875 | 3.05 | fail | fail |
| A3 zeroed (lora_B=0) vs A1 | 1.0000 | 0 | 0 | pass | **exact** |
| A3 nonzero LoRA (control) | 0.9727 | 0.594 | 0.0073 | fail | fail |
| A4 init vs A1 | 1.0000 | 0 | 0 | pass | **exact** |
| A4 nonzero delta (control) | 0.9736 | 0.750 | 0.019 | fail | fail |
| A5 init vs A1 | 1.0000 | 0 | 0 | pass | **exact** |
| A5 alpha=1.0 (control) | 0.6982 | 12.83 | 5.47 | fail | fail |

**Trainer, `scripts/check_train_arm.py` — 9/9**: refuses a missing manifest, a partial
shard set, a wrong byte size, a corrupt shard under `--verify-shards`; runs (and records
`digests_verified: false`) when it did not verify; a dry run consumes no tokens and loads
no model; the manifest — not a directory listing — defines the corpus.

**Transfer, `scripts/check_packed_transfer.py` — 6/6**: 2.16 GB copied in **8.6 s
(320.7 MB/s)** and sha256-verified; a shard truncated to 200 MB finished the transfer in
**3.4 s** (resume, not restart); a single flipped byte fails verification (rc 4); a
destination manifest from another pack is refused (rc 5); an incomplete source is
CANNOT MEASURE (rc 3); and `train_arm.py --dry-run` against the transferred copy reports
the source's manifest digest and five shards.

## Defects the controls caught (all fixed, all recorded because they repeat)

**D1 — the A2 "off" state was not A1, by float arithmetic.** The adapter upcast the whole
expression to float32; A1's reference path adds in bf16. Measured: top-1 0.9785,
max|dlogit| **0.5**, KL **0.0113** — outside G0's tolerances, which Amendment 3 §2 says to
read as "must be exact". Fixed by computing the residual term in the base dtype (the
mixer stays float32, and is zero at init). Now exactly 0.0. Stage-1's smoke was re-run
after the change: round-trip still exact (`max|dlogit| 0`, top-1 1.0), all adapter
parameters live after one step, 2,126.8 tok/s at seq 384, peak 5,063 MiB (stage 1:
2,199 tok/s / 5,065 MiB).

**D2 — A4's and A5's first pass skipped the half-step.** `capture` stored the raw block
output and returned it uncombined, so pass 0 had no residual mix at all. Measured at init:
top-1 0.8564, max|dlogit| **8.56**, KL 1.97 — against an arm whose own docstring claimed
A1 equivalence. Fixed; now exactly 0.0, and `S5_control_capture_is_not_raw` pins the
regression (a capture that returns the raw block output fails the gate).

**D3 — building A3 twice in one process corrupted the second build.** A3's LoRA wrapping
mutates the model in place (the plan's first pass holds the model's own layers), so the
second build matched against a half-wrapped block and reported a spurious 6.06 %
param-match failure. Fixed with `ArmBundle.restore()`; the rebuild is now asserted
idempotent.

**D4 — `LoRALinear` created its parameters on the CPU while the base was on the card.**
First GPU forward died with `Expected all tensors to be on the same device`. Fixed by
creating the delta on the base's device.

**D5 — a refusal that said nothing.** `CannotMeasure` set `.code = 3` on a `SystemExit`
that carried a string, so the interpreter exited 3 **and printed nothing**. Caught as
`rc=3, said: ` (empty) in the trainer test. Now printed explicitly.

**D6 — a control that was wrong, not a code defect.** The first "matcher must refuse"
control used 10× A2's parameter count, which is reachable by scaling rank — so the matcher
was *right* to accept it and the control was measuring its own assumption. Replaced with
two genuinely unreachable targets.

## Measured training-path numbers (local tiny runs, real packed corpus)

seq 384 / accum 2 / 4 steps unless noted; `--max-steps` is why each is short, and the
artifacts say `short_by_tokens` rather than rescaling.

| arm | trainable | passes | seq | tokens | tok/s | peak MiB | loss first→last |
|---|---|---|---|---|---|---|---|
| A2 | 135,170 | 28 | 384 | 3,072 | 1,383.8 | 5,063 | 2.147 → 2.351 |
| A3 | 131,072 | 28 | 384 | 3,072 | 1,364.3 | 5,227 | 2.147 → 2.366 |
| A4 | 69,633 | 32 | **192** | 1,536 | 873.6 | 4,954 | 2.371 → 1.861 |
| A5 | 69,633 | 28 | 384 | 3,072 | 1,410.9 | 5,062 | 2.144 → 2.363 |

Every run recorded the five real shards, per-shard sequence counts, tokens consumed, the
manifest digest `92c02092…a424`, and card state before/after load (290 → 3,711 MiB used).

**A4 does not fit seq 384 on the 6 GB card** — it OOM'd at 5.31 GiB in use with 116 MiB
free, because its plan duplicates the block twice more than A2's (three copies: pass 0,
branch A, branch B). It trains at seq 192. This is a local hardware limit, not a property
of the arm, and it is the reason the local numbers above are not comparable across arms
by throughput.

The losses moving *up* over four steps are plumbing, not learning: lr 1e-3 constant,
AdamW warm-up, four steps on shuffled corpus windows. No capability claim is made or
implied by any row.

## Corpus transfer: decision and evidence

**Decision — ship the 2.1 GB with `deploy/sync_packed.py`; do not publish to a bucket.**
No bucket is configured for this corpus in this repo, and a bucket adds a credential plus
a second copy to keep in sync with `manifest.json`. rsync is already the transport the
runbook uses for the repo, it resumes, and it is now verified. Measured locally: 320.7
MB/s, resume after truncation in 3.4 s.

**Not verified: the WAN leg.** Every number above is a *local* rsync on one device. The
box-side rate, the effect of instance ingress limits, and the behaviour of a dropped SSH
session mid-shard are **untested** — no rental was made (the brief forbids it). The
script's remote mode is the same rsync command, and `--verify-only` exists so the first
thing a rented box does is prove the bytes, but "it should work" is not a measurement.

## What is NOT built, or NOT verified

1. **No box numbers, no rented run.** No arm trained at seq 4096, no 20 M-token run, no
   eval score, no `A2 vs A1` comparison. The 0.506 h / $0.2109 per arm figure in
   Amendment 6 §5 is the earlier smoke's projection; this trainer has not re-measured it.
2. **A4 at seq 4096 is unmeasured** — it did not fit the local card at 384, so nothing
   here says it fits 17,411 MiB of 24,083 at 4096. Its training step is the one most
   likely to be re-planned on the box.
3. **The WAN transfer leg** (above).
4. **Two seeds per arm** (Amendment 6 §6) — not started; it needs the box.
5. **A5/A4 collapse and branch statistics are recorded but not interpreted**: 4 steps is
   not a training result. A5's alpha moved 1e-4 → −3.4e-3 and its delta weight norm is
   0.44 after four steps; whether that is learning or drift is precisely what the arms
   exist to measure, and it is not answered here.
6. **No eval harness for the arms.** Amendment 6 §1 fixes the eval file (v2, N=1,041,
   sha256 `e9876ab8…`); scoring an arm requires a served model and is out of scope of
   this build.
7. **`train_a2.py`'s smoke was re-run, but stage-1's *numbers* are not re-established as
   comparable**: the adapter's residual arithmetic is now bf16, so its throughput and
   loss trace may differ marginally from the record. The round-trip control still passes
   exactly.

## Running an arm on the box (once a rental is authorised)

```bash
# 1. ship the corpus and PROVE it
deploy/sync_packed.py --src data/packed --dst root@<host>:/workspace/lfm3/data/packed
deploy/sync_packed.py --src data/packed --dst root@<host>:/workspace/lfm3/data/packed \
    --verify-only

# 2. one arm, 20 M reference tokens, seq 4096 / accum 2 (Amendment 6 §5)
python scripts/train_arm.py --arm a2 --model .artifacts/bf16 --data data/packed \
    --seq 4096 --accum 2 --tokens 20000000 --verify-shards \
    --out-dir .artifacts/arms/a2-seed1
# A4 is matched by layer-passes, so it gets 17.5 M tokens, not 20 M.

# 3. the gates, on the box, before believing a number
python scripts/check_arms.py --model .artifacts/bf16
python scripts/check_arms_gpu.py --model .artifacts/bf16
```

`train_arm.py` refuses to start on an incomplete or mismatched corpus (rc 3) and refuses
to continue past a non-finite loss (rc 4). `--verify-shards` costs one pass over 2.1 GB
and is the only way the artifact's `digests_verified: true` is honest.
