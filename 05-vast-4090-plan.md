# Vast RTX 4090 preparation — checklist and runtime estimate before any rent

Bead `swarm-a5w9.9`. **Nothing here authorises a rental.** Prep first; the boot smoke on the rented
box replaces every estimate in §3 with a measured number before any long stretch.

## Why the move

Local seq 384 cannot rank the arms. Two measured reasons:

1. **Resolution.** The eval is N = 200 paired items; at that size the test resolves roughly a
   5-point difference, against a pre-registered **+2.0 point** practical floor. The experiment as
   designed cannot see the effect it is trying to detect.
2. **The persistent arm needs length.** Persistent latent branches carry state across positions with
   truncated BPTT 128–512; at seq 384 that is one or two windows per example. The arm is not being
   tested at 384, it is being truncated.

A 24 GB card allows seq 2048 (and probably 4096), which addresses both. It does not change any gate.

## 0. Local-first scope — where the dividing line sits

Tom's principle (Dec 6, recorded on `swarm-a5w9.8`): **do as much on the laptop as possible without
sacrificing quality or results; rent Vast only where the local ceiling degrades the result.** Applied
to this programme, that is a two-column test, and anything not in the right-hand column stays on the
4050 and costs nothing:

| stays local (RTX 4050, 6 GB) | goes to Vast (RTX 4090, 24 GB) |
|---|---|
| G0 parity, per-pass conv checks, **every correctness gate** | **training at seq 2048** — the local ceiling |
| config trade studies at seq ≤ 512 | **eval at N ≫ 200** — the resolution ceiling (200 items resolves ~5 pt) |
| short-context arm smoke runs, gradient-liveness controls | persistent-arm runs whose TBPTT window needs long sequence |
| data packing, dedup against the eval set, `sha256` verification | — |
| checkpoint round-trip verification | — |
| anything that finishes locally in minutes | — |

**Consequence for §3:** the estimate below prices a *Vast* run of the two right-hand rows only — arm
training and large-N eval. Prep, verification, smokes and every correctness gate happen here first, so
a misconfiguration is caught on the laptop for $0 rather than discovered on a rented box.

## 1. Memory: what 24 GB buys, from the local measurements

Measured locally (RTX 4050, 6 GB): bf16 weights occupy **3,601 MiB after load**; the seq-384 /
accum-2 cell peaks at **5,066 MiB**. So activation + backward overhead at seq 384 is **~1,465 MiB**.

Scaling that linearly in sequence length (an estimate, to be replaced by the boot smoke):

| seq | est. peak | fits 24 GB? | use |
|---|---|---|---|
| 384 | ~5.1 GB | yes | reference point |
| 1,024 | ~7.5 GB | yes | safe default if 2048 misbehaves |
| **2,048** | **~11.4 GB** | **yes, ~12 GB headroom** | **planned default for the arms** |
| 4,096 | ~19.3 GB | probably, ~4.7 GB margin | test for the persistent arm; do not assume |

Attention cost grows faster than linearly, so 4,096 is the row most likely to be wrong. The boot
smoke measures 2048 and 4096 and the plan follows the measurement, not this table.

**Dated note (2026-12-08) — how much weight the 4,096 row can carry.** Three independent fits of
the same local cells disagree by ~2x, so the row is an order-of-magnitude guide, not a margin:

| fit | slope | fixed | @4096 | source |
|---|---|---|---|---|
| this table | 3.816 MiB/token | 3,601 MiB | ~19.3 GB | linear scaling from the 384 cell |
| A (384+512 peaks) | 3.352 MiB/token | 3,778 MiB | ~17.5 GB | two-point fit |
| B (unsourced) | 1.312 MiB/token | 4,561 MiB | ~9.9 GB | **falsified**, see below |

B was falsified by measurement, not by preference: at seq 640 the cell OOM'd (tried to allocate
314.00 MiB, 143.38 MiB free), giving a measured demand of **5,582 MiB**. B predicted 5,401 (a
comfortable fit) and A predicted 5,923 (conservative). So A over-predicts by ~6 % and B fails in
the dangerous direction. Recorded in `stage2a-config.md` §5 as `dae301d5da`.

Consequence for the "~4.7 GB margin" in the table: the activation term at 4,096 is 15.6 GB, and a
6 % error on it is ±0.9 GB — larger than any comfortable reading of the margin once CUDA context
and allocator fragmentation are counted. **The honest statement is that 4,096 is plausible, not
that it has 4.7 GB spare**, and the boot smoke's 2048→4096 delta is what settles it. A peak
without its free-after column cannot separate allocator expansion from requirement.

## 2. Prep checklist — each item needs an acceptance test, not a file

| # | item | acceptance test |
|---|---|---|
| 1 | **Corpus + licence** | `open-r1/OpenR1-Math-220k` (apache-2.0) for reasoning + `HuggingFaceH4/ultrachat_200k` (mit) for instruction-following, revisions pinned; licence evidence (card field + repo, not a label) recorded; **deduped against the 200 frozen eval items and near-duplicates** — a contamination check that reports the overlap count, which must be 0 |
| 2 | **Packed data** | tokenised with the model's own tokenizer, packed to fixed seq length with a document-boundary mask (persistent arm resets at document boundaries, so the mask is required, not cosmetic), sharded to ~500 MB files, per-shard + total `sha256`, total token count, reproducible from a pinned seed |
| 3 | **Pinned deps** | lock file that reproduces the local stack: `torch 2.14.1+cu130`, `transformers 5.19.0`, `flashinfer 0.7.2` (or a documented reason for substitution); an install that completes unattended in under ~10 min on the box |
| 4 | **onstart** | pulls the model, **verifies sha256** against the local dequantised bf16 (or dequantises the FP8 and verifies against the recorded digest), runs the **G0 parity smoke** and **aborts on any non-zero result** — a mismatch must kill the instance before it trains, not after |
| 5 | **Checkpoint pull-back** | adapter + JSONL logs pushed to local storage at every checkpoint, resumable mid-run, verified by sha256 on arrival; a pulled checkpoint must **reload and reproduce its own logits** (stage 1's round-trip control, reused) |
| 6 | **Observability** | `events.jsonl` (one object per event: step, loss, lr, tok/s, VRAM, grad-norm) + a **heartbeat file** updated every N steps, so an agent can distinguish alive / slow / wedged without reading a terminal |
| 7 | **Fail-fast gates before any long stretch** | in order: weights sha256 → G0 parity exact → one optimizer step with finite loss → gradient-liveness control (two-phase: expected step-0 zero on the low-rank `down`, then every parameter live) → VRAM headroom check → a **short budget run** whose throughput predicts the long run within ~10 % |
| 8 | **SSH key-only** | the box accepts our public key, no password and no interactive prompt; a single `ssh` invocation runs a command and returns its exit status |

## 3. Runtime estimate — basis stated, to be replaced by measurement

> The replacement procedure is `06-vast-runbook.md`: a bounded **smoke rent** (20 min, ≤ $0.15) that
> measures VRAM and tok/s at seq 2048/4096, then a training rent authorised only from that number.
> The estimate below is not deleted — it is the figure the smoke is expected to falsify.

Measured local throughput: **2,163 tok/s** (fwd+bwd, seq 384, accum 2, batch 1) on the 4050.
A 4090 is expected to be **~3–4× faster** on this workload; the boot smoke measures it. Using
**6,000 tok/s** as the planning figure and **20 M tokens per arm**:

| phase | estimate |
|---|---|
| boot + model pull + sha verify + G0 smoke | 10–15 min |
| config smoke (seq 2048 / 4096, VRAM + throughput) | 10 min |
| one arm, 20 M tokens at 6,000 tok/s | ~56 min |
| A2 + matched A3 (the first two arms) | ~1 h 55 m |
| A4 + A5 + A6 LoopCD sweep (3 arms) | ~2 h 50 m |
| eval, 200 items × 5 arms | ~2–3 h (generation-bound, not training-bound) |
| **total (Vast only — the two right-hand rows of §0)** | **~7–9 h** on the box |

At a typical 4090 rate (~$0.35–0.50/h) that is **~$3–5** of compute, with the real risk being *idle*
time between arms, not the training. That is why the automation split matters.

## 4. Automation split — boot/smoke/first arm automated, agent supervises between arms

- **Automated on boot:** pull + verify weights, install deps, run the fail-fast chain, launch **A2**
  with a hard token budget, write JSONL + heartbeat throughout, push the checkpoint on completion.
- **Agent between arms:** read the heartbeat and JSONL, confirm the arm's loss is finite and the
  throughput matches the prediction, decide whether the next arm launches, and kill the instance if a
  gate fails. This is the part that must not be automated: "did this arm do something pathological"
  is a judgement about the numbers, not a return code.
- **Never automated:** starting a second arm without a human-or-agent decision, or spending past the
  approved budget.

## 5. Cost guardrails

- One instance at a time; destroy on completion; no persistent storage beyond the run.
- A hard token/step budget per arm, enforced in the trainer, so a hung loop bills a ceiling rather
  than an open tab.
- Checkpoint pull-back at every checkpoint, so a destroyed instance never costs more than one arm.

## 6. What must be true before the rent

Every item in §2 has a passing acceptance test, the corpus overlap with the frozen eval is **0**, the
runtime estimate has been replaced by a measured smoke number, and the operator has approved the
spend. Until then this is a document.

## 7. Host pitfalls measured on this machine — carry these to the box

- **`hf_xet` stalls silently.** Stream A's first corpus fetch moved **zero bytes in three minutes**
  with the process idle and no error. Plain HTTPS to `huggingface.co` answered 200 in 0.25 s, so the
  link was fine; `hf_xet` is installed in this venv and the Xet CAS path stalled. Relaunching with
  **`HF_HUB_DISABLE_XET=1`** moved 174 MB immediately. **Every download on the box must set it**, or
  stage 2b stalls with the meter running. The acceptance test is not "the process is alive" but
  **bytes moved > 0 within 60 s**.
- **Shards are re-derivable, not precious.** `data/packed/*.bin` is gitignored (GB-scale) and
  reproducible from `scripts/pack_data.py`; rebuild rather than transfer when the cheap route is
  rebuild.
- **Laptop disk sits at 93 %.** Check `df -h /home` before any write, and never stage a download on
  the same volume without that number.
