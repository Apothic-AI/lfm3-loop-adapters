# Stage 2a — config trade study under the measured VRAM ceiling

Bead swarm-a5w9.3. **Not arm training.** No eval, no capability claim, no corpus: this is the
measurement that decides what the arm runs can be. Structure held at stage 1's A2 exactly (frozen
base, per-pass conv state, same adapter, 135,170 trainable params, 0 base params unfrozen), because
a trade study of a different model would not describe the thing that will run.

## 1. Table

One cell per process (see §3). 1 untimed warm-up optimizer step + 3 timed, per cell.

| cell | seq | accum | eff tokens/opt step | OOM | peak VRAM | free after | tok/s (fwd+bwd) | clock | power | temp |
|---|---|---|---|---|---|---|---|---|---|---|
| seq384-acc1 | 384 | 1 | 384 | no | 5,065 MiB | **449 MiB** | 2,190.1 | 2085 MHz | 50.93 W | 61 °C |
| **seq384-acc2** | 384 | 2 | **768** | no | **5,066 MiB** | **449 MiB** | **2,163.4** | 2070 MHz | 51.23 W | 62 °C |
| seq512-acc1 | 512 | 1 | 512 | no | 5,493 MiB | 27 MiB | 2,214.0 | 2040 MHz | 49.36 W | 63 °C |
| seq512-acc2 | 512 | 2 | 1,024 | no | 5,494 MiB | 25 MiB | 2,190.9 | 1995 MHz | 52.27 W | 64 °C |
| seq768-acc1 | 768 | 1 | 768 | **YES** | 5,231 MiB | 257 MiB | — | 2565 MHz | 55.80 W | 63 °C |
| seq768-acc1-ckptON | 768 | 1 | 768 | **YES** | 5,463 MiB | 21 MiB | — | 2565 MHz | 25.75 W | 57 °C |
| seq768-acc2 | 768 | 2 | 1,536 | **YES** | 5,231 MiB | 257 MiB | — | 2175 MHz | 38.01 W | 62 °C |
| seq768-acc2-ckptON | 768 | 2 | 1,536 | **YES** | 5,463 MiB | 21 MiB | — | 2565 MHz | 46.92 W | 57 °C |

Card before load: 5,674 MiB free / 180 MiB used, 210 MHz, 4.15 W, 52 °C. One GPU, nothing else loaded.
Peak VRAM is torch.cuda.max_memory_allocated; 'free after' is nvidia-smi after the cell.

**Two readings to make explicit so they are not misread later:**

- The checkpointing cells' **power is lower (25.75 W)** because they OOM'd early and did little work.
  That measures how much work happened, not the configuration's cost. Do not read checkpointing as
  'cheaper'.
- For OOM rows, 'peak VRAM' is the live allocation **at the moment of failure**, not the config's
  requirement. The requirement is simply 'more than this card has'.

## 2. Recommendation

**Run every arm at seq 384, grad-accum 2.**

| | |
|---|---|
| peak VRAM | 5,066 MiB (449 MiB headroom) |
| effective tokens / optimizer step | 768 |
| measured throughput | 2,163 tok/s |

Reasons, in order:

1. **Accumulation is effectively free, and now measured rather than assumed.** Going 1 → 2 cost
   **+1 MiB of peak VRAM** (5,065 → 5,066 at seq 384; 5,493 → 5,494 at seq 512) and **-1.2 %
   throughput**. It doubles the effective batch for ~nothing. That is the expected shape — the same
   footprint repeated — and its appearance in the measurement is the check that the knob means what
   it should.
2. **384 is the only length with real headroom.** 449 MiB versus **25-27 MiB** at 512. 512 *runs*,
   but on the edge: the data side for stage 2 is not yet decided, and a longer item, a different
   packing rule, or a different adapter rank would tip a 25 MiB margin into an OOM.
3. **512's speed advantage is ~1 %, which does not buy the risk.** 2,214 vs 2,190 tok/s at accum 1;
   2,191 vs 2,163 at accum 2. Longer sequences are slightly more kernel-efficient per token, so 512
   is genuinely a little faster — but 425 MiB of headroom is worth more than 1 % while the corpus is
   unknown.
4. **768 is out, on three independent attempts.** OOM at accum 1 and 2; gradient checkpointing on the
   frozen base does not rescue it and in fact *raises* peak from 5,231 → 5,463 MiB; and a chunked
   vocab loss (128-token chunks) does not rescue it either — the failure just moves to a 64 MiB
   allocation with 65 MiB free. So the ceiling at 768 is not one fixable allocation, and 768 should
   not be revisited without changing the model, the loss implementation, or the card.

**The trade-off, named:** a longer sequence gives more context per example but fewer examples per
token budget, and past 512 there is no memory for it at all; accumulation gives a larger effective
batch at identical VRAM for ~1 % throughput, so it is the knob to spend first. Sequence length is
effectively a hard constraint here (384 or 512), not a tunable.

**If a later brief wants maximum throughput and accepts zero margin**, seq 512 / accum 2 is the
cell: 1,024 effective tokens/step at 2,191 tok/s. Defensible *once the data side is fixed and
measured*, not before.

## 3. Two harness defects found and fixed here (the first table was invalid)

Recorded because the corrected numbers replace numbers that were briefly wrong, and a reader
deserves to know which is which.

1. **A single-process sweep is not a capacity measurement.** The first pass ran all 8 cells in one
   process and OOM'd 5 of them — including 384/acc2, which needs no more memory than 384/acc1, and
   one cell that failed to allocate 24 MiB with 25 MiB free. PyTorch's caching allocator retains
   reserved blocks between cells, and repeated OOM attempts fragment what is left. Each cell now runs
   in its own process with a fresh CUDA context (scripts/stage2a_drive.sh), including the
   checkpointing rescue, so no cell inherits another's allocator state.
2. **Micro-batches were sliced by accum, which measured batch-doubling, not accumulation.** The
   original code took data[i*accum : (i+1)*accum], producing [accum, seq_len] tensors — so
   'accum=2' was really batch size 2, and OOM'd for a reason that had nothing to do with
   accumulation. Fixed to one row per micro-batch ([1, seq_len]). The corrected run shows
   accumulation costing +1 MiB and -1 % throughput, which is what theory predicts; the agreement
   between the two is the evidence the fix is right.

An OOM here is a data point, not a failure: no cell was forced to fit and no knob was silently
adjusted to make one pass.

## 4. What this does not establish

- Nothing about learning. No corpus, no eval, no G1 claim, and the synthetic filler used to generate
  steady token traffic measures cost only.
- Throughput is measured at micro-batch 1 with the *adapter only* trainable. A different adapter
  rank, a real corpus with a different length distribution, or data-loading overhead will move these
  numbers; they are a measured baseline, not a forecast.
- One card, one thermal state. Power and clocks are recorded per cell because they moved (2,085 MHz
  at 384 versus 2,565 MHz in the short-lived OOM cells), and a throughput number without them is not
  reproducible.
