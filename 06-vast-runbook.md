# Vast runbook — two stages, smoke first

Bead `swarm-a5w9.9`. **Nothing here authorises a rental.** This is the procedure that turns
`05-vast-4090-plan.md` §3's estimate into a measured number **before** any long stretch is paid for.

## Why two stages

The estimate cannot be replaced locally, and pretending otherwise would be the error this programme
keeps catching: **seq 2048 does not fit in 6 GB** — seq 768 OOMs even with gradient checkpointing
(`stage2a-config.md`), so a local "smoke" at the real length is impossible. The estimate is therefore
replaced by the **first measured box minute**, not by a better local guess.

Stage 1 is a bounded smoke rent. Stage 2 is the training rent, authorised only after the smoke passes,
its projection is computed from the measured rate, and the operator approves that number.

## Measured offer floor (read-only search, 2026-12-07)

```bash
vastai search offers "gpu_name=RTX_4090 num_gpus=1 rentable=true verified=true \
  disk_space>=40 cuda_max_good>=12.8" -o 'dph_total' --limit 20
```

First five rows ranged **$0.3143 – $0.4014/h** (lowest: host 623333, CUDA 13.2, 112 GB disk,
~2.7 Gbps up/down; median $0.373/h). `cuda_max_good>=12.8` is required by the `cu130` wheels.
Country affects latency, not correctness. Re-run the search on the day; do not quote these numbers
as current.

## Stage 1 — smoke rent (hard bound: 20 minutes, $0.15)

The instance is destroyed at the bound **whether or not the smoke finished**. A smoke that needs more
than 20 minutes is itself a finding about the box.

1. **Create** (no `--onstart`: the repo is not on the box yet, so boot-time automation has nothing to
   run; ssh is the transport):
   ```bash
   vastai create instance <OFFER_ID> --image nvidia/cuda:13.0.0-devel-ubuntu24.04 \
     --disk 40 --ssh --label lfm3-smoke
   ```
2. **Wait for running**, then `vastai ssh-url <INSTANCE_ID>` and rsync the repo **without** the venv,
   the weights and the packed shards (they are not needed for a memory/timing smoke):
   ```bash
   rsync -az --exclude .venv --exclude .artifacts --exclude data/packed \
     ./ root@<HOST>:/workspace/lfm3/
   ```
3. **Install** with `deploy/install.sh` (the pinned lock; unattended, and it must fail on drift).
4. **Boot verification**: `deploy/onstart.sh --source hf` with `HF_TOKEN` exported. This is where the
   silent-`hf_xet` trap bites; `onstart` exports `HF_HUB_DISABLE_XET=1` and runs every download under
   `pull_watchdog.py` ("bytes moved > 0 within 60 s", never "process alive").
5. **Smoke** (`deploy/smoke_box.sh`): for seq **2048** and **4096**, one forward+backward step at
   accum 2, report VRAM peak / free after load / step seconds / tok/s, write `smoke.json`, and print
   the projection: `hours = tokens / tok_s / 3600`, `cost = hours × dph_total`.
6. **Copy `smoke.json` back, then destroy immediately** (`vastai destroy instance <ID>`), and verify
   with `vastai show instances` that nothing is left running.

**Stage-1 acceptance:** `smoke.json` exists locally with a row for seq 2048 and seq 4096, the instance
is destroyed, and gate 6's expectation is replaced by the measured rate. If seq 2048 does not fit with
**≥ 2 GB headroom**, stage 2 does not happen: that is a re-plan, not a retry.

## Stage 2 — training rent (only after approval of the projection)

Authorised only when all of: stage-1 acceptance met, measured seq-2048 headroom ≥ 2 GB, measured
tok/s high enough that the projection is economic, and **the operator has approved the dollar figure
computed from the measurement**.

1. Create as in stage 1; rsync the repo **and** `data/packed` (~1.4 GB, cheaper to transfer than to
   re-tokenise 301,598 documents on a metered box) plus `eval/lfm3-eval-v1.jsonl`.
2. Install, then `deploy/onstart.sh --source hf`, then `deploy/gates.sh` with the **box's** floors and
   `--expect-tok-s <measured>` — never the laptop's 5,000/1,000, and never an unpinned rate (gate 6
   exits 3 `UNPINNED` by design).
3. Launch A2 with a hard token budget; pull back adapter + `events.jsonl` at every checkpoint.
4. Supervise **between** arms only: loss finite, throughput matching the smoke within 10 %, VRAM
   headroom. A second arm starts only on an explicit decision.
5. Destroy on completion; verify with `vastai show instances`.

## Stop conditions — any one destroys the instance

- `onstart` exits non-zero (a weights or parity mismatch must kill the box before it trains).
- Any gate in `deploy/gates.sh` exits non-zero, including `3 CANNOT MEASURE`.
- Heartbeat stale beyond 10 minutes while the training process is alive.
- Loss NaN/Inf, or throughput below 70 % of the smoke rate for 5 continuous minutes.
- The spend ceiling is reached (tracked as `hours × dph_total`, not as a feeling).
- Anything that would start a second arm without an explicit decision.

## Cost arithmetic

Everything is computed from the measured smoke, never from the planning figure:

```
arm_hours   = arm_tokens / measured_tok_s / 3600
arm_cost    = arm_hours × dph_total
overhead    = ~10 min per arm (pull, verify, teardown)
total       = Σ(arm_hours) × (1 + waste_margin) × dph_total + instance_hours × dph_total
```

The real risk is **idle time between arms**, not training throughput; that is why the automation split
in `05` §4 exists and why stage 2 is supervised between arms rather than inside them.
