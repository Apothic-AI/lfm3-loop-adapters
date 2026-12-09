# The four-arm run driver — what it does, what was proven locally, what was not

**Written 2026-12-07 on `ft/run-driver` for `swarm-a5w9.3.1`.** Authority for every
criterion below is `PRE-REGISTRATION.md` (Amendment 6 especially) and the arm layer
described in `arms-build.md`. Nothing here overrides them.

The one approved rental is a single ~4 h window. This document separates what has been
**measured** from what is still a hope, because a driver that cannot do the four-arm
sequence must not be discovered by spending the rental.

## What was built

| file | what it is |
|---|---|
| `scripts/run_arms.py` | the driver: A2 → A3 → A4 → A5, per-arm checkpoints, resume, `summary.json` |
| `scripts/train_arm.py` | now **schema 2** checkpoints: AdamW state, counters, consumed-order digest, and a probe fingerprint; `--resume-from`, `--ckpt-dir`, `--checkpoint-every` |
| `scripts/verify_arm_checkpoints.py` | reloads every checkpoint in a fresh process and reproduces its own probe logits, with a perturbation control |
| `scripts/check_run_arms.py` | the driver's guards, exercised without a model or GPU: 10 cases |
| `scripts/check_run_arms_resume.py` | the real kill-and-resume test: 9 cases (7 assertions + 2 resume refusals) |

The driver trains nothing itself. Every arm is `train_arm.py` in a subprocess, so the
trainer's own refusals (partial corpus, budget arithmetic, non-finite loss) stay the
authority, and a resume starts from a clean interpreter rather than a half-built arm.

### Layout on the box

```
<out-root>/
  run-config.json                 # arms, seeds, seq/accum/tokens, manifest digest, expected budgets
  driver-state.json               # current arm/seed/action; lets a watcher see where a kill landed
  ckpt/<arm>/seed-<seed>/adapters.pt
  runs/<arm>/seed-<seed>/run.json # the trainer's artifact (provenance, budget, run numbers)
  logs/<arm>-seed<seed>.log       # full trainer stdout/stderr
  logs/reload-check.log
  reload-check.json
  summary.json                    # THE artifact to scp back
```

`ckpt/<arm>/` is per arm as the bead asks; the seed subdirectory is what keeps Amendment 6
§6's two seeds from overwriting each other.

## The exact box command

The box needs the repo, `.venv`, the bf16 checkpoint, and the packed corpus synced first
(`deploy/sync_packed.py`, then `--verify-only`). Then:

```bash
.venv/bin/python scripts/run_arms.py \
  --data data/packed --model .artifacts/bf16 \
  --seq 4096 --accum 2 --tokens 20000000 \
  --seeds 20261207,20261208 \
  --out-root .artifacts/arms-run-4096 \
  --verify-shards --checkpoint-every 50
```

That is 4 arms × 2 seeds = 8 runs. A4's own token budget is derived by the trainer
(17.5 M), not passed here: the driver passes the **A2 reference** budget and checks the
trainer's artifact says `17.5 M` and `560,000,000` total layer-passes.

If a run stops early (a crash, a `--max-steps` cap, a wall-clock limit), the row says
`short_by_tokens` with the consumed count and the summary lists it under
`amendment_6.shortfalls`. It is never rescaled.

Re-running the same command after any interruption is the resume path: finished
`(arm, seed)` pairs are skipped, an interrupted one resumes from `adapters.pt`, and the
summary is rewritten to cover all of them. `--plan-only` prints the decisions without
writing anything; `--force` is the only way to re-run a finished or failed pair.

## Resume / skip decision — the record decides

| record state | checkpoint | action |
|---|---|---|
| `run.json` complete + digest matches | present | **skipped** |
| `run.json` complete, checkpoint missing or digest differs | — | **artifact_missing** (refused, no silent retrain) |
| `run.json` interrupted/running/partial | present | **resume** |
| no `run.json` | present | **resume** (killed between final save and the record) |
| `run.json` failed (non-finite loss) | — | **failed_previous** (refused without `--force`) |
| otherwise | — | **fresh** |

The re-run that follows a kill is not trusted to the presence of a file: the trainer
re-derives the consumed data order from the seed and compares a prefix digest stored in
the checkpoint, refuses a different arm/config/budget/corpus manifest, and refuses a
schema-1 checkpoint rather than treating it as step 0. The checks below show each of
those refusals firing.

## Proven on the local card — one real seq-192 run

Command (detached with `setsid nohup`, pid captured; the local card is 6 GB, so seq 4096
is not available here):

```bash
setsid nohup .venv/bin/python scripts/run_arms.py \
  --data <real packed corpus> --model <bf16 checkpoint> \
  --seq 192 --accum 2 --tokens 20480 --max-steps 40 \
  --seeds 20261207,20261208 --out-root .artifacts/arms-run-192 \
  --checkpoint-every 5 --log-every 10
```

All 8 rows completed, all 8 checkpoints reloaded and reproduced their own logits
(`reload_check.all_verified = true`, rc 0), and the summary validated. Measured numbers:

| arm | seed | tokens | layer-passes | steady tok/s | wall s | peak MiB | ckpt bytes | reload |
|---|---|---|---|---|---|---|---|---|
| A2 | 20261207 | 15,360 | 430,080 | 1,171.2 | 13.3 | 4,415 | 1,636,211 | exact |
| A2 | 20261208 | 15,360 | 430,080 | 1,706.4 | 11.1 | 4,415 | 1,636,211 | exact |
| A3 | 20261207 | 15,360 | 430,080 | 1,631.0 | 11.3 | 4,494 | 1,597,267 | exact |
| A3 | 20261208 | 15,360 | 430,080 | 1,638.7 | 11.2 | 4,494 | 1,597,267 | exact |
| A4 | 20261207 | 15,360 | 491,520 | 1,553.9 | 11.8 | 4,954 | 846,775 | exact |
| A4 | 20261208 | 15,360 | 491,520 | 1,549.5 | 11.7 | 4,954 | 846,775 | exact |
| A5 | 20261207 | 15,360 | 430,080 | 1,218.2 | 13.1 | 4,413 | 846,839 | exact |
| A5 | 20261208 | 15,360 | 430,080 | 1,777.2 | 10.6 | 4,413 | 846,839 | exact |

Every row's `shards_read` sums to 15,360 tokens and names the five real shards with their
`sha256`; the manifest digest is `92c02092…a424`, the same corpus `arms-build.md` records.
The shortfall is **5,120 tokens** for A2/A3/A5 and **2,560** for A4 — the `--max-steps 40`
cap, reported rather than rescaled. These are plumbing numbers, not a capability result.

**The cap makes the consumed layer-passes unequal and that is stated, not hidden:** A4
consumed 491,520 passes against A2's 430,080 because a common step cap gives A4 its
32-passes step the same number of times. The matched-compute claim is about the **target**
(`target_total_layer_passes` = 560,000,000 for every arm); only an uncapped run consumes
that target. A capped run is a short run and must not be read as an equal-compute
comparison.

### The defect this run found

`PackedCorpus.provenance(order)` was called with the **planned** sequence order, so a run
that stopped at `--max-steps` recorded shards and tokens it never read. Amendment 6 §8
requires "which shard set was read" to be a fact; a planned set is not a read set. Fixed
to `provenance(order[:sequences_done])` and the summary validator now requires
`sum(shards_read.tokens_read) == tokens_consumed`.

### The two defects the resume test caught (both fixed)

**D7 — `None != False` refused a legitimate resume.** A checkpoint written without
`--grad-checkpointing` has no `grad_checkpointing` key, so the stored config read
`None`; the new run's config read `False`; the identity check compared them as different
and exited 3:

```
train_arm: CANNOT MEASURE - checkpoint config differs from this run:
  {'grad_checkpointing': (None, False)}
```

The checkpoint was valid and the refusal was wrong. `_config_identity` now normalises
that field with `bool(...)`, so absent and explicit-false are the same compute config.
This is the same family as the earlier "absent path is not a different path" errors: an
absent key is not a different value.

**D8 — a CANNOT MEASURE refusal was reported as "interrupted".** When the trainer exited
3, the driver reused the stale `run.json` status from the killed pass, wrote
`status=interrupted`, and exited 143. A hard refusal therefore looked resumable, and the
resume test's R4/R5 failed for a reason the summary did not name. The driver now trusts a
trainer-written status only for rc 143 (interrupted) and rc 4 (failed); any other
non-zero rc is `failed`. The failing test run is the evidence that the old reporting
could not distinguish "stopped by a signal" from "refused to start".

## What the guards were shown to do

- `scripts/check_run_arms.py` — **10/10**, no model, no GPU (`CUDA_VISIBLE_DEVICES=""`);
  the dry run is also given a nonexistent `--model` and must still succeed, which proves
  it never loads one. Cases include the complete-without-checkpoint refusal, the
  failed-previous refusal, `--force`, a checkpoint digest mismatch, and six mutations
  that each make the summary schema invalid.
- `scripts/check_train_arm.py` — **9/9** unchanged after the schema-2 rewrite (refusals,
  budget arithmetic, manifest authority).
- `scripts/check_run_arms_resume.py` — the kill test, **10/10 after the two fixes
  below**. SIGTERM after A3's checkpoint; pass 1 exits 143 with A2 complete and A3
  interrupted. Pass 2 skips A2 (its `run.json` sha is byte-identical,
  `c73451c35b2fb4af`), resumes A3 from **step 5 / 1,920 tokens / 10 sequences**, finishes
  A3 at **24/24 steps and 9,216/9,216 tokens**, completes A4/A5, and writes
  `summary.complete = true`. The resumed checkpoint reloads and reproduces its probe
  logits exactly; a resume with a different seed and a schema-1 checkpoint are both
  refused with rc 3. Evidence: `.artifacts/check-run-arms-resume/check-run-arms-resume.json`
  and the pass logs beside it.

## NOT done, or not verifiable from here

1. **No rented run.** Nothing has trained at seq 4096, no arm has consumed 20 M tokens,
   and no eval has been scored. The only real numbers above are 40-step seq-192 runs.
2. **A4 at seq 4096 is unmeasured.** It OOM'd at seq 384 on the 6 GB card in
   `arms-build.md`; nothing here says it fits 17,411 MiB of 24,083. `--grad-checkpointing`
   exists as the rescue and is recorded in the artifact, but it has not been needed or
   measured at 4096.
3. **The WAN leg of the corpus sync is untested** — every transfer number in
   `arms-build.md` is local. The driver assumes the box already has the corpus; it does
   not sync it. Run `deploy/sync_packed.py --verify-only` first, or the trainer refuses
   the shards it does not find.
4. **Two seeds per arm is exercised locally only at the 40-step cap.** The full-budget
   two-seed run is exactly the thing the rental buys.
5. **No checkpoint was verified across a machine boundary.** The probe fingerprint was
   designed for that (it carries its own 128-token batch), but only same-machine reloads
   have run.
6. **A real 4 h run's failure modes are not simulated** — disk filling, SSH loss during
   training (the driver detaches and logs, but a box reboot is a different event), and a
   CUDA OOM at 4096. The trainer refuses a non-finite loss; an OOM raises and the driver
   records the arm as failed.
7. **The resume test's kill is SIGTERM to the driver.** SIGKILL to the whole process
   group relies on the periodic checkpoint (`--checkpoint-every`), and that path is
   implemented but has not been exercised.
