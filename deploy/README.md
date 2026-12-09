# deploy/ — boot, verification, observability for the Vast 4090 arms

Prep stream B, bead `swarm-a5w9.9.2`. Implements items 3–8 of
`docs/experiments/05-vast-4090-plan.md` §2. **Nothing here rents anything**; there is no
box and none is planned in this stream.

Every claim below has a command that produced it. Items that genuinely need a rented box
are marked **PENDING** with their exact command and pass condition — not claimed.

## Files

| file | purpose |
|---|---|
| `requirements.lock` | pinned stack, verified against `/workspace/lfm3/.venv` |
| `check_env.py` | reads the lock back out of an installed venv; exits 1 on drift |
| `install.sh` | unattended install (uv → pip fallback), then `check_env.py`; fails on drift |
| `weights.json` | recorded digests: FP8 source `9cb2a234…`, bf16 output 3,457,635,448 B + sha256 |
| `verify_weights.py` | size-then-sha256 verification; exits 1 on mismatch |
| `pull_watchdog.py` | runs any download under "bytes moved > 0 within N s", kills a silent stall |
| `onstart.sh` | boot entrypoint: deps → pull → verify FP8 → dequant → verify bf16 → G0 → status JSON |
| `pull-back.sh` | resumable rsync pull of checkpoint + logs, two-sided sha256 |
| `events.schema.json` | `events.jsonl` contract |
| `events.py` | `EventWriter` + atomic `Heartbeat` writer |
| `watch.py` | classifies a run dir alive / slow / wedged, from files, no SSH |
| `gate_probes.py` | the six probes behind `gates.sh` |
| `gates.sh` | fail-fast chain, stops at the first non-zero gate |
| `smoke_box.sh` / `smoke_box.py` | stage-1 box smoke: per-seq fwd+bwd step at accum 2, fits:false on OOM |
| `ssh-check.sh` | key-only invocation + local non-interactivity proof; box run PENDING |
| `acceptance.sh` | one entry per acceptance test; prints PASS/FAIL/PENDING |

## B1 — pinned deps

    deploy/acceptance.sh b1          # PASS: 10/10 pins, cuda 13.0, RTX 4050 visible
    deploy/acceptance.sh b1-drift    # PASS: the checker refuses a deliberately wrong pin

`torch` is read from `torch.__version__`, not dist metadata: the wheel's metadata says
`2.14.1` while the build label `+cu130` lives in torch's own version string, and the
first version of this checker reported DRIFT on a correct environment because of it. The
CUDA build is checked separately (`torch.version.cuda == "13.0"`), which is what the
`+cu130` label actually claims.

`install.sh` installs unattended (`--no-input`, `</dev/null`, no progress bars) and ends
by running `check_env.py`, so a completed install that does not match the lock fails.

## B2 — onstart

**Which weights and why:** pull the **FP8** checkpoint (`LiquidAI/LFM3-1.7B-FP8`, pinned
revision `f0162b5df9378e83082836efbf142bd7b95db443`), verify `9cb2a234…`, then dequantise
with `scripts/dequant_fp8_to_bf16.py` and verify the output against
3,457,635,448 B + `03529f704635…`. The bf16 file is a derived artifact that exists only on
this laptop, so there is nothing to pull; the FP8 is the vendor-served checkpoint whose
digest is the provenance anchor already in `spike-G0.md`. Dequantising on the box makes its
weights a verifiable function of the published bytes.

    deploy/acceptance.sh b2-digest   # PASS: wrong digest → onstart exits non-zero at verify_fp8
    deploy/acceptance.sh b2-g0       # PASS: non-zero G0 metric → onstart exits non-zero at g0_parity
    deploy/acceptance.sh b2-xet      # PASS: silent child killed (rc 90); real fetch moved 1845 B in 2.0 s

The G0 abort is deliberately not "the parity script returned 0": `scripts/g0_parity.py`
returns 0 even when its metrics fail, so `onstart.sh` reads the numbers and aborts on
`top1 < 1.0`, `max|dlogit| > 0.05`, `KL > 1e-3`, a non-zero repeat control, or a
sensitivity control that did not move.

`onstart.sh` writes `onstart-status.json` on every exit path (trap), listing each step's
rc and duration, so an agent reads a file instead of a terminal.

### hf_xet stalls silently — added mid-stream

Measured by stream A: an Xet CAS pull moved **zero bytes for three minutes**, process
alive and idle, no error; plain HTTPS answered 200 in 0.25 s. Relaunching with
`HF_HUB_DISABLE_XET=1` moved 174 MB immediately. Both `onstart.sh` and `install.sh` now
export `HF_HUB_DISABLE_XET=1`, and the pull runs under `pull_watchdog.py`, whose rule is
**bytes moved > 0 within `--stall-seconds` (default 60)** — never "the process is alive".
The acceptance test proves both halves: a silent child is killed as STALLED, and a real
(1.8 KB) fetch with XET disabled moves bytes inside the window.

## B3 — checkpoint pull-back

    deploy/acceptance.sh b3-transfer   # PASS: resumable rsync + two-sided sha256
    deploy/acceptance.sh b3-reload     # PASS: pulled adapter reproduces reference logits exactly

Verification is two-sided on purpose: `sha256sum` runs on the source and on the arrived
file and the pull fails on any mismatch. A local-only check proves the file matches itself.
Resumability is exercised by truncating the destination copy and pulling again; the
resumed file must match the source digest.

Reload control: `scripts/verify_adapter_reload.py` loads the saved adapter into fresh
modules and reproduces the reference logits, comparing a full-tensor sha256 and reporting a
sample `max_abs_dlogit` so a mismatch has a magnitude. First run emits the reference
(`--emit-ref`); verification runs against the *pulled* file with `--ref --expect`.

## B4 — observability

`events.jsonl` fields: `{ts, step, loss, lr, tok_s, vram_peak_mib, grad_norm, event}`;
extra keys allowed. `heartbeat.json` is replaced atomically every N steps.

    deploy/acceptance.sh b4    # PASS: alive/slow/wedged all classified, wedged exits 20

`watch.py` rules, first match wins: non-finite loss or heartbeat older than
`--wedged-after` (300 s) → **wedged**; older than `--slow-after` (90 s) or throughput below
70 % of a stated reference → **slow**; otherwise **alive**. With no reference rate it says
throughput was *not judged* rather than calling it alive-and-fine: a rate with no reference
is not a verdict. Exit codes 0/10/20 make it usable from a timer.

## B5 — fail-fast chain

    deploy/gates.sh [--g0-perturb EPS] [--expect-tok-s RATE] [--min-total-mib N] [--min-free-mib N]

Order is fixed by the plan: weights sha → G0 parity → one optimizer step (finite loss) →
two-phase gradient liveness → VRAM headroom → short budget run predicting the long run
within 10 %. The chain stops at the first non-zero gate and records `gates.jsonl`.

    deploy/acceptance.sh b5    # PASS: broken input at gate 2 → chain rc != 0, gates 1,2, abort

Measured with the perturbed run: `residual_alpha 1.01` → `top1 0.9375`, `max|dlogit| 0.609`,
`KL 1.44e-3`, three named fails. The b5 test now **requires those numbers to be present** in
the gate-2 log and rejects `ModuleNotFoundError`: the first version of this test passed on a
run that stopped at gate 2 because the interpreter had no torch, which is the same "stopped at
gate 2" string produced by a correct broken input. A gate chain that fails for an instrument
reason looks exactly like one that fails for the intended reason.

Interpreter discovery is therefore explicit and happens **before gate 1**: explicit
`LFM3_PYTHON` → `/opt/lfm3/.venv` → the reference laptop venv → `python3`. If the chosen
interpreter cannot import torch the chain exits 3 (CANNOT MEASURE) rather than reporting a
gate failure.

Full local chain (six gates, smoke G0): **ALL PASS**, gate 6 measured **2,173.7 tok/s** against
the 2,163 tok/s stage-1 reference, ratio **1.005**. Local VRAM floors are measured values, not
the card's marketing size: the 4050 reports **5,853 MiB total** and **2,171 MiB free after
load**, so the run uses `--min-total-mib 5000 --min-free-mib 1000`. The defaults
(20000/4000) are the 4090's floors and are what a box run uses unchanged.

The broken input is a **real parity failure**, not a fabricated exit: `--g0-perturb 1.01`
sets the looped block's residual scale away from 1.0, so the T=1 plan computes a different
function than stock and the gate fails on measured `max|dlogit|`. Gate 6 exits 3
(UNPINNED) when no `--expect-tok-s` is given rather than passing on an unreferenced rate.

**On the box, gate 6's reference is `steady_tok_s` from `smoke.json` — never the smoke's first
step.** A steady-rate arm compared against an autotuning reference passes or fails for an instrument
reason: at seq 384 the same cell read 667 tok/s on step 1 and 2,263 tok/s steady. The field names
which one it is, and `projection[].basis` names which one the cost used.

## B7 — bounded box smoke (stage 1 of the runbook)

    deploy/smoke_box.sh --seq 2048,4096 --dph-total <offer dph_total> --out smoke.json
    deploy/acceptance.sh b7        # PASS: seq 384 fits, JSON shape + projection recomputed
    deploy/acceptance.sh b7-oom    # PASS: 2048/4096 are fits:false with the OOM, no projection

One model load, reused for every row. Each row runs one forward+backward step at accum 2
(the arm config: A2, T=2, block 8-11, per-pass conv, gated low-rank adapters) and reports
`vram_peak_mib`, `vram_free_after_load_mib`, `step_s`, `tok_s`.

A row that OOMs is `fits: false` **with the error text**, and its numbers are `null` —
never 0 and never extrapolated. The live allocation at the moment of failure is recorded
separately as `vram_live_at_failure_mib`, because that is a measurement of the failure,
not of the configuration. With no fitted row there is no projection at all, and with no
`--dph-total` there is no cost: the script does not invent a price.

Measured locally (RTX 4050, 5,853 MiB visible): seq 384 fits at peak **5,066 MiB**,
first step **1.152 s / 667 tok/s**, second (steady) step **0.339 s / 2,263 tok/s**;
seq 2048 and 4096 both OOM at ~5,330 MiB live with `fits: false`.

**Both rates are reported and the projection uses the steady one.** The first step includes
first-step kernel autotune and is 3.4× slower here; projecting cost from it would inflate
the estimate by that factor. The steady rate agrees with stage 1's independent 2,163 tok/s
measurement within 4.6 %.

## B6 — SSH key-only

    deploy/acceptance.sh b6        # PASS: non-interactive form returns a status, no prompt
    deploy/ssh-check.sh --show-key # the public key to embed

The form is fixed: `BatchMode=yes`, `StrictHostKeyChecking=accept-new`,
`PreferredAuthentications=publickey`, `PasswordAuthentication=no`,
`NumberOfPasswordPrompts=0`, `ConnectTimeout=10`. The local proof points it at
TEST-NET-1 (192.0.2.1, RFC 5737): it must exit 255 within the timeout with no prompt.

**PENDING** (needs a box; none will be rented here):

    deploy/ssh-check.sh <host>
    ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 \
        -o PreferredAuthentications=publickey -o PasswordAuthentication=no \
        -o NumberOfPasswordPrompts=0 <host> \
        'echo SSH_OK; uname -srm; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader'

Pass condition: exit 0, stdout begins `SSH_OK`, no prompt with stdin closed.

## Still PENDING on a box (never faked)

| item | exact command | pass condition |
|---|---|---|
| B6 host acceptance | `deploy/ssh-check.sh <host>` | exit 0, `SSH_OK`, no prompt |
| B1 install on box | `deploy/install.sh --venv /opt/lfm3/.venv` | `ENV OK`, < 10 min |
| B2 full boot | `deploy/onstart.sh --source hf` | `onstart-status.json` `ok: true` |
| B5 full chain | `deploy/gates.sh --expect-tok-s <steady_tok_s from smoke.json>` | all 6 gates pass |
| B5 gate 6 calibration | `deploy/gate_probes.py budget --expect-tok-s <steady_tok_s from smoke.json>` | ratio within 10 % |
| B7 box smoke | `deploy/smoke_box.sh --seq 2048,4096 --dph-total <offer> --out smoke.json` | a row for each seq; 2048 headroom ≥ 2 GB decides stage 2 |
