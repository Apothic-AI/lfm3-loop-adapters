#!/usr/bin/env python3
"""The real trainer: consumes the packed corpus, trains one arm, records what it read.

WHY THIS FILE EXISTS
--------------------
`scripts/train_a2.py` is SMOKE_ONLY by its own label: its batches come from
`build_smoke_sequences()`, synthetic arithmetic templates, and its manifest says those
tokens "must never be described as training data for a real arm". PRE-REGISTRATION
Amendment 6 §8 makes the consequence explicit -- a run is admissible only if its
artifact records **which shard set was read, the token count consumed, and a digest of
`data/packed/manifest.json`**. So this trainer reads the packed shards themselves and
writes those three facts from the file system, not from an argument.

WHAT IT REFUSES TO DO (each refusal is exercised by scripts/check_train_arm.py)
------------------------------------------------------------------------------
  * **Train on a partial corpus.** The manifest is the authority: every shard it lists
    must be present at the byte size it declares, or the run exits 3 CANNOT MEASURE.
    A missing shard is not "fewer tokens", it is different data.
  * **Invent a token count.** The token budget is derived from layer-passes
    (Amendment 6 §3): the reference arm's tokens x its passes, divided by this arm's
    passes. A4 therefore gets fewer tokens than A2, not fewer steps at the same tokens.
    If the run stops short, the artifact says `short_by_tokens` and the arm is reported
    as short -- never rescaled.
  * **Quote a number without its card.** Free/used VRAM, clocks, power and temperature
    are captured before load, after load, and after training.
  * **Continue past a non-finite loss.** A NaN/Inf writes the artifact and exits 4.
  * **Resume into a different run.** A resumed arm must match the checkpoint's arm,
    config, token budget and corpus manifest digest; the consumed data order is stored
    as a prefix digest and re-derived, so a resume cannot silently train on a different
    prefix. A checkpoint that predates resumable state is refused rather than treated
    as step 0 (that would silently redo work and double-count tokens).

CHECKPOINTS (schema 2)
----------------------
The checkpoint carries everything a resume needs: adapter tensors (trainable only), the
AdamW state, the step/token/sequence counters, the loss history, the consumed order
digest, the card peak, and a **probe fingerprint** -- logits on a fixed 128-token batch
stored in the checkpoint itself. A fresh process can therefore reload the file and
reproduce its own logits without being handed the original corpus, which is what
`scripts/verify_arm_checkpoints.py` does as the pull-back acceptance test.

USAGE
    # real arm on the box (seq 4096, accum 2, 20 M reference tokens -> Amendment 6 §5)
    train_arm.py --arm a2 --model .artifacts/bf16 --data data/packed \\
        --seq 4096 --accum 2 --tokens 20000000 --out-dir .artifacts/arms/a2-seed1

    # local tiny run (the shared 6 GB card fits seq 384, nothing longer)
    train_arm.py --arm a5 --seq 384 --accum 2 --tokens 7680 --max-steps 8

    # provenance only, no model load, no GPU
    train_arm.py --arm a4 --data data/packed --dry-run

    # resume the same arm from its last checkpoint (driver does this automatically)
    train_arm.py --arm a2 ... --resume-from .artifacts/arms/a2-seed1/adapters.pt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from arms import ARMS, A2_REFERENCE_TRAINABLE, build_arm  # noqa: E402
from loop_model import BLOCK_END, BLOCK_START, PlanEntry, forward_looped  # noqa: E402
from train_a2 import card_state, lm_loss, require_idle_gpu  # noqa: E402

TRAINER = "train_arm.py/2"
REFERENCE_ARM = "a2"
CKPT_SCHEMA = 2
PROBE_LEN = 128          # fixed probe length, stored IN the checkpoint (no corpus needed)
STOP = {"flag": False}


class CannotMeasure(SystemExit):
    """Exit 3: the run cannot produce an admissible number, and says why.

    The message is printed explicitly. An earlier version only passed it to
    SystemExit and overrode `.code` to 3 -- which made the interpreter exit 3 and print
    NOTHING, so the refusal was silent. scripts/check_train_arm.py caught that as
    "rc=3, said: " (empty), which is the difference between a gate and a shrug.
    """

    def __init__(self, msg: str):
        text = f"train_arm: CANNOT MEASURE - {msg}"
        print(text, file=sys.stderr, flush=True)
        super().__init__(text)
        self.code = 3


def _on_signal(signum, _frame) -> None:
    """Ask the loop to stop AFTER the step in flight, then write a checkpoint.

    SIGKILL cannot be caught; the periodic checkpoint is the guarantee for that case.
    For SIGTERM/SIGINT this means the resume point is the step that was running, not
    the last periodic save.
    """
    STOP["flag"] = True
    print(f"train_arm: signal {signum}; will checkpoint after the current step",
          file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# corpus
# ---------------------------------------------------------------------------


class PackedCorpus:
    """Memory-mapped reader over `data/packed`: tokens (uint32) then doc_start (uint8).

    Layout is the packer's (`scripts/pack_data.py`): bytes [0, 4N) are N little-endian
    uint32 token ids, bytes [4N, 5N) are N uint8 flags, 1 at each document's first
    token. The flag is what A5 resets its persistent state on -- the data's own
    boundary, not a guessed one.
    """

    def __init__(self, packed_dir: str, seq: int, verify_digests: bool = False):
        self.dir = os.path.abspath(os.path.expanduser(packed_dir))
        manifest_path = os.path.join(self.dir, "manifest.json")
        if not os.path.isfile(manifest_path):
            raise CannotMeasure(f"no manifest.json in {self.dir}; the packed corpus is "
                                "not here (a bare directory is not a corpus)")
        with open(manifest_path, "rb") as f:
            raw = f.read()
        self.manifest_path = manifest_path
        self.manifest_sha256 = hashlib.sha256(raw).hexdigest()
        self.manifest = json.loads(raw)
        self.seq = int(seq)

        declared = self.manifest.get("shards") or []
        if not declared:
            raise CannotMeasure("manifest lists no shards")
        missing, bad_size = [], []
        self.shards = []
        for s in declared:
            path = os.path.join(self.dir, s["file"])
            if not os.path.isfile(path):
                missing.append(s["file"])
                continue
            size = os.path.getsize(path)
            if size != s["bytes"]:
                bad_size.append((s["file"], size, s["bytes"]))
                continue
            self.shards.append({
                "file": s["file"], "path": path, "bytes": s["bytes"],
                "tokens": int(s["tokens"]), "sha256": s["sha256"],
                "windows": int(s["tokens"]) // self.seq,
                "sequences_read": 0,
            })
        if missing:
            raise CannotMeasure(
                f"{len(missing)} of {len(declared)} declared shard(s) absent from "
                f"{self.dir}: {missing[:5]} -- a partial shard set is different data, "
                "not fewer tokens")
        if bad_size:
            raise CannotMeasure(f"shard size(s) disagree with the manifest: {bad_size[:5]}")
        if not self.shards:
            raise CannotMeasure("no shard survived validation")

        self.digests_verified = False
        if verify_digests:
            for s in self.shards:
                got = _sha256_file(s["path"])
                if got != s["sha256"]:
                    raise CannotMeasure(f"{s['file']} sha256 {got[:16]} != manifest "
                                        f"{s['sha256'][:16]}; refusing to train on data "
                                        "that is not the data the manifest describes")
            self.digests_verified = True
        self._mm = {}

    def _maps(self, i: int):
        if i not in self._mm:
            s = self.shards[i]
            n = s["tokens"]
            tok = np.memmap(s["path"], dtype="<u4", mode="r", offset=0, shape=(n,))
            mask = np.memmap(s["path"], dtype="u1", mode="r", offset=4 * n, shape=(n,))
            self._mm[i] = (tok, mask)
        return self._mm[i]

    def window(self, shard_i: int, w: int):
        tok, mask = self._maps(shard_i)
        a = w * self.seq
        ids = np.array(tok[a:a + self.seq], dtype=np.int64)
        doc = np.array(mask[a:a + self.seq], dtype=np.uint8)
        return ids, doc

    def sampler(self, n_sequences: int, seed: int):
        """Deterministic, shard-proportional window order; no shard is skipped by luck."""
        rng = np.random.default_rng(seed)
        order = []
        cursors = []
        perms = []
        for s in self.shards:
            p = rng.permutation(s["windows"])
            perms.append(p)
            cursors.append(0)
        weights = np.array([s["windows"] for s in self.shards], dtype=np.float64)
        probs = weights / weights.sum()
        while len(order) < n_sequences:
            i = int(rng.choice(len(self.shards), p=probs))
            if cursors[i] >= len(perms[i]):
                perms[i] = rng.permutation(self.shards[i]["windows"])
                cursors[i] = 0
            order.append((i, int(perms[i][cursors[i]])))
            cursors[i] += 1
        return order

    def provenance(self, sequence_order=None, planned=None) -> dict:
        """Which shards were ACTUALLY read.

        `sequence_order` must be the consumed prefix, not the planned order: a run that
        hit `--max-steps` did not read the shards the remaining plan named. An earlier
        version passed the full plan, so a short run's provenance claimed tokens it
        never consumed -- exactly the fact Amendment 6 §8 requires to be true.
        """
        read = {}
        if sequence_order is not None:
            for i, _ in sequence_order:
                read[i] = read.get(i, 0) + 1
        shards = []
        for i, s in enumerate(self.shards):
            shards.append({
                "file": s["file"], "bytes": s["bytes"], "tokens": s["tokens"],
                "sha256": s["sha256"],
                "windows": s["windows"],
                "sequences_read": read.get(i, 0),
                "tokens_read": read.get(i, 0) * self.seq,
            })
        out = {
            "packed_dir": self.dir,
            "manifest_path": self.manifest_path,
            "manifest_sha256": self.manifest_sha256,
            "manifest_declared_total_tokens": self.manifest.get("total_tokens"),
            "shard_count": len(self.shards),
            "shards": shards,
            "digests_verified": self.digests_verified,
            "dtype": {"tokens": "<u4", "doc_start": "u1"},
            "doc_start_semantics": self.manifest.get("mask_semantics"),
            "seq": self.seq,
        }
        if planned is not None:
            out["planned_sequences"] = len(planned)
            out["planned_tokens"] = len(planned) * self.seq
        out["sequences_consumed"] = 0 if sequence_order is None else len(sequence_order)
        out["tokens_consumed"] = out["sequences_consumed"] * self.seq
        return out


def _sha256_file(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# budget
# ---------------------------------------------------------------------------


def compute_budget(ref_tokens: int, ref_passes: int, arm_passes: int, seq: int, accum: int) -> dict:
    """Equal compute = matched total layer-passes (Amendment 6 §3), not matched steps."""
    target_passes = ref_tokens * ref_passes
    token_budget = int(round(target_passes / arm_passes))
    n_seq = math.ceil(token_budget / seq)
    n_steps = math.ceil(n_seq / accum)
    return {
        "ref_arm": REFERENCE_ARM,
        "ref_tokens": ref_tokens,
        "ref_layer_passes_per_token": ref_passes,
        "arm_layer_passes_per_token": arm_passes,
        "target_total_layer_passes": target_passes,
        "token_budget": token_budget,
        "sequences_budget": n_seq,
        "steps_budget": n_steps,
        "rule": ("token_budget = ref_tokens * ref_passes / arm_passes; a step of A4 costs "
                 "32/28 of a step of A2, so A4 gets fewer tokens, not fewer steps"),
    }


# ---------------------------------------------------------------------------
# checkpoint state
# ---------------------------------------------------------------------------


def _trainable_state(bundle) -> list:
    """Only the tensors the optimiser updates.

    A3's `LoRALinear.state_dict()` also carries the frozen base Linear (`base.weight`) --
    the q_proj/o_proj weights of eight layers, ~134 MB that never change. Checkpointing
    it would make every A3 save enormous, and reloading it would let a checkpoint
    silently replace the base weights. The trainable set IS the arm.
    """
    out = []
    for m in bundle.modules:
        names = {n for n, p in m.named_parameters() if p.requires_grad}
        sd = {k: v.detach().cpu() for k, v in m.state_dict().items() if k in names}
        out.append(sd)
    return out


def _load_trainable_state(bundle, states) -> dict:
    if len(states) != len(bundle.modules):
        raise CannotMeasure(
            f"checkpoint carries {len(states)} module state dict(s), arm builds "
            f"{len(bundle.modules)} -- not the same arm")
    loaded = 0
    for i, (m, sd) in enumerate(zip(bundle.modules, states)):
        names = {n for n, p in m.named_parameters() if p.requires_grad}
        absent = sorted(names - set(sd))
        unknown = sorted(set(sd) - names)
        if absent or unknown:
            raise CannotMeasure(
                f"module {i}: checkpoint is missing {absent[:4]} and carries unknown "
                f"{unknown[:4]}; refusing a partial or foreign adapter")
        m.load_state_dict(sd, strict=False)
        loaded += len(sd)
    return {"tensors_loaded": loaded}


def _order_prefix_digest(order, n: int) -> str:
    h = hashlib.sha256()
    for i in range(n):
        si, w = order[i]
        h.update(np.array([si, w], dtype="<i8").tobytes())
    return h.hexdigest()


def _probe_inputs(corpus: PackedCorpus) -> dict:
    n = min(PROBE_LEN, corpus.seq)
    ids, doc = corpus.window(0, 0)
    return {"input_ids": ids[:n].astype("int64").tolist(),
            "doc_start": doc[:n].astype("uint8").tolist()}


def _probe_digest(model, bundle, probe: dict) -> dict:
    """Logits on the checkpoint's own stored probe batch (corpus not needed on reload)."""
    ids = torch.tensor(probe["input_ids"], dtype=torch.long, device="cuda:0").unsqueeze(0)
    doc = torch.tensor(probe["doc_start"], dtype=torch.uint8, device="cuda:0").unsqueeze(0)
    if bundle.ctx:
        bundle.ctx["doc_start"] = doc
    with torch.no_grad():
        logits, _ = forward_looped(model, ids, bundle.plan, use_cache=False)
        flat = logits[0].to(torch.float32).cpu().numpy()
        return {
            "logits_sha256": hashlib.sha256(flat.tobytes()).hexdigest(),
            "logits_shape": list(logits.shape),
            "top1": logits.argmax(-1)[0].cpu().tolist(),
        }


def _atomic_save(payload: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _checkpoint_payload(*, args, bundle, res, opt, step, tokens_done, sequences_done,
                        losses, cumulative_wall, budget, order, probe, probe_ref,
                        peak_vram, steady, status) -> dict:
    return {
        "schema": CKPT_SCHEMA,
        "trainer": TRAINER,
        "arm": args.arm,
        "status": status,
        "step": step,
        "tokens_done": tokens_done,
        "sequences_done": sequences_done,
        "losses": list(losses),
        "cumulative_wall_seconds": cumulative_wall,
        "steady_tokens_per_second": steady,
        "peak_vram_mib": peak_vram,
        "budget": budget,
        "modules": _trainable_state(bundle),
        "meta": bundle.meta,
        "config": res["config"],
        "corpus": {k: res["corpus"][k] for k in
                   ("manifest_sha256", "seq", "shards", "digests_verified")},
        "order_prefix_sha256": _order_prefix_digest(order, sequences_done),
        "optimizer": opt.state_dict(),
        "probe": {**probe, **probe_ref},
    }


def _config_identity(config: dict) -> dict:
    """The fields a resume must match, normalised.

    `grad_checkpointing` is absent from a checkpoint written without the flag, and
    `None != False` would refuse a legitimate resume -- the resume test caught exactly
    that (checkpoint config None against this run's False). Normalise to bool here so an
    absent key and an explicit false are the same compute config, which they are.
    """
    return {k: config.get(k) for k in
            ("seq", "accum", "lr", "rank", "delta_rank", "alpha_init", "block",
             "seed")} | {"grad_checkpointing": bool(config.get("grad_checkpointing"))}


def _load_resume(path: str, args, bundle, opt, corpus: PackedCorpus, budget: dict) -> dict:
    """Validate + load a checkpoint. Refuses a foreign, older or inconsistent one."""
    if not os.path.isfile(path):
        raise CannotMeasure(f"--resume-from {path} does not exist")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:  # a truncated file is CANNOT MEASURE, not a traceback
        raise CannotMeasure(f"cannot read checkpoint {path}: {e}")
    if not isinstance(payload, dict) or payload.get("schema", 1) < CKPT_SCHEMA:
        raise CannotMeasure(
            f"{path} predates resumable state (schema {payload.get('schema')!r}); "
            "resuming it as step 0 would silently redo tokens -- start a fresh run")
    if payload.get("arm") != args.arm:
        raise CannotMeasure(f"checkpoint arm {payload.get('arm')!r} != --arm {args.arm!r}")
    old = _config_identity(payload.get("config") or {})
    new = _config_identity({
        "seq": args.seq, "accum": args.accum, "lr": args.lr, "rank": args.rank,
        "delta_rank": args.delta_rank, "alpha_init": args.alpha_init,
        "block": [int(x) for x in args.block.split("-")], "seed": args.seed,
        "grad_checkpointing": bool(args.grad_checkpointing),
    })
    if old != new:
        diff = {k: (old.get(k), new.get(k)) for k in old if old.get(k) != new.get(k)}
        raise CannotMeasure(f"checkpoint config differs from this run: {diff}")
    ck_corpus = payload.get("corpus") or {}
    if ck_corpus.get("manifest_sha256") != corpus.manifest_sha256:
        raise CannotMeasure(
            "checkpoint was trained on a different corpus manifest "
            f"({str(ck_corpus.get('manifest_sha256'))[:16]} != "
            f"{corpus.manifest_sha256[:16]}); a resume must see the same data")
    if payload.get("budget", {}).get("target_total_layer_passes") != budget["target_total_layer_passes"]:
        raise CannotMeasure(
            "checkpoint's compute budget differs from this run's "
            f"({payload.get('budget', {}).get('target_total_layer_passes')} != "
            f"{budget['target_total_layer_passes']} layer-passes); changing the target "
            "mid-arm is a different experiment")
    for key in ("token_budget", "steps_budget"):
        if payload["budget"].get(key) != budget[key]:
            raise CannotMeasure(f"checkpoint budget {key} "
                                f"{payload['budget'].get(key)} != {budget[key]}")
    step = int(payload["step"])
    if step > budget["steps_budget"]:
        raise CannotMeasure(f"checkpoint is at step {step} past the run's "
                            f"{budget['steps_budget']}-step plan")

    _load_trainable_state(bundle, payload["modules"])
    opt.load_state_dict(payload["optimizer"])
    return payload


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="a2", choices=list(ARMS))
    ap.add_argument("--model", default=os.environ.get("LFM3_BF16", ".artifacts/bf16"))
    ap.add_argument("--data", default="data/packed")
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=20_000_000,
                    help="reference-arm token budget (Amendment 6 §5: 20 M at seq 4096)")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="hard step cap; a run that hits it is reported as short")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--delta-rank", type=int, default=16)
    ap.add_argument("--alpha-init", type=float, default=0.5)
    ap.add_argument("--block", default=f"{BLOCK_START}-{BLOCK_END}")
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--out-dir", default=".artifacts/arm-run")
    ap.add_argument("--ckpt-dir", default=None,
                    help="where adapters.pt lives (default: --out-dir). The driver keeps "
                         "checkpoints in ckpt/<arm>/seed-<seed>/ apart from run.json")
    ap.add_argument("--checkpoint-every", type=int, default=50,
                    help="periodic checkpoint every N completed steps; 0 = final only")
    ap.add_argument("--resume-from", default=None,
                    help="resume this arm from the given adapters.pt (schema 2)")
    ap.add_argument("--verify-shards", action="store_true",
                    help="sha256 every shard before training (slow, and the only way to "
                         "prove the bytes are the manifest's)")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate + record corpus provenance, load no model, use no GPU")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--grad-checkpointing", action="store_true",
                    help="rescue an arm that does not fit (A4 duplicates the block twice "
                         "more than A2, so it is the arm most likely to need it); the flag "
                         "is recorded in the artifact, because a run that used it is a "
                         "different compute config, not the same one")
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    lo, hi = (int(x) for x in args.block.split("-"))
    ckpt_dir = os.path.abspath(os.path.expanduser(args.ckpt_dir or args.out_dir))
    ckpt_path = os.path.join(ckpt_dir, "adapters.pt")
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    res: dict = {
        "schema": 2,
        "trainer": TRAINER,
        "started_utc": started,
        "host": os.uname().nodename,
        "arm": args.arm.upper(),
        "label": "REAL TRAINER (packed corpus) - not the SMOKE_ONLY synthetic path",
        "config": {
            "seq": args.seq, "accum": args.accum, "dtype": "bfloat16",
            "lr": args.lr, "optimiser": "AdamW", "schedule": "constant",
            "rank": args.rank, "delta_rank": args.delta_rank,
            "alpha_init": args.alpha_init, "block": [lo, hi], "seed": args.seed,
        },
    }
    if args.grad_checkpointing:
        res["config"]["grad_checkpointing"] = True

    corpus = PackedCorpus(args.data, seq=args.seq, verify_digests=args.verify_shards)
    res["corpus"] = corpus.provenance()

    if args.dry_run:
        res["dry_run"] = True
        res["status"] = "dry_run"
        res["note"] = ("provenance only: no model loaded, no tokens consumed, no GPU used")
        res["checkpoint_planned"] = {"path": ckpt_path, "dir": ckpt_dir}
        _write(args.out_dir, res)
        print(json.dumps({"corpus": res["corpus"], "dry_run": True}, indent=2))
        return 0

    res["card_before_load"] = require_idle_gpu()

    from transformers import AutoModelForCausalLM

    t0 = time.time()
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa"
        )
        .eval()
        .to("cuda:0")
    )
    res["model"] = {"path": os.path.abspath(os.path.expanduser(args.model)),
                    "load_seconds": round(time.time() - t0, 1)}
    res["card_after_load"] = card_state()
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})

    bundle = build_arm(model, arm=args.arm, block=(lo, hi), rank=args.rank,
                       alpha_init=args.alpha_init, device="cuda:0",
                       delta_rank=args.delta_rank)
    res["arm_meta"] = bundle.meta
    if not bundle.trainable:
        raise CannotMeasure(f"arm {args.arm} produced no trainable parameters; "
                            "training it would measure nothing")

    # A2's layer-pass count, derived from the model shape rather than typed in:
    # a T=2 loop over the block is the stock pass plus one extra pass over the block.
    n_layers = len(model.model.layers)
    ref_passes = n_layers + (hi - lo + 1)
    budget = compute_budget(args.tokens, ref_passes,
                            bundle.meta["layer_passes_per_token"], args.seq, args.accum)
    if args.max_steps is not None:
        budget["steps_budget"] = min(budget["steps_budget"], args.max_steps)
        budget["capped_by_max_steps"] = args.max_steps
    res["budget"] = budget

    order = corpus.sampler(budget["sequences_budget"], seed=args.seed)

    params = [p for _, p in bundle.trainable]
    opt = torch.optim.AdamW(params, lr=args.lr)

    losses: list = []
    tokens_done = 0
    idx = 0
    steps_done = 0
    cumulative_wall = 0.0
    peak_cum = 0
    steady_prev = None
    resumed_from = None
    status = "running"
    probe = _probe_inputs(corpus)

    if args.resume_from:
        payload = _load_resume(args.resume_from, args, bundle, opt, corpus, budget)
        losses = list(payload.get("losses") or [])
        tokens_done = int(payload["tokens_done"])
        idx = int(payload["sequences_done"])
        steps_done = int(payload["step"])
        cumulative_wall = float(payload.get("cumulative_wall_seconds") or 0.0)
        peak_cum = int(payload.get("peak_vram_mib") or 0)
        steady_prev = payload.get("steady_tokens_per_second")
        if idx > len(order):
            raise CannotMeasure(f"checkpoint says {idx} sequences consumed but the "
                                f"re-derived order has {len(order)}")
        want = _order_prefix_digest(order, idx)
        got = payload.get("order_prefix_sha256")
        if want != got:
            raise CannotMeasure(
                "re-derived data order does not match the checkpoint's consumed prefix "
                f"({want[:16]} != {str(got)[:16]}); the sampler or seed changed under the "
                "resume -- refusing to train on a different prefix")
        resumed_from = {
            "path": os.path.abspath(args.resume_from),
            "sha256": _sha256_file(args.resume_from),
            "step": steps_done,
            "tokens_done": tokens_done,
            "sequences_done": idx,
        }
        print(f"train_arm: RESUMING {args.arm} from step {steps_done} / "
              f"{tokens_done} tokens / {idx} sequences", file=sys.stderr, flush=True)

    res["resumed_from"] = resumed_from
    res["corpus"] = corpus.provenance(order[:idx], planned=order)

    step_times: list = []
    step_tokens: list = []
    steps_completed = steps_done
    t_train = time.time()
    torch.cuda.reset_peak_memory_stats()

    def forward_batch(ids: torch.Tensor, doc: torch.Tensor):
        if bundle.ctx:
            bundle.ctx["doc_start"] = doc
        return forward_looped(model, ids, bundle.plan, use_cache=False, enable_grad=True)

    def save(status: str, steady=None) -> dict:
        nonlocal peak_cum
        peak_cum = max(peak_cum, round(torch.cuda.max_memory_allocated() / 2**20))
        payload = _checkpoint_payload(
            args=args, bundle=bundle, res=res, opt=opt, step=steps_completed,
            tokens_done=tokens_done, sequences_done=idx, losses=losses,
            cumulative_wall=cumulative_wall + (time.time() - t_train),
            budget=budget, order=order, probe=probe,
            probe_ref=_probe_digest(model, bundle, probe),
            peak_vram=peak_cum, steady=steady, status=status)
        _atomic_save(payload, ckpt_path)
        # The probe can raise peak memory; its allocations are not training's, so the
        # accumulated peak is captured before the probe and the counter restarted.
        torch.cuda.reset_peak_memory_stats()
        info = {"path": ckpt_path, "bytes": os.path.getsize(ckpt_path),
                "sha256": _sha256_file(ckpt_path)}
        print(f"train_arm: wrote checkpoint {ckpt_path} ({info['bytes']} B, "
              f"{info['sha256'][:16]}) at step {steps_completed}", file=sys.stderr, flush=True)
        return info

    if STOP["flag"] and steps_done == 0:
        save("interrupted")

    for step in range(steps_done, budget["steps_budget"]):
        if STOP["flag"]:
            break
        t_step = time.time()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        tok_step = 0
        for _ in range(args.accum):
            if idx >= len(order):
                break
            si, w = order[idx]
            idx += 1
            ids_np, doc_np = corpus.window(si, w)
            ids = torch.from_numpy(ids_np).unsqueeze(0).to("cuda:0")
            doc = torch.from_numpy(doc_np).unsqueeze(0).to("cuda:0")
            logits, _ = forward_batch(ids, doc)
            loss = lm_loss(logits, ids) / args.accum
            if not torch.isfinite(loss):
                res["error"] = f"non-finite loss at step {step} ({float(loss)})"
                res["status"] = "failed"
                res["card_after_train"] = card_state()
                res["run"] = {
                    "steps": steps_completed, "tokens_consumed": tokens_done,
                    "token_budget": budget["token_budget"],
                    "short_by_tokens": max(0, budget["token_budget"] - tokens_done),
                    "wall_seconds": round(cumulative_wall + (time.time() - t_train), 1),
                    "error": res["error"],
                }
                _write(args.out_dir, res)
                print(res["error"], file=sys.stderr)
                return 4
            loss.backward()
            step_loss += float(loss.detach()) * args.accum
            tokens_done += args.seq
            tok_step += args.seq
            del logits, loss, ids, doc
        opt.step()
        losses.append(step_loss / max(1, args.accum))
        steps_completed += 1
        step_tokens.append(tok_step)
        step_times.append(time.time() - t_step)
        if step == steps_done or (steps_completed) % args.log_every == 0:
            print(f"step {steps_completed}/{budget['steps_budget']} "
                  f"loss {losses[-1]:.4f} tokens {tokens_done}", flush=True)
        if args.checkpoint_every and steps_completed % args.checkpoint_every == 0:
            window = max(1, len(step_times) // 2)
            save("partial",
                 round(sum(step_tokens[-window:]) / max(1e-9, sum(step_times[-window:])), 1))
        if STOP["flag"]:
            break

    wall = time.time() - t_train
    torch.cuda.synchronize()
    tokens_this = sum(step_tokens)
    steady = None
    if step_times:
        window = max(1, len(step_times) // 2)
        steady = round(sum(step_tokens[-window:]) / max(1e-9, sum(step_times[-window:])), 1)
    elif steady_prev is not None:
        steady = steady_prev
    cumulative_wall += wall
    peak_cum = max(peak_cum, round(torch.cuda.max_memory_allocated() / 2**20))
    complete = steps_completed >= budget["steps_budget"] and not STOP["flag"]
    status = "complete" if complete else "interrupted"
    res["status"] = status
    res["corpus"] = corpus.provenance(order[:idx], planned=order)
    res["run"] = {
        "steps": steps_completed,
        "steps_this_segment": len(step_times),
        "sequences_consumed": idx,
        "tokens_consumed": tokens_done,
        "token_budget": budget["token_budget"],
        "short_by_tokens": max(0, budget["token_budget"] - tokens_done),
        "layer_passes_consumed": tokens_done * bundle.meta["layer_passes_per_token"],
        "target_total_layer_passes": budget["target_total_layer_passes"],
        "wall_seconds": round(cumulative_wall, 1),
        "wall_seconds_this_segment": round(wall, 1),
        "tokens_per_second": round(tokens_this / wall, 1) if wall > 0 else None,
        "steady_tokens_per_second": steady,
        "cumulative_tokens_per_second": (round(tokens_done / cumulative_wall, 1)
                                         if cumulative_wall > 0 else None),
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "loss_mean_first10": float(np.mean(losses[:10])) if losses else None,
        "loss_mean_last10": float(np.mean(losses[-10:])) if losses else None,
        "all_finite": all(math.isfinite(x) for x in losses),
        "resumed_from": resumed_from,
        "stopped_by_signal": bool(STOP["flag"]),
    }
    res["card_after_train"] = card_state()
    res["peak_vram_mib"] = peak_cum

    if bundle.modules and hasattr(bundle.modules[0], "collapse_stats"):
        res["arm_meta"]["collapse_stats"] = bundle.modules[0].collapse_stats()
    elif bundle.modules and hasattr(bundle.modules[0], "branch_stats"):
        res["arm_meta"]["branch_stats"] = bundle.modules[0].branch_stats()

    res["checkpoint"] = save(status, steady)
    res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    res["admissible"] = {
        "amendment_6_8": {
            "shard_set_recorded": True,
            "tokens_consumed_recorded": True,
            "manifest_sha256": res["corpus"]["manifest_sha256"],
            "note": ("all three facts above are read from the file system by this run; "
                     "none is an argument"),
        }
    }
    _write(args.out_dir, res)
    print(json.dumps({k: res[k] for k in ("arm", "arm_meta", "budget", "run", "status")},
                     indent=2))
    if status == "interrupted":
        print("train_arm: interrupted; checkpoint written, resume with --resume-from",
              file=sys.stderr, flush=True)
        return 143
    return 0


def _write(out_dir: str, res: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "run.json")
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    os.replace(tmp, path)
    print(f"train_arm: wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
