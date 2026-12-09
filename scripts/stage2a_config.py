#!/usr/bin/env python3
"""Stage 2a — config trade study under the measured VRAM ceiling.

NOT arm training. This is the measurement that decides what the arm runs can be.

The constraint it studies came out of stage 1: batch 1 at seq 384 peaked at
5,065 MiB and left ~262 MiB free on a 6 GB card, and at 2,199 tok/s a wrong
config costs hours across A2+A3+A4+A5+A6. So the knobs are swept and the answer
is a table, not an opinion.

Holds everything else at the stage-1 A2 structure, imported rather than copied --
same `GatedWorkspaceAdapter`, same per-pass conv plan, same frozen base -- because
a trade study of a different model would not describe the thing that will run.

Cells
    seq    {384, 512, 768}
    accum  {1, 2}                (effective tokens/optimizer step 384 .. 1536)
    grad-checkpointing  OFF, and ON only for cells that OOM without it. The brief
    allows it as a rescue, not as a free win; it is measured like anything else
    and reported with what it actually did.

Per cell
    peak VRAM (torch max_memory_allocated), free VRAM after the step (nvidia-smi),
    measured fwd+bwd tok/s, effective tokens/optimizer step, OOM or not, card state.

An OOM is a data point. The cell is recorded and the sweep continues; nothing is
forced to fit and no knob is silently changed to make a cell pass.

USAGE
    stage2a_config.py --out .artifacts/stage2a/config.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from loop_model import BLOCK_START, BLOCK_END, PlanEntry, looped_plan
from train_a2 import (
    EVAL_SET_SEED,
    SMOKE_DATA_SEED,
    GatedWorkspaceAdapter,
    build_smoke_sequences,
    card_state,
    lm_loss,
    require_idle_gpu,
)
from loop_model import forward_looped

SEQ_LENS = (384, 512, 768)
ACCUMS = (1, 2)
WARMUP_OPT_STEPS = 1
TIMED_OPT_STEPS = 3


def build(model, lo, hi, rank, alpha_init):
    for p in model.parameters():
        p.requires_grad_(False)
    plan = looped_plan(model, block=(lo, hi), T=2, conv_mode="per_pass")
    adapters = []
    for entry in plan:
        if isinstance(entry, PlanEntry):
            ad = GatedWorkspaceAdapter(model.config.hidden_size, rank=rank, alpha_init=alpha_init).to(
                "cuda:0"
            )
            entry.adapter = ad
            adapters.append(ad)
    trainable = [p for ad in adapters for p in ad.parameters() if p.requires_grad]
    return plan, adapters, trainable


LOSS_CHUNK = 0  # 0 = whole-vocabulary loss; >0 = chunk over tokens


def lm_loss_chunked(logits, input_ids, chunk: int):
    """Same quantity as lm_loss, without materialising one float32 copy of the
    whole [tokens, vocab] logits tensor.

    At vocab 128000 a single float32 cast is ~2 MB/token, so at seq 768 it is
    ~392 MiB -- which is the size of the allocation 768 OOMs on. This exists to
    tell "the block does not fit" apart from "the loss head does not fit", which
    decide different things about stage 2.
    """
    total = None
    n = 0
    for i in range(0, logits.shape[1] - 1, chunk):
        sl = logits[:, i : i + chunk, :].float()
        lb = input_ids[:, i + 1 : i + 1 + sl.shape[1]]
        part = torch.nn.functional.cross_entropy(
            sl.reshape(-1, sl.size(-1)), lb.reshape(-1), reduction="sum"
        )
        total = part if total is None else total + part
        n += lb.numel()
    return total / max(1, n)


def optimizer_step(model, plan, opt, batches):
    """One optimizer step over micro-batches (gradient accumulation)."""
    n = len(batches)
    for b in batches:
        logits, _ = forward_looped(model, b, plan, use_cache=False, enable_grad=True)
        loss = (lm_loss_chunked(logits, b, LOSS_CHUNK) if LOSS_CHUNK else lm_loss(logits, b)) / n
        loss.backward()
        del logits
    opt.step()
    opt.zero_grad(set_to_none=True)


def run_cell(model, plan, opt, tok, seq_len, accum, grad_ckpt, cell_id) -> dict:
    rec: dict = {
        "cell": cell_id,
        "seq_len": seq_len,
        "grad_accum": accum,
        "grad_checkpointing": grad_ckpt,
        "effective_tokens_per_opt_step": seq_len * accum,
        "micro_batch_shape": "[1, %d]" % seq_len,
        "oom": False,
        "error": None,
    }
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    rec["card_before"] = card_state()

    # One MICRO-BATCH per row: shape [1, seq_len] regardless of the accum value.
    #
    # A first version sliced [i*accum : (i+1)*accum], which produced [accum, seq_len]
    # tensors -- that doubles the BATCH SIZE rather than accumulating two passes, so
    # every accum=2 cell was measuring batch-2 memory and OOM'd for the wrong reason.
    # Accumulation must repeat the same per-step footprint, which is the whole point
    # of the knob; slicing by 1 is what makes accum mean what the brief means.
    need = (WARMUP_OPT_STEPS + TIMED_OPT_STEPS) * accum
    data = build_smoke_sequences(tok, n_seq=need + 2, seq_len=seq_len, seed=SMOKE_DATA_SEED)
    batches = [data[i : i + 1].to("cuda:0") for i in range(need)]

    try:
        # untimed warm-up: allocates the caching allocator's blocks and any lazy
        # buffers, so the timed region measures steady state rather than first-touch
        for w in range(WARMUP_OPT_STEPS):
            optimizer_step(model, plan, opt, batches[w * accum : (w + 1) * accum])
        torch.cuda.synchronize()
        warm_peak = torch.cuda.max_memory_allocated() / 2**20

        t0 = time.time()
        for s in range(TIMED_OPT_STEPS):
            i = (WARMUP_OPT_STEPS + s) * accum
            optimizer_step(model, plan, opt, batches[i : i + accum])
        torch.cuda.synchronize()
        wall = time.time() - t0

        tokens = TIMED_OPT_STEPS * seq_len * accum
        rec.update(
            {
                "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20),
                "peak_vram_after_warmup_mib": round(warm_peak),
                "peak_vram_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20),
                "timed_opt_steps": TIMED_OPT_STEPS,
                "tokens_timed": tokens,
                "wall_seconds": round(wall, 3),
                "tokens_per_second": round(tokens / wall, 1),
                "ms_per_opt_step": round(1000 * wall / TIMED_OPT_STEPS, 1),
            }
        )
    except torch.cuda.OutOfMemoryError as exc:
        rec["oom"] = True
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        rec["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    except Exception as exc:  # noqa: BLE001
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        rec["traceback"] = traceback.format_exc()[-800:]
        rec["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)

    rec["card_after"] = card_state()
    rec["free_vram_after_mib"] = rec["card_after"]["mem_free_mib"]
    opt.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=".artifacts/bf16")
    ap.add_argument("--out", default=".artifacts/stage2a/config.json")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha-init", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=1e-3)
    # ONE CELL PER PROCESS. A first version swept all cells in a single process and
    # 5 of 8 cells OOM'd -- including 384/acc2, which needs no more memory than
    # 384/acc1, and one cell failed to allocate 24 MiB with 25 MiB free. That is
    # allocator/reserved state carried between cells, not a capacity limit, so the
    # sweep is now driven one cell per process and each cell gets a clean CUDA
    # context. Numbers from a contaminated sweep are not reportable as capacity.
    ap.add_argument("--single-seq", type=int, default=None)
    ap.add_argument("--single-acc", type=int, default=1)
    ap.add_argument("--single-ckpt", choices=["off", "on"], default="off")
    ap.add_argument("--cell-out", default=None)
    ap.add_argument(
        "--chunked-loss",
        type=int,
        default=0,
        help="chunk the vocab-loss over tokens in this many steps (0 = off)",
    )
    args = ap.parse_args()

    global LOSS_CHUNK
    LOSS_CHUNK = args.chunked_loss

    res: dict = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    res["labelled"] = "Stage 2a config trade study — NOT arm training; no eval, no capability claim"
    res["card_before_load"] = require_idle_gpu()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    t0 = time.time()
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa"
        )
        .eval()
        .to("cuda:0")
    )
    res["load_seconds"] = round(time.time() - t0, 1)
    plan, adapters, trainable = build(model, BLOCK_START, BLOCK_END, args.rank, args.alpha_init)
    opt = torch.optim.AdamW(trainable, lr=args.lr)
    res["structure"] = {
        "arm": "A2 (same as stage 1: per-pass conv state, frozen base, same adapter)",
        "block": [BLOCK_START, BLOCK_END],
        "T": 2,
        "trainable_params": sum(p.numel() for p in trainable),
        "base_unfrozen_params": sum(1 for p in model.parameters() if p.requires_grad),
        "data": {
            "kind": "SMOKE_ONLY synthetic filler (cost measurement only)",
            "seed": SMOKE_DATA_SEED,
            "distinct_from_eval_set_seed": EVAL_SET_SEED,
        },
        "note": "token counts measure cost; content is irrelevant to VRAM/throughput",
    }
    res["card_after_load"] = card_state()

    if args.single_seq is not None:
        cells = [(args.single_seq, args.single_acc, args.single_ckpt == "on")]
    else:
        cells = [(seq, acc, False) for seq in SEQ_LENS for acc in ACCUMS]

    if any(ck for _, _, ck in cells):
        # Only engage checkpointing when explicitly asked for as a rescue, so it
        # cannot flatter a cell that never needed rescuing.
        model.model.gradient_checkpointing_enable()
        res["gradient_checkpointing_engaged"] = bool(
            getattr(model.model, "is_gradient_checkpointing", False)
        )

    results = []
    for seq, acc, ck in cells:
        cid = f"seq{seq}-acc{acc}-ckpt{'on' if ck else 'off'}"
        print(f"--- {cid} ---", flush=True)
        rec = run_cell(model, plan, opt, tok, seq, acc, ck, cid)
        print(
            f"    oom={rec['oom']} peak={rec.get('peak_vram_mib')}MiB "
            f"tok/s={rec.get('tokens_per_second')} err={rec.get('error')}",
            flush=True,
        )
        results.append(rec)
        # The rescue is a SEPARATE PROCESS (driver re-invokes with --single-ckpt on)
        # so a checkpointed cell never inherits the OOM attempt's allocator state.

    res["cells"] = results
    res["card_after_run"] = card_state()
    res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    out_path = args.cell_out or args.out
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
