#!/usr/bin/env python3
"""Does vLLM agree with HF on the top1-minus-top2 MARGIN? The step-3 leg, measured on CPU.

THE GAP. Both equivalence scripts compare HF to HF. They prove the 28-layer checkpoint is a
faithful re-shard of the looped plan. They do NOT show that vLLM executes that checkpoint the
way HF does. NOTES section 12 states this gap; this script closes part of it.

WHAT IS COMPARABLE AND WHAT IS NOT. vLLM returns LOGPROBS, HF returns LOGITS. Absolute values
are not comparable. The top1-minus-top2 MARGIN is, because log-softmax subtracts the same
log-sum-exp from every entry and it cancels in a difference. So:

    margin comparison -> VALID across engines
    ULP-of-logits     -> INVALID from vLLM margins (that scale is not measurable)

WHY THIS IS A CLEAN ENGINE-ONLY TEST. Batch composition changes bf16 results (the documented
batch-bias finding), so a batched vLLM stream is not comparable to a solo HF stream. The vLLM
stock artifact records, per row, which CHUNK it ran in, so this replays HF on the SAME items in
the SAME chunks at the SAME width. What differs between the legs is then the engine, not the
batching.

WHAT IT CANNOT SHOW. Margins are compared only up to the first token divergence; after that the
two legs condition on different histories and the comparison is meaningless. Margin agreement
is also not logits agreement: it says the engines separate the top two candidates by the same
amount, not that they compute the same distribution.
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vllm", default=".artifacts/vllm-stock-run.json")
    ap.add_argument("--set", default="eval/lfm3-eval-v2.jsonl")
    ap.add_argument("--model", default="/workspace/lfm3/.artifacts/bf16")
    ap.add_argument("--chunks", default="0,5",
                    help="comma-separated vLLM chunk ids to replay; keeps CPU cost bounded")
    ap.add_argument("--max-tokens", type=int, default=60,
                    help="prefix length to compare; greedy decode is prefix-deterministic")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--out", default=".artifacts/vllm-margin-vs-hf.json")
    args = ap.parse_args(argv)

    import torch
    torch.set_num_threads(max(1, args.threads))

    from eval_score import HFBackend, load_items
    from transformers import AutoTokenizer
    from vllm_loop_equiv import build_texts

    v = json.load(open(args.vllm, encoding="utf-8"))
    by_id = {r["id"]: r for r in v["rows"]}
    want_chunks = [int(x) for x in args.chunks.split(",") if x.strip() != ""]

    items = load_items(args.set, limit=0)
    items = [it for it in items if it.get("id") in by_id]
    if not items:
        print("CANNOT MEASURE: no overlap between %s and the vLLM artifact" % args.set)
        return 2

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    texts = {it["id"]: build_texts(tok, [it["prompt"]])[0] for it in items}

    print("vLLM artifact : %s (%d rows)" % (args.vllm, len(v["rows"])))
    print("replaying HF on chunks %s at width %d, max_tokens %d"
          % (want_chunks, v["width"], args.max_tokens), flush=True)

    backend = HFBackend(model_path=args.model, device="cpu", require_idle=False)

    per_item, summary = [], {"compared": 0, "token_identical": 0,
                             "diverged_early": 0, "margin_max_abs": 0.0}
    for ck in want_chunks:
        chunk_rows = [r for r in v["rows"] if r["chunk"] == ck]
        if not chunk_rows:
            print("  chunk %d: no rows in artifact, skipped" % ck)
            continue
        chunk_texts = [texts[r["id"]] for r in chunk_rows]
        print("  chunk %d: %d item(s) ..." % (ck, len(chunk_rows)), flush=True)
        outs = backend.generate_batch(chunk_texts, args.max_tokens, trace=True)
        for r, o in zip(chunk_rows, outs):
            vsteps = r.get("steps") or []
            hsteps = o.trace or []
            n = min(len(vsteps), len(hsteps))
            # Compare only while the CONTEXTS are identical: stop at the first token
            # divergence, after which the two legs condition on different histories.
            first_div, margins, tok_same = None, [], True
            for k in range(n):
                vs, hs = vsteps[k], hsteps[k]
                if vs["top1_id"] != hs["id"]:
                    first_div = {"step": k, "vllm": vs["top1_id"], "hf": hs["id"]}
                    tok_same = False
                    break
                margins.append(abs(vs["margin"] - hs["margin"]))
            reach = (first_div is None)
            rec = {
                "id": r["id"], "chunk": ck,
                "steps_compared": len(margins),
                "vllm_steps": len(vsteps), "hf_steps": len(hsteps),
                "reached_max_tokens_without_divergence": reach and n >= args.max_tokens,
                "first_top1_divergence": first_div,
                "margin_max_abs_diff": round(max(margins), 6) if margins else None,
                "margin_median_abs_diff": (round(sorted(margins)[len(margins) // 2], 6)
                                           if margins else None),
            }
            per_item.append(rec)
            summary["compared"] += 1
            summary["token_identical"] += int(tok_same)
            summary["diverged_early"] += int(first_div is not None)
            if margins:
                summary["margin_max_abs"] = max(summary["margin_max_abs"], max(margins))
            print("    %-44s steps=%d margin max|d|=%.3e %s"
                  % (r["id"][:44], len(margins), rec["margin_max_abs_diff"] or 0.0,
                     "DIVERGED step %d" % first_div["step"] if first_div else "identical"),
                  flush=True)

    del backend

    res = {
        "what": "vLLM vs HF top1-minus-top2 margin agreement, same items, same chunks",
        "why_valid": ("vLLM returns logprobs, HF logits; the MARGIN is comparable because "
                      "log-sum-exp cancels in a difference. The ABSOLUTE logit scale is not, "
                      "so no ULP-of-logits claim may be derived from this."),
        "what_it_cannot_show": ("margins are compared only up to the first token divergence; "
                                "margin agreement is not logits agreement."),
        "vllm_artifact": args.vllm, "model": args.model,
        "chunks": want_chunks, "max_tokens": args.max_tokens, "width": v["width"],
        "summary": summary, "per_item": per_item,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
        fh.write("\n")

    print()
    print("=== vLLM vs HF MARGIN ===")
    print("items compared             : %d" % summary["compared"])
    print("top-1 identical            : %d / %d"
          % (summary["token_identical"], summary["compared"]))
    print("diverged before max_tokens : %d" % summary["diverged_early"])
    print("worst margin abs diff      : %.6f" % summary["margin_max_abs"])
    print("written to                 : %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
