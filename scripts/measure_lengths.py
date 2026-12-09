#!/usr/bin/env python3
"""Measure what the 4096 filter will actually keep, per source, before anything is packed.

Why this exists: the reasoning corpus has a median near 4,234 tokens, which is ABOVE a 4096
sequence length, so the filter that refuses to truncate a reasoning trace will drop a large part
of the source. The composition claim ("OpenR1 ~50% of packed tokens") must then be stated on what
is actually packed, and the bias named: the kept subset is the SHORTER traces.

A document counts as fitting when 1 + len(tokens) <= seq, because the packer writes an EOS before
each document and a document plus its EOS must fit inside one window. Counts here are exact over
the whole corpus, not sampled.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=".artifacts/corpus/deduped.jsonl")
    ap.add_argument("--model", default=".artifacts/bf16")
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--report", default="data/length-report.json")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    per = {}
    pending, pending_src = [], []

    def drain(srcs, texts):
        for source, seq in zip(srcs, tok(texts, add_special_tokens=False)["input_ids"]):
            st = per.setdefault(source, {"documents": 0, "tokens": 0, "le_2048": 0, "le_4096": 0,
                                          "tokens_le_2048": 0, "tokens_le_4096": 0, "lengths": []})
            n = len(seq) + 1
            st["documents"] += 1
            st["tokens"] += n
            st["lengths"].append(n)
            if n <= 2048:
                st["le_2048"] += 1
                st["tokens_le_2048"] += n
            if n <= args.seq:
                st["le_4096"] += 1
                st["tokens_le_4096"] += n

    with open(args.corpus, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            pending.append(rec.get("text", ""))
            pending_src.append(rec.get("source", "?"))
            if len(pending) >= 256:
                drain(pending_src, pending)
                pending, pending_src = [], []
    if pending:
        drain(pending_src, pending)

    total_before = sum(v["tokens"] for v in per.values())
    total_after = sum(v["tokens_le_4096"] for v in per.values())
    out = {}
    for source, st in sorted(per.items()):
        lens = sorted(st["lengths"])
        entry = {
            "documents": st["documents"],
            "tokens": st["tokens"],
            "median_tokens": int(statistics.median(lens)),
            "p90_tokens": lens[int(0.9 * (len(lens) - 1))],
            "max_tokens": lens[-1],
            "documents_le_2048": st["le_2048"],
            "documents_le_4096": st["le_4096"],
            "fraction_le_2048": round(st["le_2048"] / st["documents"], 4),
            "fraction_le_4096": round(st["le_4096"] / st["documents"], 4),
            "tokens_before_filter": st["tokens"],
            "tokens_after_filter": st["tokens_le_4096"],
            "token_share_before": round(st["tokens"] / max(1, total_before), 4),
            "token_share_after": round(st["tokens_le_4096"] / max(1, total_after), 4),
            "share_of_tokens_dropped_by_filter": round(1 - st["tokens_le_4096"] / max(1, st["tokens"]), 4),
        }
        out[source] = entry
        print("%-16s docs=%-7d med=%-6d <=2048 %5.1f%%  <=4096 %5.1f%%  tokens %d -> %d  share %.1f%% -> %.1f%%"
              % (source, entry["documents"], entry["median_tokens"],
                 100 * entry["fraction_le_2048"], 100 * entry["fraction_le_4096"],
                 entry["tokens_before_filter"], entry["tokens_after_filter"],
                 100 * entry["token_share_before"], 100 * entry["token_share_after"]), flush=True)

    report = {
        "corpus": args.corpus, "seq": args.seq,
        "fit_rule": "document fits when 1 + tokens <= seq (EOS included)",
        "per_source": out,
        "totals": {
            "documents": sum(v["documents"] for v in per.values()),
            "tokens_before_filter": total_before,
            "tokens_after_filter": total_after,
            "fraction_tokens_kept": round(total_after / max(1, total_before), 4),
        },
        "bias": "the kept subset is the SHORTER traces: documents longer than seq are dropped, never truncated, so any source with a median above seq is represented by its shorter half",
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(report["totals"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
