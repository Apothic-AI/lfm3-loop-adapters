#!/usr/bin/env python3
"""Check each assembled source's document-length distribution against the reported figures.

The point is to catch an assembler that EATS TEXT. A source whose median is a fraction of the
published one is not a short source -- it is a broken assembler, and the failure would otherwise
look like a data property. Sampling is seeded so the numbers are reproducible.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics

# Figures reported by the leader (2026-12-07), used as an independent check on the assemblers.
# A median far below these means text is being dropped, not that the source is short.
EXPECTED_MEDIAN = {
    "openr1": 4209,
    "complete-fable": 1098,
    "fable5-swarm": 2263,
    "premium-v2": 394,
    "kimi": 1037,
    "gpt61": 240,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=".artifacts/raw")
    ap.add_argument("--model", default=".artifacts/bf16")
    ap.add_argument("--sample", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--report", default="data/source-shapes.json")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    out = {}
    for name in sorted(f for f in os.listdir(args.raw_dir) if f.endswith(".jsonl") and not f.startswith("deduped")):
        key = name[: -len(".jsonl")]
        rows = []
        with open(os.path.join(args.raw_dir, name), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line)["text"])
        rng = random.Random(args.seed)
        sample = rows if len(rows) <= args.sample else rng.sample(rows, args.sample)
        lens = [len(x) for x in tok(sample, add_special_tokens=False)["input_ids"]]
        lens.sort()
        median = int(statistics.median(lens)) if lens else 0
        p90 = lens[int(0.9 * (len(lens) - 1))] if lens else 0
        expected = EXPECTED_MEDIAN.get(key)
        ratio = (median / expected) if expected else None
        entry = {
            "documents": len(rows), "sampled": len(sample),
            "median_tokens": median, "p90_tokens": p90, "max_tokens": max(lens) if lens else 0,
            "expected_median_tokens": expected,
            "median_ratio_vs_expected": round(ratio, 3) if ratio is not None else None,
            "verdict": ("no expectation" if expected is None else
                        ("OK" if ratio and 0.75 <= ratio <= 1.35 else "SUSPECT: assembler may be dropping text")),
        }
        out[key] = entry
        print("%-16s docs=%-8d median=%-6d p90=%-6d max=%-6d expected=%-6s ratio=%-6s %s"
              % (key, entry["documents"], median, p90, entry["max_tokens"],
                 expected, entry["median_ratio_vs_expected"], entry["verdict"]), flush=True)

    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump({"seed": args.seed, "sample_cap": args.sample, "per_source": out}, f, indent=2, sort_keys=True)
        f.write("\n")
    suspect = [k for k, v in out.items() if v["verdict"].startswith("SUSPECT")]
    print("SUSPECT SOURCES:", suspect or "none")
    return 1 if suspect else 0


if __name__ == "__main__":
    raise SystemExit(main())
