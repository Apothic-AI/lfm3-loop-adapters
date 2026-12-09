#!/usr/bin/env python3
"""Merge per-process stage-2a cell results into one table.

Kept separate from the measurement so that "one cell per process" is not quietly
undone by an in-process sweep; the merge only reads files.
"""

from __future__ import annotations

import argparse
import glob
import json
import os


def cell_sort_key(rec: dict):
    return (rec["seq_len"], rec["grad_accum"], rec["grad_checkpointing"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".artifacts/stage2a")
    ap.add_argument("--out", default=".artifacts/stage2a/config.json")
    args = ap.parse_args()

    cells = []
    meta = {}
    for path in sorted(glob.glob(os.path.join(args.dir, "cell-*.json"))):
        with open(path) as f:
            payload = json.load(f)
        for rec in payload.get("cells", []):
            rec["source_file"] = os.path.basename(path)
            cells.append(rec)
        # structure/card fields are identical across cells; keep the first
        for k in ("structure", "labelled", "card_before_load"):
            if k in payload and k not in meta:
                meta[k] = payload[k]

    cells.sort(key=cell_sort_key)

    print(f"{'cell':28s} {'oom':5s} {'peak':>7s} {'free':>10s} {'tok/s':>8s} {'eff_tok':>8s}")
    for r in cells:
        print(
            f"{r['cell']:28s} {str(r['oom']):5s} {str(r.get('peak_vram_mib')):>7s} "
            f"{str(r.get('free_vram_after_mib')):>10s} {str(r.get('tokens_per_second')):>8s} "
            f"{str(r['effective_tokens_per_opt_step']):>8s}"
        )

    out = {"cells": cells, **meta}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.out} with {len(cells)} cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
