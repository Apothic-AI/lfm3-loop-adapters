"""Price a run from a probe, printing the RANGE WITH ITS n and naming the construction.

WHY THIS EXISTS. The gate inside a rent prints a POINT estimate. Measured 2026-12-08, from one
40-row probe artifact, four constructions were defensible and only one prices a 1,041-item run:

    12.9 tok/s   naive row-sum of decode_ms        -> 429.5 h -> $84.23   (each batch counted
                                                                          once per row: a unit bug)
   172.3 tok/s   one wall per batch, blended       ->  32.1 h -> $6.30    (right arithmetic, wrong
                                                                          mix: the probe's width-8
                                                                          tail is 20% of 40 items)
   206.3 tok/s   uniform division by width         ->  26.8 h -> $5.26    (divides a mixed-width sum
                                                                          by one width)
   215.0 tok/s   FULL-WIDTH BATCHES ONLY           ->  25.8 h -> $5.05    (the shape the run has)

The last is the right subject because a 1,041-item run at width 16 is 65 full batches and a
ONE-ITEM tail (0.1%), so it will not carry the probe's 20% tail dilution.

AND A POINT ESTIMATE WHOSE OWN SPREAD CROSSES THE THRESHOLD CANNOT DECIDE A BINARY GATE. The two
full-width batches measured 205.4 and 224.7 tok/s - a 9.4% spread against a ~2% margin. So this
prints the range, its n, and the verdict AT THE PESSIMISTIC END, which is the only end a spend
decision may be made against.

Usage:
  python3 scripts/rate_range.py PROBE.jsonl --items 1041 --configs 10 --dph 0.19611111111 \
      --fixed 5563 --cap-cents 570
"""
import argparse
import json
import sys


def batch_groups(rows):
    """One entry per BATCH: (width, wall_ms, tokens). Rows of one batch share a wall and a width."""
    groups = {}
    for r in rows:
        wall = r.get("decode_ms")
        if not wall:
            continue
        w = int(r.get("batch_size") or 1)
        g = groups.setdefault((wall, w), {"width": w, "wall_ms": wall, "tokens": 0, "items": 0})
        g["tokens"] += r.get("generated_tokens") or 0
        g["items"] += 1
    return sorted(groups.values(), key=lambda g: g["wall_ms"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe")
    ap.add_argument("--items", type=int, required=True)
    ap.add_argument("--configs", type=int, default=10)
    ap.add_argument("--dph", type=float, required=True, help="BILLED dph_total from the instance")
    ap.add_argument("--fixed", type=int, default=0, help="setup+probe+bias seconds already committed")
    ap.add_argument("--cap-cents", type=int, required=True)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.probe) if l.strip()]
    total_tok = sum(r.get("generated_tokens") or 0 for r in rows)
    per_item = total_tok / len(rows) if rows else 0.0
    groups = batch_groups(rows)
    full = max([g["width"] for g in groups] or [1])
    fg = [g for g in groups if g["width"] == full]

    # THE PRODUCER IS PART OF THE CLAIM. This range is computed offline from a pulled artifact;
    # the rent's gate prints a POINT estimate and never emits a range. Unlabeled, a range line read
    # beside a gate line gets attributed to the gate - a guarantee the gate never made. Measured
    # 2026-12-08: the overlord asked for this label specifically, and it is cheap to carry.
    print("PRODUCER: scripts/rate_range.py - computed OFFLINE from the artifact below.")
    print("          This range was NOT emitted by the rent's gate. The gate prints a point")
    print("          estimate only; same pass's data, different producer. Do not read this line")
    print("          as gate output.")
    print("")
    print("probe: %s" % a.probe)
    print("  rows=%d  tokens=%d  tokens/item=%.1f  batches=%d %s"
          % (len(rows), total_tok, per_item, len(groups),
             [(g["width"], round(g["wall_ms"] / 1000.0, 1), g["tokens"]) for g in groups]))

    if not fg:
        print("  CANNOT MEASURE: no batch carried a width", file=sys.stderr)
        return 2

    rates = [g["tokens"] / (g["wall_ms"] / 1000.0) for g in fg]
    lo, hi = min(rates), max(rates)
    mid = sum(g["tokens"] for g in fg) / (sum(g["wall_ms"] for g in fg) / 1000.0)
    need = a.items * a.configs * per_item

    print("")
    print("  CONSTRUCTION USED: FULL-WIDTH BATCHES ONLY (width %d), n=%d batch(es)" % (full, len(fg)))
    print("  per-batch rates: %s tok/s" % ", ".join("%.1f" % r for r in rates))
    # BOTH denominators stated: the same pair of rates is a 9.0% spread of the midpoint and a
    # 9.4% spread of the SLOWER batch. Quoting "9.4%" without the denominator is how two correct
    # calculations become a disagreement (measured twice today).
    print("  spread: %.1f%% of the midpoint (%.1f%% of the slower batch)"
          % (100.0 * (hi - lo) / mid if mid else 0.0, 100.0 * (hi - lo) / lo if lo else 0.0))
    print("          a point estimate whose spread crosses the margin cannot decide a binary gate")
    print("")
    print("  required work: %d items x %d configs x %.1f tok = %.2fM tokens"
          % (a.items, a.configs, per_item, need / 1e6))
    print("  fixed overhead already committed: %d s (%.2f h)" % (a.fixed, a.fixed / 3600.0))
    print("")
    print("  %-10s %10s %10s %10s   %s" % ("rate", "hours", "cost", "vs cap", "verdict"))
    verdicts = {}
    for label, r in (("pessimistic", lo), ("midpoint", mid), ("optimistic", hi)):
        h = need / r / 3600.0 + a.fixed / 3600.0
        cost = h * a.dph
        verdict = "FIT" if cost * 100 <= a.cap_cents else "OVER"
        verdicts[label] = verdict
        print("  %-10s %10.2f %10s %10s   %s"
              % (label, h, "$%.2f" % cost, "$%.2f" % (a.cap_cents / 100.0), verdict))

    print("")
    print("  RANGE: %.2f-%.2f h from n=%d full-width batch(es) at width %d"
          % (need / hi / 3600.0 + a.fixed / 3600.0, need / lo / 3600.0 + a.fixed / 3600.0,
             len(fg), full))
    # THE DECISION IS MADE AT THE PESSIMISTIC END. A pass at the midpoint alone is not a decision.
    print("  DECISION (pessimistic end): %s" % verdicts["pessimistic"])
    print("  [producer: rate_range.py, offline from %s - not gate output]" % a.probe.split("/")[-1])
    if verdicts["pessimistic"] != "FIT" and verdicts["midpoint"] == "FIT":
        print("  NOTE: the midpoint fits and the pessimistic end does not - this is exactly the")
        print("        shape where a point estimate would have decided a coin flip. Report the")
        print("        range, not the midpoint.")
    return 0 if verdicts["pessimistic"] == "FIT" else 1


if __name__ == "__main__":
    sys.exit(main())
