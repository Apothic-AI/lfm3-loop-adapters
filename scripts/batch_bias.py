#!/usr/bin/env python3
"""Is batching a BIAS or just NOISE? Compare two scored runs of the SAME items, paired.

WHY THIS EXISTS
---------------
Batched decode does not reproduce solo decode token-for-token: at bf16 the top-2 logits tie
within ~1 ULP and a batch re-orders the reduction, so argmax can flip and one flip cascades.
That is measured and it is why exact equivalence cannot be a gate. The question that decides
whether a batched eval is usable is different and cheaper: does the flip rate SHIFT the pass
rate systematically, or does it scatter symmetrically?

- systematic shift (say everything moves 8 points one way) -> arm-vs-arm differences of a few
  points are contaminated by the instrument, and the batched design is unusable.
- symmetric flips (roughly equal up and down, delta inside its CI) -> batching is a noise
  source, and a full run can still compare arms under one uniform instrument.

WHAT IS COMPARED
----------------
Per item, the verdict is score in {0, 1}. Items without a verdict are EXCLUDED from the
pass-rate denominators and counted by reason: a row whose finish_reason is "length" is budget
exhaustion, not a wrong answer, and an "unscored_constraint" is not a failure. The counts of
those exclusions are printed for BOTH legs, because batching can move an item in or out of the
denominator (a capped trace is not the same trace), and a pass rate on different denominators
is not the same measurement.

POWER, STATED HONESTLY
----------------------
With n ~= 200 scored items a 95% interval on a pass-rate difference is roughly +/- 7 points.
This screens for LARGE bias only. It cannot certify a 1-2 point equivalence and must not be
quoted as if it did.

USAGE
  python scripts/batch_bias.py --solo solo.jsonl --batched b4.jsonl
  python scripts/batch_bias.py --selftest        # proves it can report bias in both directions
"""

from __future__ import annotations

import argparse
import json
import math
import random


def load_rows(path: str) -> dict[str, dict]:
    rows = {}
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            rows[str(r.get("id"))] = r
    return rows


def verdict(row: dict) -> int | None:
    """1/0 when the row carries a verdict, None when it is excluded by rule."""
    s = row.get("score")
    if s is None:
        return None
    try:
        f = float(s)
    except (TypeError, ValueError):
        return None
    if f in (0.0, 1.0):
        return int(f)
    return None


def exclusion_reason(row: dict) -> str:
    if row.get("bucket") == "budget_exhausted" or row.get("finish_reason") == "length":
        return "budget_exhausted"
    if row.get("bucket") == "unscored_constraint":
        return "unscored_constraint"
    return "no_verdict"


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p for b vs c discordant pairs (b, c >= 0)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def bootstrap_ci(pairs: list[tuple[int, int]], n_boot: int = 10000,
                 seed: int = 0) -> tuple[float, float] | None:
    """Percentile CI for mean(batched) - mean(solo) over paired items."""
    if not pairs:
        return None
    rng = random.Random(seed)
    n = len(pairs)
    deltas = []
    for _ in range(n_boot):
        tot_s = tot_b = 0
        for _ in range(n):
            s, b = pairs[rng.randrange(n)]
            tot_s += s
            tot_b += b
        deltas.append((tot_b - tot_s) / n)
    deltas.sort()
    lo = deltas[int(0.025 * (n_boot - 1))]
    hi = deltas[int(0.975 * (n_boot - 1))]
    return lo, hi


def analyse(solo: dict[str, dict], batched: dict[str, dict],
            n_boot: int = 10000, seed: int = 0) -> dict:
    ids = sorted(set(solo) & set(batched))
    only_solo = sorted(set(solo) - set(batched))
    only_batched = sorted(set(batched) - set(solo))

    def leg(rows: dict[str, dict]) -> dict:
        scored = {i: verdict(rows[i]) for i in ids}
        have = {i: v for i, v in scored.items() if v is not None}
        exc: dict[str, int] = {}
        for i in ids:
            if scored[i] is None:
                key = exclusion_reason(rows[i])
                exc[key] = exc.get(key, 0) + 1
        return {"scored": have, "n_scored": len(have), "excluded": exc}

    s = leg(solo)
    b = leg(batched)
    rate_s = (sum(s["scored"].values()) / s["n_scored"]) if s["n_scored"] else None
    rate_b = (sum(b["scored"].values()) / b["n_scored"]) if b["n_scored"] else None

    paired = [(s["scored"][i], b["scored"][i]) for i in ids
              if i in s["scored"] and i in b["scored"]]
    up = sum(1 for sv, bv in paired if sv == 0 and bv == 1)    # batched better
    down = sum(1 for sv, bv in paired if sv == 1 and bv == 0)  # batched worse
    delta = ((sum(bv for _, bv in paired) - sum(sv for sv, _ in paired)) / len(paired)
             if paired else None)
    p_mcnemar = mcnemar_exact(down, up) if paired else None
    ci = bootstrap_ci(paired, n_boot, seed) if paired else None

    field_diffs = {}
    for field in ("answer_tokens", "thinking_tokens", "finish_reason", "bucket"):
        field_diffs[field] = sum(1 for i in ids
                                 if solo[i].get(field) != batched[i].get(field))

    solo_only = [i for i in ids if i in s["scored"] and i not in b["scored"]]
    batch_only = [i for i in ids if i in b["scored"] and i not in s["scored"]]

    return {
        "n_common": len(ids),
        "only_in_solo": len(only_solo),
        "only_in_batched": len(only_batched),
        "solo": {"n_scored": s["n_scored"], "excluded": s["excluded"], "pass_rate": rate_s},
        "batched": {"n_scored": b["n_scored"], "excluded": b["excluded"], "pass_rate": rate_b},
        "n_paired": len(paired),
        "delta": delta,
        "ci95": ci,
        "mcnemar_p": p_mcnemar,
        "flips_batched_better": up,
        "flips_batched_worse": down,
        "field_diffs": field_diffs,
        "scored_only_solo": len(solo_only),
        "scored_only_batched": len(batch_only),
    }


def report(res: dict) -> int:
    s, b = res["solo"], res["batched"]
    print("PAIRED BIAS CHECK: same items, solo vs batched")
    print("  common items: %d  (only solo %d, only batched %d)"
          % (res["n_common"], res["only_in_solo"], res["only_in_batched"]))
    print("  solo    scored=%d pass_rate=%s  excluded=%s"
          % (s["n_scored"], s["pass_rate"], s["excluded"]))
    print("  batched scored=%d pass_rate=%s  excluded=%s"
          % (b["n_scored"], b["pass_rate"], b["excluded"]))
    if res["delta"] is None:
        print("  paired: NONE (no item has a verdict in both legs) - CANNOT MEASURE")
        return 1
    lo, hi = res["ci95"]
    print("  paired items: %d" % res["n_paired"])
    print("  DELTA (batched - solo) = %+.4f  95%% CI [%+.4f, %+.4f]  (bootstrap, paired)"
          % (res["delta"], lo, hi))
    print("  McNemar exact p = %.4f" % res["mcnemar_p"])
    print("  flips: batched-better %d  batched-worse %d"
          % (res["flips_batched_better"], res["flips_batched_worse"]))
    print("  verdict on one side only: scored-only-solo %d  scored-only-batched %d"
          % (res["scored_only_solo"], res["scored_only_batched"]))
    print("  field differences (items): "
          + " ".join("%s=%d" % (k, v) for k, v in res["field_diffs"].items()))
    inside = lo <= 0.0 <= hi
    print("  VERDICT: %s" % ("NO LARGE BIAS DETECTED - flips are consistent with noise"
                             if inside else "BIAS DETECTED - the delta excludes zero"))
    print("  POWER: n ~ 200 gives roughly +/- 7 points; this screens for LARGE bias only.")
    return 0


# ---------------------------------------------------------------------------
# selftest: the comparator must be able to report bias in BOTH directions
# ---------------------------------------------------------------------------


def _rows(scores: list[int | None], prefix: str = "x") -> dict[str, dict]:
    out = {}
    for i, sc in enumerate(scores):
        row = {"id": "%s%d" % (prefix, i), "score": sc,
               "bucket": "scored" if sc is not None else "budget_exhausted",
               "finish_reason": "stop" if sc is not None else "length",
               "answer_tokens": 10, "thinking_tokens": 100}
        out[row["id"]] = row
    return out


def selftest() -> int:
    fails = []

    def chk(cond, label, detail=""):
        if not cond:
            fails.append("%s: %s" % (label, detail))

    base = [1] * 120 + [0] * 80                      # 200 items, 60% pass solo
    noise = list(base)
    for i in range(10):
        noise[i] = 0                                 # solo 1 -> batched 0 (worse)
    for i in range(120, 130):
        noise[i] = 1                                 # solo 0 -> batched 1 (better)
    r = analyse(_rows(base), _rows(noise), n_boot=2000, seed=1)
    chk(r["flips_batched_better"] == 10 and r["flips_batched_worse"] == 10,
        "noise/flips", str((r["flips_batched_better"], r["flips_batched_worse"])))
    chk(abs(r["delta"]) < 1e-9, "noise/delta-zero", str(r["delta"]))
    chk(r["ci95"][0] <= 0 <= r["ci95"][1], "noise/ci-covers-zero", str(r["ci95"]))

    up = list(base)
    for i in range(120, 140):
        up[i] = 1
    r = analyse(_rows(base), _rows(up), n_boot=2000, seed=1)
    chk(r["delta"] > 0.05, "bias-up/delta", str(r["delta"]))
    chk(r["flips_batched_better"] == 20 and r["flips_batched_worse"] == 0,
        "bias-up/flips", str((r["flips_batched_better"], r["flips_batched_worse"])))
    chk(r["ci95"][0] > 0, "bias-up/ci-excludes-zero", str(r["ci95"]))
    chk(r["mcnemar_p"] < 0.01, "bias-up/p", str(r["mcnemar_p"]))

    dn = list(base)
    for i in range(20):
        dn[i] = 0
    r = analyse(_rows(base), _rows(dn), n_boot=2000, seed=1)
    chk(r["delta"] < -0.05, "bias-down/delta", str(r["delta"]))
    chk(r["ci95"][1] < 0, "bias-down/ci-excludes-zero", str(r["ci95"]))

    capped = list(base)
    capped[0] = None
    r = analyse(_rows(base), _rows(capped), n_boot=2000, seed=1)
    chk(r["scored_only_solo"] == 1 and r["scored_only_batched"] == 0,
        "denominator/movement", str((r["scored_only_solo"], r["scored_only_batched"])))
    chk(r["solo"]["n_scored"] == 200 and r["batched"]["n_scored"] == 199,
        "denominator/counts", str((r["solo"]["n_scored"], r["batched"]["n_scored"])))

    r = analyse(_rows(base), _rows([None] * 200), n_boot=500, seed=1)
    chk(r["delta"] is None, "empty/no-delta", str(r["delta"]))

    if fails:
        print("SELFTEST RED:")
        for f in fails:
            print("  - " + f)
        return 1
    print("SELFTEST GREEN: noise (symmetric flips, delta 0), bias up, bias down, "
          "denominator movement, and the empty case (CANNOT MEASURE) all behave as declared")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo")
    ap.add_argument("--batched")
    ap.add_argument("--json", default="")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not (args.solo and args.batched):
        ap.error("--solo and --batched are required (or --selftest)")
    res = analyse(load_rows(args.solo), load_rows(args.batched),
                  args.bootstrap, args.seed)
    rc = report(res)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=1)
        print("  wrote " + args.json)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
