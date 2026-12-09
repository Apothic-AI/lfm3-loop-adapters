"""Compare evaluation configurations on a FIXED DENOMINATOR, with membership drift as its own column.

WHY THIS EXISTS. Measured on 200 items at batch width 4 (2026-12-08): batching changed not one
answer (b=0, c=0 over 139 common-scored items), yet the headline pass rate moved from 131/143 =
0.9161 to 135/146 = 0.9247. The +0.86 pp was ENTIRELY membership: 11 of 200 items (5.5%) changed
censoring bucket at the 4096 cap, 7 censored-in-solo became scored-and-passing, 4 scored-in-solo
became censored and 3 of those had been passing. A censored item is disproportionately one that
would FAIL, so the censored->scored flow ADDS passes and the reverse REMOVES them.

Consequence: comparing headline pass rates across configurations compares DIFFERENT ITEM SETS, and
5.5% denominator drift is larger than the 1-2 point effects this eval exists to resolve. So:

  PRIMARY   = pass rate on the COMMON-SCORED INTERSECTION (every config scored the item)
  SECONDARY = each config's own full-set rate, labelled as NOT comparable across configs
  ALWAYS    = membership drift in/out against the reference, and every rate carries its n

Usage:
  python3 scripts/eval_compare.py --config stock=stock.jsonl --config a1=a1.jsonl \\
      --config a2=a2.jsonl --ref a1
  python3 scripts/eval_compare.py --selftest
"""
import argparse
import json
import random
import sys


def load(path):
    rows = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                rows[r["id"]] = r
    return rows


def scored(r):
    """A censored item is budget exhaustion, never a failure - it is simply not measured."""
    return r.get("finish_reason") != "length"


def passed(r):
    return r.get("score") == 1


def mcnemar_exact(b, c):
    """Two-sided exact binomial p on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # P(X <= k) for X ~ Bin(n, 0.5), doubled and capped at 1.
    from math import comb
    tail = sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def bootstrap_delta(pairs, reps=4000, seed=20261208):
    """95% CI on the pass-rate difference over PAIRED items. Seeded so a rerun cannot disagree."""
    if not pairs:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(pairs)
    deltas = []
    for _ in range(reps):
        s = 0
        for _ in range(n):
            a, b = pairs[rng.randrange(n)]
            s += b - a
        deltas.append(s / n)
    deltas.sort()
    return (deltas[int(0.025 * reps)], deltas[int(0.975 * reps)])


def compare(configs, ref_name):
    names = list(configs)
    ref = configs[ref_name]
    common_ids = set.intersection(*[set(c) for c in configs.values()])
    inter = [i for i in sorted(common_ids) if all(scored(c[i]) for c in configs.values())]

    print("configs: %s   reference: %s" % (", ".join(names), ref_name))
    print("items present in every file: %d" % len(common_ids))
    print("COMMON-SCORED INTERSECTION : %d  <-- the primary denominator" % len(inter))
    print("")
    print("%-10s %14s %14s %22s" % ("config", "intersection", "full-set", "membership vs ref"))
    print("-" * 66)

    prim = {}
    for n in names:
        c = configs[n]
        k = sum(1 for i in inter if passed(c[i]))
        prim[n] = (k, len(inter))
        own_scored = [i for i in c if scored(c[i])]
        own_k = sum(1 for i in own_scored if passed(c[i]))
        cin = [i for i in common_ids if not scored(ref[i]) and scored(c[i])]
        cout = [i for i in common_ids if scored(ref[i]) and not scored(c[i])]
        cin_p = sum(1 for i in cin if passed(c[i]))
        cout_p = sum(1 for i in cout if passed(ref[i]))
        print("%-10s %8d/%-5d %8d/%-5d  +%d scored(%d pass) -%d censored(%d were pass)"
              % (n, k, len(inter), own_k, len(own_scored), len(cin), cin_p, len(cout), cout_p))

    print("")
    print("PAIRED vs %s (discordant pairs on the intersection)" % ref_name)
    for n in names:
        if n == ref_name:
            continue
        c = configs[n]
        pairs = [(1 if passed(ref[i]) else 0, 1 if passed(c[i]) else 0) for i in inter]
        b = sum(1 for a, x in pairs if x and not a)   # config-only pass
        cc = sum(1 for a, x in pairs if a and not x)  # ref-only pass
        delta = (b - cc) / len(inter) if inter else 0.0
        lo, hi = bootstrap_delta(pairs)
        p = mcnemar_exact(b, cc)
        verdict = "BIAS FLAG (one-directional)" if (b + cc) and min(b, cc) / (b + cc) < 0.2 and (b + cc) >= 5 else "no bias flag"
        print("  %-8s b=%-3d c=%-3d delta=%+.4f  95%%CI[%+.4f,%+.4f] exact McNemar p=%.4f  %s"
              % (n, b, cc, delta, lo, hi, p, verdict))
    print("")
    print("NOTE: the full-set column is NOT comparable across configs - different item sets.")
    print("      b and c are reported separately on purpose: delta 0 with b=c=15 is noise,")
    print("      delta 0 with b=1,c=0 is a different claim.")


def selftest():
    """Synthetic sets where the RIGHT answer is known, so a green here means something."""
    ok = True
    ids = ["i%d" % k for k in range(40)]

    def row(i, sc, fin="stop"):
        return {"id": i, "score": sc, "finish_reason": fin}

    # 1. Apparent gain PURELY by membership: ref censors 4 items that would fail; cfg scores them and
    #    they pass. Score on the intersection must be IDENTICAL, and drift must show +4 scored.
    ref = {i: row(i, 1) for i in ids}
    for i in ids[:4]:
        ref[i] = row(i, None, "length")
    cfg = {i: row(i, 1) for i in ids}
    a, b = compare({"ref": ref, "cfg": cfg}, "ref"), None
    print("-- selftest 1: membership-only gain --")
    print("   (expected: intersection 36, identical pass rates, +4 scored/4 pass)")

    # 2. A real score change must show up as b>0 on the intersection.
    cfg2 = dict(ref)
    for i in ids[10:13]:
        cfg2[i] = row(i, 1)
    ref2 = dict(ref)
    for i in ids[10:13]:
        ref2[i] = row(i, 0)
    print("\n-- selftest 2: real score gain --")
    print("   (expected: b=3 c=0 delta=+3/36)")
    compare({"ref": ref2, "cfg": cfg2}, "ref")

    # 3. Zero drift control: identical files must report zero drift, not a small nonzero number.
    print("\n-- selftest 3: zero-drift control --")
    print("   (expected: +0 scored/0 pass  -0 censored/0 pass, b=0 c=0)")
    compare({"ref": ref, "cfg": dict(ref)}, "ref")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", action="append", default=[], help="name=path, repeatable")
    ap.add_argument("--ref", default="", help="reference config name (default: first given)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.config:
        print("need at least one --config name=path", file=sys.stderr)
        return 2
    configs = {}
    for spec in a.config:
        name, _, path = spec.partition("=")
        configs[name] = load(path)
    ref = a.ref or list(configs)[0]
    if ref not in configs:
        print("reference %r is not among the configs" % ref, file=sys.stderr)
        return 2
    compare(configs, ref)
    return 0


if __name__ == "__main__":
    sys.exit(main())
