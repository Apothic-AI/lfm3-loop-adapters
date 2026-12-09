"""Per-config token/censoring table + seed-mean comparison.

Both outputs are computed from the SAME loaded rows so the numbers in the doc cannot drift from the
numbers in the table.

Definitions used, stated because they decide every number below:
  rows      every line in the JSONL
  scored    score is not None  (the harness's own verdict)
  censored  finish_reason == "length"  -- the 4096 budget closed before the thinking did
  EMPTY     answer_tokens == 0 AND finish_reason == "length"
            An empty answer is NOT a truncated answer: the budget was spent entirely inside the
            reasoning block and the item returned no content at all. Reported as its own column,
            because 'censored' would otherwise be read as 'partial data'.
"""
import glob
import json
import os
import sys

BOX = "/workspace/.local/state/lfm3/eval-20261209T040814Z/pull/eval"
LOC = "/workspace/.local/state/lfm3/local-eval"

# Budget used by both runs; the local driver and the box both used --max-tokens 4096.
BUDGET = 4096


def load(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            pass  # a torn final line is not a verdict
    return rows


def stats(rows):
    scored = [r for r in rows if r.get("score") is not None]
    cens = [r for r in rows if r.get("finish_reason") == "length"]
    empty = [r for r in rows
             if (r.get("answer_tokens") or 0) == 0 and r.get("finish_reason") == "length"]
    think = [r.get("thinking_tokens") for r in rows if isinstance(r.get("thinking_tokens"), int)]
    ans = [r.get("answer_tokens") for r in rows if isinstance(r.get("answer_tokens"), int)]
    passes = sum(1 for r in scored if r.get("score") == 1)
    return dict(rows=len(rows), scored=len(scored), cens=len(cens), empty=len(empty),
                passes=passes,
                th_mean=sum(think) / len(think) if think else 0,
                th_max=max(think) if think else 0,
                ans_mean=sum(ans) / len(ans) if ans else 0)


def main():
    print("=" * 108)
    print("PER-CONFIG TOKEN / CENSORING / EMPTY-ANSWER TABLE")
    print("empty = answer_tokens 0 with finish_reason length: the whole budget went into thinking,")
    print("the item returned NOTHING. It is not a truncated answer.")
    print("=" * 108)
    hdr = ("%-22s %6s %7s %8s %7s %7s %9s %9s %9s"
           % ("config", "rows", "scored", "censored", "empty", "pass", "scored%", "th_mean", "ans_mean"))
    print(hdr)
    print("-" * len(hdr))

    groups = [("BOX width 112", sorted(glob.glob(BOX + "/*.jsonl"))),
              ("LOCAL width 4", sorted(glob.glob(LOC + "/*.jsonl")))]
    data = {}
    for label, files in groups:
        print("[%s]" % label)
        for f in files:
            name = os.path.basename(f)[:-6]
            rows = load(f)
            data[name] = rows
            s = stats(rows)
            print("%-22s %6d %7d %8d %7d %7d %9.1f %9.0f %9.0f"
                  % (name, s["rows"], s["scored"], s["cens"], s["empty"], s["passes"],
                     100.0 * s["scored"] / max(1, s["rows"]), s["th_mean"], s["ans_mean"]))
            if s["cens"]:
                print("%-22s   of %d censored rows, %d are EMPTY answers (%.1f%% of censored)"
                      % ("", s["cens"], s["empty"], 100.0 * s["empty"] / s["cens"]))
        print()

    # ---- seed means, per arm, on that arm's own intersection with a1 --------------------------
    print("=" * 108)
    print("SEED-MEAN PER ARM (box, width 112). The arm is the MEAN of its two seeds.")
    print("Intersection is per-arm: items scored by a1 AND by BOTH seeds of that arm.")
    print("=" * 108)

    a1 = data.get("a1")
    if not a1:
        print("a1 not loaded - cannot compute seed means")
        return 1
    a1map = {r["id"]: r.get("score") for r in a1 if r.get("score") is not None}

    print("%-6s %6s %8s %8s %8s %9s %9s %5s %5s"
          % ("arm", "n", "a1_pass", "s07", "s08", "arm_mean", "delta_pp", "b", "c"))
    print("-" * 78)
    for arm in ("a2", "a3", "a4", "a5"):
        s07 = data.get("%s_seed-20261207" % arm)
        s08 = data.get("%s_seed-20261208" % arm)
        if not (s07 and s08):
            print("%-6s MISSING SEED" % arm)
            continue
        m07 = {r["id"]: r.get("score") for r in s07 if r.get("score") is not None}
        m08 = {r["id"]: r.get("score") for r in s08 if r.get("score") is not None}
        common = set(a1map) & set(m07) & set(m08)
        n = len(common)
        if not n:
            print("%-6s EMPTY INTERSECTION" % arm)
            continue
        a1p = sum(1 for i in common if a1map[i] == 1)
        p07 = sum(1 for i in common if m07[i] == 1)
        p08 = sum(1 for i in common if m08[i] == 1)
        mean = (p07 + p08) / 2.0
        delta = 100.0 * (mean - a1p) / n
        # b/c summed over BOTH seeds: 2n paired comparisons, NOT independent (a seed pair of the
        # same item is correlated), so any interval built on it is ANTI-CONSERVATIVE. Stated here
        # and in the doc rather than silently presented as a clean paired test.
        b = sum(1 for i in common if a1map[i] == 1 and m07[i] != 1) + \
            sum(1 for i in common if a1map[i] == 1 and m08[i] != 1)
        c = sum(1 for i in common if a1map[i] != 1 and m07[i] == 1) + \
            sum(1 for i in common if a1map[i] != 1 and m08[i] == 1)
        print("%-6s %6d %7d/%d %8d %8d %9.1f %+9.2f %5d %5d"
              % (arm, n, a1p, n, p07, p08, mean, delta, b, c))

    print()
    print("NOTE: b/c above are summed over 2n comparisons and are NOT independent - a seed pair of")
    print("the same item is correlated, so an interval built on them is anti-conservative. The")
    print("per-seed paired tests (scripts/eval_compare.py) remain the primary evidence.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
