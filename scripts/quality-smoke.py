#!/usr/bin/env python3
"""A small deterministic smoke test for output quality by quant.

Why this exists: `README.md` says `Q6_K` stays the default "until output quality is
measured", and nothing in this repo measured it. Every other comparison on this card
turned out to be prefill, decode or VRAM, and the quants are indistinguishable on all
three - so quality is the only measurement that could move the default.

What this is NOT: a benchmark. 16 items with exact-match answers, greedy decoding, one
run per quant. It can detect a broken or badly-degraded quant and it cannot rank two
close ones. Report it as a smoke test, never as "quality".

  quality-smoke.py --port 30001 --label Q6_K [--json out.json]

Every item ends by demanding `ANSWER: <value>` on its own line, and the last such line
in the whole reply wins - thinking is always on here, so the reasoning block is part of
the text the answer is extracted from.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import urllib.error
import urllib.request

TAIL = "\n\nEnd your reply with a final line of exactly the form: ANSWER: <value>"


def build_items() -> list[dict]:
    rng = random.Random(20261108)
    items: list[dict] = []

    # 6 arithmetic - one right answer, checkable by arithmetic rather than by judgement.
    for _ in range(6):
        a, b, c = rng.randint(12, 99), rng.randint(12, 99), rng.randint(2, 9)
        kind = rng.choice(["add", "mul", "chain", "sub"])
        if kind == "add":
            q, ans = f"What is {a} + {b}?", str(a + b)
        elif kind == "mul":
            q, ans = f"What is {a} * {b}?", str(a * b)
        elif kind == "chain":
            q, ans = f"What is ({a} + {b}) * {c}?", str((a + b) * c)
        else:
            hi, lo = max(a, b), min(a, b)
            q, ans = f"What is {hi} - {lo}?", str(hi - lo)
        items.append({"id": f"math-{kind}-{a}-{b}", "prompt": q + TAIL, "expected": ans})

    # 3 counting - the answer is a property of the supplied string, not of the model.
    for _ in range(3):
        word = "".join(rng.choice("abecidofugy") for _ in range(24))
        ch = "e"
        items.append(
            {
                "id": f"count-{ch}-in-{word[:6]}",
                "prompt": f'How many times does the letter "{ch}" appear in this string: "{word}"?'
                + TAIL,
                "expected": str(word.count(ch)),
            }
        )

    # 3 exact copy - verbatim recall of a supplied token sequence.
    for i in range(3):
        token = f"KX{rng.randint(100, 999)}-{rng.choice('ABCDEF')}{rng.randint(10, 99)}"
        items.append(
            {
                "id": f"copy-{i}-{token}",
                "prompt": f'Repeat this identifier back exactly, changing nothing: "{token}"' + TAIL,
                "expected": token,
            }
        )

    # 2 constraint - the whole answer, not a substring, must equal one word.
    for i, word in enumerate(["pinecone", "gravel"]):
        items.append(
            {
                "id": f"constraint-{word}",
                "prompt": f"Reply with the single word {word} and nothing else." + TAIL,
                "expected": word,
                "whole": True,
            }
        )

    # 2 format - a shape constraint with a unique correct rendering.
    # These deliberately ask for a multi-line answer block, because the first version of
    # this file appended the single-line ANSWER tail to a prompt that also said "nothing
    # else" - a contradiction that made every quant fail identically, which is how a
    # harness defect announces itself.
    for i in range(2):
        n = 3 + i
        lines = "\n".join(str(k) for k in range(1, n + 1))
        items.append(
            {
                "id": f"format-{i}-{n}lines",
                "prompt": f"Output the numbers 1 to {n}, one per line, in ascending order. "
                "Then finish with a line reading exactly ANSWER: followed by those same "
                f"{n} lines, one per line, and nothing after them.",
                "expected": lines,
                "whole": True,
            }
        )

    return items


def answer_of(text: str) -> str:
    """Everything after the LAST `ANSWER:` marker.

    Multi-line on purpose: the format items answer with several lines, and an earlier
    version of this returned only the first line, which made those items unpassable.
    """
    last = None
    for m in re.finditer(r"ANSWER\s*:", text, flags=re.IGNORECASE):
        last = m
    if last is None:
        return ""
    tail = text[last.end() :]
    tail = tail.split("```")[0]
    return tail.strip().strip("`*_ ").strip()


def normalise(value: str) -> str:
    """Whitespace-insensitive comparison, so indentation is not a format failure."""
    return re.sub(r"\s+", " ", value).strip().lower()


def ask(port: int, prompt: str, max_output: int, timeout: float) -> tuple[str, str, dict]:
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_output,
        "temperature": 0,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.loads(r.read())
    except urllib.error.HTTPError as e:
        return "", f"HTTP {e.code}: {e.read().decode(errors='replace')[:200]}", {}
    except Exception as e:  # noqa: BLE001
        return "", f"{type(e).__name__}: {e}", {}
    choice = (body.get("choices") or [{}])[0]
    usage = body.get("usage") or {}
    return (
        choice.get("message", {}).get("content") or "",
        choice.get("finish_reason") or "",
        usage,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=30001)
    ap.add_argument("--label", required=True)
    ap.add_argument("--max-output", type=int, default=4096)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--only", default="", help="substring filter on item id")
    ap.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="times to ask each item; the frontier between quants is per item, so repeats "
        "belong on the item rather than on the quant",
    )
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    items = build_items()
    if args.only:
        items = [it for it in items if args.only in it["id"]]
        if not items:
            print(f"no item matches --only {args.only!r}", flush=True)
            return 2
    results = []
    for rep in range(args.repeat):
        for it in items:
            content, finish, usage = ask(args.port, it["prompt"], args.max_output, args.timeout)
            got = answer_of(content)
            if it.get("whole"):
                correct = normalise(got) == normalise(it["expected"])
            else:
                correct = normalise(it["expected"]) in normalise(got)
            # With thinking always on, a budget can be spent entirely inside the
            # reasoning block - that is a limit of THIS harness, not a quality result,
            # and reporting it as a wrong answer would blame the quant for the budget.
            exhausted = finish == "length"
            gen_tokens = usage.get("completion_tokens") or usage.get("output_tokens")
            results.append(
                {
                    "id": it["id"],
                    "rep": rep,
                    "kind": it["id"].split("-")[0],
                    "expected": it["expected"],
                    "got": got,
                    "correct": bool(correct),
                    "budget_exhausted": exhausted,
                    "finish": finish,
                    "gen_tokens": gen_tokens,
                    "chars": len(content),
                }
            )
            tag = "BUDGET" if exhausted else ("PASS" if correct else "FAIL")
            print(
                f"{tag:7s} rep{rep} {it['id']:34s} "
                f"expected={it['expected'][:18]!r:22s} got={got[:18]!r} "
                f"finish={finish} gen_tokens={gen_tokens}",
                flush=True,
            )

    n = len(results)
    k = sum(r["correct"] for r in results)
    exhausted = sum(r["budget_exhausted"] for r in results)
    answered = n - exhausted
    toks = [r["gen_tokens"] for r in results if r["gen_tokens"]]
    ex_toks = [r["gen_tokens"] for r in results if r["budget_exhausted"] and r["gen_tokens"]]
    ans_toks = [r["gen_tokens"] for r in results if not r["budget_exhausted"] and r["gen_tokens"]]
    kinds: dict[str, list[bool]] = {}
    for r in results:
        if not r["budget_exhausted"]:
            kinds.setdefault(r["kind"], []).append(r["correct"])
    print(f"\nRESULT {args.label}: {k}/{n} exact-match, {answered} answered, "
          f"{exhausted} budget-exhausted at max_output={args.max_output}", flush=True)
    if toks:
        print(
            f"  generated tokens: max={max(toks)} mean={sum(toks) / len(toks):.0f}"
            + (f" | answered mean={sum(ans_toks) / len(ans_toks):.0f}" if ans_toks else "")
            + (f" | budget-exhausted mean={sum(ex_toks) / len(ex_toks):.0f}"
               if ex_toks else ""),
            flush=True,
        )
    if exhausted:
        print(
            f"  {exhausted}/{n} items never emitted an ANSWER line: the whole budget went "
            "into the reasoning block. Those are a harness limit and are EXCLUDED from "
            "the per-category rates below, not counted as wrong answers.",
            flush=True,
        )
    for kind, vals in sorted(kinds.items()):
        print(f"  {kind:11s} {sum(vals)}/{len(vals)}", flush=True)
    if args.repeat > 1:
        print("  per item (correct / capped / wrong, over " f"{args.repeat} repeats):", flush=True)
        for it in items:
            rows = [r for r in results if r["id"] == it["id"]]
            ok = sum(r["correct"] for r in rows)
            cap = sum(r["budget_exhausted"] for r in rows)
            print(f"    {it['id']:34s} {ok} / {cap} / {len(rows) - ok - cap}", flush=True)
    if answered == 0:
        print("  INVALID RUN: nothing answered; raise --max-output.", flush=True)
    else:
        print(
            "NOTE smoke test, not a benchmark: 16 deterministic items, greedy, one run. "
            f"At n={answered} answered the 95% interval is roughly "
            f"{max(0.0, k / n - 0.24):.2f}-{min(1.0, k / n + 0.24):.2f}, so it can show a "
            "quant is broken and cannot rank two close ones.",
            flush=True,
        )
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(
                {
                    "label": args.label,
                    "n": n,
                    "correct": k,
                    "answered": answered,
                    "budget_exhausted": exhausted,
                    "by_kind": {k2: [sum(v), len(v)] for k2, v in kinds.items()},
                    "results": results,
                },
                fh,
                indent=1,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
