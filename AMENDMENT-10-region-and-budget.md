# Amendment 10 — the measured token basis, the scored region, and the abort condition

**Status:** decided before any full-eval run. Appended, dated, never edited in place.
**Date:** 2026-12-08. **Author:** lfm3-leader. **Source:** `lfm3-eval-build` slice (n=18, a2 adapter, no spend).

## A10.1 — The token basis is measured, and it is a floor

A bounded slice replaced the model in A8.7:

```
math500  n=12  mean 1312.1 tokens/item   min 361  max 2048   at cap 6/12
ifeval   n=6   mean 1615.7 tokens/item   min 679  max 2048   at cap 2/6
COMBINED n=18  mean 1413.3               sum 25439           at cap 8/18  (44%)
task-weighted to the real mix (500 math / 541 ifeval): 1470 tokens/item
```

**1,470 tokens/item is a FLOOR, not a settled mean**, for the reason the builder gave: 44% of items hit
the 2,048 cap, and a capped item is censored — its true length is ≥ 2,048 and unknown. My model assumed a
third would cap; the measurement says 44%. The non-capped half is short (median ~790), which is why the
mean still lands near 1,500 while the tail is heavier than modelled.

Also true of the numbers: the slice takes the first N items in file order, not a random sample, and the
per-task means come from n=12 and n=6. Slice, not distribution.

## A10.2 — The eval runs at 4,096, and the budget is not shrunk to fit the cost

The temptation is to run at 2,048, which is the number just measured and therefore the number that makes
the estimate look good. **Rejected, for a measurement reason:** at 2,048 the run would be measuring the cap.
44% of items already stop there, so a 2,048 run converts the model's tail into budget exhaustion and then
reports that as if it were the model's length. `.4` says "generous `max_tokens`", and a cap that binds on
44% of items is not generous.

**So: `max_tokens` 4,096 for the full eval.** Consequence, stated rather than discovered: the true mean at
4,096 is unknown and could be materially above 1,470 — if every capped item ran to the cap, the mean would
approach 2,300 and the token total would rise by ~50%. That uncertainty is handled by A10.3, not by
shortening the budget.

## A10.3 — The abort condition is measured on the rent, not assumed before it

The rent proceeds in a fixed order:

1. Start the box, load base + one adapter, and run **the first 40 items at `max_tokens 4096`**.
2. Measure tokens/item and decode tok/s on those 40, and project the full total
   (1,041 items × 10 configurations × measured mean).
3. **Continue only if the projected cost fits inside the approved cap.** Otherwise destroy and report the
   projection. A projection that does not fit is a result, not a failure.

This makes the spend bounded by a measurement taken on the target card at the intended budget, rather than
by an estimate made on a different card at a smaller one.

## A10.4 — The scored region is the ANSWER, and the divergence is reported

**Decision: ifeval is scored on the answer region** — what the model emits after its think block, which is
what a user actually receives. The whole-text verdict is recorded per item (`score_whole_text`,
`ok_whole_text`) and the **divergence count is reported with the pass rate**.

**Why this needed deciding rather than defaulting:** in the slice, **2 of 4 scored ifeval items flip verdict**
depending on the region. Half of the scored items are affected, so the region is a first-order part of the
instrument, not a formatting detail.

The reasoning for the answer region: a constraint satisfied only inside a hidden reasoning trace has not been
satisfied in the response a user gets, and a model should not be credited for it. The opposite reading —
that a thinking model's constraint compliance should be judged on everything it generated — is recorded as
the whole-text column so a later reader can see both. **The primary claim uses the answer region, stated
explicitly wherever the pass rate appears.**

**Empty answer region** (budget spent entirely inside thinking, `finish_reason: length`) is budget exhaustion,
recorded as such and never scored as a wrong answer — unchanged from Amendment 7.

## A10.5 — What is now settled and what is still open

Settled: the item set, the scoring rules, the constraint families, the region, the budget, the token basis,
the abort condition.

Still open, and a human decision: **the spend itself** (`ub_w43w8c`, $13 estimated, $25 cap). No box is
created before it is answered, and A10.3's projection is what enforces the cap once it is.
