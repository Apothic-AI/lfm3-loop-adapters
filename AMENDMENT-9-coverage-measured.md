# Amendment 9 — the ifeval denominator, measured; and one quantity that is not static

**Status:** measured after Amendment 8, before any model has been scored on the full set.
Appended, dated, never edited in place. **Date:** 2026-12-08. **Author:** lfm3-leader.
**Source:** `lfm3-eval-build`, static analysis of the frozen set plus the merged scorer.

## A9.1 — Coverage is 510 of 541, and the residual is a single family

Amendment 8 expected "~511 of 541 scored, ~30 unscored (≈5.5%)". **Measured: 510 scored (94.3%),
31 `unscored_constraint` (5.7%)**, and **all 31 are `language:response_language`**. No other id
contributes a single unscored item, so the residual is one family rather than a long tail — which is
the strongest form this correction could have taken.

Scored surface: 24 instruction ids across 13 families. Items touching each family (a multi-constraint
item counts once per family it touches): formatting 153, keyword 118, count_units 97, case 84, comma 66,
startend 66, word_count 50, repeat_prompt 41, letter_frequency 33, placeholder 27, separator 14,
nth_paragraph_first_word 12, constrained_response 10.

**This supersedes the amendment-8 estimate. The 31 `language` items are excluded from the pass rate and
their denominator prints beside it, as A8.3 requires.**

## A9.2 — "Items the whitespace rule decides" is not a static property, and I asked for it wrongly

I asked the builder for "the count of items the whitespace rule decides" as pure static analysis. That
was wrong, and the correction is worth keeping: the quantity is defined as **strict fails AND
whitespace-insensitive passes**, which is a function of the MODEL answer, not of the reference. It
cannot be computed without a model, and asking for it as set statistics conflated what is static with
what is measured.

**What is static is the exposure bound:** of 133 expression references, **45 contain whitespace in
normalised form**. Those 45 — at most 4.3% of the 1,041 items — can be decided by spacing alone; the
other 88 expressions and all 367 numeric references cannot be affected by the rule at all.

**So the rule is bounded and symmetric:** bounded because at most 45 items can turn on it, symmetric
because it applies to the A1 bar and every arm identically. The per-item record carries both verdicts,
and the aggregate reports the observed decided-count with its `n` — a slice, not a set property.

A first bounded slice (12 math500 + 6 ifeval, a2 adapter, no spend) already shows the convention is not
rare: reference `\left( 3, \frac{\pi}{2} \right)` against extracted `(3,\frac{\pi}{2})` is
`strict_match: false`, `whitespace_insensitive_match: true` — 1 of 1 scored expression items so far.
n=1 is a hint, not a rate, and the slice totals are reported with their `n` when they land.

## A9.3 — What this does not change

The frozen set, the item count, the equal layer-pass accounting, the two-directional fixtures, the
`unscored_constraint` rule, and the requirement that no capability claim is made before the full run.