# Amendment 8 — answers to the scorer's seven questions, pre-registered before any scoring run

**Status:** decided before any model has been scored on this instrument. Appended, dated, never edited in place.
**Date:** 2026-12-08. **Author:** lfm3-leader. **Responds to:** `lfm3-eval-build`, commit `0a5fc58e9a`.
**Verified first:** blob sha256 `c469604d806dcba8…` (`eval_score.py`) and `7db683c3f00910d2…`
(`check_eval_score.py`); fixture suite run **against the blob** by the leader: `SUITE GREEN: 296 checks,
0 failures`. The worker's deliberate red (6 failures, then restored byte-identical) is accepted as run.

## A8.1 — The numeric bucket is a label, and Amendment 7's "318" was wrong

Amendment 7 said "numeric references (318 of 500)". That 318 came from a crude test —
`str(ref).strip().replace(".","").replace("-","").isdigit()` — which counts only plain decimal/integer
answers and silently excludes `\frac{…}` and other numeric-valued expressions.

**Measured: 367 exact-number / 133 expression** (318 plain + 47 `\frac` + 2 other numeric-valued).
The amendment's figure is superseded by the measured one, and the count is reported as
**367 exact-number / 133 expression**. Comparison is by value either way, so this changes a label, not a
verdict — which is exactly why it was cheap to correct and expensive to leave.

## A8.2 — Whitespace-insensitive comparison is the PRIMARY rule, not a fallback

Amendment 7 said "collapse internal spaces", which still fails `p - q` vs `p-q`. Whitespace carries no
meaning in a LaTeX math answer, so a human scorer would call those the same answer.

**Decision: whitespace-insensitive comparison is the primary expression rule, applied identically to every
config** — the A1 bar, the stock base, and all four arms. Two conditions make this a definition refinement
rather than a thumb on the scale:

1. It is decided **before any config has been scored**, and applies symmetrically. A leniency that applies
   to the bar as well as the arms cannot manufacture a win.
2. The per-item record carries **both** verdicts (`normalised_string` and
   `normalised_string_whitespace_insensitive`), and the aggregate reports **how many items the rule
   decides** — where strict fails and insensitive passes. If that number is large, it is information about
   how much of the eval rests on this convention, not a result to bury.

## A8.3 — Three families are added; `response_language` is not

Amendment 7 estimated ≤ 10% unscored and said the exact count would be measured, not asserted. **Measured:
93 of 541 unscored (17.2%)** — the estimate was wrong and this amendment says so rather than re-deriving it.

No model output has been scored yet, so amending the family list now is pre-registration, not goalpost
moving. **Added** (all mechanically checkable, no judge, no language identifier):

- `repeat_prompt` (41) — the response must repeat/echo the request verbatim or with a stated casing rule
- `constrained_response` (10) — the response must be one of an enumerated set
- `nth_paragraph_first_word` (12) — the Nth paragraph must start with a given word

**Not added: `response_language` (31).** Verifying "answer in language X" needs a language identifier, which
is a different instrument with its own error rate; adding one after implementation would silently change what
"scored" means. Those items stay `unscored_constraint`, and the denominator prints beside the pass rate.

**Expected coverage after the three additions: ~511 of 541 scored, ~30 unscored (≈5.5%), all
`response_language`.** The measured figure replaces this expectation as soon as it exists.

## A8.4 — The checkpoints are schema-2 arm bundles, not PEFT adapters

The brief said "PEFT adapter"; that was the leader's imprecision. The eight checkpoints are this repo's
schema-2 arm bundles (custom modules), `peft` is not in the venv, and loading them through `peft` would be
wrong by construction. **Loading through `arms.build_arm()` is correct, and refusing a PEFT directory by name
is required.**

## A8.5 — `max_tokens` stays 4096; the compute consequence is the leader's call

`.4` says "generous", so the default stays 4096. The measured consequence: at the probe's 30.72 tok/s decode
with 94.7% of tokens spent thinking, a budget-bound item costs ~2 minutes on the local card. That is an input
to the compute decision — **which is the leader's, not the worker's**, and is handled in A8.7.

## A8.6 — Two honest nulls, and neither is to be derived

- **`hard_token_loss`**: schema-2 checkpoints carry per-step `losses`, not a hard-token loss. Recorded
  `null` with `hard_token_loss_source` saying why. **"Where available" means absent here — do not derive it.**
  Deriving a quantity the artefact does not carry would be inventing a measurement.
- **HTTP back end `thinking_tokens`**: `null` with `thinking_split: "unknown"` unless the server returns
  `reasoning_content`. An honest null is worth more than an invented split. (Adapter runs use the in-process
  HF path, where the split is measured and template-aware.)

## A8.7 — Compute is not decided here; the measured basis is

The local card measures 30.72 tok/s (and 36.35 in a warmer card state — same code, different clocks, both
quoted with their conditions). At ~1,000–2,000 tokens per item that is **~14 h per config for 1,041 items, and
~140 h across ten configs** — so a full local eval is not a plan, it is a month of one machine's evenings.

A rent is therefore required for the full set, and **that is new spend beyond the approved eight-unit
training scope, so it is filed for the operator rather than assumed.** The ask carries the measured rate, the
estimated hours, and the estimated cost at the billed rate; no eval rent is created before it is answered.

## What this amendment does not do

It does not change the frozen set, the item count, the equal layer-pass accounting, the two-directional
fixture requirement, or the rule that `unscored_constraint` is never counted as a failure.
