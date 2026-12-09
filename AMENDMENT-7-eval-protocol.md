# Amendment 7 — equal-compute eval protocol (bead `swarm-a5w9.4`)

**Status:** pre-registered before any eval run. Appended, dated, never edited in place.
**Date:** 2026-12-08. **Author:** lfm3-leader.
**Supersedes nothing.** Amendment 6 fixed the eval SET (frozen v2, `e9876ab8…`, 1,041 items); this fixes how
those items are SCORED, which Amendment 6 did not specify.

## Why this amendment exists

`.4`'s acceptance names the bar ("vaultpls training-free looped at equal layer-pass budget") and the
quantities to track, but not the scoring rule. Inspecting the frozen set before writing any code turned up
the reason that matters:

| task | items | `reference` |
|---|---|---|
| `math500` | 500 | a LaTeX or numeric answer string |
| `ifeval` | 541 | **`None` on all 541** |

**52% of the frozen set has no reference answer.** Those items are verifiable by *constraint*, not by match
— that is IFEval's design, and it is correct — but it means the scoring rule for half the eval is a design
decision. A design decision discovered while reading scorer output is indistinguishable from a result, so it
is pre-registered here.

## What is scored, and what is not

**math500 (500 items) — exact match on a normalised answer.**
Normalisation: strip whitespace, strip `\boxed{…}` and `$…$`, drop trailing periods, collapse internal
spaces. Numeric references (318 of 500) additionally compare as `Decimal` after normalisation, so `1/2` and
`0.5` are handled by explicit rules rather than by string luck. The 182 non-numeric references (`p - q`,
expressions) compare as normalised strings. A response with no extractable final answer scores 0 and is
flagged `no_answer_extracted` — visible in the per-item record, never silently a wrong answer.

**ifeval (541 items) — mechanical constraint verification, on a stated subset.**
A first pass classified the prompts by constraint family and caught **335 of 541 (62%)**; the residual 206
carried separator, paragraph-count, placeholder-count and "or more"-style wording that the first pattern set
missed. **That 62% is a property of a quick classifier, not of the corpus** — reading the residual showed
constraints in essentially all of them. The families to implement, and the ones that will remain unscored,
are therefore fixed HERE, before implementation:

Scored (mechanically checkable without a judge):
1. word count (`at least N`, `N or more`, `less than N`, `exactly N`, `N+`)
2. sentence count, paragraph count, response count (`exactly two different responses`)
3. comma presence/absence and comma count
4. keyword include / exclude / frequency
5. letter frequency (`the letter e appears at least N times`)
6. case constraints (all caps, lowercase, capitalised-word counts)
7. formatting presence: JSON validity, bullet list, highlighted sections (`*…*`), title, postscript
8. start-with / end-with phrase
9. separator constraints (`separate … with 6 asterisk symbols`)
10. placeholder count (`at least N placeholders such as [name]`)

**Not scored, and reported as a fraction:** any item whose constraint cannot be verified by the rules above
(estimated ≤ 10% after implementation; the exact count is measured, not asserted, and printed with the
result). Such items are recorded `unscored_constraint` and excluded from the ifeval pass rate, with the
denominator printed beside it. **They are never counted as failures** — an unscored item and a failed item
must not share a bucket, or a scoring gap reads as a model weakness.

## The positive control that gates the scorer

Before the scorer may score a single model output, **every constraint family needs two hand-written fixtures:
one that PASSES and one that FAILS**, and the fixture set runs as a test. A checker that only ever returns
True passes every fixture it is given; a checker that only ever returns False fails everything and is
indistinguishable from a model that ignores instructions. Both directions are required for each family, and
the fixture suite exits non-zero if any family is exercised in only one direction.

This is the same rule that caught the `format 0/2` run: when every candidate fails the same item the same
way, the subject is the instrument.

## Equal layer-pass accounting (the comparison that makes the word "equal" mean something)

Per `.4` and PR §29–31, every claim compares arms at equal **layer-pass count**, never at equal steps or
equal tokens:

- A1 (training-free looped, the bar) = **32 passes** per generated token → compare with A2/A5 at 32.
- A4 (branched) must be run at the pass count that **matches T=3**, i.e. K=2 plus the shared first pass;
  the exact per-arm accounting is recorded beside every number, not assumed.
- A3 (d1 LoRA control) runs at the same pass count as the arm it is controlling for. **If A3 matches A2/A4/A5
  within noise, the gain is LoRA and not the recurrence** — that is a pre-registered falsification of the
  loop-adapter hypothesis, written up the same way a win would be.

## Recorded per item (so a later reader can re-derive any aggregate)

`id`, `task`, `score` (0/1 or `unscored_constraint`), `thinking_tokens`, `answer_tokens`,
`finish_reason`, `max_tokens` in force, `wall_ms`, and — for adapter runs — `gate_stats`, `alpha`, and
`hard_token_loss`. `finish_reason: length` is recorded as **budget exhaustion**, never as a wrong answer:
LFM3 always thinks, and a small budget is spent entirely inside the think block and returns empty content.
`max_tokens` is generous per `.4`, and the value used is printed with every table so a reader can see
whether a budget bound the run.

Card state is recorded beside every rate (`clocks.current.sm`, `clocks.max.sm`, `power.draw`, `temperature.gpu`,
`memory.used`) — a throughput number without its conditions is not reproducible.

## What this amendment does NOT decide

Compute (local 6 GB card vs a rent) is deliberately left open: it is decided by a measured generation rate
with an adapter loaded, not by an estimate. That measurement and its spend are stated on the bead before any
eval rent is created.
