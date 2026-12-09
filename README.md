# Do loop adapters improve a 1.7B looped language model?

**A pre-registered experiment with a negative result.** Ten configurations, a fixed evaluation set of
1,041 items, two batch widths, one rented A100 and one laptop GPU. Total measured spend: **$10.54**.

![license](https://img.shields.io/badge/code-Apache--2.0-blue)
![adapters](https://img.shields.io/badge/adapters-LFM_Open_License_v1.0-orange)
![result](https://img.shields.io/badge/result-negative-red)
![preregistered](https://img.shields.io/badge/pre--registered-yes-informational)
![spend](https://img.shields.io/badge/measured_spend-%2410.54-lightgrey)

---

## The verdict, first

> **No adapter arm beat the training-free looped model.**
>
> On the pre-registered primary denominator — the intersection of items scored by all nine box
> configurations, **n = 371** — the training-free looped bar (`a1`) scores **339/371 = 91.4%**.
> Seven of the eight adapter runs are statistically indistinguishable from it. One is significantly
> worse *and does not replicate across its own two seeds*.
>
> **And the loop itself does not help either.** Measured directly against the unlooped model at the
> same width (n = 661), the training-free looped model is significantly **worse**: −1.21 pp, 95% CI
> [−2.27, −0.30], p = 0.0386, one-directional.
>
> The honest one-liner: **the loop costs about 1.2 pp, and none of the four adapter arms recovers it.**
> Training bought parity at best, and instability at worst.

A secondary result is worth as much as the headline, and it is about **measurement** rather than
models: roughly **a quarter of all items returned an empty answer** because the 4,096-token budget was
consumed entirely inside the model's reasoning block. "26% censored" reads like partial data. It is
not. See [§ The number that misleads](#the-number-that-misleads).

---

## What was tested

A looped transformer applies a block of layers more than once to the same hidden state. The base
model here is **LFM3-1.7B** (LiquidAI), looped over layer passes. The question: **do small trained
adapters on top of the loop beat the loop itself?**

| config | what it is | seeds |
|---|---|---|
| `stock` | the unlooped base model | 1 |
| **`a1`** | **the training-free looped model — the bar to beat** | 1 |
| `a2` | loop adapter, "T2" (gated low-rank workspace, rank 16) | 2 |
| `a3` | LoRA control (`q_proj`/`o_proj`, rank 4) — the *d1* control | 2 |
| `a4` | branched T2 | 2 |
| `a5` | persistent T2 | 2 |

Every arm was trained to a **fixed, equal compute budget** — eight training units, all completed,
seeds verified to agree within 0.05%.

---

## Results

### Does looping help? `stock` vs `a1`

Same instrument, both local, batch width 4. This is a separate question from the arm comparisons and
is deliberately not folded into the headline.

| | scored on intersection | pass | % |
|---|---|---|---|
| `stock` (unlooped) | 661 | **591** | **89.4** |
| `a1` (looped) | 661 | 583 | 88.2 |

| comparison | b | c | Δ | 95% CI | exact McNemar |
|---|---|---|---|---|---|
| `a1` vs `stock` | **2** | **10** | **−1.21 pp** | **[−2.27, −0.30]** | **p = 0.0386** |

One-directional: on items both models finished, the looped model fails 10 that the unlooped model
passes and passes only 2 that it fails. The interval excludes zero.

**Caveat that runs in the result's favour:** `a1` censors more than `stock` (334 vs 299), so the
intersection is biased toward items the looped model *could* finish — i.e. against the observed
result. On the full set the raw scores are 88.3% (`stock`) against 87.4% (`a1`), the same direction.

### Per-arm accuracy

`b` = items the bar passes and the arm fails. `c` = items the arm passes and the bar fails.
`delta` is on the **common-scored intersection** — only items both configurations actually finished —
so it cannot be produced by one configuration skipping the hard half.

| config | b | c | Δ | 95% CI | exact McNemar |
|---|---|---|---|---|---|
| `a2` seed-20261207 | 3 | 5 | −0.54 pp | [−2.16, +1.08] | p = 0.727 |
| `a2` seed-20261208 | 1 | 4 | −0.81 pp | [−1.89, +0.27] | p = 0.375 |
| `a3` seed-20261207 | 2 | 6 | −1.08 pp | [−2.70, +0.27] | p = 0.289 |
| `a3` seed-20261208 | 3 | 8 | −1.35 pp | [−2.96, +0.54] | p = 0.227 |
| `a4` seed-20261207 | 3 | 7 | −1.08 pp | [−2.70, +0.54] | p = 0.344 |
| `a4` seed-20261208 | 1 | 4 | −0.81 pp | [−2.16, +0.27] | p = 0.375 |
| `a5` seed-20261207 | 5 | 10 | −1.35 pp | [−3.50, +0.81] | p = 0.302 |
| **`a5` seed-20261208** | **2** | **25** | **−6.20 pp** | **[−8.89, −3.77]** | **p < 0.0001** |

The seven non-flagged rows are reported as **"no disagreement detected at n = 371"** — never as
"verdicts are unaffected". The intervals are tight enough to exclude an improvement beyond about
1–2 pp, which is a real bound.

### Seed means — the arm is the unit, not the seed

`a5`'s two seeds disagree with each other. Publishing per-seed cells alone would let a reader pick the
seed that supports the story they already had, so each arm is also reported as the **mean of its two
seeds**, on an intersection computed per arm:

| arm | n | bar | seed 07 | seed 08 | arm mean | Δ |
|---|---|---|---|---|---|---|
| `a2` | 515 | 459 | 457 | 458 | 457.5 | −0.29 pp |
| `a3` | 434 | 389 | 391 | 389 | 390.0 | **+0.23 pp** |
| `a4` | 531 | 473 | 467 | 468 | 467.5 | −1.04 pp |
| `a5` | 501 | 443 | 434 | 419 | 426.5 | **−3.29 pp** |

Note `a3` moves **positive** here while both of its per-seed cells were negative. That is not a
fluctuation to average away — the intersection changed (434 items instead of 371), so the two tables
answer slightly different questions. It means **`a3`'s apparent deficit is not robust to the choice
of denominator**, and it must not be reported as a deficit.

**Does each arm reproduce with itself?**

| arm | b | c | Δ | McNemar | verdict |
|---|---|---|---|---|---|
| `a2` | 16 | 13 | +0.52 pp | p = 0.711 | reproduces |
| `a3` | 7 | 8 | −0.21 pp | p = 1.000 | reproduces |
| `a4` | 17 | 16 | +0.16 pp | p = 1.000 | reproduces |
| **`a5`** | **19** | **33** | **−2.46 pp** | **p = 0.070** | **does not reproduce** |

`a2`, `a3` and `a4` are stable across seeds. **`a5` is not** — and that instability is exactly what
manufactured the significant regression above. A single seed of `a5` would have supported either
*"no effect"* or *"a serious 6 pp regression"* with equal confidence.

### Per-arm thinking, censoring and empty answers

`empty` = `answer_tokens == 0` with `finish_reason == "length"`: the entire budget was spent inside
the reasoning block and the item returned **no content at all**.

| config | rows | scored | censored | **empty** | pass | scored % | think (mean) | answer (mean) |
|---|---|---|---|---|---|---|---|---|
| `a1` (bar) | 1041 | 711 | 330 | **305** | 620 | 68.3 | 2282 | 169 |
| `a2` s07 | 1041 | 695 | 346 | 332 | 591 | 66.8 | 2240 | 171 |
| `a2` s08 | 1041 | 664 | 377 | 364 | 569 | 63.8 | 2291 | 155 |
| `a3` s07 | 1041 | **519** | **522** | **510** | 461 | **49.9** | 2686 | 111 |
| `a3` s08 | 1041 | 626 | 415 | 392 | 554 | 60.1 | 2364 | 133 |
| `a4` s07 | 1041 | 691 | 350 | 330 | 593 | 66.4 | 2180 | 164 |
| `a4` s08 | 1041 | 695 | 346 | 322 | 594 | 66.8 | 2160 | 165 |
| `a5` s07 | 1041 | 721 | 320 | 294 | 601 | **69.3** | 2117 | 202 |
| `a5` s08 | 1041 | 631 | 410 | 389 | 517 | 60.6 | 2400 | 142 |
| `stock` (width 4) | 1041 | 742 | 299 | 270 | 655 | **71.3** | 2184 | 177 |

Two things this table exists to make unavoidable:

1. **Between 90.3% and 97.7% of censored rows are empty answers.** Roughly a quarter of all items
   produced *nothing*.
2. **`a3` seed-20261207 lost more than half its set** (519 of 1,041 scored). That is config behaviour,
   not a regression against a baseline — but it is also what narrows every intersection in this
   README, because an item enters an intersection only if *every* configuration in it finished.

---

## The number that misleads

This is the finding we would most want someone else to carry forward.

**"26% censored" is not "26% truncated".** Every row with `finish_reason=length` looks the same in a
summary: the budget ran out. But the overwhelming majority spent the entire 4,096 tokens inside the
thinking block and returned **an empty answer** — scored as `None`, contributing nothing.

That distinction changes what the number *means*:

- if censoring were truncation, the scored subset would be a **partial** measurement of those items;
- in fact the scored subset **excludes** those items entirely, and the excluded ones are
  disproportionately the hard ones.

Which produces a second trap: **the primary denominator is only 371 of 1,041 items (35.6%)**. The
intersection analysis answers a question about items *every* configuration could finish. That is a
selected subset, not the full set — and it is why `a3`'s censoring narrows the intersection toward
items that are easy for the most verbose configuration.

And a third: **full-set pass rates are not comparable across configurations.** Membership drift is
large enough to invent a result. For example `a2` seed-07 gains 82 scored items (57 passing) and
loses 98 items the bar scored (81 of them passes) — a net −24 passes on the full set, about
**−2.3 pp of pure composition**. A report built on full-set pass rates would have shown a difference
that does not exist.

---

## Why a negative result is worth trusting here

A negative is only as good as the controls behind it.

- **Pre-registered.** The design, thresholds and analysis were written down before the eval ran, with
  13 dated amendments appended as decisions changed. None were edited in place.
- **The bar is not a straw man.** `a1` is the *training-free* looped model — the thing the adapters
  were supposed to improve. Every arm is compared against it, not against `stock`.
- **Both directions reported.** `b` and `c` are published separately. A delta of 0 with `b = c = 15`
  is noise; a delta of 0 with `b = 1, c = 0` is a different claim.
- **Two seeds per arm**, with seed-pair agreement published as its own table — which is what caught
  `a5`.
- **The instrument was screened.** Before comparing verdicts across batch widths, a paired bias
  screen was run at **widths 4, 16 and 112**, returning `b = 0, c = 0` at each. That screen is what
  licenses comparing quality across widths at all. It licenses nothing about throughput.
- **Failures were kept.** Five rents died before the eval ran; each is in the cost table with its
  cause rather than quietly omitted.

---

## Methods

**Model.** LFM3-1.7B, looped. Thinking is always enabled by design, so `max_tokens` must leave room
for the reasoning block — a tight budget is consumed inside it and yields an empty answer, which is
the failure mode documented above.

**Evaluation set.** 1,041 items, frozen with a printed sha256
(`e9876ab806bc84fd…`): 500 from MATH-500 and 541 from IFEval. Scoring uses the harness's own verdict
rules, not a second scorer written for the paper.

**Training.** Eight units at a fixed equal-compute budget; teardown verified twice; 8 of 8 adapters
verified by digest. Adapters are published in `adapters/`.

**Evaluation protocol.**
- one fixed batch width applied **uniformly** to the bar and every arm;
- per-item resume, so an interrupted configuration never restarts from zero;
- `finish_reason=length` recorded as **budget exhaustion**, never as a wrong answer;
- a partial configuration is **excluded** from every intersection, never included at a smaller `n`;
- point estimates are reported with their range and `n`, and gates are decided at the pessimistic end.

**Instruments.** Nine configurations on one rented **A100 80 GB** at **batch width 112**; `stock` and
`a1` additionally on a laptop **RTX 4050** at **batch width 4**. Comparing quality across that split
is licensed *only* by the bias screen. **Throughput is never compared across it** — the change is
designed to move throughput.

---

## Reproduction

The evaluation set, the analysis scripts, the trained adapters and every result file are in this repo.

```bash
# 1. Score a configuration (resumable; skips items that already carry a verdict)
python scripts/eval_score.py \
    --backend hf --adapter adapters/a2/seed-20261207/adapters.pt \
    --max-tokens 4096 --batch 112 \
    --out results/a2_seed-20261207.jsonl

# 2. The pre-registered analysis: common-scored intersection, membership as its own
#    column, paired b/c with an exact McNemar test and a seeded bootstrap CI.
python scripts/eval_compare.py \
    --config a1=results/a1.jsonl \
    --config a2=results/a2_seed-20261207.jsonl \
    --ref a1

# 3. Token / censoring / empty-answer table and per-arm seed means
python scripts/eval_tables.py
```

Every number in this README is recomputed by `scripts/eval_tables.py` from the files in `results/`.
The results document that mirrors this README, with the full caveat list, is in
[`07-results-20261209.md`](07-results-20261209.md).

---

## Cost — measured, not estimated

Figures below are summed from **invoice line items**, not wall-time × rate. Partial hours bill, so
wall-time arithmetic understates the total: the first failed rent was estimated at $0.06 and billed
$0.162.

| item | cost |
|---|---|
| training, 8 units (4.667 h billed) | **$2.060** |
| eval rents — 8 instances, 7 of which died before producing a result | **$8.483** |
| laptop evaluation (RTX 4050) | **$0.00** |
| **total** | **$10.54** |

The eight eval rents, all measured:

| instance | cost | outcome |
|---|---|---|
| `64834793` | $0.162 | driver 555 could not run the required CUDA 13 wheels — died at install |
| `64836412` | $0.004 | the image tag did not exist |
| `64842998` | $0.503 | proved the deploy path end-to-end; stopped when credit ran short |
| `64856846` | $0.001 | aborted |
| `64857012` | $0.446 | baked-in spend cap would have self-destroyed earlier than the job needed |
| `64861218` | $0.528 | superseded |
| `64865911` | $1.035 | **bias screen passed at width 112**; killed by a reporting bug in the gate that decides whether to spend |
| `64870843` | **$5.804** | **the evaluation box** — 9 configurations, destroyed, 0 instances and zero billing verified |

The last row is the honest cost of the answer: **$5.80 of the $10.54 bought the actual measurement.**

---

## Limitations

- **371 of 1,041 items** in the primary denominator (35.6%). A selected subset, not the full set.
- The two analysis tables use **different intersections** (371 vs 434–531). Their numbers are not
  interchangeable.
- **Full-set pass rates are not comparable** across configurations (see membership drift above).
- **< 100% of items are scored**, and the unscored ones are not missing at random — they are the
  items that ran out of budget.
- `a5`'s regression is **seed-dependent**, so it is a property of that seed, not established as a
  property of the arm.
- **Per-step logit margins** were measured after publication (the port's CPU replay) and the two
  engines **diverge**: on 8 items at width 4 and 60 tokens, top-1 is identical on only 1, and 7 diverge
  before the cap, worst top1-minus-top2 margin gap **4.75**. Only the *margin* is comparable across
  engines (log-sum-exp cancels in a difference); the absolute logit scale is not, so no ULP-of-logits
  claim may be derived. What survives is verdict robustness on a small n — verdicts agree 25/25 with
  b=0, c=0 over the 25-item overlap, while generated token counts match **0 of 25**. That is answer
  robustness, not engine equivalence, and it is why the evaluation was never moved onto the port.
- An unexplained **7 h 05 m gap** occurred during local evaluation in which zero rows were produced,
  and the four rows that followed carried only ~2 minutes of tokens. The mechanism is
  **undetermined**; it is recorded as a defect, not a result.

### What the data does **not** support

Stated explicitly, because an unsupported reading is more dangerous than a missing one — it arrives
with a number attached.

- ❌ *"Training loop adapters degrades the model."* Only `a5` shows a consistent negative direction,
  and its magnitude is seed-dependent (−1.35 pp / −6.20 pp). `a3`'s seed mean is **positive**.
- ❌ *"The adapters failed, so looping does not help."* Different question. `a1` **is** the looped
  model; the arms are adapters on top of it.
- ❌ *"`a3` is worse because it censors more."* The intersection controls for that, and under a
  per-arm denominator `a3` is +0.23 pp.
- ❌ *Any throughput comparison across widths.* Width 4 and width 112 ran on different hardware under
  different batch shapes.
- ❌ *"`a5` seed-20261208 is 6 pp worse"* as a property of the arm. It is a property of *that seed*.

---

## Where we went wrong

A negative result is only half the finding. This is the postmortem, written after the numbers were
in, and it is deliberately unflattering. Each item is labelled **measured** (a number in this repo)
or **judgement** (our reading, which a reader should feel free to dispute).

### 1. The evaluation set was saturated, and we resolved almost nothing

**Measured.** The bar scores **91.4%** (339/371) on the box intersection and `stock` scores **89.4%**
(591/661) locally. At those levels the instrument can resolve about **2 percentage points** and no
finer — the confidence intervals exclude improvements larger than roughly 1–2 pp, which sounds
precise but is useless when every real effect we were looking for was smaller than that.

**The consequence is the headline.** "No arm beat the bar" is true, but it is partly a statement
about the *set*: an eval that sits near 90% has too few discriminating items left to separate a good
adapter from a null one. **We needed a harder set before we needed more training.** That is the
single biggest design failure in the programme.

### 2. The empty-answer censoring was found late, and our primary analysis hid it

**Measured.** ~26% of items are censored, and **90.3–97.7% of censored rows are EMPTY ANSWERS** —
the whole 4,096-token budget consumed inside the reasoning block, returning no content at all. `a3`
seed-07 lost **half its set** (519 of 1,041 scored).

Three separate failures, in increasing order of seriousness:

- **We found it late.** A censoring rate this high is visible in a handful of items and should have
  been caught by the *first* smoke run, not by an analysis after the fact.
- **`a3` losing half its set was a signal, and we treated it as a curiosity.** A configuration that
  cannot finish half the items is telling you the budget is wrong for that configuration.
- **The common-scored intersection actively hid the behaviour.** That denominator removes precisely
  the items where configurations disagree about censoring — which is a *finding*, not noise. The
  primary analysis was designed to be robust to membership drift, and it bought that robustness by
deleting the most informative rows. The intersection must be reported **beside** the censoring
  table, never instead of it.

### 3. The per-arm training budget was too small to attribute the result to the mechanism

**Judgement.** The postmortem's figure is **~20M tokens per arm**, and at that scale a null result
does not distinguish "the mechanism does not work" from "the mechanism was never given enough signal
to show". We can say the arms did not beat the bar. **We cannot say the adapter idea is wrong.**

The correct response was to narrow the scope — pick *one* mechanism and give it a real budget —
rather than running four mechanisms at a budget that cannot resolve any of them.

### 4. The loop was a guess, and we never swept it

**Measured.** The looped model is **1.21 pp WORSE** than the unlooped one (b=2, c=10, p=0.0386).

**Judgement, and this is the uncomfortable one.** The layer-pass count (in the 8–11 range) was a
guess, never a sweep. So the entire adapters programme was built on a decomposition parameter that
nobody had validated — and the decomposition turned out to be a net negative. Every adapter in this
repository was trained on top of a choice we did not test.

### 5. Thinking-token efficiency was not a co-primary metric, and it should have been

**Measured.** Thinking length *drives* the censoring: `a3` spends a mean 2,686 thinking tokens per
item against the bar's 2,282, and censors 522 items instead of 330.

**Judgement.** We treated deliberation length as a diagnostic rather than a target. Since budget
exhaustion decides whether an item is scored at all, **thinking-token efficiency belongs beside
accuracy as a co-primary outcome** — a change that shortens reasoning can raise the pass rate without
making the model any smarter, and nothing in our original design would have separated those two
effects.

### 6. Operational waste — the money and the hours

**Measured, from invoice lines.** Total spend **$10.54**, of which **$8.48** was evaluation rents. Seven
of eight rents died before producing a result. The evaluation box itself was **$5.80**.

**Judgement, and the postmortem's own estimate: 30–40% of that was avoidable.** Specifically:

- **We rented the wrong card first.** An A100 80 GB at **$1.27/h** against a viable PCIe alternative at
  **$0.871/h** — a 46% premium on the single largest line item, for a workload that is bandwidth-bound
  rather than compute-bound.
- **A seven-hour stall** produced zero rows while a live process sat at 88% CPU, and nothing alerted.
  The mechanism is still **undetermined**.
- **Width and cache-memory estimates were wrong twice**, once badly enough that a configuration asked
  for more VRAM than the machine physically had (`0.95 × 6141 MiB` against 5,646 MiB free).
- **Seven failed rents before the eighth worked.** Each failure was individually reasonable; together
  they were a quarter of the spend.

### What we did get right

Worth stating plainly, because a postmortem that only lists failures teaches the wrong lesson.

- **Pre-registration**, with 13 dated amendments appended and never edited in place.
- **Paired `b`/`c` reported separately**, with an exact McNemar test and a seeded bootstrap interval —
  never a bare delta.
- **Two seeds per arm.** This is what caught `a5`: one seed showed a 6 pp regression, the other showed
  nothing, and without the pair we would have published whichever seed we liked.
- **The training-free looped model as the bar**, not `stock`. Comparing adapters against the unlooped
  model would have produced a flattering, meaningless positive.
- **Publishing the negative in full**, including the empty-answer finding that makes our own primary
  analysis look weaker.

### What to fix first, next time

**Not more training.** In order:

1. **Raise the eval difficulty** until there is resolution where the models actually sit — a set that
   saturates at 90% cannot answer the question this programme asked.
2. **Find the root cause of the empty answers.** ~26% of items returning nothing is a harness-level
   defect first and a model property second, and it silently sets the denominator of everything else.
3. **Sweep the loop**, or drop it: a decomposition parameter that is a guess should not have four
   training runs built on top of it.
4. **Then** and only then, train — one mechanism, with a budget large enough to distinguish "wrong"
   from "underfed".

## Repository layout

```
README.md                     this file
07-results-20261209.md        the full results document with the complete caveat list
PRE-REGISTRATION.md           the design, written before the run
AMENDMENT-*.md                dated amendments, appended never edited
*.md                          the rest of the experiment record (methods, ladder, runbook)
scripts/                      evaluation, analysis, training
eval/                         the frozen 1,041-item evaluation set
results/                      every configuration's per-item verdicts
  results/local/              the laptop width-4 runs
adapters/                     the trained adapters (a2–a5, two seeds each)
deploy/                       how the evaluation box was provisioned
```

---

## Licence — two licences, and they are not the same

This repository is not uniformly licensed, and the distinction matters.

| what | licence |
|---|---|
| our original work — harness (`scripts/`), evaluation set (`eval/`), analysis, documents | **Apache-2.0** ([LICENSE](LICENSE)) |
| **the adapters** (`adapters/`) — Derivative Works of LFM3-1.7B | **LFM Open License v1.0** ([LFM-OPEN-LICENSE.md](LFM-OPEN-LICENSE.md)) |
| the base model weights | **not distributed here** — obtain from Liquid AI and accept its licence |

**The adapters are not Apache-2.0.** They are Derivative Works of `LiquidAI/LFM3-1.7B` and are
distributed under the LFM Open License v1.0, of which this repository carries a copy as §4(a)
requires. Each `adapters.pt` holds only the trained delta applied on top of the frozen base model;
the base weights themselves are **not** redistributed. See [`adapters/README.md`](adapters/README.md)
for the modification notice (§4(b)) and attribution (§4(c)). No endorsement by Liquid AI is implied;
this is an independent research artefact.

**If you intend commercial use, read §5 of the LFM Open License first.** It conditions Commercial Use
on an annual-revenue threshold of **US$10,000,000** and exempts qualified non-profits for research
purposes. That restriction travels with the Derivative Work, not with our code.
