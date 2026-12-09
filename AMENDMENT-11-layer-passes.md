# Amendment 11 — the layer-pass counts for THIS checkpoint, and a stale number of mine

**Status:** correction, appended. **Date:** 2026-12-08. **Author:** lfm3-leader.
**Caused by:** `lfm3-eval-build` refusing to implement a control value on my say-so, and measuring it instead.

## A11.1 — Amendment 7 carried the pre-correction numbers, and this document already had the right ones

Amendment 7 (mine) said:

> A1 (training-free looped, the bar) = **32 passes** per generated token → compare with A2/A5 at 32.

**Measured on the real checkpoint** (`arms.build_arm` on `.artifacts/bf16`, `num_hidden_layers 24`,
block 8..11 = 4 layers):

| arm | layer passes / token | Amendment 7 said |
|---|---|---|
| stock (T=1) | **24** | — |
| A1, A2, A5 (T=2) | **28** | 32 |
| A4 (branched, K=2 + shared first pass) | **32** | 32 (by coincidence) |
| A2 at T=3 | **32** | 36 |

**The pre-registration was right and I was wrong.** Its *Amendment 3*, written after G0 and before any
training step, states exactly this correction — 24 / 28 / 32 — and adds: *"Any equal-compute claim made
against the old numbers is void."* I copied the superseded column into Amendment 7 and then handed the
stale figure to the builder as a fixture value it should assert. It measured instead and refused. That is
the correct behaviour and the reason the number is now right.

## A11.2 — No claim is voided, because the relations that make "equal compute" meaningful all hold

| relation | measured | holds |
|---|---|---|
| A1 = A2 = A5 at T=2 | 28 = 28 = 28 | yes |
| A1 > stock | 28 > 24 | yes |
| A4 = A2 at T=3 | 32 = 32 | yes |

The comparison is between arms at equal pass count, and every pairing the pre-registration asks for is
still equal. What changes is the **absolute** number on the label: an eval report that quotes 32 for A1 or
36 for T=3 is quoting the 28-layer arithmetic and is wrong for this model. **Any absolute pass count in an
eval table is 24 / 28 / 32.**

## A11.3 — The fixture now pins the relations, not my arithmetic

The control is `arm plans on the real shape: stock=24 a1=28 a2=28 block=4 layers=24`, with PASS and FAIL
directions, and a deliberate red on the failure the bar could hide behind — `resolve_arm_mode` returning
`"stock"` for `a1` — which produces:

```
FAIL arm/mode-a1 :: --arm a1 with no adapter must build the weightless arm
SUITE RED: 1 failure(s) of 362 checks
```

So a regression that made the bar resolve to stock would fail the gate rather than quietly making every
arm look like a win against a baseline it never met.

## A11.4 — A1 is reachable now, and proven to generate

`--arm a1` with no `--adapter` calls `arms.build_arm(model, arm="a1")` and uses its plan and modules;
`describe` records `arm: a1`, `layer_passes_per_token: 28`. End-to-end on the local card, 1 item, 512
budget: 512 generated tokens (406 thinking / 105 answer), `finish_reason: length`, 26.70 tok/s decode.
The lower rate against a2's 30.72 is card state (sm = 780/3105 MHz, the card never ramped on a short run),
not arm cost — A1 and A2 are both 28 passes per token, so **A1 costs what A2 costs per token**, which is
why it can serve as the equal-compute bar at all.

Three refusals are loud rather than silent: `--adapter … --arm a1` ("weights wearing the bar's name"),
weightless `a2..a5` ("only a1 is weightless"), and `--arm` disagreeing with a bundle's own arm (which
previously relabelled the weights without saying so).
