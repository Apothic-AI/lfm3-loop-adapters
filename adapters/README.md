# Adapters — Derivative Works of LFM3-1.7B

These files are **not** original work and they are **not** Apache-2.0. They are **Derivative Works**
of `LiquidAI/LFM3-1.7B` and are distributed under the **LFM Open License v1.0**, a copy of which is
at [`../LFM-OPEN-LICENSE.md`](../LFM-OPEN-LICENSE.md).

| | |
|---|---|
| Base model | `LiquidAI/LFM3-1.7B` |
| Licensor | Liquid AI, Inc. |
| Licence | LFM Open License v1.0 (`license_name: lfm1.0`) |
| Copy of licence | [`../LFM-OPEN-LICENSE.md`](../LFM-OPEN-LICENSE.md) |

## Notice of modification

**These files were created by us and differ from the base model.** They are not weights of the base
model and they do not contain it. Each `adapters.pt` holds only the trained delta (low-rank
factors / gating parameters) that is applied on top of the frozen base model at load time. This
notice satisfies the "prominent notices stating that You changed the files" condition of LFM Open
License v1.0 §4(b).

The base model weights themselves are **not** redistributed here. To use these adapters you must
obtain LFM3-1.7B from Liquid AI and accept its licence separately.

## Attribution

Base model: **LFM3-1.7B**, Copyright Liquid AI, Inc., made available under the LFM Open License v1.0.
No endorsement by Liquid AI is implied. This repository is an independent research artefact and is
not affiliated with or sponsored by Liquid AI.

## Commercial use

LFM Open License v1.0 §5 conditions Commercial Use on the user or their Legal Entity not exceeding an
annual revenue **Threshold of US$10,000,000**, and exempts Qualified Non-Profit Organizations using
the work for Non-Commercial or Research Purposes. **If you intend commercial use, read §5 of the
licence before using these adapters** — the restriction travels with the Derivative Work, not with
our code.

## What this repository's Apache-2.0 does and does not cover

- **Apache-2.0** covers our *original* contributions: the harness under `scripts/`, the evaluation
  set under `eval/`, the analysis and the documents.
- **Apache-2.0 does NOT cover the files in this directory.** We cannot and do not relicense
  Derivative Works of LFM3-1.7B; §4 permits additional terms for our own modifications only, and
  only where use of the underlying Work still complies with the LFM Open License.

## Files

```
a2/seed-20261207/adapters.pt   loop adapter "T2"      (gated low-rank workspace, rank 16)
a2/seed-20261208/adapters.pt
a3/seed-20261207/adapters.pt   LoRA control (q_proj/o_proj, rank 4)
a3/seed-20261208/adapters.pt
a4/seed-20261207/adapters.pt   branched T2
a4/seed-20261208/adapters.pt
a5/seed-20261207/adapters.pt   persistent T2
a5/seed-20261208/adapters.pt
```
