#!/usr/bin/env python3
"""Freeze the LFM3 arm-evaluation set (bead swarm-a5w9.3, stage 1).

WHY A FROZEN FILE AND NOT A DATASET NAME
----------------------------------------
`PRE-REGISTRATION.md` requires the item file, its item count and its `sha256` to be
recorded BEFORE the first training step, and every arm to be scored on that exact
file. A dataset *name* is not a frozen set: it resolves to whatever the hub serves
that day, and a hub-side revision would silently change the items between arms.
So this downloads once, pins the dataset revision, samples deterministically, and
writes a single JSONL whose bytes are the eval set.

STOPPING RULE
-------------
If the download fails, this script stops -- it does not substitute a different
dataset. Any substitution has to be a recorded decision made before results, never
a fallback invented at 3am.

COMPOSITION (fixed here, before any result)
-------------------------------------------
    140 MATH-500   reasoning anchor, MIT
     60 IFEval      instruction-following slice, Apache-2.0
    ---
    200 items, seed 20261206, proportional stratified sample without replacement.

Stratification keys: MATH-500 by `subject`; IFEval by the instruction family
(the part of an instruction id before the colon, e.g. `length_constraints`). This
keeps one subject or one instruction family from dominating the sample. The
manifest records the achieved composition against the population so the claim can
be checked rather than taken on trust.

OUTPUTS
    eval/lfm3-eval-v1.jsonl             the eval set (bytes = identity)
    eval/lfm3-eval-v1.manifest.json     provenance, counts, seed, sha256, licence
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict

# Standing rule for this repo: Xet's CAS path stalled at zero bytes for three minutes
# with the process idle and no error (prep stream A, 2026-12-06). freeze time is a
# download, so it runs with Xet off. See deploy/pull_watchdog.py.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

SEED = 20261206
MATH_SOURCE = "HuggingFaceH4/MATH-500"
MATH_SPLIT = "test"
MATH_N = 140
IFE_SOURCE = "google/IFEval"
IFE_SPLIT = "train"
IFE_N = 60


def stratified_sample(rows: list[dict], stratum_key: str, n: int, seed: int) -> list[int]:
    """Proportional stratified sample without replacement, deterministic in `seed`.

    Buckets are visited in sorted order so the RNG is consumed in a fixed sequence;
    ties in the largest-remainder allocation break on the stratum name, not on dict
    order.
    """
    buckets: dict = defaultdict(list)
    for i, r in enumerate(rows):
        buckets[stratum_key(r)].append(i)
    total = len(rows)
    if n > total:
        raise SystemExit(f"requested {n} > population {total}")

    exact = {k: n * len(v) / total for k, v in buckets.items()}
    alloc = {k: int(v) for k, v in exact.items()}
    leftover = n - sum(alloc.values())
    order = sorted(buckets, key=lambda k: (-(exact[k] - alloc[k]), k))
    for k in order[:leftover]:
        alloc[k] += 1

    rng = random.Random(seed)
    picks: list[int] = []
    for k in sorted(buckets):
        idxs = sorted(buckets[k])  # stable order before sampling
        picks.extend(rng.sample(idxs, alloc[k]))
    return sorted(picks)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true",
                    help="every item from every source, no sampling (v2)")
    ap.add_argument("--n", type=int, default=None,
                    help="total item count, allocated proportionally across tasks (v2)")
    ap.add_argument("--out", default=None, help="default depends on --full/--n")
    ap.add_argument("--manifest", default=None, help="default depends on --full/--n")
    ap.add_argument("--assert-superset", action="append", default=[], metavar="JSONL",
                    help="fail unless every id in JSONL appears in the produced set")
    ap.add_argument("--force", action="store_true",
                    help="allow overwriting an existing frozen file (never the default)")
    args = ap.parse_args()

    if args.full and args.n is not None:
        raise SystemExit("--full and --n are mutually exclusive: --full is every item, --n is a size")

    # The v1 defaults stay exactly as they were, so a run with no flags still
    # reproduces the frozen v1 set (checked by digest, not assumed). Anything that
    # expands the set is v2 and writes its own files.
    if args.full or args.n is not None:
        eval_set = "lfm3-eval-v2"
        out_path = args.out or "eval/lfm3-eval-v2.jsonl"
        manifest_path = args.manifest or "eval/lfm3-eval-v2.manifest.json"
        mode = "full" if args.full else "n"
    else:
        eval_set = "lfm3-eval-v1"
        out_path = args.out or "eval/lfm3-eval-v1.jsonl"
        manifest_path = args.manifest or "eval/lfm3-eval-v1.manifest.json"
        mode = "v1"

    if os.path.exists(out_path) and not args.force:
        raise SystemExit(
            f"refusing to overwrite frozen eval file {out_path}: its bytes ARE the eval set. "
            "Pass --force only when the new bytes are the intended freeze."
        )

    from datasets import load_dataset
    from huggingface_hub import HfApi

    api = HfApi()
    prov = {}
    for name in (MATH_SOURCE, IFE_SOURCE):
        info = api.dataset_info(name)
        prov[name] = {
            "revision_sha": info.sha,
            "declared_license": (info.card_data or {}).get("license", None),
        }

    # MATH-500's card declares no licence, and that silence is not a licence. The
    # problems are a repackaging of the MATH benchmark, whose own card declares MIT,
    # so record BOTH facts: the content licence and the fact that this repackaging
    # states none. Left as "MIT (unstated by the mirror)" rather than silently
    # upgraded to "MIT", because redistribution rests on the upstream terms.
    upstream = api.dataset_info("hendrycks/competition_math")
    math_license = {
        "content_license": "mit",
        "evidence": (
            "HuggingFaceH4/MATH-500 card declares no licence field; upstream "
            "hendrycks/competition_math declares license:mit "
            f"(revision {upstream.sha}), and MATH-500 is a 500-item subset of the MATH "
            "benchmark (per the MATH-500 card, via OpenAI prm800k splits)."
        ),
        "redistribution_caveat": (
            "this mirror states no licence of its own; redistribution of the item text "
            "rests on the upstream MIT terms, not on a grant from the mirror"
        ),
    }
    ife_license = {
        "content_license": prov[IFE_SOURCE]["declared_license"],
        "evidence": f"declared on the google/IFEval card at revision {prov[IFE_SOURCE]['revision_sha']}",
    }

    math_ds = load_dataset(MATH_SOURCE, split=MATH_SPLIT, revision=prov[MATH_SOURCE]["revision_sha"])
    ife_ds = load_dataset(IFE_SOURCE, split=IFE_SPLIT, revision=prov[IFE_SOURCE]["revision_sha"])

    math_rows = list(math_ds)
    ife_rows = list(ife_ds)
    ife_stratum = lambda r: r["instruction_id_list"][0].split(":")[0]  # noqa: E731

    if mode == "full":
        # Every item, no sampling, no seed: the dataset order at the pinned revision
        # IS the order, and the manifest records that revision.
        math_pick = list(range(len(math_rows)))
        ife_pick = list(range(len(ife_rows)))
    elif mode == "n":
        total_pop = len(math_rows) + len(ife_rows)
        if args.n < 1:
            raise SystemExit("--n must be positive")
        if args.n > total_pop:
            raise SystemExit(f"--n {args.n} exceeds the population {total_pop}")
        n_math_target = round(args.n * len(math_rows) / total_pop)
        n_math_target = max(0, min(n_math_target, len(math_rows)))
        n_ife_target = min(args.n - n_math_target, len(ife_rows))
        math_pick = stratified_sample(math_rows, lambda r: r["subject"], n_math_target, SEED)
        ife_pick = stratified_sample(ife_rows, ife_stratum, n_ife_target, SEED + 1)
    else:
        math_pick = stratified_sample(math_rows, lambda r: r["subject"], MATH_N, SEED)
        ife_pick = stratified_sample(ife_rows, ife_stratum, IFE_N, SEED + 1)

    items = []
    for i in math_pick:
        r = math_rows[i]
        items.append(
            {
                "id": f"math500:{r['unique_id']}",
                "task": "math500",
                "prompt": r["problem"],
                "reference": r["answer"],
                "meta": {"subject": r["subject"], "level": str(r["level"])},
            }
        )
    for i in ife_pick:
        r = ife_rows[i]
        items.append(
            {
                "id": f"ifeval:{r['key']}",
                "task": "ifeval",
                "prompt": r["prompt"],
                "reference": None,
                "verify": {
                    "instruction_id_list": list(r["instruction_id_list"]),
                    "kwargs": list(r["kwargs"]),
                },
                "meta": {"key": str(r["key"])},
            }
        )

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")

    digest = sha256_file(out_path)
    # Pin the manifest to the exact bytes it describes, so the two cannot drift.
    jsonl_bytes = os.path.getsize(out_path)

    # Subset check, run against the produced ids rather than against a memory of them.
    # A claim that a new set superset-s an old one is exactly the kind of assertion
    # that is cheap to make and expensive to be wrong about, so it is recorded with
    # the ids that were missing, not just a boolean.
    our_ids = {it["id"] for it in items}
    superset = []
    for path in args.assert_superset:
        with open(path, encoding="utf-8") as f:
            their = [json.loads(line)["id"] for line in f if line.strip()]
        missing = [i for i in their if i not in our_ids]
        superset.append({
            "path": path,
            "sha256": sha256_file(path),
            "item_count": len(their),
            "present": len(their) - len(missing),
            "missing_count": len(missing),
            "missing_ids_sample": missing[:20],
            "ok": not missing,
        })
    n_math = sum(1 for it in items if it["task"] == "math500")
    n_ife = sum(1 for it in items if it["task"] == "ifeval")
    manifest = {
        "eval_set": eval_set,
        "path": out_path,
        "item_count": len(items),
        "counts_by_task": {"math500": n_math, "ifeval": n_ife},
        "sha256": digest,
        "bytes": jsonl_bytes,
        "seed": SEED if mode != "full" else None,
        "selection": {
            "method": (
                "all items from every source, no sampling (deterministic in the pinned revision)"
                if mode == "full"
                else "proportional stratified sample without replacement"
            ),
            "requested_total": None if mode == "full" else (args.n if mode == "n" else MATH_N + IFE_N),
            "strata": {"math500": "subject", "ifeval": "instruction family (id before ':')"},
            "ifeval_seed_offset": 1,
            "ordering": (
                "dataset row order at the pinned revision (--full has no seed to order by)"
                if mode == "full"
                else "rows sorted by integer index before sampling; strata visited in sorted order"
            ),
        },
        "superset_check": superset,
        "sources": {
            MATH_SOURCE: {
                "split": MATH_SPLIT,
                "population": len(math_rows),
                "sampled": n_math,
                "revision_sha": prov[MATH_SOURCE]["revision_sha"],
                "license": math_license,
                "fields_used": ["problem", "answer", "unique_id", "subject", "level"],
            },
            IFE_SOURCE: {
                "split": IFE_SPLIT,
                "population": len(ife_rows),
                "sampled": n_ife,
                "revision_sha": prov[IFE_SOURCE]["revision_sha"],
                "license": ife_license,
                "fields_used": ["prompt", "instruction_id_list", "kwargs", "key"],
            },
        },
        "achieved_math_subjects": dict(
            sorted(Counter(it["meta"]["subject"] for it in items if it["task"] == "math500").items())
        ),
        "population_math_subjects": dict(
            sorted(Counter(r["subject"] for r in math_rows).items())
        ),
        "availability": "downloaded once at freeze time (network reachable); the file is self-contained thereafter",
        "scoring_note": (
            "math500: exact match on the reference final answer after normalisation (scorer is a "
            "stage-2 deliverable and may not change the item set). ifeval: official IFEval "
            "instruction verifiers over the recorded instruction_id_list + kwargs. Neither task is "
            "agentic, so the Docker tool-isolation rule in 03-eval-discipline.md does not apply to "
            "this eval set."
        ),
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")

    print(json.dumps(manifest, indent=2, sort_keys=True))
    failed = [s for s in superset if not s["ok"]]
    if failed:
        print(f"SUPERSET CHECK FAILED: {len(failed)} set(s) have missing ids", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
