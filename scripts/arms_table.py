#!/usr/bin/env python3
"""Merge per-unit run.json from one or more rentals into ONE table.

WHY: each box writes its own summary.json (or per-unit run.json when its bound truncated before the
summary), so an experiment spanning two rentals has two records and no single table. Run 6 delivers
a2/a3/a4; the follow-up box delivers the rest. The eight-unit matrix only exists by merging.

RULES, each learned the hard way in this space:

  * A unit is COMPLETE only when its own record says status=complete. Driver index counts a unit that is
    still running, so index 6/8 can mean five usable units. A unit with a partial checkpoint and no
    run.json is UNMEASURED, never a completed unit with missing fields.
  * Every row carries its own started_utc/finished_utc and the path it was read from. A number without
    its instant and its source is a claim about a different run.
  * The same (arm, seed) in two roots is a CONFLICT unless the records agree; say so rather than picking
    one, because two honest measurements of one subject disagreeing means an instrument resolved the
    wrong thing.
  * A zero needs a positive control: no run.json at all is CANNOT MEASURE (exit 3), never an empty table
    that reads as "nothing ran".

TWO SCHEMAS EXIST AND THIS HANDLES BOTH, measured 2026-12-07:
  trainer per-unit run.json:  {"arm": "A2", "config": {"seed": ...}, "run": {"tokens_consumed": ...}}
                              - began life reading the SUMMARY row schema and printed seed None and
                                tokens None against real files, so the flat names below are not assumed.
  driver summary row:         {"arm": "a2", "seed": ..., "tokens_consumed": ...} (flat)
  Note `arm` differs in CASE between the two ("A2" vs "a2"); normalising it is what stops one unit
  appearing twice as two different units.
"""
import argparse
import glob
import hashlib
import json
import os
import sys

DEFAULTS = ["/workspace/.local/state/lfm3/train-run6",
            "/workspace/.local/state/lfm3/train-run-a5"]


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()[:16]


def normalise(raw):
    """One row, whichever schema it came from."""
    run = raw.get("run") or {}
    cfg = raw.get("config") or {}
    bud = raw.get("budget") or {}
    cor = raw.get("corpus") or {}
    ck = raw.get("checkpoint") or {}
    arm = raw.get("arm")
    return {
        "arm": (arm or "?").lower(),
        "seed": raw.get("seed", cfg.get("seed")),
        "status": raw.get("status"),
        "tokens_consumed": raw.get("tokens_consumed", run.get("tokens_consumed")),
        "token_budget": raw.get("token_budget", run.get("token_budget", bud.get("token_budget"))),
        "layer_passes_consumed": raw.get("layer_passes_consumed", run.get("layer_passes_consumed")),
        "target_total_layer_passes": raw.get("target_total_layer_passes",
                                             run.get("target_total_layer_passes",
                                                     bud.get("target_total_layer_passes"))),
        "peak_vram_mib": raw.get("peak_vram_mib"),
        "steady_tokens_per_second": raw.get("steady_tokens_per_second",
                                             run.get("steady_tokens_per_second")),
        "wall_seconds": raw.get("wall_seconds", run.get("wall_seconds")),
        "short_by_tokens": raw.get("short_by_tokens", run.get("short_by_tokens")),
        "started_utc": raw.get("started_utc"),
        "finished_utc": raw.get("finished_utc"),
        "manifest_sha256": raw.get("manifest_sha256", cor.get("manifest_sha256")),
        "checkpoint_sha256": ck.get("sha256"),
        "trainer": raw.get("trainer") or raw.get("driver"),
    }


COMPARE = ("status", "tokens_consumed", "token_budget", "layer_passes_consumed",
           "steady_tokens_per_second", "wall_seconds")


def collect(root):
    out = []
    seen = set()
    for pat in ("summary.json", "**/run.json"):
        for p in glob.glob(os.path.join(root, pat), recursive=True):
            if p in seen:
                continue
            seen.add(p)
            try:
                d = json.load(open(p))
            except Exception:
                continue
            rows = d.get("rows") if isinstance(d.get("rows"), list) else [d]
            for r in rows:
                if r.get("arm"):
                    out.append({"root": root, "path": p, "sha": digest(p), "row": normalise(r)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", action="append", default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    roots = args.root or DEFAULTS

    found = []
    for r in roots:
        got = collect(r)
        print("# %-56s %d unit record(s)" % (r, len(got)), file=sys.stderr)
        found.extend(got)
    if not found:
        print("arms_table: CANNOT MEASURE - no run.json under any root", file=sys.stderr)
        for r in roots:
            print("  absent or empty: %s" % r, file=sys.stderr)
        return 3

    by_unit, conflicts = {}, []
    for f in found:
        key = (f["row"]["arm"], str(f["row"]["seed"]))
        if key not in by_unit:
            by_unit[key] = f
            continue
        a, b = by_unit[key]["row"], f["row"]
        if any(a.get(k) != b.get(k) for k in COMPARE):
            conflicts.append({"unit": key, "a": by_unit[key]["path"], "b": f["path"]})

    rows = [by_unit[k] for k in sorted(by_unit, key=lambda k: (k[0], str(k[1])))]
    complete = [f for f in rows if f["row"]["status"] == "complete"]

    # TOKEN BUDGETS ARE PER-ARM, so they must never be read as work. Each arm is sized so its LAYER
    # PASSES reach the same target (a4 spends 32 passes/token against the 28 reference, so it gets
    # 17.5M tokens where a2/a3 get 20.0M). Printing tokens/budget beside passes/target keeps the two
    # quantities distinguishable: the budget column answers "what was it allowed", the passes column
    # answers "what work did it do", and only the second is comparable across arms.
    print("%-4s %-9s %-9s %11s %11s %21s %8s %9s %7s  %-9s %s" % (
        "arm", "seed", "status", "tokens", "budget", "passes/target", "peakMiB", "tok/s", "wall_s",
        "started", "source"))
    for f in rows:
        r = f["row"]
        passes = "%s/%s" % (r["layer_passes_consumed"], r["target_total_layer_passes"])
        print("%-4s %-9s %-9s %11s %11s %21s %8s %9s %7s  %-9s %s%s" % (
            r["arm"], str(r["seed"]), r["status"], r["tokens_consumed"], r["token_budget"],
            passes, r["peak_vram_mib"], r["steady_tokens_per_second"],
            (str(r["wall_seconds"]).split(".")[0] if r["wall_seconds"] else None),
            (r["started_utc"] or "?")[11:19],
            os.path.relpath(f["path"], os.path.dirname(f["root"])),
            "" if not r["short_by_tokens"] else "  SHORT by %s" % r["short_by_tokens"]))

    per_arm = {}
    for f in complete:
        per_arm[f["row"]["arm"]] = per_arm.get(f["row"]["arm"], 0) + 1
    print("", file=sys.stderr)
    print("units: %d COMPLETE of %d recorded; per arm %s" % (
        len(complete), len(rows),
        ", ".join("%s x%d" % (a, per_arm[a]) for a in sorted(per_arm)) or "none"), file=sys.stderr)
    if conflicts:
        print("CONFLICT: %d unit(s) recorded twice with different measurements:" % len(conflicts),
              file=sys.stderr)
        for c in conflicts:
            print("  %s: %s vs %s" % (c["unit"], c["a"], c["b"]), file=sys.stderr)
    if args.json:
        print(json.dumps({"units": [{"key": list(k), "row": v["row"], "path": v["path"],
                                    "sha": v["sha"]} for k, v in sorted(by_unit.items())],
                          "complete": len(complete), "conflicts": conflicts}, indent=2))
    return 0 if not conflicts else 4


if __name__ == "__main__":
    raise SystemExit(main())