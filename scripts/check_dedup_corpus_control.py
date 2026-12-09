#!/usr/bin/env python3
"""Live positive control for the eval dedup, on the REAL assembled corpus.

The claim under test is "residual overlap 0". An absence claim needs a control that could have
reported presence, and it must run on the corpus itself through the SAME code path the build uses.

Three runs, one invocation:
    A  the real corpus, unmodified   -> must CONTAIN real contamination (the known 13-word cases,
                                        including math500/test/precalculus/1201) and still leave
                                        residual 0 after removal
    B  the real corpus + 4 fixtures  -> each detector's count rises by exactly 1
    C  the real corpus, fixtures gone -> every count returns to A's value   (0-threshold: back)

Run A is the real-case arm the leader asked for: it does not use a synthetic copy of the 1201
problem, it asserts that the document the leader independently found is caught by the build's own
detector. Fixtures exist only to prove each detector CAN fire, not to stand in for the real case.

Each fixture is built to fire EXACTLY ONE detector, so a rise of 1 in a column cannot be another
detector's work.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dedup_eval as D

REAL_CASE = "math500:test/precalculus/1201.json"


def build_fixtures(eval_paths: list, out_path: str) -> dict:
    items = []
    for p in eval_paths:
        items += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    prompts = sorted((e["prompt"] for e in items), key=lambda s: -len(s.split()))
    exact_prompt = items[0]["prompt"]
    near_prompt = prompts[0]
    cont_prompt = prompts[1]

    near_words = near_prompt.split()
    near_words[len(near_words) // 2] = "zeta"
    near_text = " ".join(near_words)

    filler = ("The archive had been moved twice that year and nobody had updated the index, so the "
              "clerk spent the morning reading shelf marks that no longer matched the rooms they "
              "described. It was tedious work but not difficult, and by noon the correspondence had "
              "been sorted by date rather than by subject, which was the only order the surviving "
              "catalogue still supported.")
    cont_text = "Problem:\n" + filler + " Here is a passage quoted from another source: " + cont_prompt + " " + filler + "\n\nSolution:\n(placeholder trace)"

    vb_words = D.norm(prompts[2]).split()
    run_start = max(0, (len(vb_words) - 13) // 2)
    vb_run = " ".join(vb_words[run_start : run_start + 13])
    vb_text = "Problem:\n" + filler + " " + vb_run + " " + filler + "\n\nSolution:\n(placeholder trace)"

    rows = [
        {"source": "fixture-exact", "doc_id": 0, "first_user": "", "text": "Problem:\n" + exact_prompt.replace(" ", "  ") + "\n\nSolution:\n(placeholder trace)"},
        {"source": "fixture-near", "doc_id": 1, "first_user": "", "text": "Problem:\n" + near_text + "\n\nSolution:\n(placeholder trace)"},
        {"source": "fixture-containment", "doc_id": 2, "first_user": "", "text": cont_text},
        {"source": "fixture-verbatim", "doc_id": 3, "first_user": "", "text": vb_text},
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {
        "near_jaccard": D.jaccard(D.shingles(D.words(near_text)), D.shingles(D.words(near_prompt))),
        "containment_jaccard": D.jaccard(D.shingles(D.words(cont_text)), D.shingles(D.words(cont_prompt))),
        "verbatim_run": vb_run,
    }


def run_dedup(raw_dir: str, out_dir: str, report: str, eval_paths: list) -> dict:
    cmd = [sys.executable, "scripts/dedup_eval.py", "--raw-dir", raw_dir, "--out-dir", out_dir, "--report", report]
    for p in eval_paths:
        cmd += ["--eval", p]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-1200:])
        print(proc.stderr[-1200:], file=sys.stderr)
    return json.load(open(report, encoding="utf-8"))


def counts(rep: dict) -> dict:
    m = rep["removed"]
    return {
        "exact": m["exact"], "near": m["near"], "containment": m["containment"],
        "verbatim": m.get("verbatim_run", 0), "residual": rep["residual_overlap_total"],
        "docs": rep["documents_seen"],
        "implicated": set((rep.get("contamination_rule") or {}).get("implicated_eval_items") or []),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=".artifacts/corpus")
    ap.add_argument("--scratch", default=".artifacts/dedup-control")
    ap.add_argument("--eval", action="append", default=None)
    args = ap.parse_args()
    eval_paths = args.eval or [p for p in D.DEFAULT_EVAL if os.path.exists(p)]

    if os.path.exists(args.scratch):
        shutil.rmtree(args.scratch)
    os.makedirs(args.scratch)
    real = sorted(f for f in os.listdir(args.raw_dir) if f.endswith(".jsonl") and not f.startswith("deduped") and not f.startswith("fixtures"))
    for name in real:
        os.symlink(os.path.abspath(os.path.join(args.raw_dir, name)), os.path.join(args.scratch, name))

    staging = tempfile.mkdtemp(prefix="dedup-fixtures-")
    fixture_src = os.path.join(staging, "fixtures.jsonl")
    meta = build_fixtures(eval_paths, fixture_src)
    print("fixture geometry: near Jaccard %.4f (threshold %.2f), containment Jaccard %.4f"
          % (meta["near_jaccard"], D.NEAR_THRESHOLD, meta["containment_jaccard"]))
    if not (D.NEAR_THRESHOLD <= meta["near_jaccard"] < 1.0):
        print("CONTROL INVALID: near fixture is not inside the band")
        return 2

    print("run A: real corpus, no fixtures ...", flush=True)
    a = counts(run_dedup(args.scratch, args.scratch, os.path.join(args.scratch, "report-A.json"), eval_paths))
    print("   A ->", {k: v for k, v in a.items() if k != "implicated"}, flush=True)
    print("   A real cases found:", len(a["implicated"]), "| includes %s: %s" % (REAL_CASE, REAL_CASE in a["implicated"]), flush=True)

    shutil.copy(fixture_src, os.path.join(args.scratch, "fixtures.jsonl"))
    print("run B: real corpus + 4 fixtures ...", flush=True)
    b = counts(run_dedup(args.scratch, args.scratch, os.path.join(args.scratch, "report-B.json"), eval_paths))
    print("   B ->", {k: v for k, v in b.items() if k != "implicated"}, flush=True)

    os.remove(os.path.join(args.scratch, "fixtures.jsonl"))
    print("run C: fixtures removed ...", flush=True)
    c = counts(run_dedup(args.scratch, args.scratch, os.path.join(args.scratch, "report-C.json"), eval_paths))
    print("   C ->", {k: v for k, v in c.items() if k != "implicated"}, flush=True)

    failures = []
    if not (a["docs"] == b["docs"] - 4 == c["docs"]):
        failures.append("population must grow by 4 then return: A=%d B=%d C=%d" % (a["docs"], b["docs"], c["docs"]))
    if REAL_CASE not in a["implicated"]:
        failures.append("real case %s was NOT found in the baseline corpus" % REAL_CASE)
    if a["verbatim"] < 1:
        failures.append("baseline must show real contamination (verbatim >= 1), got %d" % a["verbatim"])
    for key, expect in (("exact", 1), ("near", 1), ("containment", 1), ("verbatim", 1)):
        if b[key] != a[key] + expect:
            failures.append("%s must rise by exactly %d: A=%d B=%d" % (key, expect, a[key], b[key]))
        if c[key] != a[key]:
            failures.append("%s must return to A after fixtures are removed: A=%d C=%d" % (key, a[key], c[key]))
    for name, r in (("A", a), ("B", b), ("C", c)):
        if r["residual"] != 0:
            failures.append("run %s has residual %d, must be 0" % (name, r["residual"]))

    print("")
    print("%-4s %-7s %-7s %-13s %-9s %-9s %s" % ("run", "exact", "near", "containment", "verbatim", "residual", "docs"))
    for name, r in (("A", a), ("B", b), ("C", c)):
        print("%-4s %-7d %-7d %-13d %-9d %-9d %d" % (name, r["exact"], r["near"], r["containment"], r["verbatim"], r["residual"], r["docs"]))
    if failures:
        print("CORPUS DEDUP CONTROL: FAIL")
        for f in failures:
            print("  - " + f)
        return 1
    print("CORPUS DEDUP CONTROL: PASS (real case found; every detector fires and returns)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
