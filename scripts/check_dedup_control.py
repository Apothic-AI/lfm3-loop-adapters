#!/usr/bin/env python3
"""Positive control for scripts/dedup_eval.py.

A residual overlap of 0 is the acceptance criterion, and a zero is only meaningful if the
instrument could have reported non-zero. This builds a four-document corpus whose answers
are known in advance -- one exact copy of an eval prompt, one copy changed by a single word
(which measures Jaccard 0.8744, inside the 0.80 threshold), one eval prompt embedded verbatim
inside a longer document, and one unrelated document -- and asserts that each detector fires
exactly once and the unrelated document survives.

Why the single-word variant exists: an earlier version of this control perturbed six words,
which dropped Jaccard below 0.80, so the near detector correctly did not fire and the control
failed on its own construction rather than on the code. A perturbation has to land INSIDE the
band it is testing.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dedup_eval as D


def main() -> int:
    eval_path = "eval/lfm3-eval-v1.jsonl"
    items = [json.loads(l) for l in open(eval_path, encoding="utf-8") if l.strip()]
    prompt = sorted((e["prompt"] for e in items), key=lambda s: -len(s.split()))[0]
    ws = prompt.split()
    pert_words = list(ws)
    pert_words[len(pert_words) // 2] = "zeta"
    pert = " ".join(pert_words)

    j_near = D.jaccard(D.shingles(D.words(pert)), D.shingles(D.words(prompt)))
    print("measured Jaccard, one word changed: %.4f (threshold %.2f)" % (j_near, D.NEAR_THRESHOLD))
    if not (D.NEAR_THRESHOLD <= j_near < 1.0):
        print("CONTROL INVALID: perturbation is not inside the near-duplicate band")
        return 2

    def mathdoc(p: str) -> str:
        return "Problem:\n" + p + "\n\nSolution:\n(placeholder trace)"

    embedded = (
        "Problem:\nWarm-up preamble that is unrelated.\n\nSolution:\n"
        "A long trace quoting this verbatim: " + prompt + " and then continuing with unrelated work."
    )
    rows = [
        {"source": "ctl", "doc_id": 0, "text": mathdoc(prompt)},
        {"source": "ctl", "doc_id": 1, "text": mathdoc(pert)},
        {"source": "ctl", "doc_id": 2, "text": embedded},
        {"source": "ctl", "doc_id": 3, "text": mathdoc("What is 2+2? Compute it carefully.")},
    ]
    d = tempfile.mkdtemp()
    with open(os.path.join(d, "ctl.jsonl"), "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    rep = os.path.join(d, "rep.json")
    subprocess.run(
        [sys.executable, "scripts/dedup_eval.py", "--raw-dir", d, "--report", rep],
        check=True,
        capture_output=True,
    )
    out = json.load(open(rep, encoding="utf-8"))
    ok = (
        out["removed"]["exact"] == 1
        and out["removed"]["near"] == 1
        and out["removed"]["containment"] == 1
        and out["kept_documents"] == 1
        and out["residual_overlap_total"] == 0
    )
    print("removed %s | kept %d | residual %d" % (out["removed"], out["kept_documents"], out["residual_overlap_total"]))
    print("POSITIVE CONTROL:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
