#!/usr/bin/env python3
"""Control for the G0 gate: prove scripts/g0_parity.py can FAIL.

The defect this exists to prevent: g0_parity.py returned 0 unconditionally, so every
caller downstream of it was told a gate had passed that had never been evaluated. A
command that cannot fail is not a gate.

Each arm perturbs exactly one thing in a saved real result and asserts the process exits
non-zero, so the failure path is exercised through the same code the live run uses
(--recheck-json calls evaluate_g0, and main() calls evaluate_g0 on a live result). The
clean arm asserts the unperturbed result still passes and that the numbers it reads are
the numbers in the file, because a gate that passes by reading nothing is the original
defect with extra steps.

Arms:
    clean            unperturbed saved result          -> rc 0
    top1             0.9990234375 (one position wrong) -> rc 1
    dlogit           0.0625 (above the 0.05 floor)     -> rc 1
    kl               0.0011 (above 1e-3)               -> rc 1
    missing_block    G0_T1_parity absent               -> rc 1
    missing_metric   max_abs_dlogit absent             -> rc 1
    error_field      the metric block carries a raise  -> rc 1
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile

RESULT = ".artifacts/g0.json"
SCRIPT = "scripts/g0_parity.py"


def run_case(res: dict, name: str, tmp: str):
    path = os.path.join(tmp, name + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    proc = subprocess.run(
        [sys.executable, SCRIPT, "--recheck-json", path],
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stderr.strip().splitlines()


def main() -> int:
    if not os.path.exists(RESULT):
        print("CANNOT MEASURE: %s is missing; run the G0 harness first" % RESULT)
        return 2
    base = json.load(open(RESULT, encoding="utf-8"))
    tmp = tempfile.mkdtemp()
    failures = []

    rc, err = run_case(base, "clean", tmp)
    parity = base.get("G0_T1_parity", {})
    print("clean            rc=%d  %s" % (rc, err[0] if err else ""))
    if rc != 0:
        failures.append("clean result must exit 0, got %d" % rc)
    # The gate must read the file's numbers, not invent a pass.
    if not any(str(parity.get(k)) in (err[1] if len(err) > 1 else "") for k in ("top1_agreement",)):
        failures.append("clean arm did not report the top1 it read from the file")

    arms = [
        ("top1", lambda r: r["G0_T1_parity"].__setitem__("top1_agreement", 0.9990234375), "top1_agreement"),
        ("dlogit", lambda r: r["G0_T1_parity"].__setitem__("max_abs_dlogit", 0.0625), "max_abs_dlogit"),
        ("kl", lambda r: r["G0_T1_parity"].__setitem__("kl_stock_loop_max", 1.1e-3), "kl_stock_loop_max"),
        ("missing_block", lambda r: r.pop("G0_T1_parity"), "G0_T1_parity missing"),
        ("missing_metric", lambda r: r["G0_T1_parity"].pop("max_abs_dlogit"), "max_abs_dlogit missing"),
        ("error_field", lambda r: r["G0_T1_parity"].__setitem__("error", "RuntimeError: boom"), "raised"),
    ]
    for name, mutate, expect in arms:
        res = copy.deepcopy(base)
        mutate(res)
        rc, err = run_case(res, name, tmp)
        joined = " ".join(err)
        hit = expect in joined
        print("%-16s rc=%d  %s" % (name, rc, err[0] if err else ""))
        if rc != 1:
            failures.append("%s must exit 1, got %d" % (name, rc))
        if not hit:
            failures.append("%s did not name the failure (%r)" % (name, expect))

    if failures:
        print("G0 GATE CONTROL: FAIL")
        for f in failures:
            print("  - " + f)
        return 1
    print("G0 GATE CONTROL: PASS (%d arms)" % (1 + len(arms)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
