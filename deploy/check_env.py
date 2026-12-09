#!/usr/bin/env python3
"""Check an environment against deploy/requirements.lock; exit non-zero on drift.

Why this exists: an install that "completed" is not an install that matches. The
lock is only a claim until something reads the installed metadata back and compares
it, so install.sh finishes by running this and refuses to report success otherwise.

Drift is reported per line and the process exits 1. A package that is absent is
also drift (absent == cannot be verified == not installed).
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import sys


def parse_lock(path: str) -> list[tuple[str, str]]:
    pins = []
    with open(path) as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line or line.startswith("-"):
                continue
            if "==" not in line:
                raise SystemExit(f"lock line is not pinned: {line!r}")
            name, ver = line.split("==", 1)
            pins.append((name.strip(), ver.strip()))
    return pins


def installed_version(name: str) -> tuple[str | None, str]:
    """Return (version, which_field_it_came_from).

    torch is special and the distinction is real: its wheel metadata says 2.14.1
    while torch.__version__ says 2.14.1+cu130, because the +cuXXX local label is
    torch build info appended at import, not a field of the dist metadata. Comparing
    metadata against a +cu130 pin therefore reports DRIFT on a perfectly correct
    environment - measured here 2026-12-06, the first version of this checker did
    exactly that. So torch is read from torch.__version__ and the CUDA build is
    checked separately (torch.version.cuda == 13.0), which is the fact the +cu130
    label is actually claiming.
    """
    if name.lower() == "torch":
        try:
            import torch

            return torch.__version__, "torch.__version__"
        except Exception:  # noqa: BLE001
            pass
    try:
        return md.version(name), "dist-metadata"
    except md.PackageNotFoundError:
        return None, "dist-metadata"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", default="deploy/requirements.lock")
    ap.add_argument("--allow-no-gpu", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--selftest-wrong", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    pins = parse_lock(args.lock)
    if args.selftest_wrong:
        # Deliberate breakage used by the acceptance test: refuses only if the
        # checker can actually see a wrong pin.
        pins[0] = (pins[0][0], "0.0.0-does-not-exist")

    rows, drift = [], []
    for name, want in pins:
        have, source = installed_version(name)
        ok = have == want
        rows.append({"package": name, "want": want, "have": have, "source": source, "ok": ok})
        if not ok:
            drift.append(f"DRIFT {name}: want {want}, have {have} (read from {source})")

    cuda = None
    try:
        import torch

        cuda = {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
        if torch.version.cuda != "13.0":
            drift.append(f"DRIFT torch cu version: want 13.0, have {torch.version.cuda}")
        if not torch.cuda.is_available() and not args.allow_no_gpu:
            drift.append("DRIFT no CUDA device visible (pass --allow-no-gpu on a CPU-only host)")
    except Exception as exc:  # noqa: BLE001
        drift.append(f"DRIFT torch unusable: {type(exc).__name__}: {exc}")

    if args.json:
        import json

        print(json.dumps({"ok": not drift, "pins": rows, "cuda": cuda, "drift": drift}, indent=2))
    else:
        for r in rows:
            mark = "ok  " if r["ok"] else "FAIL"
            print(f"{mark} {r['package']:<22} want {r['want']:<18} have {r['have']} ({r['source']})")
        if cuda:
            print(f"cuda {cuda['torch_cuda']} available={cuda['cuda_available']} device={cuda['device']}")
        for d in drift:
            print(d)
        print("ENV OK" if not drift else f"ENV DRIFT ({len(drift)} problem(s))")
    return 0 if not drift else 1


if __name__ == "__main__":
    sys.exit(main())
