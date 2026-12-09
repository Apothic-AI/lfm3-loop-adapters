#!/usr/bin/env python3
"""Reload each arm checkpoint in a fresh process and reproduce its own logits.

WHY THIS EXISTS
---------------
A checkpoint that was written is not a checkpoint that reloads. `train_arm.py` stores a
**probe fingerprint** inside every checkpoint: the token ids and document-start flags of a
fixed 128-token batch, and the sha256 of the logits it computed on that batch at save time.
This script builds the arm from the checkpoint's own config, loads ONLY the trainable
tensors (the base weights are frozen and are not carried), recomputes the probe, and
requires the digest to match. The corpus is not needed: the probe travels with the file,
so the pull-back test works on a rented box whose corpus arrived by a different transport.

The control is part of the measurement: after a successful match the script perturbs one
loaded tensor and recomputes, which MUST change the digest. A comparison that cannot fail
is not evidence, so the JSON reports `control_digest_differs` and `all_ok` requires it.

USAGE
    verify_arm_checkpoints.py --model .artifacts/bf16 \\
        --checkpoint ckpt/a2/seed-1/adapters.pt --run-json runs/a2/seed-1/run.json \\
        --checkpoint ckpt/a3/seed-1/adapters.pt --run-json runs/a3/seed-1/run.json \\
        --json reload-check.json

Exit: 0 every checkpoint reloaded and reproduced its logits; 1 any failure; 2 usage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from arms import build_arm  # noqa: E402
from train_arm import PROBE_LEN, _load_trainable_state, _probe_digest  # noqa: E402


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: str):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def first_trainable(module):
    for _, p in module.named_parameters():
        if p.requires_grad:
            return p
    return None


def verify_one(model, ckpt_path: str, run_json: str | None) -> dict:
    out: dict = {"checkpoint": os.path.abspath(ckpt_path), "ok": False}
    if not os.path.isfile(ckpt_path):
        out["why"] = "checkpoint file does not exist"
        return out
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    out["arm"] = payload.get("arm")
    out["step"] = payload.get("step")
    out["tokens_done"] = payload.get("tokens_done")
    out["ckpt_sha256"] = sha256_file(ckpt_path)
    if run_json:
        rec = load_json(run_json) or {}
        recorded = (rec.get("checkpoint") or {}).get("sha256")
        out["run_json"] = os.path.abspath(run_json)
        out["recorded_sha256"] = recorded
        out["sha_matches_record"] = recorded == out["ckpt_sha256"]
        if not out["sha_matches_record"]:
            out["why"] = ("checkpoint sha256 does not match the run record that claims "
                          "it; this is not the artifact the run wrote")
            return out
    if payload.get("schema", 1) < 2 or not payload.get("probe"):
        out["why"] = ("checkpoint predates the probe fingerprint (schema < 2); its "
                      "logits cannot be reproduced without the original batch")
        return out
    probe = payload["probe"]
    if len(probe.get("input_ids") or []) == 0:
        out["why"] = "probe batch is empty"
        return out
    cfg = payload["config"]
    lo, hi = cfg["block"]
    bundle = None
    try:
        bundle = build_arm(model, arm=payload["arm"], block=(lo, hi),
                           rank=cfg["rank"], alpha_init=cfg["alpha_init"],
                           device="cuda:0", delta_rank=cfg["delta_rank"])
        loaded = _load_trainable_state(bundle, payload["modules"])
        got = _probe_digest(model, bundle, probe)
        out["tensors_loaded"] = loaded["tensors_loaded"]
        out["logits_sha256"] = got["logits_sha256"]
        out["expected_sha256"] = probe["logits_sha256"]
        out["logits_shape"] = got["logits_shape"]
        out["digest_match"] = got["logits_sha256"] == probe["logits_sha256"]
        out["top1_match"] = got["top1"] == probe.get("top1")
        # Control: a comparison that cannot fail is not evidence.
        p = first_trainable(bundle.modules[0]) if bundle.modules else None
        if p is None:
            out["control_digest_differs"] = None
            out["why"] = "no trainable tensor to perturb; the control could not run"
        else:
            with torch.no_grad():
                p.add_(1e-2)
            ctl = _probe_digest(model, bundle, probe)
            out["control_sha256"] = ctl["logits_sha256"]
            out["control_digest_differs"] = ctl["logits_sha256"] != got["logits_sha256"]
        out["ok"] = bool(out["digest_match"] and out.get("top1_match")
                         and out.get("control_digest_differs"))
        if not out["ok"] and not out.get("why"):
            out["why"] = ("logits differ from the checkpoint's own fingerprint"
                          if not out["digest_match"] else
                          "control did not move the logits; the probe cannot detect a "
                          "changed adapter")
    except SystemExit as e:          # CannotMeasure from the loader
        out["why"] = str(e)
    finally:
        if bundle is not None:
            bundle.restore()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("LFM3_BF16", ".artifacts/bf16"))
    ap.add_argument("--checkpoint", action="append", default=[])
    ap.add_argument("--run-json", action="append", default=[])
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    if not args.checkpoint:
        print("verify_arm_checkpoints: at least one --checkpoint is required",
              file=sys.stderr)
        return 2
    if args.run_json and len(args.run_json) != len(args.checkpoint):
        print("verify_arm_checkpoints: --run-json must be given once per --checkpoint "
              "(or not at all)", file=sys.stderr)
        return 2

    torch.cuda.init()
    from transformers import AutoModelForCausalLM

    t0 = torch.cuda.memory_allocated()
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, trust_remote_code=True,
            attn_implementation="sdpa"
        ).eval().to("cuda:0")
    )
    for p in model.parameters():
        p.requires_grad_(False)
    assert t0 == 0

    results = []
    for i, ckpt in enumerate(args.checkpoint):
        rj = args.run_json[i] if args.run_json else None
        try:
            r = verify_one(model, ckpt, rj)
        except Exception as e:      # one bad file must not hide the others
            r = {"checkpoint": os.path.abspath(ckpt), "ok": False,
                 "why": f"{type(e).__name__}: {e}"}
        results.append(r)
        print(f"{'PASS' if r['ok'] else 'FAIL'}  {r.get('arm')} {ckpt}: "
              f"{r.get('why') or 'digest reproduced exactly'}", flush=True)

    out = {"schema": 1, "probe_len": PROBE_LEN, "model": os.path.abspath(args.model),
           "checkpoints": results, "all_ok": all(r["ok"] for r in results)}
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"verify_arm_checkpoints: wrote {args.json}", file=sys.stderr)
    print(json.dumps({k: out[k] for k in ("all_ok",)}, indent=2))
    return 0 if out["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
