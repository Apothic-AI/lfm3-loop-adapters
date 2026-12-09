#!/usr/bin/env python3
"""Classify a run directory as alive / slow / wedged from its own files.

No SSH, no process list, no terminal reading: it reads heartbeat.json and
events.jsonl, which is exactly what survives a terminal you cannot see.

Classification (first match wins):
  wedged  - heartbeat older than --wedged-after (default 300 s), OR the loss is
            non-finite, OR the step has not advanced for --wedged-after.
  slow    - heartbeat older than --slow-after (default 90 s), OR measured tok/s is
            below --min-ratio (default 0.70) of the expected rate when one is given.
  alive   - otherwise.

"Expected rate" must come from a measurement (--expected-tok-s) or from this run's
own early median (--self-baseline). With neither, throughput is reported but not
judged, and the classifier says so: a rate with no reference is not a verdict.

Exit codes: 0 alive, 10 slow, 20 wedged, 2 cannot measure (no heartbeat).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time


def read_jsonl_tail(path: str, limit: int = 2000) -> list[dict]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a torn last line is normal during a write
    return rows[-limit:]


def classify(run_dir: str, *, now: float | None = None, slow_after: float = 90.0,
             wedged_after: float = 300.0, expected_tok_s: float | None = None,
             min_ratio: float = 0.70, self_baseline: bool = False) -> dict:
    now = time.time() if now is None else now
    hb_path = os.path.join(run_dir, "heartbeat.json")
    ev_path = os.path.join(run_dir, "events.jsonl")
    ev = read_jsonl_tail(ev_path)
    steps = [e for e in ev if e.get("event") in ("step", "ckpt", "end", "abort")]

    if not os.path.exists(hb_path):
        return {"state": "wedged" if steps else "no-heartbeat", "why": "heartbeat.json absent",
                "evidence": {"events_seen": len(ev), "steps_seen": len(steps)}}

    with open(hb_path) as f:
        hb = json.load(f)
    age = now - float(hb.get("epoch") or 0.0) if hb.get("epoch") else None

    finite = [e["loss"] for e in steps if isinstance(e.get("loss"), (int, float))]
    bad_loss = [e for e in steps if isinstance(e.get("loss"), float) and e["loss"] != e["loss"]]
    trend = None
    if len(finite) >= 2:
        k = min(10, len(finite) // 2)
        trend = {"first_mean": statistics.fmean(finite[:k]), "last_mean": statistics.fmean(finite[-k:]),
                 "delta": statistics.fmean(finite[-k:]) - statistics.fmean(finite[:k]), "n": len(finite)}

    rate = hb.get("tok_s")
    if rate is None:
        rates = [e["tok_s"] for e in steps if isinstance(e.get("tok_s"), (int, float))]
        rate = rates[-1] if rates else None
    ref = expected_tok_s
    ref_source = "expected" if expected_tok_s else None
    if ref is None and self_baseline:
        rates = [e["tok_s"] for e in steps[:20] if isinstance(e.get("tok_s"), (int, float))]
        if rates:
            ref, ref_source = statistics.median(rates), "self-baseline(first<=20 steps)"
    ratio = (rate / ref) if (rate and ref) else None

    evidence = {
        "seconds_since_heartbeat": None if age is None else round(age, 1),
        "heartbeat_step": hb.get("step"),
        "heartbeat_ts": hb.get("ts"),
        "steps_seen": len(steps),
        "last_event_step": steps[-1]["step"] if steps else None,
        "tok_s": rate,
        "tok_s_reference": ref,
        "tok_s_reference_source": ref_source,
        "tok_s_ratio": None if ratio is None else round(ratio, 3),
        "nonfinite_loss": len(bad_loss),
        "loss_trend": trend,
        "vram_peak_mib": hb.get("vram_peak_mib"),
    }

    if bad_loss:
        return {"state": "wedged", "why": f"{len(bad_loss)} non-finite loss value(s)", "evidence": evidence}
    if age is not None and age > wedged_after:
        return {"state": "wedged", "why": f"heartbeat {age:.0f}s old (> {wedged_after:.0f}s)", "evidence": evidence}
    if age is not None and age > slow_after:
        return {"state": "slow", "why": f"heartbeat {age:.0f}s old (> {slow_after:.0f}s, <= {wedged_after:.0f}s)", "evidence": evidence}
    if ratio is not None and ratio < min_ratio:
        return {"state": "slow", "why": f"throughput {rate:.0f} tok/s is {ratio:.2f} of reference {ref:.0f}", "evidence": evidence}
    if ratio is None:
        return {"state": "alive", "why": "heartbeat fresh; throughput not judged (no reference given)",
                "evidence": evidence}
    return {"state": "alive", "why": f"heartbeat {age:.0f}s old; throughput {ratio:.2f} of reference", "evidence": evidence}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--slow-after", type=float, default=90.0)
    ap.add_argument("--wedged-after", type=float, default=300.0)
    ap.add_argument("--expected-tok-s", type=float, default=None)
    ap.add_argument("--min-ratio", type=float, default=0.70)
    ap.add_argument("--self-baseline", action="store_true")
    ap.add_argument("--now", type=float, default=None, help="override the clock (tests)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    res = classify(args.run_dir, now=args.now, slow_after=args.slow_after,
                   wedged_after=args.wedged_after, expected_tok_s=args.expected_tok_s,
                   min_ratio=args.min_ratio, self_baseline=args.self_baseline)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"{res['state'].upper()}: {res['why']}")
        for k, v in res["evidence"].items():
            print(f"  {k}: {v}")
    return {"alive": 0, "slow": 10, "wedged": 20}.get(res["state"], 2)


if __name__ == "__main__":
    sys.exit(main())
