#!/usr/bin/env python3
"""events.jsonl writer + heartbeat writer for a training run.

The point of both files is that an agent can answer "is this run alive, slow or
wedged" without reading a terminal. That only works if the writer is boring: one
JSON object per line, flushed, plus a heartbeat file replaced atomically so a
reader never sees a half-written one.

Primary fields (schema in deploy/events.schema.json):
    ts, step, loss, lr, tok_s, vram_peak_mib, grad_norm, event
Extra keys are allowed and ignored by the readers; required keys are validated here
so a malformed line fails at write time rather than at diagnosis time.
"""
from __future__ import annotations

import json
import os
import time

REQUIRED = ("ts", "step", "loss", "lr", "tok_s", "vram_peak_mib", "grad_norm", "event")
EVENTS = {"start", "step", "ckpt", "gate", "heartbeat", "end", "abort"}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class EventWriter:
    def __init__(self, run_dir: str, fsync: bool = False):
        self.run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        self.path = os.path.join(run_dir, "events.jsonl")
        self.fsync = fsync

    def write(self, event: str, step: int, *, loss=None, lr=None, tok_s=None,
              vram_peak_mib=None, grad_norm=None, ts=None, **extra) -> dict:
        if event not in EVENTS:
            raise ValueError(f"unknown event {event!r}; allowed: {sorted(EVENTS)}")
        rec = {
            "ts": ts or _now(),
            "step": int(step),
            "loss": None if loss is None else float(loss),
            "lr": None if lr is None else float(lr),
            "tok_s": None if tok_s is None else float(tok_s),
            "vram_peak_mib": None if vram_peak_mib is None else int(vram_peak_mib),
            "grad_norm": None if grad_norm is None else float(grad_norm),
            "event": event,
        }
        rec.update(extra)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
            if self.fsync:
                f.flush()
                os.fsync(f.fileno())
        return rec


class Heartbeat:
    """heartbeat.json, replaced atomically every N steps."""

    def __init__(self, run_dir: str, every_n: int = 10):
        self.run_dir = run_dir
        self.every_n = max(1, int(every_n))
        self.path = os.path.join(run_dir, "heartbeat.json")
        os.makedirs(run_dir, exist_ok=True)
        self.t0 = time.time()
        self.steps_seen = 0

    def tick(self, step: int, *, tokens: int = 0, loss=None, tok_s=None, force=False) -> dict | None:
        self.steps_seen += 1
        if not force and self.steps_seen % self.every_n:
            return None
        hb = {
            "ts": _now(),
            "epoch": time.time(),
            "step": int(step),
            "tokens": int(tokens),
            "tok_s": None if tok_s is None else float(tok_s),
            "loss": None if loss is None else float(loss),
            "pid": os.getpid(),
            "host": os.uname().nodename,
            "uptime_s": round(time.time() - self.t0, 1),
        }
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(hb, f)
        os.replace(tmp, self.path)
        return hb
