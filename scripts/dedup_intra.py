#!/usr/bin/env python3
"""Session-level intra-corpus dedup across the three Fable-5 sources.

WHY THE KEY IS (first_user, text) FOR Complete-FABLE, AND FIRST-USER ONLY FOR CROSS-SOURCE:

Complete-FABLE rows are PER ASSISTANT STEP -- each row is one step of a trajectory with its
context. Keying those rows on the first user turn alone maps every step of a session to one key,
so all but one are dropped as "duplicates of their own session": that is not deduplication, it
discards the trajectories the agentic goal exists for. Measured on a 40,001-row sample: 5,625
sessions had more than one row, of which 4,517 were byte-identical repeats (correct to drop) and
1,108 were genuinely different steps (wrong to drop).

So: within a source, a row is dropped only when (first_user, text) is identical -- a true repeat.
Across sources, the key stays the session (first_user), because there the question really is
"is this the same conversation in another source".

Priority decides which source keeps a shared session, not file order:
    1 Complete-FABLE.5-traces-2M
    2 Swarm-AI-Research/fable5-traces-sft
    3 saidutta69/fable-5-premium-v2

A blank first_user is NEVER hashed: it would collapse unrelated rows onto one key. Such rows are
kept and counted as kept_no_key.

Reported per source, so the operator's question is answered by a measurement rather than a total:
    sessions_seen, rows_seen, rows_kept,
    rows_dropped_cross_source   (a higher-priority source already holds this session)
    rows_dropped_within_source  (evidence of true repetition inside one source)
    rows_preserved_by_text_key  (steps a first-user-only key would have destroyed)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re

WS = re.compile(r"\s+")
PRIORITY = {"complete-fable": 1, "fable5-swarm": 2, "premium-v2": 3}


def norm(s: str) -> str:
    return WS.sub(" ", s.strip().lower())


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=".artifacts/raw")
    ap.add_argument("--out-dir", default=".artifacts/corpus")
    ap.add_argument("--report", default="data/intra-dedup-report.json")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    files = {
        f[: -len(".jsonl")]: os.path.join(args.raw_dir, f)
        for f in os.listdir(args.raw_dir)
        if f.endswith(".jsonl") and not f.startswith("deduped")
    }
    ordered = sorted(files, key=lambda k: (PRIORITY.get(k, 99), k))

    claimed_sessions = set()
    stats = {}
    out_path = os.path.join(args.out_dir, "corpus.jsonl")
    kept_total = 0

    with open(out_path, "w", encoding="utf-8") as out:
        for key in ordered:
            st = stats.setdefault(key, {
                "rows_seen": 0, "sessions_seen": 0, "rows_kept": 0,
                "rows_dropped_cross_source": 0, "rows_dropped_within_source": 0,
                "rows_preserved_by_text_key": 0, "kept_no_key": 0,
                "deduped_against_fable_sources": key in PRIORITY,
            })
            if key not in PRIORITY:
                # Not compared against the Fable sources: different content, different question.
                with open(files[key], encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        st["rows_seen"] += 1
                        rec = json.loads(line)
                        st["rows_kept"] += 1
                        kept_total += 1
                        out.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
                print("[intra] %-15s seen %7d kept %7d (not deduped)" % (key, st["rows_seen"], st["rows_kept"]), flush=True)
                continue

            claimed_before = set(claimed_sessions)
            sessions = set()
            rows = set()
            kept_sessions = {}
            with open(files[key], encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    st["rows_seen"] += 1
                    rec = json.loads(line)
                    fu = norm(rec.get("first_user", ""))
                    if not fu:
                        st["kept_no_key"] += 1
                        st["rows_kept"] += 1
                        kept_total += 1
                        out.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
                        continue
                    sess = sha(fu)
                    row = sha(fu + "\x00" + norm(rec.get("text", "")))
                    sessions.add(sess)
                    if sess in claimed_before:
                        st["rows_dropped_cross_source"] += 1
                        continue
                    if row in rows:
                        st["rows_dropped_within_source"] += 1
                        continue
                    if sess in kept_sessions:
                        # A different step of a session already kept: the first-user-only key
                        # would have destroyed this row. Count what the text key saved.
                        st["rows_preserved_by_text_key"] += 1
                    kept_sessions[sess] = True
                    rows.add(row)
                    st["rows_kept"] += 1
                    kept_total += 1
                    out.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            st["sessions_seen"] = len(sessions)
            claimed_sessions |= sessions
            print("[intra] %-15s sessions %7d seen %7d kept %7d cross %6d within %6d preserved %6d no_key %5d"
                  % (key, st["sessions_seen"], st["rows_seen"], st["rows_kept"],
                     st["rows_dropped_cross_source"], st["rows_dropped_within_source"],
                     st["rows_preserved_by_text_key"], st["kept_no_key"]), flush=True)

    report = {
        "rule": {
            "within_source": "drop only when (first_user, text) is identical after normalisation -- a true repeat",
            "cross_source": "drop when the session (first_user) is already claimed by a higher-priority source",
            "blank_first_user": "never hashed; kept and counted as kept_no_key",
            "why": "Complete-FABLE rows are per assistant step, so a first-user-only key would delete every step but one of a trajectory",
        },
        "priority": PRIORITY,
        "scope": "cross-source among the three Fable-5 sources only; OpenR1/Kimi/gpt61 are never compared against them",
        "per_source": stats,
        "documents_out": kept_total,
        "distinct_sessions_claimed": len(claimed_sessions),
        "kept_no_key_total": sum(v["kept_no_key"] for v in stats.values()),
        "cross_source_drops_total": sum(v["rows_dropped_cross_source"] for v in stats.values()),
        "within_source_drops_total": sum(v["rows_dropped_within_source"] for v in stats.values()),
        "rows_preserved_by_text_key_total": sum(v["rows_preserved_by_text_key"] for v in stats.values()),
        "corpus_path": out_path,
        "sanity": {
            "tests": [
                "within-source drops for Complete-FABLE must be a small fraction of rows_seen, otherwise the row key is wrong again",
                "rows_preserved_by_text_key approximates the steps a first-user-only key would have destroyed",
                "documents_out - kept_no_key_total should not exceed the sum of rows_kept",
            ],
            "documents_out": kept_total,
        },
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({k: report[k] for k in ("documents_out", "distinct_sessions_claimed", "cross_source_drops_total",
                                             "within_source_drops_total", "rows_preserved_by_text_key_total")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
