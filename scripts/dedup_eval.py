#!/usr/bin/env python3
"""A2 - remove eval overlap from the corpus, and PROVE the residual is zero.

THE DEFINITION OF CONTAMINATION (Amendment 4, leader-set):
    any 13-word VERBATIM run, normalised (lowercase, whitespace collapsed), between an
    eval prompt and a corpus document.

Why the definition is not a Jaccard threshold: on short prompts a fully shared problem setup
scores LOW. Measured: math500 precalculus/1201 shares 17 words with a corpus line out of ~40
each, i.e. Jaccard ~0.27, so a 0.80 threshold cannot fire on it BY CONSTRUCTION. Jaccard is a
SECONDARY report here, never the gate.

EVAL SETS: dedup runs against the UNION of every eval file given (default v1 + v2), keyed by
item id. v2 is a superset by id, but the union is what makes the rule right whichever file a
reader points at, and it lets a drop be attributed to the file(s) that implicated it.

Every detector is re-run on the SURVIVORS: the acceptance criterion is residual 0, and a
detector's own report is not evidence about the object.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter

SHINGLE = 13
NEAR_THRESHOLD = 0.80
NEAR_REPORT_ALSO = 0.50
MIN_WORDS_FOR_CONTAINMENT = 20
ANCHOR_MIN_LEN = 5
MIN_VERBATIM_RUN = 13
DEFAULT_EVAL = ["eval/lfm3-eval-v1.jsonl", "eval/lfm3-eval-v2.jsonl"]

WS = re.compile(r"\s+")


def norm(s: str) -> str:
    return WS.sub(" ", s.strip().lower())


def words(s: str) -> list:
    return norm(s).split(" ") if s.strip() else []


def shingles(ws: list, n: int = SHINGLE) -> set:
    if len(ws) < n:
        return {" ".join(ws)} if ws else set()
    return {" ".join(ws[i : i + n]) for i in range(len(ws) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def prompt_of(text: str) -> str:
    if text.startswith("Problem:"):
        body = text[len("Problem:") :]
        head, sep, _ = body.partition("\n\nSolution:")
        return head.strip() if sep else body.strip()
    for block in text.split("\n\n"):
        if block.lower().startswith("user"):
            return block.split(":", 1)[-1].strip()
    return text.split("\n\n")[0].strip()


def build_needles(items: list, n: int) -> dict:
    needles = {}
    for it in items:
        ws = norm(it["prompt"]).split()
        for i in range(len(ws) - n + 1):
            needles.setdefault(" " + " ".join(ws[i : i + n]) + " ", []).append(it["id"])
    return needles


def write_stream(paths: list, out_path: str) -> int:
    n = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for path in paths:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    out.write(" " + norm(json.loads(line).get("text", "")) + " \n")
                    n += 1
    return n


def grep_verbatim_hits(stream_path: str, needles_path: str) -> list:
    proc = subprocess.run(["grep", "-F", "-o", "-n", "-f", needles_path, stream_path], capture_output=True, text=True)
    if proc.returncode not in (0, 1):
        raise SystemExit("grep failed (rc=%d): %s" % (proc.returncode, proc.stderr[-500:]))
    hits = []
    for line in proc.stdout.splitlines():
        num, sep, match = line.partition(":")
        if sep:
            hits.append((int(num), match))
    return hits


def find_verbatim_hits(paths: list, needles: dict, work_dir: str):
    stream_path = os.path.join(work_dir, "verbatim-stream.txt")
    needles_path = os.path.join(work_dir, "verbatim-needles.txt")
    total = write_stream(paths, stream_path)
    with open(needles_path, "w", encoding="utf-8") as f:
        for needle in needles:
            f.write(needle + "\n")
    hits = {}
    implicated = set()
    for line_no, match in grep_verbatim_hits(stream_path, needles_path):
        idx = line_no - 1
        ids = needles.get(match, [])
        hits.setdefault(idx, set()).update(ids)
        implicated.update(ids)
    os.remove(stream_path)
    return hits, implicated, total


prepared_by_norm = {}


def score(doc_prompt: str, doc_text: str, prepared: list, inv: dict, anchors: list):
    pn = norm(doc_prompt)
    if pn in prepared_by_norm:
        return "exact", 1.0
    ws = words(doc_prompt)
    sh = shingles(ws)
    shared = Counter()
    for s in sh:
        for i in inv.get(s, ()):
            shared[i] += 1
    best = 0.0
    for i, c in shared.items():
        denom = len(sh) + len(prepared[i]["sh"]) - c
        j = (c / denom) if denom else 0.0
        if j > best:
            best = j
    if best >= NEAR_THRESHOLD:
        return "near", best
    docw = set(words(doc_text))
    for i, a in enumerate(anchors):
        if a and a in docw and prepared[i]["nwords"] >= MIN_WORDS_FOR_CONTAINMENT:
            if prepared[i]["norm"] in norm(doc_text):
                return "containment", best
    return None, best


def load_eval_sets(paths: list):
    sets = []
    items_by_id = {}
    for path in paths:
        raw = open(path, "rb").read()
        sha = hashlib.sha256(raw).hexdigest()
        rows = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
        tag = os.path.basename(path)
        sets.append({"path": path, "sha256": sha, "items": len(rows), "tag": tag})
        for r in rows:
            e = items_by_id.setdefault(r["id"], {"id": r["id"], "prompt": r.get("prompt", ""), "files": []})
            if tag not in e["files"]:
                e["files"].append(tag)
    return sets, list(items_by_id.values())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=".artifacts/corpus")
    ap.add_argument("--eval", action="append", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--report", default="data/dedup-report.json")
    ap.add_argument("--min-verbatim-run", type=int, default=MIN_VERBATIM_RUN)
    args = ap.parse_args()

    eval_paths = args.eval or [p for p in DEFAULT_EVAL if os.path.exists(p)]
    if not eval_paths:
        raise SystemExit("no eval files found")
    out_dir = args.out_dir or args.raw_dir

    eval_sets, eval_items = load_eval_sets(eval_paths)
    id_to_files = {e["id"]: e["files"] for e in eval_items}

    global prepared_by_norm
    prepared = []
    prepared_by_norm = {}
    for it in eval_items:
        e = {"id": it["id"], "norm": norm(it["prompt"]), "sh": shingles(words(it["prompt"])), "nwords": len(words(it["prompt"]))}
        prepared.append(e)
        prepared_by_norm.setdefault(e["norm"], []).append(e["id"])

    inv = {}
    for i, e in enumerate(prepared):
        for s in e["sh"]:
            inv.setdefault(s, []).append(i)
    anchors = []
    for e in prepared:
        toks = [t for t in e["norm"].split(" ") if len(t) >= ANCHOR_MIN_LEN]
        anchors.append(max(toks, key=len) if toks else (e["norm"].split(" ")[0] if e["norm"] else ""))

    in_paths = sorted(
        os.path.join(args.raw_dir, f) for f in os.listdir(args.raw_dir) if f.endswith(".jsonl") and not f.startswith("deduped")
    )

    work_dir = tempfile.mkdtemp(prefix="dedup-work-", dir=".artifacts")
    needles = {}
    verbatim_hits = {}
    implicated = set()
    if args.min_verbatim_run > 0:
        needles = build_needles(eval_items, args.min_verbatim_run)
        verbatim_hits, implicated, _ = find_verbatim_hits(in_paths, needles, work_dir)
        print("[dedup] verbatim rule: %d-word runs, %d needles, %d document(s) hit" % (args.min_verbatim_run, len(needles), len(verbatim_hits)), file=sys.stderr, flush=True)

    counts = {"exact": 0, "near": 0, "containment": 0, "verbatim_run": 0, "total_removed": 0}
    per_source = {}
    removed_examples = []
    kept = 0
    docs_seen = 0
    deduped_path = os.path.join(out_dir, "deduped.jsonl")
    os.makedirs(out_dir, exist_ok=True)

    with open(deduped_path, "w", encoding="utf-8") as out:
        for path in in_paths:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    idx = docs_seen
                    docs_seen += 1
                    rec = json.loads(line)
                    src = rec.get("source", "?")
                    st = per_source.setdefault(src, {"seen": 0, "removed": Counter(), "kept": 0})
                    st["seen"] += 1
                    text = rec.get("text", "")
                    reason, best = score(prompt_of(text), text, prepared, inv, anchors)
                    if reason is None and idx in verbatim_hits:
                        reason = "verbatim_run"
                        best = 0.0
                    if reason:
                        counts[reason] += 1
                        st["removed"][reason] += 1
                        if len(removed_examples) < 12:
                            removed_examples.append({
                                "source": src, "why": reason, "jaccard": round(best, 4),
                                "prompt_head": prompt_of(text)[:120],
                                "eval_items": sorted(verbatim_hits.get(idx, []))[:4],
                            })
                    else:
                        kept += 1
                        st["kept"] += 1
                        out.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
    counts["total_removed"] = sum(v for k, v in counts.items() if k != "total_removed")

    residual = {"exact": 0, "near": 0, "containment": 0, "verbatim_run": 0}
    band = 0
    with open(deduped_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            text = json.loads(line).get("text", "")
            reason, best = score(prompt_of(text), text, prepared, inv, anchors)
            if reason:
                residual[reason] += 1
            if NEAR_REPORT_ALSO <= best < NEAR_THRESHOLD:
                band += 1
    residual_verbatim = 0
    if args.min_verbatim_run > 0:
        survivor_hits, _, _ = find_verbatim_hits([deduped_path], needles, work_dir)
        residual_verbatim = len(survivor_hits)
        residual["verbatim_run"] = residual_verbatim

    per_file = {}
    for s in eval_sets:
        per_file[s["tag"]] = sum(1 for i in implicated if s["tag"] in id_to_files.get(i, []))
    implicated_source = Counter()
    for idx, ids in verbatim_hits.items():
        pass
    for src, st in per_source.items():
        st["removed"] = dict(st["removed"])

    report = {
        "eval_sets": eval_sets,
        "eval_union_items": len(eval_items),
        "contamination_rule": {
            "definition": "any %d-word verbatim run, normalised (lowercase, whitespace collapsed), between an eval prompt and a corpus document" % args.min_verbatim_run,
            "min_verbatim_run_words": args.min_verbatim_run,
            "verbatim_run_documents_removed": counts["verbatim_run"],
            "verbatim_run_residual": residual_verbatim,
            "implicated_eval_items": sorted(implicated),
            "implicated_items_per_eval_file": per_file,
            "note": "the Jaccard detectors are SECONDARY and are never the gate; a short prompt can share its whole setup at Jaccard ~0.27",
        },
        "methods": {
            "exact_normalised": "lowercase + whitespace collapsed, equality on prompt text",
            "near_duplicate": {
                "shingle_words": SHINGLE, "metric": "Jaccard", "threshold": NEAR_THRESHOLD,
                "count_at_threshold": counts["near"],
                "survivors_in_0.50_to_0.80_band": band,
                "role": "secondary report only",
            },
            "containment": "normalised eval prompt (>=%d words) is a substring of the normalised WHOLE document; candidates found by the prompt's longest word (>=%d chars)" % (MIN_WORDS_FOR_CONTAINMENT, ANCHOR_MIN_LEN),
        },
        "prompt_text_definition": "math: problem statement; chat: first user message",
        "scope": {
            "corpus_vs_eval": True,
            "intra_corpus_dedup": True,
            "note": "intra-corpus dedup is applied BEFORE this step (scripts/dedup_intra.py) across the three Fable-5 sources only; this report covers corpus-vs-eval only",
        },
        "documents_seen": docs_seen,
        "removed": counts,
        "removed_examples": removed_examples,
        "per_source": per_source,
        "kept_documents": kept,
        "deduped_path": deduped_path,
        "residual_overlap": residual,
        "residual_overlap_total": sum(residual.values()),
        "acceptance_met": sum(residual.values()) == 0,
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({k: report[k] for k in ("documents_seen", "removed", "kept_documents", "residual_overlap", "acceptance_met")}, indent=2))
    return 0 if report["acceptance_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
