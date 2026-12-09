#!/usr/bin/env python3
"""Eval dedup, inverted: eval side built ONCE, corpus normalised in parallel, rg for matching.

The previous implementation walked the corpus in Python and compared each document against 1,041
eval items. On a 4.19 GB / 390,433-document corpus that is tens of millions of Python-level
comparisons: it ran 44m51s at 96% CPU with no progress line. The work is inverted here.

  1. EVAL SIDE, once: every 13-word shingle of every eval prompt (v1 UNION v2), space-padded and
     word-aligned, into a needle file; a shingle -> eval-item map beside it. A full-prompt needle
     file covers containment.
  2. CORPUS, in parallel chunks: normalise (lowercase, whitespace-collapsed) each document to one
     padded line, and its prompt to another line. N chunks run concurrently.
  3. MATCH with rg -F -f (Aho-Corasick, C speed) instead of Python loops.
  4. Attribute every hit to the eval item(s) that produced the needle, and stream progress.

Reasons, in precedence order: exact > near (Jaccard >= 0.80) > containment > verbatim_run (any
13-word run). The verbatim run is the GATE; Jaccard is a secondary report, because a short prompt
can share its whole setup at Jaccard ~0.27 and a threshold cannot see it.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import subprocess
import sys
import time

RG = "/usr/bin/rg"
WS = re.compile(r"\s+")
SHINGLE = 13
NEAR_THRESHOLD = 0.80
MIN_WORDS_FOR_CONTAINMENT = 20


def norm(s: str) -> str:
    return WS.sub(" ", (s or "").strip().lower())


def prompt_of(text: str) -> str:
    if text.startswith("Problem:"):
        body = text[len("Problem:"):]
        head, sep, _ = body.partition("\n\nSolution:")
        return head.strip() if sep else body.strip()
    for block in text.split("\n\n"):
        if block.lower().startswith("user"):
            return block.split(":", 1)[-1].strip()
    return text.split("\n\n")[0].strip()


def build_eval_side(eval_paths, work):
    sets = []
    by_id = {}
    for path in eval_paths:
        raw = open(path, "rb").read()
        rows = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
        sets.append({"path": path, "sha256": hashlib.sha256(raw).hexdigest(), "items": len(rows),
                     "tag": os.path.basename(path)})
        for r in rows:
            e = by_id.setdefault(r["id"], {"id": r["id"], "prompt": r.get("prompt", ""), "files": []})
            if os.path.basename(path) not in e["files"]:
                e["files"].append(os.path.basename(path))
    items = list(by_id.values())

    shingle_map, full_map, exact = {}, {}, {}
    item_shingle_count = {}
    for it in items:
        ws = norm(it["prompt"]).split()
        sh = {" ".join(ws[i:i + SHINGLE]) for i in range(len(ws) - SHINGLE + 1)}
        item_shingle_count[it["id"]] = max(1, len(sh))
        for s in sh:
            shingle_map.setdefault(" " + s + " ", []).append(it["id"])
        full = norm(it["prompt"])
        exact.setdefault(full, []).append(it["id"])
        if len(ws) >= MIN_WORDS_FOR_CONTAINMENT:
            full_map.setdefault(" " + full + " ", []).append(it["id"])

    p_sh = os.path.join(work, "needles-13.txt")
    p_full = os.path.join(work, "needles-full.txt")
    with open(p_sh, "w", encoding="utf-8") as f:
        f.write("\n".join(shingle_map) + "\n")
    with open(p_full, "w", encoding="utf-8") as f:
        f.write("\n".join(full_map) + "\n")
    p_map = os.path.join(work, "map.json")
    with open(p_map, "w", encoding="utf-8") as f:
        json.dump({"shingles": shingle_map, "full": full_map, "exact": exact,
                   "item_shingles": item_shingle_count}, f)
    return sets, items, p_sh, p_full, p_map


def split_offsets(path, n_chunks):
    size = os.path.getsize(path)
    bounds = [0]
    if n_chunks <= 1:
        return [(0, size)]
    with open(path, "rb") as f:
        for k in range(1, n_chunks):
            f.seek(size * k // n_chunks)
            f.readline()
            bounds.append(f.tell())
    bounds.append(size)
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1) if bounds[i + 1] > bounds[i]]


def process_chunk(args):
    idx, corpus, start, end, work, needles13, needles_full, map_path = args
    t0 = time.time()
    docs_path = os.path.join(work, "norm-docs-%03d.txt" % idx)
    prm_path = os.path.join(work, "norm-prompts-%03d.txt" % idx)
    out_path = os.path.join(work, "survivors-%03d.jsonl" % idx)

    n = 0
    with open(corpus, encoding="utf-8") as f, \
            open(docs_path, "w", encoding="utf-8") as fd, \
            open(prm_path, "w", encoding="utf-8") as fp:
        f.seek(start)
        pos = start
        while pos < end:
            line = f.readline()
            if not line:
                break
            pos += len(line.encode("utf-8"))
            if not line.strip():
                continue
            rec = json.loads(line)
            text = rec.get("text", "")
            fd.write(" " + norm(text) + " \n")
            fp.write(norm(prompt_of(text)) + "\n")
            n += 1
    norm_t = time.time() - t0

    def rg_hits(needles):
        t = time.time()
        proc = subprocess.run([RG, "-F", "-o", "-n", "--no-filename", "-f", needles, docs_path],
                              capture_output=True, text=True)
        if proc.returncode not in (0, 1):
            raise RuntimeError("rg failed rc=%d: %s" % (proc.returncode, proc.stderr[-300:]))
        hits = {}
        for line in proc.stdout.splitlines():
            num, sep, match = line.partition(":")
            if not sep:
                continue
            hits.setdefault(int(num) - 1, set()).add(match)
        return hits, time.time() - t

    sh_hits, rg_t = rg_hits(needles13)
    full_hits, rg_full_t = rg_hits(needles_full)
    rg_t += rg_full_t

    with open(map_path, encoding="utf-8") as f:
        maps = json.load(f)
    shingle_map, full_map = maps["shingles"], maps["full"]
    exact_map, item_shingles = maps["exact"], maps["item_shingles"]

    # prompts for exact matching, in the same order as documents
    with open(prm_path, encoding="utf-8") as f:
        prompts = [l.rstrip("\n") for l in f]
    # Jaccard denominators must be the DOCUMENT's shingle count, not the prompt's: the question is
    # how much of the document is covered by the eval prompt. Using the prompt side understated
    # every denominator and could turn a non-duplicate into a near-duplicate.
    with open(docs_path, encoding="utf-8") as f:
        doc_words = [l.count(" ") - 1 for l in f]

    removed = {"exact": 0, "near": 0, "containment": 0, "verbatim_run": 0}
    flagged = {}
    n = 0
    with open(corpus, encoding="utf-8") as f, open(out_path, "w", encoding="utf-8") as out:
        f.seek(start)
        pos = start
        while pos < end:
            line = f.readline()
            if not line:
                break
            pos += len(line.encode("utf-8"))
            if not line.strip():
                continue
            rec = json.loads(line)
            reason = None
            ids_for_line = set()

            if prompts[n] in exact_map:
                reason = "exact"
                ids_for_line.update(exact_map[prompts[n]])
            else:
                shared = sh_hits.get(n)
                if shared:
                    counts = {}
                    for m in shared:
                        for iid in shingle_map.get(m, ()):
                            counts[iid] = counts.get(iid, 0) + 1
                    words = doc_words[n] if n < len(doc_words) else 0
                    doc_sh = max(1, words - SHINGLE + 1) if words >= SHINGLE else 1
                    best = 0.0
                    for iid, c in counts.items():
                        j = c / (doc_sh + item_shingles.get(iid, 1) - c)
                        if j > best:
                            best = j
                        if j >= NEAR_THRESHOLD and reason is None:
                            reason = "near"
                            ids_for_line.add(iid)
                    if reason is None:
                        ids_for_line.update(set().union(*[set(shingle_map.get(m, ())) for m in shared]))
                        reason = "verbatim_run"
                if reason is None:
                    fh = full_hits.get(n)
                    if fh:
                        reason = "containment"
                        for m in fh:
                            ids_for_line.update(full_map.get(m, ()))

            if reason:
                removed[reason] += 1
                flagged[n] = {"why": reason, "eval_items": sorted(ids_for_line)[:4]}
            else:
                out.write(line if line.endswith("\n") else line + "\n")
            n += 1

    return {"chunk": idx, "documents": n, "removed": removed, "flagged": flagged,
            "norm_s": round(norm_t, 1), "rg_s": round(rg_t, 1), "total_s": round(time.time() - t0, 1)}


def run_parallel(corpus, work, n_chunks, needles13, needles_full, map_path, total_docs, label):
    ranges = split_offsets(corpus, n_chunks)
    t0 = time.time()
    done = 0
    results = []
    with cf.ProcessPoolExecutor(max_workers=min(len(ranges), 10)) as ex:
        futs = [ex.submit(process_chunk, (i, corpus, s, e, work, needles13, needles_full, map_path))
                for i, (s, e) in enumerate(ranges)]
        for f in cf.as_completed(futs):
            r = f.result()
            results.append(r)
            done += r["documents"]
            el = time.time() - t0
            rate = done / el if el else 0
            eta = (total_docs - done) / rate if rate else 0
            print("[%s] %5.1f%% docs %d/%d  %.0f docs/s  elapsed %.0fs  ETA %.0fs"
                  % (label, 100.0 * done / max(1, total_docs), done, total_docs, rate, el, eta), flush=True)
    return results, time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=".artifacts/corpus/corpus.jsonl")
    ap.add_argument("--out", default=".artifacts/corpus/deduped.jsonl")
    ap.add_argument("--eval", action="append", default=None)
    ap.add_argument("--report", default="data/dedup-report.json")
    ap.add_argument("--work", default=".artifacts/dedup-fast")
    ap.add_argument("--chunks", type=int, default=10)
    args = ap.parse_args()

    eval_paths = args.eval or [p for p in ("eval/lfm3-eval-v1.jsonl", "eval/lfm3-eval-v2.jsonl") if os.path.exists(p)]
    os.makedirs(args.work, exist_ok=True)

    t_all = time.time()
    sets, items, p_sh, p_full, p_map = build_eval_side(eval_paths, args.work)
    with open(p_sh, encoding="utf-8") as f:
        n_sh = sum(1 for _ in f)
    print("[eval] %d items, %d 13-word needles, eval side built in %.1fs" % (len(items), n_sh, time.time() - t_all), flush=True)

    total_docs = 0
    with open(args.corpus, "rb") as f:
        for _ in f:
            total_docs += 1
    print("[corpus] %d documents, %.2f GB" % (total_docs, os.path.getsize(args.corpus) / 1e9), flush=True)

    results, elapsed = run_parallel(args.corpus, args.work, args.chunks, p_sh, p_full, p_map, total_docs, "dedup")

    # merge survivors in chunk order
    kept = 0
    removed = {"exact": 0, "near": 0, "containment": 0, "verbatim_run": 0}
    flagged = {}
    with open(args.out, "w", encoding="utf-8") as out:
        for r in sorted(results, key=lambda x: x["chunk"]):
            base = r["chunk"] * 10_000_000_000  # chunk-relative index, made unique
            for k, v in r["flagged"].items():
                flagged[base + k] = v
            for k in removed:
                removed[k] += r["removed"][k]
            p = os.path.join(args.work, "survivors-%03d.jsonl" % r["chunk"])
            with open(p, encoding="utf-8") as f:
                for line in f:
                    out.write(line)
                    kept += 1
    removed_total = sum(removed.values())

    # residual: re-scan the survivors with the SAME needles
    surv_docs = 0
    with open(args.out, "rb") as f:
        for _ in f:
            surv_docs += 1
    res_results, res_elapsed = run_parallel(args.out, args.work, max(2, args.chunks // 2),
                                            p_sh, p_full, p_map, surv_docs, "residual")
    residual = {"exact": 0, "near": 0, "containment": 0, "verbatim_run": 0}
    for r in res_results:
        for k in residual:
            residual[k] += r["removed"][k]

    per_item = {}
    for v in flagged.values():
        for iid in v["eval_items"]:
            per_item[iid] = per_item.get(iid, 0) + 1
    per_file = {}
    by_id = {it["id"]: it for it in items}
    for iid, c in per_item.items():
        for tag in by_id.get(iid, {}).get("files", []):
            per_file[tag] = per_file.get(tag, 0) + c

    report = {
        "eval_sets": sets,
        "eval_union_items": len(items),
        "contamination_rule": {
            "definition": "any %d-word verbatim run, normalised, between an eval prompt and a corpus document" % SHINGLE,
            "min_verbatim_run_words": SHINGLE,
            "verbatim_run_documents_removed": removed["verbatim_run"],
            "verbatim_run_residual": residual["verbatim_run"],
            "implicated_eval_items": sorted(per_item),
            "implicated_items_per_eval_file": per_file,
            "note": "Jaccard >= 0.80 is SECONDARY and is never the gate; a short prompt can share its whole setup at Jaccard ~0.27",
        },
        "methods": {"engine": "rg -F -f over normalised parallel chunks (Aho-Corasick)",
                    "near_duplicate": {"threshold": NEAR_THRESHOLD, "count": removed["near"]}},
        "scope": {"corpus_vs_eval": True, "intra_corpus_dedup": True},
        "documents_seen": total_docs,
        "removed": dict(removed, total_removed=removed_total),
        "kept_documents": kept,
        "deduped_path": args.out,
        "residual_overlap": residual,
        "residual_overlap_total": sum(residual.values()),
        "acceptance_met": sum(residual.values()) == 0,
        "timing": {"dedup_s": round(elapsed, 1), "residual_s": round(res_elapsed, 1),
                   "total_s": round(time.time() - t_all, 1)},
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({k: report[k] for k in ("documents_seen", "removed", "kept_documents",
                                             "residual_overlap", "acceptance_met", "timing")}, indent=2))
    return 0 if report["acceptance_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
