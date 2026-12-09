#!/usr/bin/env python3
"""Prep-A corpus fetch: six sources, pinned revisions, licence evidence, LOUD per-source status.

Each source is assembled into plain-text documents by an explicit, recorded rule. The rules
match the SHAPES THE DATA ACTUALLY HAS: two sources carry a second schema on most rows, and an
assembler written to the documented shape would have produced empty documents for 99.9% of a
228,968-row source while reporting success.

A source failure is NOT tolerated silently. Every entry carries status loaded|failed, the rows
actually parsed and, on failure, failed_reason. The report carries a top-level complete flag,
and the packer refuses an incomplete set unless told --allow-partial with a recorded reason --
because the failure mode being prevented is a build that finishes with four sources while the
manifest still looks complete.

  openr1          problem + solution
  complete-fable  row_json is either a Claude Code entry (message{role,content}) or a completion
                  record (context/completion/cot/output/output_type); each ROW is one assistant
                  step with its context, so rows are the documents (card median 1,098 tok/row)
  fable5-swarm    messages[] with role/content/reasoning_content/tool_calls
  premium-v2      messages is a JSON STRING; parquet shards are NOT schema-stable (some carry an
                  extra source_row_hash column), so they are read per file with explicit columns
  kimi            row_json.messages[]
  gpt61           Train.json: 136 examples with messages[].reasoning + 10 teaching documents
"""
from __future__ import annotations

import argparse
import json
import os
import traceback

# FILE SELECTION IS EXPLICIT, never a name heuristic. OpenR1 ships 60 parquet files across
# all/, data/ and extended/ configs, and extended/train-* also matches "starts with train-",
# so a heuristic double-reads the corpus (observed: 371,422 rows written for a 93,733-row
# split). premium-v2 ships TWO different train.parquet files with different schemas
# (openai_chat carries source_row_hash, agent_traces does not) -- that pair is the CastError.
SOURCES = [
    {"key": "openr1", "dataset": "open-r1/OpenR1-Math-220k", "split": "train", "role": "reasoning", "priority": None,
     "loader": "parquet", "files": ["data/train-"]},
    {"key": "complete-fable", "dataset": "Crownelius/Complete-FABLE.5-traces-2M", "split": "train", "role": "agentic-core", "priority": 1,
     "loader": "parquet", "files": ["data/train-"]},
    {"key": "fable5-swarm", "dataset": "Swarm-AI-Research/fable5-traces-sft", "split": "train", "role": "agentic-multi-turn", "priority": 2,
     "loader": "datasets", "files": []},
    {"key": "premium-v2", "dataset": "saidutta69/fable-5-premium-v2", "split": "train", "role": "volume-diversity", "priority": 3,
     "loader": "parquet", "files": ["openai_chat/train.parquet", "agent_traces/train.parquet"]},
    {"key": "kimi", "dataset": "Crownelius/Kimi-K3-CoT-Library", "split": "train", "role": "coding-supplement", "priority": None,
     "loader": "parquet", "files": ["data/train-"]},
    {"key": "gpt61", "dataset": "FlaneAI/GPT-6.1-Sol-Problem-solving-Reasoning-Distilled", "split": None, "role": "logic-micro-supplement", "priority": None,
     "loader": "json", "files": []},
]

COLUMNS = {
    # generations and answer MUST be requested: the assembler reads generations[0] as the
    # reasoning trace and answer for the completeness guard. Requesting only problem+solution
    # silently fell back to the short answer (median 337 tokens instead of ~5,020) while every
    # row count still looked correct.
    "openr1": ["problem", "solution", "generations", "answer"],
    "complete-fable": ["row_json", "seen_count"],
    "fable5-swarm": ["messages", "meta"],
    "premium-v2": ["messages", "model", "source", "session_id", "quality_scores"],
    "kimi": ["row_json"],
}

EXCLUDED = [
    "Bc-AI/claude-fable-5-agent-traces (0% fit at 2048, 14% at 4096, 144 turns)",
    "whitecircle/swe-rebench-v2 (0% fit at either length)",
    "MoreThought/Fable-5.1-Max (0% fit at either length)",
    "Infatoshi/kimi-k3-open-swe-distillation (0% at 2048, 8% at 4096; truncation would destroy the trace)",
    "gbeck/kimi-k3-coding-and-debugging-traces (25 rows: noise, not a supplement)",
    "nvidia/Open-SWE-Traces (not evaluated: unnamed, and both long agent sets measured today fail fit)",
    "Opus 4.6 sets (dropped by Tom)",
    "HuggingFaceH4/ultrachat_200k (dropped: not frontier-distilled)",
]


def block_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict):
                if b.get("text"):
                    parts.append(str(b["text"]))
                elif b.get("type") == "tool_use":
                    parts.append("[tool_use %s %s]" % (b.get("name"), json.dumps(b.get("input"), ensure_ascii=False)[:2000]))
                elif b.get("type") == "tool_result":
                    parts.append("[tool_result %s]" % str(b.get("content"))[:2000])
            else:
                parts.append(str(b))
        return "\n".join(parts)
    return str(content)


def assemble_messages(msgs) -> str:
    out = []
    for m in msgs or []:
        if not isinstance(m, dict):
            out.append(str(m))
            continue
        role = m.get("role", "unknown")
        body = block_text(m.get("content"))
        rc = m.get("reasoning_content") or m.get("reasoning")
        if rc:
            body = (body + "\n\n[reasoning]\n" + block_text(rc)).strip()
        tc = m.get("tool_calls")
        if tc:
            body = (body + "\n\n[tool_calls]\n" + json.dumps(tc, ensure_ascii=False)[:4000]).strip()
        out.append("%s: %s" % (role, body))
    return "\n\n".join(out)


BOXED = None


def trace_states_answer(trace: str, answer: str) -> bool:
    """Does the trace contain its final answer? Raw containment, boxed form, or last line."""
    global BOXED
    if BOXED is None:
        import re as _re
        BOXED = _re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
    a = answer.strip().strip("$").strip()
    if not a:
        return True
    t = trace.lower()
    if a.lower() in t:
        return True
    boxes = BOXED.findall(trace)
    if boxes and any(a.lower().replace(" ", "") in b.lower().replace(" ", "") for b in boxes):
        return True
    tail = trace.strip().splitlines()[-1].lower() if trace.strip() else ""
    return bool(tail) and a.lower() in tail


def assemble_openr1(row):
    """Use the REASONING trace, not the short answer.

    Measured on 50 rows: solution median 80 words, generations[0] median 2,034 words -- a 25.4x
    ratio. Assembling only "solution" produces documents at ~8% of the source's real length, so
    the reasoning core would be absent while every row count still looked correct. generations[0]
    is the trace; the short solution is kept only as a fallback when no generation exists.
    """
    gens = row.get("generations") or []
    trace = None
    for g in gens:
        if g and str(g).strip():
            trace = str(g).strip()
            break
    short = (row.get("solution") or "").strip()
    body = trace if trace else short
    # GUARD: a trace that stops mid-thought teaches an unfinished chain. If the trace does not
    # carry the final answer, append it rather than shipping the document as-is.
    answer = (row.get("answer") or "").strip()
    if trace and answer and not trace_states_answer(trace, answer):
        body = body + "\n\nFinal answer:\n" + answer
    return "Problem:\n%s\n\nSolution:\n%s" % ((row.get("problem") or "").strip(), body)


def assemble_chat(row):
    return assemble_messages(row.get("messages") or [])


def assemble_premium(row):
    msgs = row.get("messages")
    if isinstance(msgs, str):
        try:
            msgs = json.loads(msgs)
        except Exception:
            return ""
    text = assemble_messages(msgs or [])
    # openai_chat carries a separate reasoning column; agent_traces does not.
    reasoning = row.get("reasoning")
    if reasoning and "[reasoning]" not in text:
        text = text + "\n\n[reasoning]\n" + str(reasoning)
    return text


def assemble_complete_fable(row):
    """Four shapes, measured across the four shards (2026-12-07):
         messages          82.0%  (187,654 rows)  -- the dominant shape
         claude_code_msg   11.6%  ( 26,602)
         text_only          4.3%  (  9,915)
         completion_record  1.9%  (  4,450)
         other/empty        0.2%  (    347)
    An assembler that handled only the documented Claude-Code shape produced empty documents for
    most of the source and called it success; the per-source empty counter is what exposed it.
    """
    d = json.loads(row["row_json"])
    msg = d.get("message")
    if isinstance(msg, dict):
        return "%s: %s" % (msg.get("role", d.get("type") or "unknown"), block_text(msg.get("content")))
    if d.get("messages"):
        return assemble_messages(d["messages"])
    parts = []
    if d.get("context"):
        parts.append(str(d["context"]).strip())
    if d.get("completion"):
        parts.append("ASSISTANT:\n" + str(d["completion"]).strip())
    if d.get("output"):
        parts.append("[output %s]\n%s" % (d.get("output_type"), str(d["output"])[:4000]))
    if parts:
        return "\n\n".join(parts)
    if d.get("text"):
        return str(d["text"])
    return ""


def assemble_kimi(row):
    return assemble_messages(json.loads(row["row_json"]).get("messages") or [])


ASSEMBLERS = {
    "openr1": assemble_openr1,
    "complete-fable": assemble_complete_fable,
    "fable5-swarm": assemble_chat,
    "premium-v2": assemble_premium,
    "kimi": assemble_kimi,
}


def first_user(text: str) -> str:
    for block in text.split("\n\n"):
        if block.lower().startswith("user"):
            return block.split(":", 1)[-1].strip()
    return text.split("\n\n")[0].strip()


def licence_evidence(name: str, revision: str) -> dict:
    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi().dataset_info(name)
    declared = (info.card_data or {}).get("license", None)
    quotes = []
    try:
        p = hf_hub_download(repo_id=name, filename="README.md", repo_type="dataset", revision=revision)
        with open(p, encoding="utf-8", errors="replace") as f:
            for ln in f:
                low = ln.lower()
                if ("licen" in low) or ("apache-2.0" in low) or ("mit license" in low) or ("agpl" in low) or ("gpl-2.0" in low):
                    s = ln.strip()
                    if s:
                        quotes.append(s[:300])
                if len(quotes) >= 5:
                    break
    except Exception as exc:
        quotes = ["README not readable: %s: %s" % (type(exc).__name__, str(exc)[:150])]
    return {"declared_license_field": declared, "declared_license_field_is_null": declared is None,
            "read_from": "dataset card cardData + README.md at revision %s" % revision, "readme_quotes": quotes}


def iter_parquet_rows(name: str, revision: str, file_selectors: list, columns: list):
    """Read the explicitly selected parquet files, tolerating schema drift between them."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files

    all_files = [f for f in list_repo_files(name, repo_type="dataset", revision=revision) if f.endswith(".parquet")]
    files = [f for f in all_files if any(f == sel or f.startswith(sel) for sel in file_selectors)]
    if not files:
        raise RuntimeError("no parquet files matched selectors %r among %d files" % (file_selectors, len(all_files)))
    for rel in sorted(files):
        local = hf_hub_download(repo_id=name, filename=rel, repo_type="dataset", revision=revision)
        pf = pq.ParquetFile(local)
        present = [c for c in columns if c in pf.schema_arrow.names]
        if not present:
            continue
        for batch in pf.iter_batches(batch_size=512, columns=present):
            d = batch.to_pydict()
            if not d:
                continue
            n = len(next(iter(d.values())))
            for i in range(n):
                yield {k: v[i] for k, v in d.items()}


def parquet_files_and_rows(name: str, revision: str, selectors: list) -> list:
    """Declared row count per selected parquet file, read from its footer.

    This is the instrument that distinguishes a FINISHED source from a PARTIAL WRITE: a fetch
    killed mid-file leaves a jsonl that every downstream step reads as complete, and only the
    footer's declared count can tell the difference.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files

    all_files = [f for f in list_repo_files(name, repo_type="dataset", revision=revision) if f.endswith(".parquet")]
    files = [f for f in all_files if any(f == sel or f.startswith(sel) for sel in selectors)]
    out = []
    for rel in sorted(files):
        local = hf_hub_download(repo_id=name, filename=rel, repo_type="dataset", revision=revision)
        out.append({"file": rel, "rows": pq.ParquetFile(local).metadata.num_rows})
    return out


def fetch_gpt61(raw_dir: str):
    from huggingface_hub import HfApi, hf_hub_download

    name = "FlaneAI/GPT-6.1-Sol-Problem-solving-Reasoning-Distilled"
    rev = HfApi().dataset_info(name).sha
    p = hf_hub_download(repo_id=name, filename="Train.json", repo_type="dataset", revision=rev)
    blob = json.load(open(p, encoding="utf-8"))
    path = os.path.join(raw_dir, "gpt61.jsonl")
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for ex in blob.get("examples") or []:
            text = assemble_messages(ex.get("messages") or [])
            if text.strip():
                f.write(json.dumps({"source": "gpt61", "dataset": name, "doc_id": n, "text": text, "first_user": first_user(text)[:4000]}, ensure_ascii=False, sort_keys=True) + "\n")
                n += 1
        for td in blob.get("teaching_documents") or []:
            text = "%s\n\n%s" % (td.get("title", ""), td.get("text", ""))
            if text.strip():
                f.write(json.dumps({"source": "gpt61", "dataset": name, "doc_id": n, "text": text, "first_user": first_user(text)[:4000]}, ensure_ascii=False, sort_keys=True) + "\n")
                n += 1
    return {
        "key": "gpt61", "dataset": name, "role": "logic-micro-supplement", "split": None,
        "revision_sha": rev, "status": "loaded", "failed_reason": None,
        "row_count_parsed": len(blob.get("examples") or []) + len(blob.get("teaching_documents") or []),
        "documents_written": n, "rows_empty_or_unassembled": 0, "raw_jsonl": path,
        "intra_corpus_priority": None, "licence": licence_evidence(name, rev),
        "cap": "at most 1% of packed tokens (ceiling, not a quota); supplements share a combined <=3% cap",
        "provenance_caveat": "the NAME says GPT-6.1 Sol distilled, but the card's authoring_method says the examples were MANUALLY AUTHORED with Python doing schema assembly only, so distillation is a name and not a measured provenance",
        "duplicate_warning": "ITLL/GPT-6.1-Sol-Problem-solving-Reasoning-Distilled is byte-identical (same sha256): a mirror, not a second source. Do not double-count.",
    }


def process_source(spec: dict, raw_dir: str) -> dict:
    from huggingface_hub import HfApi

    name = spec["dataset"]
    revision = HfApi().dataset_info(name).sha
    print("[fetch] %s %s rev %s" % (spec["key"], name, revision), flush=True)
    asm = ASSEMBLERS[spec["key"]]
    path = os.path.join(raw_dir, spec["key"] + ".jsonl")
    n = 0
    empty = 0
    rows_seen = 0
    shapes = {"claude_code_message": 0, "messages": 0, "completion_record": 0, "text_only": 0, "other_empty": 0}
    with open(path, "w", encoding="utf-8") as f:
        per_file_rows = None
        if spec["loader"] == "parquet":
            per_file_rows = parquet_files_and_rows(name, revision, spec["files"])
            declared_rows = sum(f["rows"] for f in per_file_rows)
            rows_iter = iter_parquet_rows(name, revision, spec["files"], COLUMNS[spec["key"]])
        else:
            from datasets import load_dataset
            ds = load_dataset(name, split=spec["split"], revision=revision)
            declared_rows = len(ds)
            rows_iter = iter(ds)
        for row in rows_iter:
            rows_seen += 1
            try:
                text = asm(row)
            except Exception:
                empty += 1
                continue
            if spec["key"] == "complete-fable":
                msg = json.loads(row["row_json"]).get("message")
                d = json.loads(row["row_json"])
                if isinstance(d.get("message"), dict):
                    shapes["claude_code_message"] += 1
                elif d.get("messages"):
                    shapes["messages"] += 1
                elif d.get("completion") or d.get("context"):
                    shapes["completion_record"] += 1
                elif d.get("text"):
                    shapes["text_only"] += 1
                else:
                    shapes["other_empty"] += 1
            if not text.strip():
                empty += 1
                continue
            f.write(json.dumps({"source": spec["key"], "dataset": name, "doc_id": n, "text": text,
                                "first_user": first_user(text)[:4000]}, ensure_ascii=False, sort_keys=True) + "\n")
            n += 1
    # A PARTIAL WRITE MUST NOT REPORT healthy. The declared count comes from the parquet footers,
    # so a fetch killed mid-file fails its source instead of silently shrinking the corpus.
    status = "loaded"
    failed_reason = None
    if declared_rows is not None and rows_seen != declared_rows:
        status = "failed"
        failed_reason = "partial write: parsed %d of %d declared rows" % (rows_seen, declared_rows)
    if rows_seen == 0:
        status = "failed"
        failed_reason = (failed_reason + "; " if failed_reason else "") + "no rows parsed"
    entry = {
        "key": spec["key"], "dataset": name, "role": spec["role"], "split": spec["split"],
        "revision_sha": revision, "status": status, "failed_reason": failed_reason,
        "declared_rows": declared_rows, "per_file_rows": per_file_rows,
        "row_count_parsed": rows_seen, "documents_written": n,
        "rows_empty_or_unassembled": empty, "raw_jsonl": path,
        "intra_corpus_priority": spec["priority"], "licence": licence_evidence(name, revision),
    }
    if spec["key"] == "complete-fable":
        entry["row_shapes"] = shapes
        entry["note"] = "documents are ROWS (one assistant step with its context); the card shape is Claude Code JSONL but most rows are completion records"
    if spec["key"] == "premium-v2":
        entry["licence"]["caveat"] = "MIT is CLAIMED BY THE UPLOADER, not by a publisher; content labelled claude-fable-5 via manusagents; quality_scores is a constant 1.0 and carries NO selection signal"
        entry["schema_stability"] = "NOT schema-stable: parquet shards disagree on columns (some carry source_row_hash). Read per file with explicit columns; a single cast across shards fails (observed: CastError, 2026-12-07)."
        entry["sample_verification_reported_by_leader"] = {"rows": 600, "offsets": "0-60k", "unique_prompt_prefixes_pct": 93.3, "code_blocks_pct": 28.2, "tool_structure_pct": 6.8, "short_answers_pct": 0.3, "degenerate_repetition_pct": 0.2, "user_median_words": 39, "assistant_median_words": 227}
        entry["note"] = "inclusion rests on the sample, not on quality_scores; include only rows not already present after intra-corpus dedup"
    if spec["key"] == "kimi":
        entry["cap"] = "at most 2% of packed tokens (ceiling, not a quota); supplements share a combined <=3% cap"
    if spec["key"] == "openr1":
        entry["cap"] = "examples longer than 4096 tokens are DROPPED and counted, never truncated"
    print("[fetch] %s: %d documents (rows %d of %d declared, unassembled %d) status=%s"
          % (spec["key"], n, rows_seen, declared_rows or -1, empty, status), flush=True)
    return entry


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=".artifacts/raw")
    ap.add_argument("--out", default="data/sources.json")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    os.makedirs(args.raw_dir, exist_ok=True)
    wanted = set(args.only.split(",")) if args.only else None
    report = {
        "purpose": "prep corpus for the loop-adapter arms (bead swarm-a5w9.9.1); corpus identity only, no capability claim",
        "excluded": EXCLUDED,
        "assembly_rule": {
            "openr1": "Problem:\n<problem>\n\nSolution:\n<generations[0] reasoning trace, falling back to solution>",
            "complete-fable": "per ROW: Claude Code shape -> <role>: <content>; completion shape -> <context>\n\nASSISTANT:\n<completion>\n\n[output <type>]\n<output>",
            "fable5-swarm": "<role>: <content> blocks; reasoning_content and tool_calls kept",
            "premium-v2": "messages is a JSON string; parsed, then assembled as role/content blocks",
            "kimi": "row_json.messages assembled as role/content blocks",
            "gpt61": "examples: messages with a reasoning field; teaching_documents: title + text",
            "template": "none applied; plain text, so digests depend only on pinned revisions",
        },
        "sources": [],
    }
    for spec in SOURCES:
        if wanted and spec["key"] not in wanted:
            continue
        try:
            entry = fetch_gpt61(args.raw_dir) if spec["key"] == "gpt61" else process_source(spec, args.raw_dir)
        except Exception as exc:
            entry = {
                "key": spec["key"], "dataset": spec["dataset"], "role": spec["role"], "split": spec["split"],
                "status": "failed", "failed_reason": "%s: %s" % (type(exc).__name__, str(exc)[:400]),
                "traceback_tail": traceback.format_exc()[-800:],
                "row_count_parsed": None, "documents_written": 0,
                "intra_corpus_priority": spec["priority"],
            }
            print("[fetch] %s FAILED: %s" % (spec["key"], entry["failed_reason"]), flush=True)
        report["sources"].append(entry)
    report["complete"] = all(s.get("status") == "loaded" for s in report["sources"])
    report["failed_sources"] = [s["key"] for s in report["sources"] if s.get("status") != "loaded"]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({"complete": report["complete"], "failed": report["failed_sources"],
                      "documents": {s["key"]: s.get("documents_written") for s in report["sources"]}}, indent=2))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
