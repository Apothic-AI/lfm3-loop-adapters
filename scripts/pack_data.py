#!/usr/bin/env python3
"""A3 - tokenise, pack to fixed sequence length with a document-boundary mask, shard.

REFUSAL CONTRACT: the packer will not build from an incomplete source set. If data/sources.json
exists and its complete flag is false, packing stops unless --allow-partial "<reason>" is given,
and the reason is repeated in the manifest. The failure mode this prevents is a build that
finishes with four sources while the manifest still reads like a complete corpus.

OVER-LENGTH EXAMPLES ARE DROPPED, NEVER TRUNCATED: a truncated reasoning trace teaches an
unfinished thought. Each dropped document is counted per source, and the maximum token length
seen is recorded so the reader can see how far over the boundary the tail sat.

WHY THE MASK EXISTS: packing concatenates documents into a continuous stream. Without a mask the
model learns across the seam between two unrelated documents, and the persistent arm in
particular carries that forward because it resets state at document boundaries by design.
doc_start[i] == 1 marks a document's first token.

SHARD FORMAT (raw binary, no container metadata, so bytes are deterministic):
    bytes [0, 4*N)    tokens, little-endian uint32 (vocab 128000 fits)
    bytes [4*N, 5*N)  doc_start, uint8, 1 at each document's first token
zip/npz containers are avoided deliberately: they embed timestamps.

SHARDS END ON A SEQUENCE BOUNDARY, so a sample never straddles two files. Because the boundary is
4096, each shard is also a whole number of 2048 halves, which is how the corpus can be sliced to
2048 later without re-packing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

DTYPE_TOK = np.dtype("<u4")
DTYPE_MASK = np.dtype("u1")
BYTES_PER_TOKEN = DTYPE_TOK.itemsize + DTYPE_MASK.itemsize


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=".artifacts/bf16")
    ap.add_argument("--corpus", default=".artifacts/corpus/deduped.jsonl")
    ap.add_argument("--out-dir", default="data/packed")
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--shard-bytes", type=int, default=500 * 1000 * 1000)
    ap.add_argument("--sources", default="data/sources.json")
    ap.add_argument("--allow-partial", default=None, metavar="REASON")
    args = ap.parse_args()

    partial_reason = None
    sources_info = None
    if os.path.exists(args.sources):
        sources_info = json.load(open(args.sources, encoding="utf-8"))
        if not sources_info.get("complete", True):
            failed = sources_info.get("failed_sources") or [s["key"] for s in sources_info.get("sources", []) if s.get("status") != "loaded"]
            if not args.allow_partial:
                print("[pack] REFUSED: sources.json reports complete=false, failed=%r" % (failed,), file=sys.stderr)
                print("[pack] Re-run the fetch, or pass --allow-partial \"<reason>\" to build a deliberately partial corpus.", file=sys.stderr)
                return 2
            partial_reason = args.allow_partial
            print("[pack] PARTIAL BUILD ALLOWED: %r (failed=%r)" % (partial_reason, failed), file=sys.stderr)

    # EVAL OVERLAP IS A REFUSAL CONDITION, not a note. A corpus that still overlaps the eval set
    # teaches the test; packing it and recording the number would make the number decorative.
    length_info = None
    length_report_path = "data/length-report.json"
    if os.path.exists(length_report_path):
        length_info = json.load(open(length_report_path, encoding="utf-8"))

    def _rule_block(info):
        """The contamination rule as declared, from EITHER report schema.

        Two schemas exist: this packer's own (contamination_rule.definition) and the operator's
        fast scanner (rule.definition + documents_removed/hit_occurrences). Passing a null rule
        through would leave the manifest saying "0" without saying what was measured, which is
        indistinguishable from measuring the wrong thing.
        """
        if not info:
            return None
        cr = info.get("contamination_rule") or {}
        if cr.get("definition"):
            return cr
        r = info.get("rule") or {}
        if r.get("definition"):
            return {
                "definition": r.get("definition"),
                "min_verbatim_run_words": r.get("min_verbatim_run_words"),
                "method": r.get("method"),
                "secondary": r.get("secondary"),
                "verbatim_run_documents_removed": info.get("documents_removed"),
                "verbatim_run_hit_occurrences": info.get("hit_occurrences"),
                "verbatim_run_residual": info.get("residual_overlap_total"),
                "implicated_items_per_eval_file": None,
            }
        return None

    def _union_items(info):
        n = (info or {}).get("eval_union_items")
        if n:
            return n
        ids = set()
        for s in (info or {}).get("eval_sets") or []:
            p = s.get("path")
            if p and os.path.exists(p):
                with open(p, encoding="utf-8") as ef:
                    for line in ef:
                        if line.strip():
                            ids.add(json.loads(line).get("id"))
        return len(ids) or None

    eval_info = None
    eval_report_path = "data/dedup-report.json"
    if os.path.exists(eval_report_path):
        eval_info = json.load(open(eval_report_path, encoding="utf-8"))
        residual = eval_info.get("residual_overlap_total")
        if residual != 0:
            print("[pack] REFUSED: dedup report shows residual_overlap_total=%r, must be 0" % (residual,), file=sys.stderr)
            print("[pack] Re-run scripts/dedup_eval.py before packing.", file=sys.stderr)
            return 3
    else:
        print("[pack] REFUSED: %s missing; eval overlap is unmeasured" % eval_report_path, file=sys.stderr)
        return 3

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok_path = os.path.join(args.model, "tokenizer.json")
    tok_sha = sha256_file(tok_path) if os.path.exists(tok_path) else None
    eos = tok.eos_token_id
    if eos is None:
        raise SystemExit("tokenizer has no eos_token_id; document boundaries would be ambiguous")

    shard_tokens = max(1, args.shard_bytes // BYTES_PER_TOKEN)
    os.makedirs(args.out_dir, exist_ok=True)
    for stale in os.listdir(args.out_dir):
        if stale.endswith(".bin"):
            os.remove(os.path.join(args.out_dir, stale))

    shards = []
    buf_tok = []
    buf_mask = []
    shard_idx = 0
    dropped_tail = 0
    total_tokens = 0
    per_source = {}

    def src_stats(name: str) -> dict:
        return per_source.setdefault(name, {
            "documents": 0, "tokens": 0, "dropped_overlength": 0, "max_document_tokens": 0,
            # In-pass length accounting: every document is tokenised here anyway, so the
            # before-filter totals and the fit counts cost nothing extra. Computing them in this
            # pass is better than a separate tokenisation, because then the evidence and the
            # artifact cannot come from different reads of the corpus.
            "documents_seen": 0, "tokens_before_filter": 0, "tokens_dropped": 0,
            "documents_le_2048": 0, "documents_le_seq": 0,
        })

    def flush(final: bool = False) -> None:
        nonlocal shard_idx, buf_tok, buf_mask, dropped_tail
        n = len(buf_tok)
        keep = n - (n % args.seq)
        if keep == 0:
            if final:
                dropped_tail += n
                buf_tok, buf_mask = [], []
            return
        name = "shard-%05d.bin" % shard_idx
        path = os.path.join(args.out_dir, name)
        toks = np.asarray(buf_tok[:keep], dtype=DTYPE_TOK)
        mask = np.asarray(buf_mask[:keep], dtype=DTYPE_MASK)
        with open(path, "wb") as f:
            toks.tofile(f)
            mask.tofile(f)
        shards.append({
            "file": name,
            "tokens": int(keep),
            "sequences": int(keep // args.seq),
            "bytes": os.path.getsize(path),
            "sha256": sha256_file(path),
            "documents_starting": int(mask.sum()),
        })
        print("[pack] wrote %s  %d tokens  %d sequences  %s" % (name, keep, keep // args.seq, shards[-1]["sha256"][:16]), flush=True)
        shard_idx += 1
        rest_tok, rest_mask = buf_tok[keep:], buf_mask[keep:]
        if final:
            dropped_tail += len(rest_tok)
            buf_tok, buf_mask = [], []
        else:
            buf_tok, buf_mask = rest_tok, rest_mask

    with open(args.corpus, encoding="utf-8") as f:
        pending = []
        pending_src = []

        def drain(batch_src, batch_txt) -> None:
            nonlocal total_tokens
            ids = tok(batch_txt, add_special_tokens=False)["input_ids"]
            for source, seq in zip(batch_src, ids):
                st = src_stats(source)
                length = len(seq) + 1
                st["documents_seen"] += 1
                st["tokens_before_filter"] += length
                if length <= 2048:
                    st["documents_le_2048"] += 1
                if length <= args.seq:
                    st["documents_le_seq"] += 1
                if length > args.seq:
                    st["tokens_dropped"] += length
                    st["dropped_overlength"] += 1
                    if length > st["max_document_tokens"]:
                        st["max_document_tokens"] = length
                    continue
                st["documents"] += 1
                st["tokens"] += length
                if length > st["max_document_tokens"]:
                    st["max_document_tokens"] = length
                buf_tok.append(int(eos))
                buf_mask.append(1)
                buf_tok.extend(seq)
                buf_mask.extend([0] * len(seq))
                total_tokens += length
                if len(buf_tok) >= shard_tokens:
                    flush()

        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            pending.append(rec.get("text", ""))
            pending_src.append(rec.get("source", "?"))
            if len(pending) >= 256:
                drain(pending_src, pending)
                pending, pending_src = [], []
        if pending:
            drain(pending_src, pending)
    flush(final=True)

    ragged = [s["file"] for s in shards if s["tokens"] % args.seq != 0]

    # Cross-check the packer's own drop count against the pre-pack measurement. Two instruments
    # that disagree here mean one of them is measuring a different corpus.
    if length_info:
        for src, st in per_source.items():
            lr = (length_info.get("per_source") or {}).get(src, {})
            expect = lr.get("documents", 0) - lr.get("documents_le_4096", 0)
            st["dropped_overlength_expected_by_length_report"] = expect
            st["dropped_overlength_matches_length_report"] = (expect == st["dropped_overlength"])
    lf_sources = {}
    for src, st in per_source.items():
        seen = st.get("documents_seen", 0) or 1
        lf_sources[src] = {
            "documents_seen": st.get("documents_seen", 0),
            "documents_kept": st["documents"],
            "documents_dropped_overlength": st["dropped_overlength"],
            "tokens_before_filter": st.get("tokens_before_filter", 0),
            "tokens_dropped": st.get("tokens_dropped", 0),
            "tokens_after_filter": st["tokens"],
            "documents_le_2048": st.get("documents_le_2048", 0),
            ("documents_le_%d" % args.seq): st.get("documents_le_seq", 0),
            "retained_fraction_of_documents": round(st["documents"] / seen, 4),
            "post_filter_token_share": None,  # filled below, needs the total
        }
    lf_total_tokens_after = sum(v["tokens_after_filter"] for v in lf_sources.values()) or 1
    for v in lf_sources.values():
        v["post_filter_token_share"] = round(v["tokens_after_filter"] / lf_total_tokens_after, 4)
    lf_totals = {
        "documents_seen": sum(v["documents_seen"] for v in lf_sources.values()),
        "documents_kept": sum(v["documents_kept"] for v in lf_sources.values()),
        "documents_dropped_overlength": sum(v["documents_dropped_overlength"] for v in lf_sources.values()),
        "tokens_before_filter": sum(v["tokens_before_filter"] for v in lf_sources.values()),
        "tokens_dropped": sum(v["tokens_dropped"] for v in lf_sources.values()),
        "tokens_after_filter": sum(v["tokens_after_filter"] for v in lf_sources.values()),
    }
    _skewed = sorted((v["retained_fraction_of_documents"], k) for k, v in lf_sources.items()
                     if v["documents_dropped_overlength"])
    lf_bias = ("documents longer than %d tokens are dropped, never truncated or split, so the kept "
               "subset is skewed to shorter traces in every source that lost documents" % args.seq)
    if _skewed:
        lf_bias += ": " + ", ".join("%s keeps %.1f%% of its documents" % (k, 100.0 * f) for f, k in _skewed)
    measured_rows = None
    if sources_info:
        measured_rows = {s["key"]: s.get("row_count_parsed") for s in sources_info.get("sources", [])}

    manifest = {
        "purpose": "packed SFT corpus for the loop-adapter arms (bead swarm-a5w9.9.1)",
        "seq_len": args.seq,
        "seed": args.seed,
        "dtype": {"tokens": str(DTYPE_TOK), "doc_start": str(DTYPE_MASK)},
        "bytes_per_token": BYTES_PER_TOKEN,
        "mask_semantics": "doc_start[i]=1 marks the first token of a document; reset recurrent state there",
        "half_slice_note": "shards are whole multiples of seq, so each is also a whole number of %d-token halves" % (args.seq // 2),
        "tokenizer": {"path": tok_path, "sha256": tok_sha, "eos_token_id": int(eos)},
        "documents": sum(s["documents"] for s in per_source.values()),
        "total_tokens": total_tokens,
        "shard_target_bytes": args.shard_bytes,
        "shards": shards,
        "shard_count": len(shards),
        "ragged_shards_not_multiple_of_seq": ragged,
        "dropped_tail_tokens_no_partial_sequence": dropped_tail,
        "per_source": per_source,
        "measured_row_counts": measured_rows,
        "sources_complete": (sources_info or {}).get("complete"),
        "partial_build_reason": partial_reason,
        # The length filter is a property of the hardware, not of the assembly. It must be
        # visible in the artifact: which documents were dropped, how many tokens that cost, and
        # the direction of the resulting bias.
        "length_filter": {
            "seq": args.seq,
            "rule": "1 + tokens <= seq (EOS included); over-length documents are DROPPED and "
                    "counted, never truncated and never split",
            "bias": lf_bias,
            "totals": lf_totals,
            "per_source": lf_sources,
            "external_length_report": (length_report_path if length_info else None),
            "hit_concentration_note": "counts are DOCUMENTS; one document can carry many matches",
        },
        "eval_overlap": {
            "report": eval_report_path,
            "eval_sets": (eval_info or {}).get("eval_sets"),
            "eval_union_items": _union_items(eval_info),
            "rule": _rule_block(eval_info),
            "residual_overlap_total": (eval_info or {}).get("residual_overlap_total"),
            "acceptance_met": ((eval_info or {}).get("acceptance_met")
                               if (eval_info or {}).get("acceptance_met") is not None
                               else ((eval_info or {}).get("residual_overlap_total") == 0
                                     if eval_info else None)),
            "hit_concentration_note": "documents_removed counts DOCUMENTS; hit_occurrences counts "
                                      "matches - one document can carry many occurrences",
        },
        # complete is TRUE only if every source loaded, no partial override was used, and the
        # eval overlap measurement exists and reads zero.
        "complete": bool(
            (sources_info or {}).get("complete") is True
            and partial_reason is None
            and eval_info is not None
            and eval_info.get("residual_overlap_total") == 0
        ),
        "reproduce": "python scripts/pack_data.py --corpus %s --out-dir %s --seq %d --seed %d" % (args.corpus, args.out_dir, args.seq, args.seed),
    }
    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({"documents": manifest["documents"], "total_tokens": total_tokens,
                      "shards": len(shards), "ragged": ragged, "dropped_tail": dropped_tail,
                      "per_source": per_source}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
