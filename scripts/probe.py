#!/usr/bin/env python3
"""Send a prompt of a known token length to an OpenAI-compatible server and report.

Used to prove a context length actually works (a server that boots is not a server
that can prefill the length it advertised).

  probe.py --tokens 8192 [--port 30000] [--api responses|completions]
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request

CORPUS = (
    "The harbour at Kestrel Point was built in 1873 to move coal from the inland "
    "seams to the coastal steamers. Its outer wall has been repaired four times, "
    "most recently after the storm of 1998, which carried away the western groyne "
    "and left the lighthouse keeper's store flooded to the second shelf. "
)


def build_prompt(tokenizer, n_tokens: int) -> str:
    """Grow a varied prompt until it tokenizes to at least n_tokens, then trim.

    Grows geometrically and encodes once per doubling. Re-encoding the whole text
    on every appended passage made this O(n^2): measured 0.068 ms/token at 4K but
    0.197 ms/token at 16K, i.e. ~14 minutes to build a 256K prompt, which dominates
    any wall-clock reading and looks exactly like a hung server. The text produced
    for a given passage count is identical to the old builder's.
    """
    passage = lambda i: f"[passage {i}] " + CORPUS  # noqa: E731
    n_passages = 1
    text = passage(0)
    n = len(tokenizer.encode(text, add_special_tokens=False))
    while n < n_tokens:
        n_passages *= 2
        text = "".join(passage(i) for i in range(n_passages))
        n = len(tokenizer.encode(text, add_special_tokens=False))
    ids = tokenizer.encode(text, add_special_tokens=False)[:n_tokens]
    return tokenizer.decode(ids)


def post(url: str, payload: dict, timeout: float) -> tuple[int, dict]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        return e.code, {"error_body": body[:2000]}


def stream_chat(url: str, payload: dict, timeout: float) -> int:
    """POST with stream=true and separate TTFT from the inter-token rate.

    Client-side instrument, on purpose: llama-server hands out its own prompt_ms and
    predicted_per_second, SGLang does not, and a single wall clock conflates them.
    Reports TTFT, the first-delta-to-last-delta span, and the rate over the deltas
    that actually arrived, so the number is reproducible from the log alone.
    """
    payload = dict(payload, stream=True)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    t0 = time.time()
    t_first = None
    t_last = None
    n = 0
    chars = 0
    events = 0
    errors = []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status = r.status
            for raw in r:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                events += 1
                # A rejected request can arrive as HTTP 200 with an error payload and
                # no deltas - which reads as a successful empty completion unless the
                # error is surfaced. SGLang does exactly this when a prompt exceeds the
                # boot-time KV pool.
                if obj.get("error"):
                    errors.append(json.dumps(obj["error"])[:400])
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if not piece:
                    continue
                now = time.time()
                if t_first is None:
                    t_first = now
                t_last = now
                n += 1
                chars += len(piece)
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}", flush=True)
        return 1
    except Exception as e:  # noqa: BLE001
        print(f"stream failed after {time.time() - t0:.1f}s / {n} deltas: {e}", flush=True)
        return 1

    total = time.time() - t0
    print(f"HTTP {status} streamed, wallclock {total:.1f}s, sse_events {events}", flush=True)
    for e in errors:
        print(f"stream error: {e}", flush=True)
    if t_first is None:
        if errors:
            print("REJECTED: no content deltas, error payload above", flush=True)
        else:
            print("no content deltas arrived (thinking-only or empty completion)", flush=True)
        return 1 if errors else 0
    span = (t_last - t_first) if t_last and t_last > t_first else 0.0
    ttft = t_first - t0
    rate = (n - 1) / span if span > 0 and n > 1 else float("nan")
    print(
        f"ttft_ms={ttft * 1000:.1f} deltas={n} chars={chars} span_ms={span * 1000:.1f} "
        f"decode_tok_per_s={rate:.2f}",
        flush=True,
    )
    print(f"timings: {json.dumps({'prompt_ms': ttft * 1000, 'predicted_n': n, 'predicted_per_second': rate})}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--model", default="LFM3-1.7B-FP8")
    ap.add_argument("--api", choices=["responses", "chat", "completions"], default="responses")
    ap.add_argument("--max-output", type=int, default=32)
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument(
        "--stream",
        action="store_true",
        help="chat/completions only: stream and time the first delta (TTFT) and the "
        "inter-delta rate. SGLang has no timings block like llama-server, so a "
        "stream is the only way to separate TTFT from decode there. Client-side, "
        "so it carries HTTP overhead that a server-side timing does not.",
    )
    args = ap.parse_args()

    base = f"http://127.0.0.1:{args.port}"
    # Ask the server what it calls itself rather than guessing the served name.
    try:
        with urllib.request.urlopen(f"{base}/v1/models", timeout=30) as r:
            served = [m["id"] for m in json.loads(r.read()).get("data", [])]
        if served:
            args.model = served[0]
        print(f"served model: {args.model}", flush=True)
    except Exception as e:  # noqa: BLE001 - non-fatal, fall back to the default
        print(f"could not list models ({e}); using {args.model}", flush=True)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        "/workspace/Models/llm/LiquidAI/LFM3-1.7B-FP8", trust_remote_code=True
    )
    prompt = build_prompt(tok, args.tokens)
    real = len(tok.encode(prompt, add_special_tokens=False))
    print(f"prompt tokens: {real} (~{len(prompt)} chars)", flush=True)

    if args.api == "responses":
        url = f"{base}/v1/responses"
        payload = {"model": args.model, "input": prompt, "max_output_tokens": args.max_output}
    elif args.api == "chat":
        url = f"{base}/v1/chat/completions"
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": args.max_output,
        }
    else:
        url = f"{base}/v1/completions"
        payload = {"model": args.model, "prompt": prompt, "max_tokens": args.max_output}

    t0 = time.time()
    if args.stream:
        if args.api != "chat":
            print("--stream is implemented for --api chat only", flush=True)
            return 2
        return stream_chat(url, payload, args.timeout)
    status, body = post(url, payload, args.timeout)
    dt = time.time() - t0
    print(f"HTTP {status} in {dt:.1f}s", flush=True)

    if status != 200:
        print(json.dumps(body)[:3000], flush=True)
        return 1

    usage = body.get("usage") or {}
    print("usage:", json.dumps(usage), flush=True)
    # llama-server reports its own split: prompt_ms is TTFT, predicted_per_second is
    # decode rate. Wall-clock alone cannot separate them, so print it when present.
    if body.get("timings"):
        print("timings:", json.dumps(body["timings"]), flush=True)
    out = body.get("output_text") or ""
    if not out:
        # Responses API shape: output[] -> message -> content[] -> output_text
        for item in body.get("output", []) or []:
            for part in item.get("content", []) or []:
                if part.get("type") == "output_text":
                    out += part.get("text", "")
    if not out:
        try:
            out = body["choices"][0]["message"].get("content") or body["choices"][0].get("text", "")
        except Exception:
            out = json.dumps(body)[:400]
    print("output:", out.strip()[:300].replace("\n", " "), flush=True)
    # An empty `output` at a 256K context is a length/context truncation, not a serving
    # failure: thinking is always on and the block is charged against the same budget.
    # llama.cpp reports it as `truncated` in the server log; the API exposes finish_reason.
    fr = None
    if isinstance(body.get("choices"), list) and body["choices"]:
        fr = body["choices"][0].get("finish_reason")
    if fr is None and isinstance(body.get("output"), list) and body["output"]:
        fr = body["output"][-1].get("finish_reason")
    if fr is not None:
        print("finish_reason:", fr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
