#!/usr/bin/env bash
# LFM3-1.7B-FP8 on SGLang (PR #46858). Best local config for the RTX 4050 6 GB.
#
# Verified on RTX 4050 Laptop (6 GB, sm_89):
#   ctx 32768, mem_frac 0.72 -> KV pool 50,212, 32K prefill OK (18 s)
#   ctx 49152, mem_frac 0.74 -> KV pool 55,889, 49K prefill OK (28 s)
#   ctx 65536, mem_frac 0.76 -> pool 63,662: request rejected (pool < ctx)
#   ctx 65536, mem_frac 0.78 -> pool 79,856: CUDA OOM during prefill (321 MiB free)
# So ~49K is the practical ceiling here; the wall is activation headroom, not pool.
#
# Gives the OpenAI Responses API (/v1/responses) plus chat/completions.
set -euo pipefail

LF=/workspace/lfm3
MODEL=${MODEL:-/workspace/Models/llm/LiquidAI/LFM3-1.7B-FP8}
CTX=${CTX:-49152}
KV=${KV:-fp8_e4m3}
MEM_FRAC=${MEM_FRAC:-0.74}
CHUNK=${CHUNK:-4096}
PORT=${PORT:-30000}

exec "$LF/.venv/bin/python" -m sglang.launch_server \
  --model-path "$MODEL" \
  --host 127.0.0.1 --port "$PORT" \
  --context-length "$CTX" \
  --kv-cache-dtype "$KV" \
  --mem-fraction-static "$MEM_FRAC" \
  --chunked-prefill-size "$CHUNK" \
  --mamba-full-memory-ratio 0.1 \
  --max-running-requests 4 \
  --trust-remote-code \
  --reasoning-parser qwen3-thinking
