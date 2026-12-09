#!/usr/bin/env bash
# LFM3-1.7B GGUF on CUDA llama.cpp -- the ONLY local stack that serves the full
# 256K context on a 6 GB card.
#
# Why it works when sglang doesn't: GGUF/llama.cpp splits the cache per layer
# type, so the 5 sliding-window layers cost only their 256-token window and
# never grow with context. Weights stay small (Q4/Q6) and KV is quantized, so
# 256K fits.
#
# Verified on RTX 4050 Laptop (6 GB, sm_89):
#   Q8_0   + q8_0 KV, c=262144 -> 261,642-token prefill, HTTP 200, 205 s  (default)
#   Q4_K_M + q8_0 KV, c=262144 -> 261,642-token prefill, HTTP 200, 234 s
#   Q6_K   + q8_0 KV, c=262144 -> 261,642-token prefill, HTTP 200, 321 s
#
# API: OpenAI-compatible chat/completions + completions (NO /v1/responses).
# Thinking is ALWAYS ON (by request). Budget max_tokens generously: a small budget
# is spent inside the reasoning block and returns empty content.
set -euo pipefail

LF=/workspace/lfm3
MODEL=${MODEL:-/workspace/Models/llm/LiquidAI/LFM3-1.7B-GGUF/LFM3-1.7B-Q6_K.gguf}
CTX=${CTX:-262144}
KV=${KV:-q8_0}
NGL=${NGL:-99}
PORT=${PORT:-30001}
ALIAS=${ALIAS:-lfm3}

exec "$LF/llama.cpp/build/bin/llama-server" \
  -m "$MODEL" \
  --host 127.0.0.1 --port "$PORT" \
  -ngl "$NGL" -c "$CTX" \
  -ctk "$KV" -ctv "$KV" \
  -fa on --jinja -a "$ALIAS"
