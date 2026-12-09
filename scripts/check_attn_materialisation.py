"""Verify that attention does NOT materialise the L x L matrix, empirically.

The whole linear memory projection for seq 4096 rests on this. modelling_lfm3.py defaults
attention_interface to eager_attention_forward, which DOES materialise attn_weights
(16 heads x L^2 x 2 B = 512 MiB PER full-attention layer at L=4096, 6 such layers = 3 GB).
It only avoids that if config._attn_implementation resolves to "sdpa" and SDPA takes a
fused path.

So: load the model, report what implementation actually resolved, then measure peak memory
at two sequence lengths with a no-grad forward. Eager materialisation would show up as a
quadratic step (+32 MiB at 1024, +128 MiB at 2048 for the weights alone, times layers).
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PATH = ".artifacts/bf16"
tok = AutoTokenizer.from_pretrained(PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(PATH, torch_dtype=torch.bfloat16, trust_remote_code=True)
model = model.to("cuda").eval()

impl = getattr(model.config, "_attn_implementation", None)
print("RESOLVED _attn_implementation:", impl)
print("sdpa available:", torch.backends.cuda.flash_sdp_enabled(),
      "| efficient:", torch.backends.cuda.mem_efficient_sdp_enabled(),
      "| math fallback:", torch.backends.cuda.math_sdp_enabled())

full = sum(1 for t in (model.config.layer_types or []) if t == "full_attention")
print("full_attention layers:", full, "| heads:", model.config.num_attention_heads,
      "| head_dim:", model.config.head_dim)
print("if eager, weights at 4096 would be %.0f MiB across those layers" %
      (full * model.config.num_attention_heads * 4096 * 4096 * 2 / 2**20))

results = []
for seq in (1024, 2048):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    ids = torch.randint(0, 1000, (1, seq), device="cuda")
    with torch.no_grad():
        model(ids, use_cache=False)
    peak = torch.cuda.max_memory_allocated() / 2**20
    results.append((seq, peak))
    print("seq %5d  peak %.1f MiB" % (seq, peak), flush=True)

(s1, p1), (s2, p2) = results
delta = p2 - p1
print("DELTA 1024->2048: %.1f MiB" % delta)
print("quadratic weight term would add %.0f MiB; linear activation growth predicts ~%.0f MiB"
      % (full * model.config.num_attention_heads * (2048**2 - 1024**2) * 2 / 2**20, delta))
