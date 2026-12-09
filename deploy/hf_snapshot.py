"""Pull and resolve the FP8 checkpoint — with ONE definition of the file patterns.

Why this module exists
----------------------
The pull is deliberately PARTIAL: `allow_patterns` selects the files onstart needs, not the
whole repo. `snapshot_download(..., local_files_only=True)` with no patterns then asks
huggingface_hub to satisfy the FULL repo from that partial cache, and it refuses:

    IncompleteSnapshotError: The cached snapshot ... is incomplete: 9 file(s) are missing

That is what aborted the 11:39Z chain: the pull succeeded, the resolver raised, `FP8_DIR`
captured empty stdout, and onstart correctly refused to verify a model it had not produced.
The failure was NOT in the pull, NOT in install, and NOT in the weights.

The fix is structural rather than a second copy of the pattern list: both directions call
`patterns(rec)`, so the two cannot drift apart. A resolve that took a different list would
reproduce the same defect the moment either side changed.
"""
from __future__ import annotations

import json
import sys

from huggingface_hub import snapshot_download

# Everything onstart needs to verify the FP8 digest, dequantise to bf16, and load the model.
# `*.py` carries configuration_lfm3.py and modeling_lfm3.py, which the loader imports by
# `trust_remote_code`; `tokenizer*` carries both tokenizer files. Measured against the repo:
# all eight COPY_SUFFIXES files used by the dequant step are matched by this list.
PATTERNS_EXTRA = [
    "config.json",
    "*.py",
    "tokenizer*",
    "chat_template.jinja",
    "generation_config.json",
    "special_tokens_map.json",
    "LICENSE",
    "*.index.json",
]


def _record(weights_json: str) -> dict:
    with open(weights_json) as f:
        return json.load(f)["source_fp8"]


def patterns(rec: dict) -> list[str]:
    """The one definition. Used by BOTH pull and resolve."""
    return [rec["file"]] + PATTERNS_EXTRA


def pull(weights_json: str) -> str:
    rec = _record(weights_json)
    return snapshot_download(
        repo_id=rec["repo"], revision=rec["revision"], allow_patterns=patterns(rec)
    )


def resolve(weights_json: str) -> str:
    """The snapshot dir the pull just filled — no second download, same patterns."""
    rec = _record(weights_json)
    return snapshot_download(
        repo_id=rec["repo"],
        revision=rec["revision"],
        allow_patterns=patterns(rec),
        local_files_only=True,
    )


def main(argv: list[str]) -> int:
    if len(argv) != 3 or argv[1] not in ("pull", "resolve"):
        print("usage: hf_snapshot.py {pull|resolve} <weights.json>", file=sys.stderr)
        return 64
    action, weights_json = argv[1], argv[2]
    path = pull(weights_json) if action == "pull" else resolve(weights_json)
    # The caller checks this too; printing a path that lacks the file would just move the
    # failure one step later with a worse message.
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
