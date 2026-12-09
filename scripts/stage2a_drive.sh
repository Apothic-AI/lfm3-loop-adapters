#!/usr/bin/env bash
# Stage 2a driver: ONE CELL PER PROCESS.
#
# A single-process sweep produced OOMs in 5 of 8 cells, including 384/acc2 (which
# needs no more memory than 384/acc1) and one cell that failed to allocate 24 MiB
# with 25 MiB free. That is allocator/reserved state carried between cells, not a
# capacity limit: PyTorch's caching allocator holds blocks, and repeated OOM
# attempts fragment what is left. A capacity number measured that way describes the
# harness, not the hardware. So each cell gets a fresh CUDA context, and the
# checkpointing rescue is also its own process.
#
# Usage: scripts/stage2a_drive.sh <outdir>
set -u
OUT="${1:-.artifacts/stage2a}"
PY=/workspace/lfm3/.venv/bin/python
cd "$(dirname "$0")/.." || exit 1
mkdir -p "$OUT"
rm -f "$OUT"/cell-*.json

for seq in 384 512 768; do
  for acc in 1 2; do
    cell="$OUT/cell-seq${seq}-acc${acc}-off.json"
    echo "=== seq${seq} acc${acc} ckpt off ==="
    "$PY" scripts/stage2a_config.py --single-seq "$seq" --single-acc "$acc" --single-ckpt off --cell-out "$cell" >/dev/null 2>&1
    oom=$("$PY" -c "import json,sys;print('true' if json.load(open(sys.argv[1]))['cells'][0]['oom'] else 'false')" "$cell" 2>/dev/null || echo unknown)
    echo "    oom=$oom"
    if [ "$oom" = "true" ] && [ "$seq" = "768" ]; then
      cellck="$OUT/cell-seq${seq}-acc${acc}-ckptON.json"
      echo "    -> 768 OOM'd, running the checkpointing rescue as its own process"
      "$PY" scripts/stage2a_config.py --single-seq "$seq" --single-acc "$acc" --single-ckpt on --cell-out "$cellck" >/dev/null 2>&1
      oom2=$("$PY" -c "import json,sys;print('true' if json.load(open(sys.argv[1]))['cells'][0]['oom'] else 'false')" "$cellck" 2>/dev/null || echo unknown)
      echo "    ckpt-on oom=$oom2"
    fi
  done
done

"$PY" scripts/stage2a_merge.py --dir "$OUT" --out "$OUT/config.json"
echo "STAGE2A_RC=$?"
touch "$OUT/DONE"
