#!/usr/bin/env bash
# Local acceptance tests for prep stream B. Each item prints PASS or FAIL.
# Items that need a rented box are never faked: they print PENDING and exit 3.
#
#   deploy/acceptance.sh b1|b1-drift|b2-digest|b2-g0|b3-transfer|b3-reload|b4|b5|b6|all
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PY="${LFM3_PYTHON:-/workspace/lfm3/.venv/bin/python}"
TMP="${LFM3_ACC_TMP:-$(mktemp -d /tmp/lfm3-acc.XXXXXX)}"
# gates.sh discovers its interpreter, and this is the one that has torch.
export LFM3_PYTHON="$PY"
MODEL="${LFM3_BF16:-$ROOT/.artifacts/bf16}"
ADAPTER="${LFM3_ADAPTER:-$ROOT/.artifacts/a2-smoke/adapter.pt}"
mkdir -p "$TMP"

pass() { echo "PASS $1"; }
fail() { echo "FAIL $1"; exit 1; }

b1() {
  echo "== B1: lock verified against the reference venv =="
  "$PY" "$HERE/check_env.py" --lock "$HERE/requirements.lock" || fail "b1 env does not match the lock"
  pass "b1 deps-lock"
}

b1_drift() {
  echo "== B1 control: the checker must SEE a wrong pin =="
  if "$PY" "$HERE/check_env.py" --lock "$HERE/requirements.lock" --selftest-wrong >/dev/null 2>&1; then
    fail "b1-drift: checker accepted a deliberately wrong pin (it cannot detect drift)"
  fi
  pass "b1-drift detector fires on a wrong pin"
}

b2_digest() {
  echo "== B2: corrupt digest must abort the boot before anything trains =="
  local d="$TMP/b2-bad"; mkdir -p "$d/src"
  head -c 64 /dev/urandom > "$d/src/model.safetensors"
  local bytes; bytes=$(stat -c %s "$d/src/model.safetensors")
  python3 - "$HERE/weights.json" "$d/weights.json" "$bytes" "$d/src/model.safetensors" <<'PY'
import json, sys
man = json.load(open(sys.argv[1]))
out, bytes_, path = sys.argv[2], int(sys.argv[3]), sys.argv[4]
man["source_fp8"].update({"path": path, "bytes": bytes_,
                          "sha256": "0" * 64})  # deliberately wrong digest
man["local_bf16"].update({"path": path, "bytes": bytes_, "sha256": "0" * 64})
json.dump(man, open(out, "w"), indent=2)
PY
  set +e
  LFM3_DEPS_CHECK=0 LFM3_RUN_DIR="$d/run" LFM3_WEIGHTS_JSON="$d/weights.json" \
    LFM3_SOURCE="$d/src" LFM3_BF16="$d/src" \
    timeout 120 "$HERE/onstart.sh" --source local --skip-g0 > "$d/onstart.out" 2>&1
  local rc=$?
  set -e
  [[ "$rc" -ne 0 ]] || fail "b2-digest: onstart exited 0 on a wrong digest"
  grep -q 'ABORT at step' "$d/onstart.out" || fail "b2-digest: no abort recorded in the log"
  python3 - "$d/run/onstart-status.json" <<'PY' || exit 1
import json, sys
s = json.load(open(sys.argv[1]))
assert s["ok"] is False, s
assert [st["step"] for st in s["steps"]][-1] in ("verify_fp8", "dequant"), s["steps"]
PY
  echo "  onstart rc=$rc; last step: $(grep -o 'ABORT at step.*' "$d/onstart.out" | head -1)"
  pass "b2-digest abort path (rc=$rc)"
}

b2_g0() {
  echo "== B2 control: a non-zero G0 metric must abort even though g0_parity.py exits 0 =="
  local d="$TMP/b2-g0"; mkdir -p "$d/src"
  head -c 128 /dev/urandom > "$d/src/model.safetensors"
  local bytes sha; bytes=$(stat -c %s "$d/src/model.safetensors"); sha=$(sha256sum "$d/src/model.safetensors" | awk '{print $1}')
  python3 - "$HERE/weights.json" "$d/weights.json" "$bytes" "$sha" "$d/src/model.safetensors" <<'PY'
import json, sys
man = json.load(open(sys.argv[1])); out, bytes_, sha_, path = sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
man["source_fp8"].update({"path": path, "bytes": bytes_, "sha256": sha_})
man["local_bf16"].update({"path": path, "bytes": bytes_, "sha256": sha_})
json.dump(man, open(out, "w"), indent=2)
PY
  cat > "$d/bad-g0.sh" <<'PY'
#!/usr/bin/env bash
cat > "$LFM3_RUN_DIR/g0.json" <<'JSON'
{"G0_T1_parity": {"top1_agreement": 1.0, "max_abs_dlogit": 0.12, "kl_stock_loop_mean": 0.0},
 "control_repeat_same_path_prompt0": {"max_abs_dlogit": 0.0},
 "control_sensitivity_alpha0.5": {"max_abs_dlogit": 0.3}}
JSON
exit 0
PY
  chmod +x "$d/bad-g0.sh"
  set +e
  LFM3_DEPS_CHECK=0 LFM3_RUN_DIR="$d/run" LFM3_WEIGHTS_JSON="$d/weights.json" \
    LFM3_SOURCE="$d/src" LFM3_BF16="$d/src" LFM3_G0_CMD="$d/bad-g0.sh" \
    timeout 120 "$HERE/onstart.sh" --source local > "$d/onstart.out" 2>&1
  local rc=$?
  set -e
  [[ "$rc" -ne 0 ]] || fail "b2-g0: onstart exited 0 on a failing G0 metric"
  grep -q 'max_abs_dlogit=0.12' "$d/run/g0.json.summary.json" || fail "b2-g0: failing metric not named in the summary"
  echo "  onstart rc=$rc; $(grep -o 'ABORT at step.*' "$d/onstart.out" | head -1)"
  pass "b2-g0 abort path (rc=$rc)"
}

b2_xet() {
  echo "== B2 requirement: a pull that moves no bytes is a stall, not a result =="
  local d="$TMP/b2-xet"; rm -rf "$d"; mkdir -p "$d/watch"
  # (a) instrument: a child that stays alive and silent must be killed as STALLED.
  set +e
  python3 "$HERE/pull_watchdog.py" --watch "$d/watch" --stall-seconds 2 --poll 1 \
    --label fake-stall -- bash -c 'sleep 30' > "$d/stall.out" 2>&1
  local rc=$?
  set -e
  [[ "$rc" -eq 90 ]] || fail "b2-xet: watchdog returned $rc on a silent child, want 90"
  grep -q '"stalled": true' "$d/stall.out" || fail "b2-xet: stall not named in the output"
  echo "  simulated stall: rc=90 $(grep -o '"why": "[^"]*"' "$d/stall.out" | head -1)"
  # (b) real: with XET disabled, a tiny HF fetch must move bytes inside the window.
  set +e
  HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 \
  HF_HUB_CACHE="$d/cache" python3 "$HERE/pull_watchdog.py" --watch "$d/cache" \
    --stall-seconds 60 --poll 2 --label hf-real -- \
    "$PY" -c 'from huggingface_hub import hf_hub_download; print(hf_hub_download("hf-internal-testing/tiny-random-gpt2", "config.json"))' \
    > "$d/real.out" 2>&1
  rc=$?
  set -e
  tail -5 "$d/real.out"
  [[ "$rc" -eq 0 ]] || fail "b2-xet: real fetch failed rc=$rc (network or HF unavailable — environment, not the watchdog)"
  python3 - "$d/real.out" <<'PY' || exit 1
import json, sys, re
txt = open(sys.argv[1]).read()
m = [l for l in txt.splitlines() if l.startswith("{") and '"bytes_moved"' in l]
assert m, txt
rec = json.loads(m[-1])
assert rec["bytes_moved"] > 0, rec
assert rec["seconds"] <= 60, rec
print(f"  real fetch: {rec['bytes_moved']} bytes in {rec['seconds']}s (XET disabled)")
PY
  pass "b2-xet (silent stall killed; real fetch moved bytes)"
}

b3_transfer() {
  echo "== B3: resumable pull + two-sided sha256, no box =="
  local d="$TMP/b3"; rm -rf "$d"; mkdir -p "$d/src"
  cp "$ADAPTER" "$d/src/adapter.pt"
  head -c 4096 /dev/urandom > "$d/src/events.jsonl"
  printf '{"ts":"2026-12-07T00:00:00Z","step":10}' > "$d/src/heartbeat.json"
  # real form: local:<dir>
  "$HERE/pull-back.sh" "local:$d/src" run-1 --dest "$d/dest" > "$d/pull1.out" 2>&1 \
    || fail "b3-transfer: first pull failed: $(tail -3 "$d/pull1.out")"
  # resumability control: truncate the destination copy, pull again, digest must be restored
  head -c 200000 "$d/src/adapter.pt" > "$d/dest/adapter.pt"
  "$HERE/pull-back.sh" "local:$d/src" run-1 --dest "$d/dest" > "$d/pull2.out" 2>&1 \
    || fail "b3-transfer: resume pull failed: $(tail -3 "$d/pull2.out")"
  [[ "$(sha256sum "$d/src/adapter.pt" | awk '{print $1}')" == "$(sha256sum "$d/dest/adapter.pt" | awk '{print $1}')" ]] \
    || fail "b3-transfer: resumed adapter digest differs"
  grep -q 'pull-back: ok adapter.pt' "$d/pull2.out" || fail "b3-transfer: no per-file verification line"
  pass "b3-transfer (resume + two-sided digest)"
}

b3_reload() {
  echo "== B3 reload control: pulled adapter reproduces its own logits =="
  local d="$TMP/b3r"; rm -rf "$d"; mkdir -p "$d/src"
  cp "$ADAPTER" "$d/src/adapter.pt"
  command -v rsync >/dev/null || fail "b3-reload: rsync missing"
  head -c 4096 /dev/urandom > "$d/src/events.jsonl"
  printf '{"ts":"2026-12-07T00:00:00Z","step":10}\n' > "$d/src/heartbeat.json"
  "$HERE/pull-back.sh" "local:$d/src" run-r --dest "$d/dest" > "$d/pull.out" 2>&1 \
    || fail "b3-reload: pull failed: $(tail -3 "$d/pull.out")"
  "$PY" "$ROOT/scripts/verify_adapter_reload.py" --adapter "$ADAPTER" --model "$MODEL" \
    --emit-ref "$d/ref.json" > "$d/emit.out" 2>&1 || fail "b3-reload: emit-ref failed: $(tail -3 "$d/emit.out")"
  "$PY" "$ROOT/scripts/verify_adapter_reload.py" --adapter "$d/dest/adapter.pt" --model "$MODEL" \
    --ref "$d/ref.json" --expect > "$d/verify.out" 2>&1 || fail "b3-reload: digest mismatch: $(tail -5 "$d/verify.out")"
  grep -q '"digest_match": true' "$d/verify.out" || fail "b3-reload: digest_match not true"
  pass "b3-reload (exact logits reproduced)"
}

b4() {
  echo "== B4: alive / slow / wedged from files only =="
  local d="$TMP/b4"; rm -rf "$d"; mkdir -p "$d/alive" "$d/slow" "$d/wedged"
  local now=1700000000
  python3 - "$d" "$now" <<'PY'
import json, os, sys
base, now = sys.argv[1], float(sys.argv[2])
def mk(name, hb_age, step, tok_s, loss):
    d = os.path.join(base, name)
    with open(os.path.join(d, "heartbeat.json"), "w") as f:
        json.dump({"ts": "2026-12-06T20:00:00Z", "epoch": now - hb_age, "step": step,
                   "tokens": step * 384, "tok_s": tok_s, "loss": loss, "pid": 1, "host": "h",
                   "uptime_s": step}, f)
    with open(os.path.join(d, "events.jsonl"), "w") as f:
        for i in range(20):
            f.write(json.dumps({"ts": "2026-12-06T20:00:00Z", "step": i, "loss": loss + 0.01 * (20 - i),
                                "lr": 1e-4, "tok_s": tok_s, "vram_peak_mib": 5066,
                                "grad_norm": 0.9, "event": "step"}) + "\n")
mk("alive", 5, 400, 2100, 1.2)
mk("slow", 150, 402, 700, 1.2)
mk("wedged", 900, 402, 0, 1.2)
PY
  local a s w
  a=$("$PY" "$HERE/watch.py" "$d/alive" --now "$now" --expected-tok-s 2163 --json | python3 -c 'import json,sys;print(json.load(sys.stdin)["state"])')
  s=$("$PY" "$HERE/watch.py" "$d/slow" --now "$now" --expected-tok-s 2163 --json | python3 -c 'import json,sys;print(json.load(sys.stdin)["state"])')
  w=$("$PY" "$HERE/watch.py" "$d/wedged" --now "$now" --expected-tok-s 2163 --json | python3 -c 'import json,sys;print(json.load(sys.stdin)["state"])')
  echo "  alive=$a slow=$s wedged=$w"
  [[ "$a" == alive && "$s" == slow && "$w" == wedged ]] || fail "b4: classifier returned $a/$s/$w"
  "$HERE/watch.py" "$d/wedged" --now "$now" --expected-tok-s 2163 >/dev/null 2>&1
  [[ $? -eq 20 ]] || fail "b4: wedged exit code is not 20"
  "$PY" -c 'import json,sys; d=json.load(open("'"$HERE"'/events.schema.json")); assert set(d["required"])=={"ts","step","loss","lr","tok_s","vram_peak_mib","grad_norm","event"}' \
    || fail "b4: schema required keys drifted from the brief"
  pass "b4 watch.py classification + schema"
}

b5() {
  echo "== B5: chain stops at gate 2 with a broken input =="
  local d="$TMP/b5"; rm -rf "$d"
  set +e
  "$HERE/gates.sh" --run-dir "$d" --smoke --g0-perturb 1.01 > "$d.out" 2>&1
  local rc=$?
  set -e
  [[ "$rc" -ne 0 ]] || fail "b5: chain exited 0 with a perturbed G0"
  local gates_run
  gates_run=$(python3 - "$d/gates.jsonl" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
print(",".join(str(r.get("gate", "aborted")) for r in rows))
PY
)
  echo "  chain rc=$rc gates recorded: $gates_run"
  grep -q 'STOP at gate 2' "$d.out" || fail "b5: no stop at gate 2 in the log"
  # The gate that stops the chain must be the PERTURBED PARITY GATE, not a broken
  # instrument: a missing torch also produces "stopped at gate 2", and the first run
  # of this test passed on exactly that (measured 2026-12-06). Require the parity
  # numbers in the gate-2 log and forbid an import failure.
  grep -q 'max_abs_dlogit' "$d/gate-2.log" || fail "b5: gate 2 did not produce parity numbers: $(tail -3 "$d/gate-2.log")"
  if grep -qE 'ModuleNotFoundError|No module named' "$d/gate-2.log"; then
    fail "b5: gate 2 failed because the interpreter lacked a dependency, not because of the broken input"
  fi
  grep -q 'fails' "$d/gate-2.log" || fail "b5: gate 2 log has no fails block"
  [[ "$gates_run" == "1,2,aborted" ]] || fail "b5: expected gates 1,2 then abort, got $gates_run"
  pass "b5 fail-fast (stopped at gate 2, gates 3-6 never ran)"
}

b7() {
  echo "== B7: smoke_box measures a cell that fits (seq 384 on this card) =="
  local d="$TMP/b7"; rm -rf "$d"; mkdir -p "$d"
  "$HERE/smoke_box.sh" --seq 384 --accum 2 --out "$d/smoke384.json" \
    --dph-total 0.373 --plan-tokens 20000000 --json-only > "$d/run.out" 2>&1 \
    || fail "b7: seq 384 did not fit: $(tail -5 "$d/run.out")"
  python3 - "$d/smoke384.json" <<'PY' || exit 1
import json, sys
d = json.load(open(sys.argv[1]))
assert d["model"]["loads"] == 1, d["model"]
assert d["config"]["accum"] == 2, d["config"]
row = [r for r in d["rows"] if r["seq"] == 384][0]
for k in ("seq", "vram_peak_mib", "vram_free_after_load_mib", "step_s", "tok_s"):
    assert row.get(k) is not None, (k, row)
assert row["fits"] is True
assert row["tok_s"] > 0 and row["step_s"] > 0
assert row["tokens_per_step"] == 384 * 2, row
p = d["projection"][0]
# the projection states its own basis (steady_tok_s by default); recompute from THAT,
# not from whichever rate the test assumed
rate = row[p["basis"]]
hours = d["plan"]["tokens_per_arm"] / rate / 3600
assert abs(p["arm_hours"] - round(hours, 4)) < 1e-3, (p["arm_hours"], hours)
assert abs(p["arm_cost_usd"] - round(hours * d["dph_total"], 4)) < 1e-3
assert d["dph_total"] == 0.373
assert "4090" not in d["card"]["name"], d["card"]
assert "this host only" in d["scope"], d["scope"]
print("  seq384 fits: peak", row["vram_peak_mib"], "MiB, first step", row["step_s"], "s,",
      row["tok_s"], "tok/s; steady", row["steady_step_s"], "s,", row["steady_tok_s"], "tok/s;",
      "projection", p["arm_cost_usd"], "USD/arm at", d["dph_total"], "USD/h")
PY
  pass "b7 smoke_box fitted-cell JSON shape + projection"
}

b7_oom() {
  echo "== B7 control: cells that do not fit must say so, with the OOM and no number =="
  local d="$TMP/b7oom"; rm -rf "$d"; mkdir -p "$d"
  set +e
  "$HERE/smoke_box.sh" --seq 2048,4096 --accum 2 --out "$d/smoke-oom.json" \
    --dph-total 0.373 --json-only > "$d/run.out" 2>&1
  local rc=$?
  set -e
  [[ "$rc" -eq 3 ]] || fail "b7-oom: expected exit 3 (no measured cell), got $rc: $(tail -5 "$d/run.out")"
  python3 - "$d/smoke-oom.json" <<'PY' || exit 1
import json, sys
d = json.load(open(sys.argv[1]))
assert len(d["rows"]) == 2, d["rows"]
assert d["projection"] is None, d["projection"]
assert "no_projection_reason" in d, d
for r in d["rows"]:
    assert r["fits"] is False, r
    assert r["error"] and "out of memory" in r["error"].lower(), r
    for k in ("step_s", "tok_s", "vram_peak_mib"):
        assert r[k] is None, (k, r[k])
assert d["model"]["loads"] == 1, d["model"]
print("  " + d["no_projection_reason"])
for r in d["rows"]:
    print("  seq", r["seq"], "fits=False live_at_failure=",
          r["vram_live_at_failure_mib"], "MiB error=", r["error"][:60])
PY
  pass "b7-oom unmeasured cells refused (fits:false, no projection)"
}

b6() {
  echo "== B6: key-only SSH, local non-interactivity proof =="
  "$HERE/ssh-check.sh" --local-proof || fail "b6: local proof failed"
  "$HERE/ssh-check.sh" --show-key > "$TMP/b6.key" 2>"$TMP/b6.err" || fail "b6: no public key"
  grep -q '^ssh-' "$TMP/b6.key" || fail "b6: --show-key did not print an ssh public key"
  pass "b6 ssh non-interactivity (box run PENDING)"
}

case "${1:-all}" in
  b1) b1 ;;
  b1-drift) b1_drift ;;
  b2-digest) b2_digest ;;
  b2-g0) b2_g0 ;;
  b2-xet) b2_xet ;;
  b3-transfer) b3_transfer ;;
  b3-reload) b3_reload ;;
  b4) b4 ;;
  b5) b5 ;;
  b6) b6 ;;
  b7) b7 ;;
  b7-oom) b7_oom ;;
  all)
    b1; b1_drift; b2_digest; b2_g0; b2_xet; b3_transfer; b4; b6
    echo "GPU items run separately: b3-reload, b5, b7, b7-oom"
    ;;
  *) echo "unknown item $1" >&2; exit 64 ;;
esac
