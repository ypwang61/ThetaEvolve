#!/usr/bin/env bash
# Usage: bash run_baseline_suite.sh [absolute_output_directory]
# Starts the baseline vLLM server, runs the measured seeds, then one diagnostic
# kernel-profile run against a profiler-enabled server (excluded from timing).
# Environment: HPML_BUDGET (seconds per seed, default 900), HPML_SEEDS ("42 43 44"),
# HPML_MODEL, HPML_REVISION, HPML_SKIP_PROFILE=1 to skip the diagnostic run (debugging
# only: every reported suite needs its kernel trace), HPML_PROFILE_ONLY=1 with an
# existing suite directory to add the kernel trace to it without re-running the seeds,
# HPML_TARGET_F1 (search F1 whose first crossing is reported as time to target),
# HPML_HELDOUT_DATA (labeled held-out archive; each seed's best detector is scored on it
# after that seed's run ends), HPML_SKIP_HELDOUT=1 to run without held-out scoring.
# Batching: HPML_WORKERS (loop workers = requests in flight, default 1) and
# HPML_MAX_NUM_SEQS (server batch limit, default 1; set it above the worker count).
# The diagnostic profile uses the same workers and server limit. With one worker it
# records the start of one request; with several it waits until all of them are
# decoding together, so the trace shows the full batch.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
source "$ROOT/.venv-vllm/bin/activate"
BUDGET="${HPML_BUDGET:-900}"
SEEDS="${HPML_SEEDS:-42 43 44}"
export HPML_MODEL="${HPML_MODEL:-Qwen/Qwen2.5-Coder-7B-Instruct}"
REVISION="${HPML_REVISION:-c03e6d358207e414f1eca0bb1891e29f1db0e242}"
PORT=8000
export HPML_WORKERS="${HPML_WORKERS:-1}"
export HPML_MAX_NUM_SEQS="${HPML_MAX_NUM_SEQS:-1}"
export HPML_HELDOUT_DATA="${HPML_HELDOUT_DATA:-$ROOT/../time_series_data/kpi_heldout.npz}"
if [[ "${HPML_SKIP_HELDOUT:-0}" != "1" && ! -f "$HPML_HELDOUT_DATA" ]]; then
    # Checked before anything starts, so a suite cannot finish without its held-out scores by accident.
    echo "Held-out archive not found: $HPML_HELDOUT_DATA (set HPML_HELDOUT_DATA, or HPML_SKIP_HELDOUT=1)" >&2; exit 2
fi
SUITE="$ROOT/openevolve_adapted/outputs/baseline_suite_$(date -u +%Y%m%dT%H%M%SZ)"
if [[ $# -gt 0 ]]; then SUITE="$(realpath -m "$1")"; fi
PROFILE_ONLY="${HPML_PROFILE_ONLY:-0}"
if [[ "$PROFILE_ONLY" == "1" ]]; then
    if [[ $# -eq 0 || ! -f "$SUITE/baseline_summary.json" ]]; then echo "HPML_PROFILE_ONLY=1 needs a finished suite directory" >&2; exit 2; fi
    if [[ -e "$SUITE/diagnostic_profile" ]]; then echo "Refusing to overwrite $SUITE/diagnostic_profile" >&2; exit 2; fi
    # The suite's own copy of this script is the one its timed runs used; keep it.
    mkdir "$SUITE/diagnostic_profile"
    cp "$SCRIPT_DIR/run_baseline_suite.sh" "$SUITE/diagnostic_profile/"
else
    mkdir "$SUITE"
    cp "$SCRIPT_DIR/BASELINE_PROTOCOL.md" "$SCRIPT_DIR/run_baseline_suite.sh" "$SUITE/"
fi
printf 'running\n' > "$SUITE/status.txt"
SERVER_PID=""

stop_server() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill -TERM -- "-$SERVER_PID" 2>/dev/null || true
        for _ in $(seq 60); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
        kill -KILL -- "-$SERVER_PID" 2>/dev/null || true
    fi
    SERVER_PID=""
}
trap stop_server EXIT

# start_server <name> [extra serve.py arguments]; records startup seconds.
start_server() {
    local name="$1"; shift
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then
        echo "Port $PORT already has a server; stop it first." >&2; exit 2
    fi
    local began; began="$(date +%s.%N)"
    setsid python "$SCRIPT_DIR/serve.py" --model "$HPML_MODEL" --revision "$REVISION" --gpu 0 --port "$PORT" \
        --max-num-seqs "$HPML_MAX_NUM_SEQS" --launch-record "$SUITE/$name.launch.json" "$@" > "$SUITE/$name.log" 2>&1 &
    SERVER_PID=$!
    until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "Server exited during startup; see $SUITE/$name.log" >&2; tail -n 30 "$SUITE/$name.log" >&2; exit 1
        fi
        sleep 1
    done
    python - "$began" "$SUITE/$name.startup.json" <<'PY'
import json, sys, time
from pathlib import Path
json.dump({'startup_seconds': time.time() - float(sys.argv[1]),
           'note': 'Includes model download when the Hugging Face cache was cold.'},
          open(sys.argv[2], 'w'), indent=2)
PY
    printf '%s Server %s ready\n' "$(date -u +%FT%TZ)" "$name"
}

if [[ "$PROFILE_ONLY" != "1" ]]; then
start_server server
# Weight size as loaded by vLLM, for the hardware-limit summary.
export HPML_WEIGHTS_GIB="$(grep -oP 'Model loading took \K[0-9.]+(?= GiB)' "$SUITE/server.log" | head -n 1)"
for SEED in $SEEDS; do
    printf '%s Starting seed %s\n' "$(date -u +%FT%TZ)" "$SEED"
    if ! bash "$SCRIPT_DIR/run_baseline.sh" "$SUITE/server.launch.json" "$SEED" "$BUDGET" "$SUITE/seed_$SEED" > "$SUITE/seed_$SEED.launcher.log" 2>&1; then
        printf 'failed seed %s\n' "$SEED" > "$SUITE/status.txt"
        tail -n 20 "$SUITE/seed_$SEED.launcher.log"
        exit 1
    fi
    printf '%s Finished seed %s\n' "$(date -u +%FT%TZ)" "$SEED"
done
curl -sf "http://127.0.0.1:$PORT/metrics" > "$SUITE/server_metrics_final.txt" || true
stop_server

HPML_TARGET_F1="${HPML_TARGET_F1:-}" python "$SCRIPT_DIR/suite_summary.py" "$SUITE" "$BUDGET" $SEEDS
fi

if [[ "${HPML_SKIP_PROFILE:-0}" != "1" ]]; then
    # Diagnostic only: CUDA kernel trace of one request's start, or of the full batch decoding.
    printf '%s Starting diagnostic kernel profile\n' "$(date -u +%FT%TZ)"
    start_server profile_server --profile-dir "$SUITE/diagnostic_profile/gpu_kernel_trace"
    cd "$ROOT/openevolve_adapted"
    python -u examples/anomaly_detection/single_gpu/run.py --mode profile --model "$HPML_MODEL" \
        --seed "${SEEDS%% *}" --workers "$HPML_WORKERS" --iterations "$(( HPML_WORKERS > 3 ? HPML_WORKERS : 3 ))" --budget-seconds 600 --target-f1 1.0 \
        --output "$SUITE/diagnostic_profile/evolution" > "$SUITE/diagnostic_profile/run.log" 2>&1 \
        || printf 'Diagnostic profile failed; see %s\n' "$SUITE/diagnostic_profile/run.log"
    python examples/anomaly_detection/single_gpu/analyze_kernel_trace.py "$SUITE/diagnostic_profile/gpu_kernel_trace" \
        --profile-status "$SUITE/diagnostic_profile/evolution/traces/gpu_profile_status.json" \
        --output "$SUITE/diagnostic_profile/kernel_summary.json" > /dev/null \
        || printf 'Kernel trace analysis failed\n'
    stop_server
fi
printf 'complete\n' > "$SUITE/status.txt"
# One file to download and pass around: summaries, traces, logs and best programs.
# Checkpoints and per-process raw trace fragments are left out to keep it small.
(cd "$(dirname "$SUITE")" && python - "$(basename "$SUITE")" <<'PY'
import sys, zipfile
from pathlib import Path
suite = Path(sys.argv[1])
skip = ('checkpoints', '__pycache__', 'visualizations')
with zipfile.ZipFile(f'{suite}.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(suite.rglob('*')):
        if path.is_file() and not any(part in skip for part in path.parts) and not path.name.endswith('.jsonl'):
            archive.write(path)
print(f'Shareable archive: {Path.cwd() / (str(suite) + ".zip")}')
PY
)
printf 'Suite results: %s\n' "$SUITE"
