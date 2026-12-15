#!/usr/bin/env bash
# Usage: bash run_baseline.sh <server_launch.json> [seed] [seconds] [output_directory]
# The server (see run_baseline_suite.sh) must already be up.
# After the run has ended, its best detector is scored once on the held-out set
# (HPML_HELDOUT_DATA, default <repository>/../time_series_data/kpi_heldout.npz).
# The search never sees that file or its score. HPML_SKIP_HELDOUT=1 skips the step.
# Batching: HPML_WORKERS (loop workers = requests in flight, baseline 1) and
# HPML_MAX_NUM_SEQS (the limit the server must have been started with, baseline 1).
# HPML_EXPERIMENT names the configuration in summary.json.
set -euo pipefail
SCRIPT_PATH="$(realpath "$0")"
PROJECT_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
if [[ -z "${HPML_PYTHON:-}" ]]; then
    source "$PROJECT_ROOT/.venv-vllm/bin/activate"
fi
PYTHON="${HPML_PYTHON:-python}"
cd "$PROJECT_ROOT/openevolve_adapted"
MODEL="${HPML_MODEL:-Qwen/Qwen2.5-Coder-7B-Instruct}"
LAUNCH_RECORD="$(realpath "$1")"
SEED="${2:-42}"
BUDGET="${3:-900}"
WORKERS="${HPML_WORKERS:-1}"
MAX_NUM_SEQS="${HPML_MAX_NUM_SEQS:-1}"
EXPERIMENT="${HPML_EXPERIMENT:-single_gpu_7b_baseline}"
OUTPUT="$PWD/outputs/baseline_$(date -u +%Y%m%dT%H%M%SZ)_seed$SEED"
if [[ $# -ge 4 ]]; then OUTPUT="$(realpath -m "$4")"; fi
if [[ -e "$OUTPUT/evolution" ]]; then echo "Refusing to overwrite $OUTPUT/evolution" >&2; exit 2; fi
HELDOUT="${HPML_HELDOUT_DATA:-$PROJECT_ROOT/../time_series_data/kpi_heldout.npz}"
if [[ "${HPML_SKIP_HELDOUT:-0}" != "1" && ! -f "$HELDOUT" ]]; then
    echo "Held-out archive not found: $HELDOUT (set HPML_HELDOUT_DATA, or HPML_SKIP_HELDOUT=1 to run without it)" >&2; exit 2
fi
mkdir -p "$OUTPUT"
cp "$SCRIPT_PATH" "$OUTPUT/run_baseline.sh"
git rev-parse HEAD > "$OUTPUT/git_commit.txt"
git branch --show-current > "$OUTPUT/git_branch.txt"
git diff --binary HEAD > "$OUTPUT/code_changes.patch"
cp "$LAUNCH_RECORD" "$OUTPUT/server_launch.json"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$OUTPUT/gpu.csv"
"$PYTHON" - "$OUTPUT" "$MODEL" "$MAX_NUM_SEQS" <<'PY'
import importlib.metadata as m, json, os, sys
from pathlib import Path
p=Path(sys.argv[1]); model=sys.argv[2]; max_num_seqs=sys.argv[3]
versions={name:m.version(name) for name in ('vllm','torch','transformers','openai','numpy','scipy','PyYAML')}
(p/'software_versions.json').write_text(json.dumps(versions,indent=2))
mem=dict(line.split(':',1) for line in open('/proc/meminfo'))
(p/'host.json').write_text(json.dumps({'cpu_count':os.cpu_count(),'mem_total':mem['MemTotal'].strip()},indent=2))
launch=json.loads((p/'server_launch.json').read_text())
cmd=launch['command']
# Baseline definition: one sequence (unless batching was asked for), no prefix cache, eager, no kernel profiler.
assert cmd[cmd.index('--model')+1]==model
assert cmd[cmd.index('--max-num-seqs')+1]==max_num_seqs
assert '--no-enable-prefix-caching' in cmd and '--enforce-eager' in cmd
assert not launch['profiler_enabled'] and 'VLLM_TORCH_PROFILER_DIR' not in launch['environment']
import yaml
config=yaml.safe_load(Path('examples/anomaly_detection/configs/config_anomaly_detection_vllm.yaml').read_text())
assert config['prompt']['use_system_message_sampling'] is True
PY
RC=0
STOP_RULE=(--target-f1 1.0)
if [[ "${HPML_FIXED_BUDGET:-0}" == "1" ]]; then STOP_RULE=(--fixed-budget); fi
"$PYTHON" -u examples/anomaly_detection/single_gpu/run.py --mode benchmark --model "$MODEL" --seed "$SEED" --workers "$WORKERS" "${STOP_RULE[@]}" --budget-seconds "$BUDGET" --api-base "http://127.0.0.1:${HPML_PORT:-8000}/v1" --gpu "${HPML_GPU:-0}" ${HPML_WEIGHTS_GIB:+--weights-gib "$HPML_WEIGHTS_GIB"} --output "$OUTPUT/evolution" > "$OUTPUT/evolution.log" 2>&1 || RC=$?
printf '%s\n' "$RC" > "$OUTPUT/exit_code.txt"
# Held-out guardrail: after the run, outside its budget, in a separate process with a time limit.
if [[ "${HPML_SKIP_HELDOUT:-0}" != "1" && -f "$OUTPUT/evolution/best/best_program.py" ]]; then
    timeout "${HPML_HELDOUT_TIMEOUT:-300}" "$PYTHON" examples/anomaly_detection/score_heldout.py \
        --program "$OUTPUT/evolution/best/best_program.py" --data "$HELDOUT" --output "$OUTPUT/heldout.json" \
        > "$OUTPUT/heldout.log" 2>&1 || printf 'Held-out scoring failed; see %s\n' "$OUTPUT/heldout.log" >&2
fi
"$PYTHON" - "$OUTPUT" "$EXPERIMENT" <<'PY'
import json, sys
from pathlib import Path
p=Path(sys.argv[1])
meta=json.loads((p/'evolution/run_metadata.json').read_text())
best_path=p/'evolution/best/best_program_info.json'
best=json.loads(best_path.read_text()) if best_path.exists() else None
trace_path=p/'evolution/trace_summary.json'
trace=json.loads(trace_path.read_text()) if trace_path.exists() else None
heldout_path=p/'heldout.json'
heldout=json.loads(heldout_path.read_text()) if heldout_path.exists() else None
summary={'experiment':sys.argv[2],'run':meta,'best':best,'trace_summary':trace,'heldout_evaluated':heldout is not None,'heldout':heldout,'best_program_saved':(p/'evolution/best/best_program.py').is_file()}
(p/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
if meta['exit_code'] not in (0,124) or best is None:
    raise SystemExit('Run failed or best program missing; inspect evolution.log')
PY
printf 'Baseline results: %s\n' "$OUTPUT"
