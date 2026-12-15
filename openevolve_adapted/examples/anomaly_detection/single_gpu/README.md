# Single GPU setup and traces

For the FP8 and GPTQ/AWQ experiment runner, see [quantization/README.md](quantization/README.md).

This uses the OpenAI-compatible evolution loop directly: one vLLM server generates edits on one NVIDIA GPU, and the existing Python evaluator scores them on the CPU. It does not launch the original SLIME/SGLang/Ray training stack.

The starter model is `Qwen/Qwen2.5-Coder-1.5B-Instruct`. It is a small coding model for checking the setup, not a claim that it can reach the team's target F1. Use the same `--model` in both launchers if the team selects another model.

## Tests locally

These checks are quick, need no dataset or GPU, and do not contact an LLM:

```bash
python -m unittest discover -s openevolve_adapted/examples/anomaly_detection/tests -p test_profiling.py -v
python openevolve_adapted/examples/anomaly_detection/single_gpu/serve.py --print-command
python openevolve_adapted/examples/anomaly_detection/single_gpu/run.py --mode profile --print-command
```

The tests use a local mock HTTP server. Passing them verifies trace files and profiler start/stop behavior; it does not verify CUDA inference.

## GPU VM and environment

Before installing Python packages, `nvidia-smi` must work. The driver must support the CUDA build used by the pinned vLLM wheel; vLLM's installation guide lists its requirements. The scripts and tests can be prepared before provisioning any paid VM.

On that VM, from the repository root, in a fresh environment:

```bash
nvidia-smi
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip git
python3 -m venv .venv-vllm
source .venv-vllm/bin/activate
python -m pip install --upgrade pip
python -m pip install -r openevolve_adapted/examples/anomaly_detection/single_gpu/requirements-vllm.txt
python -m pip install -e ./openevolve_adapted
python -m pip check
```

vLLM, Transformers and the OpenAI SDK are pinned to make the version-specific flags explicit. This is a reproducible starting version, not a request to use the latest release. Let vLLM install its matching PyTorch/CUDA dependencies. Do not install the root repository's training requirements for this path.

Put the real `kpi_search.npz` and `kpi_search_labels.npz` in `openevolve_adapted/examples/anomaly_detection/data/`. Keep the held-out archive for the separate final scoring command. Data and outputs are already ignored.

## Diagnostic profile: two terminals on the same VM

The following commands are the later GPU check. The first launch downloads and loads the model; it may take several minutes. Both terminals start from `openevolve_adapted/` with `.venv-vllm` activated.

Terminal 1:

```bash
python examples/anomaly_detection/single_gpu/serve.py \
  --gpu 0 --profile-dir outputs/gpu_trace_smoke
```

Once the server says it is ready, terminal 2:

```bash
python examples/anomaly_detection/single_gpu/run.py \
  --mode profile --iterations 2 --budget-seconds 600 \
  --seed 42 --output outputs/trace_smoke
```

The client checks the served model and warms it up outside the evolution timer. It then evaluates the initial program, asks for up to two edits, and records:

| File | What it contains |
| --- | --- |
| `outputs/trace_smoke/loop_trace.json` | CPU spans from the controller and worker processes |
| `outputs/gpu_trace_smoke/*.pt.trace.json.gz` | vLLM's CPU/CUDA trace of the first generation call |
| `outputs/gpu_trace_smoke/server_launch.json` | Server command, profiler settings, software version and GPU information |
| `outputs/trace_smoke/resolved_config.yaml` | Exact evolution settings used in this run |
| `outputs/trace_smoke/run_metadata.json` | Seed, data hashes, termination state and profile completion state |

Open `loop_trace.json` and the vLLM GPU trace separately in [Perfetto](https://ui.perfetto.dev/). The client trace shows parent selection, database snapshots, prompt building, LLM waiting time, diff application, candidate evaluation, database updates and checkpoints. CUDA kernels appear in the vLLM trace. Do not add nested span durations together or interpret all client waiting time as GPU computation. No prompt text or API keys are added to trace events.

With one worker, the profiler is enabled only for the first generation call, and is stopped `--profile-seconds` (default 5) into that call or in a `finally` block, whichever comes first. The kernel trace therefore covers prefill and the first decode steps. With several workers (`--workers N`, and `--iterations` of at least N, which is the default), the launcher instead waits until N requests are past their first token and records `--profile-seconds` of the full batch decoding; `traces/gpu_profile_status.json` records how many requests were decoding at the start and end. In both cases the whole step is covered by the loop spans and the sampled GPU counters in `loop_trace.json`. The launcher attempts to stop it after a hard client timeout too. If the initial program already reaches the target, no LLM request runs and the launcher reports that a GPU profile was not produced. Use an empty output directory for each run.

Profiling changes latency. **Exclude diagnostic runs from speed comparisons.** If the model returns an invalid diff, the trace can still be valid; verify that the logs also show a successfully scored child before declaring evolution ready.

## Timing runs after the profile works

Stop the profiling server with Ctrl+C and restart it without `--profile-dir`:

```bash
python examples/anomaly_detection/single_gpu/serve.py --gpu 0
```

Then run one seeded trial (target and budget below are examples):

```bash
python examples/anomaly_detection/single_gpu/run.py \
  --mode benchmark --target-f1 0.85 --budget-seconds 3600 \
  --seed 42 --output outputs/reference_seed42
```

`benchmark` never uses the server-side CUDA kernel profiler. It does record the cheap loop spans and sampled GPU/vLLM counters (`loop_trace.json`, `trace_summary.json`, `traces/gpu_samples.csv`, `traces/vllm_metrics.csv`) unless `--no-trace` is passed; keep that choice the same across compared runs. The launcher records `time_to_target_seconds` when the controller confirms the target, using the same host's monotonic clock. The clock starts just before the evolution process launches, including client startup and the initial evaluation; model download, server startup, the fixed warmup, cleanup and held-out scoring are excluded. A target observed after the budget is a miss and has a null time to target. `wall_seconds_including_cleanup` is a separate diagnostic value.

A deadline gets the same 20-second cleanup allowance as Sonya's launcher, followed by process-group termination if needed. Timeout exit status is 124 even if cleanup exits normally. An iteration ceiling is only a safety limit. The team should keep the model/revision, prompts, data, target, budget, sampling settings and hardware fixed across comparisons, and use the same 2-3 seeds for each setup. Seeds reduce variation; they do not guarantee identical generated code. Use `--revision <model-commit>` in the server launcher to fix the model revision.

`run_baseline.sh` and `run_baseline_suite.sh` score each seed's best detector on the held-out set automatically, once, after that seed's run has ended and outside its budget. The archive is read from `HPML_HELDOUT_DATA` (default `<repository>/../time_series_data/kpi_heldout.npz`). Both scripts refuse to start if it is missing, unless `HPML_SKIP_HELDOUT=1`. The result is written to `seed_<N>/heldout.json` and appears as `heldout_f1` in `baseline_summary.json`; `heldout_evaluated` is true only when every seed was scored. The search never sees the archive or its score.

To score a detector by hand, or a suite that finished without held-out scores, from `openevolve_adapted/`:

```bash
python examples/anomaly_detection/score_heldout.py \
  --program outputs/reference_seed42/best/best_program.py \
  --data /absolute/path/to/kpi_heldout.npz \
  --output outputs/reference_seed42/heldout.json
# Then rebuild the suite's cross-seed table:
HPML_TARGET_F1=0.5 python examples/anomaly_detection/single_gpu/suite_summary.py outputs/<suite> 900 42 43 44
```

## What is on or off

These are explicit **starter settings**, not an assertion that every vLLM optimization is disabled. BF16 weights/KV and FlashAttention are already active. Before reporting a strict full-precision baseline, the team must choose a supported FP32 attention/model configuration and validate it separately, or define these features as fixed infrastructure in the baseline. This launcher does not provide or validate an FP32/ordinary-attention comparison.

| Feature | Starter setting | Control for later experiments |
| --- | --- | --- |
| Concurrent request batching | One sequence at a time | `--max-num-seqs 1`; increase alongside client workers to expose batching |
| Parallel evolution/evaluation | One worker | `evaluator.parallel_evaluations: 1`; in this repo a worker performs generation plus evaluation, so changing it changes both |
| Islands | One | `database.num_islands`; multiple islands do not imply multiple GPUs |
| Within-request KV cache | On | Fundamental to the selected vLLM generation path; there is no supported ordinary off switch here |
| Cross-request prefix cache | Off | `--no-enable-prefix-caching`; replace with `--enable-prefix-caching` |
| CUDA graphs | Off | `--enforce-eager`; enabling requires revisiting compilation/graph settings together |
| `torch.compile` | Off | `--compilation-config '{"level": 0}'`; V1 otherwise normally uses optimized compilation |
| Attention backend | FlashAttention | `VLLM_ATTENTION_BACKEND=FLASH_ATTN`; alternative backends require model/dtype/GPU compatibility checks |
| Chunked prefill | Off | `--no-enable-chunked-prefill`; replace with `--enable-chunked-prefill` |
| Weight precision | BF16, unquantized | Explicit `--dtype bfloat16`; an FP32 or quantized experiment needs a separately validated server setup |
| KV precision | BF16 | `--kv-cache-dtype auto` follows this model dtype; FP8 is a separate optimization |
| KV sizing | 90% GPU-memory allowance; 8192 total tokens | `--gpu-memory-utilization 0.90`, `--max-model-len 8192`; allowance includes model/runtime and is not all KV memory |
| Speculative decoding | Off | No `--speculative-config` is passed |
| Output/sampling | 4096 tokens, temperature 0.7, top-p 0.95 | Resolved YAML; these are fixed across comparisons |
| Evolution | Diff edits, population 1000 | Inherited from Sonya's configuration |
| LLM retries | No outer loop retries | Launcher sets `llm.retries: 0`; the OpenAI SDK still has its own default transport retries |

The 8192-token context includes prompt **and** output. Leave room for the 4096 output-token cap; if evolved code/prompts grow too large, choose a larger context and matching batched-token limit before fixing the experiment configuration.

Other possible experiments after identifying the bottleneck are CPU verifier data reuse, reducing repeated database snapshots, and avoiding excessive checkpoint/plotting work. Measure these first. Changing the model, token cap, population, prompts or acceptance logic also changes the search problem and should not be presented as a pure runtime optimization.

## Batch sweep: choosing the batch size

`batch_sweep.py` replays the prompts saved by a finished suite against a running server at several batch sizes. It does not run the search. A batch size is a number of stand-in workers; each sends a request, waits for the reply, pauses for the median grading time (1.3 s) and sends the next.

```bash
# No server needed: how many requests fit in the KV cache, and the sizes a sweep would test.
python examples/anomaly_detection/single_gpu/batch_sweep.py outputs/baseline_suite_20261122_v2 --estimate-only

# Terminal 1: the baseline server with the batch limit raised above every size to be tested.
python examples/anomaly_detection/single_gpu/serve.py --gpu 0 \
  --model Qwen/Qwen2.5-Coder-7B-Instruct --revision c03e6d358207e414f1eca0bb1891e29f1db0e242 --max-num-seqs 64
# Terminal 2: about 4 minutes per size (60 s warm-up, 180 s measured).
python examples/anomaly_detection/single_gpu/batch_sweep.py outputs/baseline_suite_20261122_v2
```

For each size it reports programs per second, output tokens per second, output tokens per pass through the model, request time, peak KV cache use and CPU use, and writes them to `outputs/batch_sweep_<UTC time>.json`. A trial is stopped at once, and larger sizes are skipped, when vLLM evicts a request or requests stay queued for 15 s. The suggested size is the smallest clean one within 10% of the fastest (`--close-enough 0.90`; the team has not agreed that figure).

The sweep measures serving only. With more workers each prompt is built from an older copy of the program database, and every request takes longer, so confirm the suggested size with full runs of the loop and compare time to target. The grading pause is a sleep, so the CPU load of real grading is not reproduced. Repeat the sweep after any change that frees GPU memory (8-bit weights, 8-bit KV cache).

## Dashboard (Weights & Biases)

`upload_wandb.py` sends a finished suite to W&B, one W&B run per seed, grouped by configuration. It reads only files the run already wrote and runs after the run has ended, so it cannot affect timing.

```bash
# See exactly what would be sent; W&B is not contacted.
python examples/anomaly_detection/single_gpu/upload_wandb.py outputs/<suite> --configuration baseline --dry-run
# Upload (after `wandb login`).
python examples/anomaly_detection/single_gpu/upload_wandb.py outputs/<suite> --configuration baseline --project <project> --entity <team>
```

Metric names say what each number is for: `summary/...` compares configurations (speed and quality), `diagnostic/...` shows where the time went inside a run, and `progress/`, `requests/`, `gpu/`, `server/`, `timeline/` are series over elapsed seconds. The kernel-profile run is uploaded as its own run with job type `kernel_profile`.

File paths, launch command lines, host and user names, the git remote and source code are not sent. The evolved detector is sent only with `--include-best-program`. Run ids are fixed per suite and seed, so delete a run in W&B before uploading it again.

**Status on 2026-12-07: not finished.** The script has been run only with `--dry-run` and `--offline`. Nothing has been uploaded, and no W&B team or project exists yet. Left to do:

1. Create the W&B team and project and run `wandb login`.
2. Upload the current baseline (`outputs/baseline_suite_20261122_v2`, which is on the VM and in its zip, not in git).
3. Build the panels. The agreed layout is 14 panels in four sections, with tokens/s, valid programs per hour and time to target together as the headline:
   - Results: tokens/s; valid programs per hour; time to F1 0.50 (one dot per seed); search F1 and held-out F1 side by side; results table.
   - How runs unfolded: best F1 over time; cumulative valid programs.
   - Bottleneck: stage shares; queue / prefill / decode; tokens per decode step; share of the memory-bandwidth limit; GPU kernel types.
   - Detail: time to first token and inter-token latency; GPU memory and power.
4. Check whether W&B can draw stacked bars for the stage-share and queue / prefill / decode panels; this has not been tried.

## References

- [vLLM 0.11.0 GPU installation](https://docs.vllm.ai/en/v0.11.0/getting_started/installation/gpu.html)
- [vLLM 0.11.0 profiling](https://docs.vllm.ai/en/v0.11.0/contributing/profiling.html)
- [vLLM 0.11.0 server arguments](https://docs.vllm.ai/en/v0.11.0/cli/serve.html)
- [Qwen model card and serving example](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct)
- [GCP GPU driver installation](https://cloud.google.com/compute/docs/gpus/install-drivers-gpu)
