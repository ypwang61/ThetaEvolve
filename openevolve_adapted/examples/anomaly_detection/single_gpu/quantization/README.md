# ThetaEvolve quantization on a single L4

From the repository root, use this CPU-only preview:

~~~bash
python3 openevolve_adapted/examples/anomaly_detection/single_gpu/quantization/runner.py minimum --dry-run
~~~

On the L4 with vLLM 0.11.0, use the installed GPU Python for **check**,
then **minimum --execute**. The minimum workflow checks the model on the
timed server, runs three seeds at 34 workers, and starts a separate CUDA
diagnostic. The first FP8 setting uses BF16 compute and KV dtype. The
effective V1 config in both published BF16 archives enables chunked
prefill despite the CLI flag, so the controlled comparison verifies the
same effective behavior.

The **recommended --execute** workflow also needs a replay JSON with
the 126 original system/user prompts and 231 request-length pairs.
Generate it on the machine that has the original checkpoints and raw
client trace fragments:

~~~bash
python3 openevolve_adapted/examples/anomaly_detection/single_gpu/batch_sweep.py \
  openevolve_adapted/outputs/baseline_suite_20261122_v2 \
  --export-replay "$HOME/thetaevolve-replay.json"
~~~

Add **--help** for stage and configuration flags. The CPU analysis can
read extracted suites and ZIPs, with Matplotlib for plots:

~~~bash
python3 openevolve_adapted/examples/anomaly_detection/single_gpu/quantization/analyze.py \
  path/to/existing-bf16.zip path/to/new-fp8.zip --out comparison
~~~

Dedicated model download, smoke, fixed, profile, sweep, optimized,
profile-opt, pack and W&B stages can run independently. Presets and
dataset hashes are in **models.json** and **experiment.json**.
