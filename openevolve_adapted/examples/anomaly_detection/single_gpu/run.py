"""Run the anomaly-detection loop against a local single-GPU vLLM server."""

import argparse
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen

import yaml

from serve import DEFAULT_MODEL

EXAMPLE_DIR = Path(__file__).resolve().parents[1]
OPENEVOLVE_DIR = EXAMPLE_DIR.parents[1]


def resolved_config(args):
    config = yaml.safe_load((EXAMPLE_DIR / "configs/config_anomaly_detection_vllm.yaml").read_text())
    config["random_seed"] = args.seed
    config["llm"].update(
        models=[{"name": args.model, "weight": 1.0}],
        api_base=args.api_base, api_key="EMPTY", max_tokens=args.max_tokens, retries=0,
    )
    config["database"]["num_islands"] = 1
    config["database"]["random_seed"] = args.seed
    # One worker = one request in flight; the worker count is the client batch size.
    config["evaluator"]["parallel_evaluations"] = args.workers
    config["prompt"]["template_dir"] = str(EXAMPLE_DIR / "prompts")
    # The resolved YAML lives in outputs/, so resolve staging paths explicitly.
    config["evaluator"]["copy_files"] = [
        {str(EXAMPLE_DIR / "data/kpi_search.npz"): "data/kpi_search.npz"}
    ]
    return config


def request_json(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    headers = {"Authorization": "Bearer EMPTY", "Content-Type": "application/json"}
    with urlopen(Request(url, data=data, headers=headers), timeout=120) as response:
        return json.load(response)


def wait_for_run(command, environment, budget_seconds):
    """Use the existing loop's target stop and the launcher's 20s cleanup policy."""
    process = subprocess.Popen(command, cwd=OPENEVOLVE_DIR, env=environment, start_new_session=(os.name == "posix"))
    reason = "finished"
    try:
        return process.wait(timeout=budget_seconds), reason
    except subprocess.TimeoutExpired:
        reason = "wall_timeout"
        print(f"{budget_seconds}s budget reached; allowing 20s for cleanup.", flush=True)
    except KeyboardInterrupt:
        reason = "interrupted"
    # Signal the controller first so it can save the current best program.
    process.terminate()
    try:
        process.wait(timeout=20)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            process.kill()
        process.wait()
    return (124 if reason == "wall_timeout" else 130), reason


DECODING_LINE = re.compile(r"^vllm:(time_to_first_token_seconds_count|request_success_total)(?:\{[^}]*\})?\s+([-+eE.\d]+)$", re.M)


def requests_decoding(metrics_text):
    """Requests that have produced a first token and not finished, from vLLM's /metrics text."""
    first_tokens, finished = request_counters(metrics_text)
    return first_tokens - finished


def request_counters(metrics_text):
    totals = {"time_to_first_token_seconds_count": 0.0, "request_success_total": 0.0}
    for name, value in DECODING_LINE.findall(metrics_text):
        totals[name] += float(value)
    return int(totals["time_to_first_token_seconds_count"]), int(totals["request_success_total"])


def profile_full_batch(api_base, workers, seconds, status_path, stop_event, wait_seconds=300.0, read_metrics=None):
    """Record CUDA kernels for `seconds` once `workers` requests are decoding together.

    The client-side trigger starts at the first request, which for a batch is
    mostly prefill. This one waits for the whole batch to be past its first
    token, and records how many requests were decoding at each end of the window.
    """
    from openevolve.utils.trace_utils import _profile_endpoint
    if read_metrics is None:
        def read_metrics():
            with urlopen(api_base[: -len("/v1")] + "/metrics", timeout=10) as response:
                return response.read().decode()
    status = {"status": "waiting_for_full_batch", "trigger": "full_batch_decoding", "api_base": api_base,
              "workers": workers, "window_seconds": seconds, "started": False, "stopped": False}
    status_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        deadline, decoding = time.monotonic() + wait_seconds, 0
        while not stop_event.is_set():
            first_tokens, completed = request_counters(read_metrics())
            decoding = first_tokens - completed
            if decoding >= workers:
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f"Only {decoding} of {workers} requests were decoding together after {wait_seconds:.0f}s")
            stop_event.wait(0.25)
        else:
            raise RuntimeError("Run ended before the full batch was decoding")
        _profile_endpoint(api_base, "start_profile", "EMPTY")
        status.update(status="recording", started=True, requests_decoding_at_start=decoding)
        status_path.write_text(json.dumps(status))
        try:
            stop_at = time.monotonic() + seconds
            samples = []
            while True:
                remaining = stop_at - time.monotonic()
                interrupted = stop_event.wait(max(0, min(0.25, remaining)))
                first, finish = request_counters(read_metrics())
                samples.append({"remaining_seconds": max(0, stop_at - time.monotonic()),
                                "requests_decoding": first - finish, "requests_completed_since_start": finish - completed})
                if interrupted or time.monotonic() >= stop_at:
                    break
            status.update(requests_decoding_at_stop=samples[-1]["requests_decoding"], samples=samples,
                          min_requests_decoding=min(decoding, *(s["requests_decoding"] for s in samples)),
                          requests_completed_during_window=samples[-1]["requests_completed_since_start"],
                          window_interrupted=interrupted)
        finally:
            _profile_endpoint(api_base, "stop_profile", "EMPTY")
            status["stopped"] = True
        status["full_batch_throughout"] = (status["min_requests_decoding"] >= workers
                                          and status["requests_completed_during_window"] == 0
                                          and not status["window_interrupted"])
        status["status"] = "complete" if status["full_batch_throughout"] else "batch_not_full_at_stop"
    except Exception as error:
        status.update(status="error", error=str(error))
    status_path.write_text(json.dumps(status))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "profile", "benchmark"), default="smoke")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget-seconds", type=int, default=600)
    parser.add_argument("--iterations", type=int, help="Defaults to 2 for smoke/profile; high ceiling for benchmark")
    parser.add_argument("--target-f1", type=float, help="Defaults to 1.0 for smoke/profile and 0.85 for benchmark")
    parser.add_argument("--fixed-budget", action="store_true", help="Benchmark only: run to the time limit regardless of F1")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=1, help="Loop workers = requests in flight (baseline 1)")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Reply cap per request")
    parser.add_argument("--no-trace", action="store_true",
                        help="Benchmark only: disable loop spans and GPU/vLLM counter sampling")
    parser.add_argument("--gpu", default="0", help="GPU index sampled by nvidia-smi")
    parser.add_argument("--weights-gib", type=float, help="Model weight size from the server log, for the hardware-limit summary")
    parser.add_argument("--bandwidth-gb-per-s", type=float, default=300.0, help="GPU memory bandwidth (L4: 300)")
    parser.add_argument("--profile-seconds", type=float, default=5.0,
                        help="Profile mode: length of the CUDA kernel recording. One worker: from the start of the "
                             "first LLM call (0 = whole call). Several: once all of them are decoding together")
    parser.add_argument("--print-command", action="store_true", help="Print only; no data, server or GPU needed")
    args = parser.parse_args(argv)
    args.api_base = args.api_base.rstrip("/")
    if args.target_f1 is None:
        args.target_f1 = 0.85 if args.mode == "benchmark" else 1.0
    if args.iterations is None:
        # A profile of a batch needs every worker's request in flight at once.
        args.iterations = 2147483647 if args.mode == "benchmark" else max(2, args.workers)
    if args.workers < 1 or args.max_tokens < 1:
        parser.error("--workers and --max-tokens must be positive")
    if args.budget_seconds < 1 or args.iterations < 1 or not 0 <= args.target_f1 <= 1:
        parser.error("Budget/iterations must be positive; target F1 must lie in [0, 1]")
    if args.fixed_budget and args.mode != "benchmark":
        parser.error("--fixed-budget requires --mode benchmark")
    full_batch_profile = args.mode == "profile" and args.workers > 1
    if full_batch_profile and (args.profile_seconds <= 0 or args.iterations < args.workers):
        parser.error("A batched profile needs --profile-seconds above 0 and --iterations of at least --workers")
    if args.mode == "profile":
        from urllib.parse import urlsplit
        base = urlsplit(args.api_base)
        if base.scheme != "http" or base.hostname not in {"127.0.0.1", "localhost", "::1"} or base.path != "/v1":
            parser.error("GPU profiling needs a local vLLM http://localhost:<port>/v1 URL")
    output = args.output or Path("outputs") / f"single_gpu_{args.mode}_{datetime.now():%Y%m%d_%H%M%S}_{args.seed}"
    if not output.is_absolute():
        output = OPENEVOLVE_DIR / output
    output = output.resolve()
    config_path = output / "resolved_config.yaml"
    command = [
        sys.executable, str(OPENEVOLVE_DIR / "openevolve-run.py"),
        str(EXAMPLE_DIR / "initial_programs/initial_program.py"),
        str(EXAMPLE_DIR / "evaluators/evaluator_modular.py"),
        "--config", str(config_path), "--iterations", str(args.iterations),
        "--output", str(output),
    ]
    if not args.fixed_budget:
        command.extend(["--target-score", str(args.target_f1)])
    print(shlex.join(command), flush=True)
    if args.print_command:
        print(yaml.safe_dump(resolved_config(args), sort_keys=False))
        return 0
    if output.exists() and any(output.iterdir()):
        parser.error(f"Output directory is not empty: {output}; choose a new --output")
    for name in ("kpi_search.npz", "kpi_search_labels.npz"):
        if not (EXAMPLE_DIR / "data" / name).is_file():
            parser.error(f"Missing {EXAMPLE_DIR / 'data' / name}")
    models = request_json(args.api_base + "/models")
    if args.model not in {model["id"] for model in models["data"]}:
        parser.error(f"Server is not serving {args.model}; use the same --model in serve.py and run.py")
    # Equal warmup for all modes, outside the evolution timer and GPU trace.
    request_json(args.api_base + "/chat/completions", {
        "model": args.model, "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": 8, "temperature": 0, "seed": args.seed,
    })
    output.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(resolved_config(args), sort_keys=False))
    environment = os.environ.copy()
    environment["OPENEVOLVE_CONFIG_PATH"] = str(config_path)
    environment["PYTHONPATH"] = str(OPENEVOLVE_DIR) + os.pathsep + environment.get("PYTHONPATH", "")
    # Candidate execution invokes python/python3 through PATH. Keep it in the
    # launcher's environment even when run.py was called by an absolute venv path.
    environment["PATH"] = str(Path(sys.executable).parent) + os.pathsep + environment.get("PATH", "")
    for key in ("HPML_TRACE_DIR", "HPML_VLLM_PROFILE", "HPML_VLLM_PROFILE_SECONDS", "HPML_HELDOUT_DATA"):
        environment.pop(key, None)
    trace_directory = output / "traces"
    # Loop spans (one file append per span) and nvidia-smi//metrics sampling are
    # cheap and identical in every measured configuration, so timing runs keep
    # them. Only the server-side CUDA kernel profiler is restricted to profile mode.
    tracing = args.mode == "profile" or not args.no_trace
    if tracing:
        environment["HPML_TRACE_DIR"] = str(trace_directory)
    if args.mode == "profile" and not full_batch_profile:
        environment.update(HPML_VLLM_PROFILE="1", HPML_VLLM_PROFILE_SECONDS=str(args.profile_seconds))
    metadata = {
        "mode": args.mode, "seed": args.seed, "target_dev_f1": None if args.fixed_budget else args.target_f1,
        "budget_seconds": args.budget_seconds, "iterations_ceiling": args.iterations,
        "command": command, "warmup_outside_budget": True,
        "model": args.model, "api_base": args.api_base, "workers": args.workers,
        "max_tokens": args.max_tokens, "tracing": tracing,
        "started_at_utc": datetime.utcnow().isoformat() + "Z",
        "data_sha256": {
            name: hashlib.sha256((EXAMPLE_DIR / "data" / name).read_bytes()).hexdigest()
            for name in ("kpi_search.npz", "kpi_search_labels.npz")
        },
    }
    environment["HPML_TARGET_STATUS_PATH"] = str(output / "target_status.json")
    environment["HPML_RUN_START_NS"] = str(time.perf_counter_ns())
    monitor = None
    if tracing:
        from gpu_monitor import Monitor
        monitor = Monitor(trace_directory, gpu=args.gpu,
                          metrics_url=args.api_base[: -len("/v1")] + "/metrics").start()
    profiler, profiler_stop = None, threading.Event()
    if full_batch_profile:
        sys.path.insert(0, str(OPENEVOLVE_DIR))
        profiler = threading.Thread(target=profile_full_batch, daemon=True, args=(
            args.api_base, args.workers, args.profile_seconds, trace_directory / "gpu_profile_status.json", profiler_stop))
        profiler.start()
    start = time.perf_counter()
    try:
        returncode, reason = wait_for_run(command, environment, args.budget_seconds)
    finally:
        if profiler:
            profiler_stop.set()
            profiler.join(timeout=180)
        if monitor:
            monitor.stop()
    metadata.update(exit_code=returncode, stop_reason=reason,
                    wall_seconds_including_cleanup=time.perf_counter() - start)
    target_path = output / "target_status.json"
    target = json.loads(target_path.read_text()) if target_path.exists() else None
    reached = bool(target and target["elapsed_seconds"] <= args.budget_seconds)
    metadata["target_reached_within_budget"] = reached
    metadata["time_to_target_seconds"] = target["elapsed_seconds"] if reached else None
    if reached:
        metadata["stop_reason"] = "target_reached"
    if tracing:
        sys.path.insert(0, str(OPENEVOLVE_DIR))
        from openevolve.utils.trace_utils import merge_traces
        from trace_summary import summarize
        events = merge_traces(trace_directory, output / "loop_trace.json")
        metadata["trace_events"] = len(events)
        trace_summary = summarize(events, trace_directory, args.weights_gib, args.bandwidth_gb_per_s,
                                  budget_seconds=args.budget_seconds)
        (output / "trace_summary.json").write_text(json.dumps(trace_summary, indent=2))
        with (output / "best_f1_curve.csv").open("w") as stream:
            stream.write("elapsed_seconds,best_f1,iteration\n")
            for point in trace_summary.get("best_f1_curve", []):
                stream.write(f"{point['elapsed_seconds']},{point['best_f1']},{point['iteration']}\n")
        if not any(event.get("ph") == "X" for event in events):
            print("CPU trace is empty; check trace output permissions.", file=sys.stderr)
            returncode = returncode or 1
    if args.mode == "profile":
        from openevolve.utils.trace_utils import _profile_endpoint
        status_path = trace_directory / "gpu_profile_status.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        # A force-killed client thread cannot execute its finally block.
        if status.get("started", (trace_directory / "gpu-profile.claim").exists()) and not status.get("stopped"):
            try:
                _profile_endpoint(args.api_base, "stop_profile", "EMPTY")
            except Exception as error:
                print(f"Profiler cleanup: {error}", file=sys.stderr)
        metadata["gpu_profile"] = status or {"status": "not_started"}
        if status.get("status") != "complete":
            print("GPU profile did not complete. Check server profiler settings and whether an LLM call ran.", file=sys.stderr)
            returncode = returncode or 1
    metadata["exit_code"] = returncode
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Outputs: {output}")
    if args.mode == "profile":
        print("Diagnostic profile: exclude this run from reported speed comparisons.")
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
