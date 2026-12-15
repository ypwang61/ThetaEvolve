"""Run ThetaEvolve quantization stages on the existing L4, or preview them on the Mac."""

import argparse
import contextlib
import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from model import FULL_SHA, PRESETS, cached_snapshot, inspect_snapshot, sha256

HERE = Path(__file__).resolve().parent
SG = HERE.parent
EXAMPLE = SG.parent
ROOT = SG.parents[3]
sys.path.insert(0, str(SG))
from batch_sweep import load_replay
from suite_summary import summarize_suite

SETTINGS = json.loads((HERE / "experiment.json").read_text())
OUTPUT = ROOT / "openevolve_adapted/outputs/quantization"
VERSIONS = {"vllm": "0.11.0", "torch": "2.8.0", "transformers": "4.57.1", "openai": "2.6.1"}
GPU_STAGES = {"smoke", "fixed", "profile", "sweep", "optimized", "profile-opt", "minimum", "recommended"}


def timestamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def command(*parts):
    return [str(part) for part in parts]


def python(script, *args):
    return command(sys.executable, "-u", script, *args)


def log_command(cmd):
    print(shlex.join(cmd), flush=True)


def run_short(cmd, **kwargs):
    return subprocess.check_output(cmd, text=True, timeout=12, **kwargs).strip()


def model_options(args):
    model = dict(PRESETS[args.model])
    if args.model_id and not args.revision:
        raise ValueError("--model-id requires its own --revision")
    model["id"] = args.model_id or model["id"]
    model["revision"] = args.revision or model["revision"]
    if not re.fullmatch(r"[0-9a-f]{7,40}", model["revision"]):
        raise ValueError("--revision must be a Hugging Face commit hash")
    if model["id"] != PRESETS["bf16"]["id"] and model["revision"] == PRESETS["bf16"]["revision"]:
        raise ValueError("The BF16 revision cannot be reused by a different checkpoint")
    model["dtype"] = args.dtype or model["dtype"]
    return model


def suite_path(args, workers):
    return args.out / f"{args.label}{args.model}-w{workers}-cap{args.max_num_seqs}"


def server_command(args, model, directory, profile=False):
    record_name = "profile_server" if profile else "server"
    argv = python(SG / "serve.py", "--model", model["id"], "--revision", model["revision"],
                  "--tokenizer-revision", model["revision"], "--dtype", model["dtype"],
                  "--kv-cache-dtype", args.kv_cache_dtype, "--gpu", args.gpu, "--port", args.port,
                  "--max-num-seqs", args.max_num_seqs, "--launch-record", directory / f"{record_name}.launch.json")
    quant = args.quantization or model.get("quantization_flag")
    if quant:
        argv += ["--quantization", quant]
    if profile:
        argv += command("--profile-dir", directory / "diagnostic_profile/gpu_kernel_trace")
    return argv


def profile_command(args, model, workers, directory):
    return python(SG / "run.py", "--mode", "profile", "--model", model["id"], "--api-base",
                  args.api + "/v1", "--gpu", args.gpu, "--seed", args.seeds[0], "--workers", workers,
                  "--iterations", max(workers, 3), "--budget-seconds", 600, "--target-f1", 1.0,
                  "--profile-seconds", args.profile_seconds, "--output", directory / "diagnostic_profile/evolution")


def sweep_command(args, model, output):
    return python(SG / "batch_sweep.py", "--replay", args.replay, "--model", model["id"],
                  "--api-base", args.api + "/v1", "--gpu", args.gpu, "--sizes", args.sizes,
                  "--max-seqs", args.max_num_seqs, "--warmup-seconds", args.warmup_seconds,
                  "--measure-seconds", args.measure_seconds, "--output", output)


def preview(args, model):
    directory = suite_path(args, args.workers)
    show_profile = args.stage in {"profile", "minimum", "recommended", "profile-opt"}
    print(f"{args.stage}  {model['id']}@{model['revision']}  dtype={model['dtype']}  "
          f"KV={args.kv_cache_dtype}  workers={args.workers}  seeds={args.seeds}  output={args.out}")
    if args.stage in {"fixed", "minimum", "recommended", "optimized", "smoke"}:
        log_command(server_command(args, model, directory) + ["--print-command"])
        if args.stage != "smoke":
            for seed in args.seeds:
                print(f"HPML_MODEL={model['id']} HPML_WORKERS={args.workers} HPML_MAX_NUM_SEQS={args.max_num_seqs} "
                      f"HPML_PORT={args.port} HPML_GPU={args.gpu} HPML_FIXED_BUDGET=1")
                log_command(command("bash", SG / "run_baseline.sh", directory / "server.launch.json", seed,
                                    args.budget_seconds, directory / f"seed_{seed}"))
    if show_profile:
        log_command(server_command(args, model, directory, profile=True) + ["--print-command"])
        log_command(profile_command(args, model, args.workers, directory))
    if args.stage in {"sweep", "recommended"}:
        sweep_dir = args.out / f"{args.label}{args.model}-sweep-cap{args.max_num_seqs}"
        log_command(server_command(args, model, sweep_dir) + ["--print-command"])
        log_command(sweep_command(args, model, sweep_dir / "sweep.json"))
        print(f"Replay prerequisite: {args.replay}. Optimized stages read the measured recommendation.")
    if args.stage == "download":
        print(f"Verify pinned checkpoint metadata and cache model shards under {args.cache}")
    if args.stage in {"optimized", "profile-opt"} and args.selected is None:
        print("Preview shows the fixed setting. Execution reads the matched sweep unless --selected is given.")
    print("Dry run complete. No subprocesses launched.")


def candidate_data(args, filename):
    inner_data = Path("openevolve_adapted/examples/anomaly_detection/data")
    locations = [EXAMPLE / "data", ROOT.parent / "time_series_data", Path.home() / "time_series_data",
                 ROOT.parent / "ThetaEvolve-hpml" / inner_data,
                 Path.home() / "ThetaEvolve-hpml" / inner_data,
                 Path.home() / "Downloads"]
    if args.data_dir:
        locations.insert(0, args.data_dir)
    return [directory / filename for directory in locations]


def verify_data(args, install=False, required=True, need_heldout=True):
    found = {}
    for name, expected in SETTINGS["data_sha256"].items():
        if name == "kpi_heldout.npz" and not need_heldout:
            continue
        choices = candidate_data(args, name)
        source = next((path for path in choices if path.is_file() and sha256(path) == expected), None)
        if source is None:
            message = f"{name}: matching file missing; use --data-dir with SHA-256 {expected}"
            if required:
                raise ValueError(message)
            print(message)
            continue
        print(f"{name}: SHA-256 matches baseline ({source})", flush=True)
        if install and name != "kpi_heldout.npz":
            target = EXAMPLE / "data" / name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.open("rb") as incoming, target.open("xb") as outgoing:
                    shutil.copyfileobj(incoming, outgoing)
            if sha256(target) != expected:
                raise ValueError(f"{target} has different content. Move it aside or use a clean worktree.")
        found[name] = str(source)
    return found


def gpu_status(args):
    if platform.system() != "Linux":
        raise ValueError("Run GPU stages on the Linux L4 VM")
    versions = {name: metadata.version(name) for name in VERSIONS}
    for name, expected in VERSIONS.items():
        if versions[name].split("+")[0] != expected:
            raise ValueError(f"Expected {name} {expected}, found {versions[name]}. Use the GPU environment guide.")
    if not shutil.which("timeout"):
        raise ValueError("GNU timeout is required by run_baseline.sh")
    row = run_short(command("nvidia-smi", "-i", args.gpu,
                             "--query-gpu=uuid,name,compute_cap,memory.total,memory.free,driver_version",
                             "--format=csv,noheader,nounits"))
    uuid, name, capability, memory, free, driver = (part.strip() for part in row.split(","))
    if name != "NVIDIA L4" or capability != "8.9":
        raise ValueError(f"Expected an Ada NVIDIA L4 (8.9), found {name} ({capability})")
    return {"uuid": uuid, "name": name, "compute_capability": capability, "memory_mib": int(memory),
            "free_mib": int(free), "driver": driver, "versions": versions,
            "python": platform.python_version(), "platform": platform.platform()}


def assert_gpu_available(args, gpu):
    active = run_short(command("nvidia-smi", "-i", args.gpu, "--query-compute-apps=pid",
                               "--format=csv,noheader,nounits"))
    if active or gpu["free_mib"] < gpu["memory_mib"] * 0.93:
        raise ValueError(f"GPU {args.gpu} has {active or 'existing allocations'}. Coordinate with the current user.")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as test:
        test.bind(("127.0.0.1", args.port))


@contextlib.contextmanager
def gpu_lock(gpu):
    import fcntl

    name = re.sub(r"[^a-zA-Z0-9_-]", "", gpu["uuid"])
    lock = Path("/tmp") / f"thetaevolve-{name}.lock"
    try:
        descriptor = os.open(lock, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        try:
            descriptor = os.open(lock, os.O_RDONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        except FileExistsError:
            descriptor = os.open(lock, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another quantization runner holds the GPU lock {lock}") from error
        yield


@contextlib.contextmanager
def owned_process(cmd, logfile, env, initial_signal=signal.SIGTERM):
    log_command(cmd)
    with logfile.open("xb") as stream:
        process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            yield process
        finally:
            # a server can leave children in its group after its launcher exits
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, initial_signal)
            try:
                process.wait(timeout=30 if initial_signal == signal.SIGINT else 15)
            except subprocess.TimeoutExpired:
                pass
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)


def checked_process(cmd, logfile, env, timeout, allowed=(0,)):
    with owned_process(cmd, logfile, env, initial_signal=signal.SIGINT) as process:
        status = process.wait(timeout=timeout)
        if status not in allowed:
            raise ValueError(f"Exit {status}. See {logfile}")


def api(url, payload=None, timeout=5):
    encoded = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(url, data=encoded, headers={
        "Content-Type": "application/json", "Authorization": "Bearer EMPTY"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        return response.read()


def runtime_evidence(text, model, kv_cache_dtype, max_num_seqs):
    engine = next((line for line in text.splitlines() if "Initializing a V1 LLM engine" in line), "")
    attn = next((line for line in text.splitlines() if re.search(r"Using Flash[ _]?Attention backend", line, re.I)), "")
    quant = re.search(r"\bquantization=['\"]?([\w-]+)", engine)
    runtime_method = quant[1].lower() if quant else None
    if runtime_method not in model["runtime_methods"]:
        raise ValueError(f"Unexpected vLLM engine quantization {runtime_method!r}; see server log")
    expected_dtype = {"bfloat16": "bfloat16", "half": "float16",
                      "auto": "bfloat16" if model["checkpoint_method"] in (None, "compressed-tensors") else "float16"}
    resolved_dtype = expected_dtype[model["dtype"]]
    required = (f"dtype=torch.{resolved_dtype}", f"revision={model['revision']}",
                f"tokenizer_revision={model['revision']}", f"kv_cache_dtype={kv_cache_dtype}",
                "enforce_eager=True", "enable_prefix_caching=False", "chunked_prefill_enabled=True",
                "max_seq_len=8192", "speculative_config=None")
    if not all(fragment in engine.replace("'", "").replace('"', "") for fragment in required):
        raise ValueError("Effective vLLM V1 dtype, revision, cache, or eager settings differ from the archived BF16 recipe")
    if not attn:
        raise ValueError("Missing FlashAttention startup evidence")
    caps = re.findall(r"'max_num_seqs':\s*(\d+)", text)
    if max_num_seqs != 256 and str(max_num_seqs) not in caps:
        raise ValueError("No startup evidence for the requested scheduler sequence limit")
    weights = re.search(r"Model loading took ([\d.]+) GiB and ([\d.]+) seconds", text)
    kv_tokens = re.search(r"GPU KV cache size: ([\d,]+) tokens", text)
    if not weights or not kv_tokens:
        raise ValueError("Missing model memory, load time or KV capacity in startup log")
    fp8_backend_lines = [line for line in text.splitlines()
                         if re.search(r"\b(fp8|marlin|cutlass|scaled.mm)\b", line, re.I) and line != engine]
    return {"runtime_method": runtime_method, "compute_dtype": resolved_dtype,
            "kv_cache_dtype": resolved_dtype if kv_cache_dtype == "auto" else kv_cache_dtype,
            "requested_kv_cache_dtype": kv_cache_dtype, "chunked_prefill_enabled": True,
            "model_weight_gib": float(weights[1]), "model_loading_seconds": float(weights[2]),
            "kv_cache_tokens": int(kv_tokens[1].replace(",", "")), "attention": attn, "engine_config": engine,
            "backend_log_lines": fp8_backend_lines[:20]}


@contextlib.contextmanager
def server(args, model, directory, env, profile=False):
    stem = "profile_server" if profile else "server"
    logfile = directory / f"{stem}.log"
    gpu = gpu_status(args)
    assert_gpu_available(args, gpu)
    started = time.monotonic()
    with owned_process(server_command(args, model, directory, profile), logfile, env) as process:
        deadline = started + args.startup_timeout
        while True:
            if process.poll() is not None:
                raise ValueError(f"vLLM exited before ready: {logfile}")
            try:
                api(args.api + "/health", timeout=2)
                break
            except (urllib.error.URLError, TimeoutError):
                if time.monotonic() >= deadline:
                    raise ValueError(f"vLLM startup exceeded {args.startup_timeout}s: {logfile}")
                time.sleep(1)
        startup = time.monotonic() - started
        evidence = runtime_evidence(logfile.read_text(errors="replace"), model, args.kv_cache_dtype, args.max_num_seqs)
        write_json(directory / f"{stem}.startup.json", {"startup_seconds": startup, **evidence})
        write_json(directory / f"{stem}.host.json", gpu)
        served = json.loads(api(args.api + "/v1/models"))
        if model["id"] not in {entry["id"] for entry in served["data"]}:
            raise ValueError("Served model ID differs from the pinned checkpoint")
        reply = json.loads(api(args.api + "/v1/chat/completions", {
            "model": model["id"], "messages": [{"role": "user", "content": "Reply with OK."}],
            "temperature": 0, "max_tokens": 8, "seed": 42}, timeout=90))
        content = reply["choices"][0]["message"].get("content")
        if not content or reply.get("usage", {}).get("completion_tokens", 0) < 1:
            raise ValueError(f"Empty inference result from {model['id']}")
        write_json(directory / f"{stem}.smoke.json", reply)
        print(f"Ready: {model['id']} · {evidence['runtime_method']} · {evidence['kv_cache_tokens']:,} KV tokens",
              flush=True)
        yield evidence


def rotate(path):
    if path.exists():
        path.rename(path.with_name(f"{path.name}.{timestamp()}.previous"))


def load_model(args, model):
    destination = args.out / f"{args.label}{args.model}.checkpoint.json"
    if destination.is_file():
        evidence = json.loads(destination.read_text())
        if evidence["model"] != model["id"] or not evidence["revision"].startswith(model["revision"]):
            raise ValueError(f"Conflicting checkpoint at {destination}; use a new --label or --out")
        resolved = {**model, "revision": evidence["revision"]}
        snapshot = cached_snapshot(args.cache, resolved)
        if snapshot.is_dir():
            current = inspect_snapshot(snapshot, resolved)
            for key, value in current.items():
                if evidence.get(key) != value:
                    raise ValueError(f"Cached checkpoint evidence changed ({key}); use a new --label and verify the cache")
            return resolved, evidence
    rotate(destination.with_suffix(".download.log"))
    cmd = python(HERE / "model.py", "--cache", args.cache, "--model-json", json.dumps(model), "--output", destination)
    checked_process(cmd, destination.with_suffix(".download.log"), os.environ.copy(), args.download_timeout)
    evidence = json.loads(destination.read_text())
    return {**model, "revision": evidence["revision"]}, evidence


def seed_completed(path, need_heldout):
    result = path / "summary.json"
    if not result.is_file():
        return False
    data = json.loads(result.read_text())
    return (data["run"]["exit_code"] in (0, 124) and data["best_program_saved"]
            and (not need_heldout or data["heldout_evaluated"]))


def wait_idle(args, limit=60):
    from gpu_monitor import parse_metrics

    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        current = parse_metrics(api(args.api + "/metrics").decode())
        if current.get("requests_running") == 0 and current.get("requests_waiting") == 0:
            return
        time.sleep(1)
    raise ValueError("The server still has requests in flight. The next seed was not started.")


def suite_spec(args, model, evidence, gpu, workers, data):
    hashes = {name: sha256(path) for name, path in data.items()}
    return {"preset": args.model, "model": model["id"], "revision": model["revision"],
            "dtype": model["dtype"], "kv_cache_dtype": args.kv_cache_dtype, "workers": workers,
            "max_num_seqs": args.max_num_seqs, "budget_seconds": args.budget_seconds, "seeds": args.seeds,
            "target_f1": SETTINGS["target_f1"], "quantization_override": args.quantization,
            "checkpoint_sha256": evidence["config_sha256"], "dataset_sha256": hashes,
            "gpu": {key: gpu[key] for key in ("uuid", "driver", "versions", "python")},
            "git_commit": run_short(["git", "rev-parse", "HEAD"], cwd=ROOT),
            "tracked_diff_sha256": hashlib.sha256(
                subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=ROOT, timeout=30)).hexdigest()}


def check_manifest(path, spec):
    if path.exists():
        if json.loads(path.read_text()) != spec:
            raise ValueError(f"Settings or source differ from {path}; choose a new --label")
    else:
        write_json(path, spec)


def timed(args, model, evidence, gpu, env, workers, data):
    directory = suite_path(args, workers)
    check_manifest(directory / "quantization.json", suite_spec(args, model, evidence, gpu, workers, data))
    write_json(directory / "checkpoint.json", evidence)
    missing = [seed for seed in args.seeds if not seed_completed(directory / f"seed_{seed}", not args.skip_heldout)]
    if not missing:
        print(f"All timed seeds already complete: {directory}", flush=True)
    else:
        for name in ("server.log", "server.launch.json", "server.startup.json", "server.smoke.json", "server.host.json"):
            rotate(directory / name)
        with server(args, model, directory, env) as runtime:
            trial_env = {**env, "HPML_MODEL": model["id"], "HPML_WORKERS": str(workers),
                         "HPML_MAX_NUM_SEQS": str(args.max_num_seqs), "HPML_PORT": str(args.port),
                         "HPML_GPU": str(args.gpu), "HPML_PYTHON": sys.executable,
                         "HPML_FIXED_BUDGET": "1",
                         "HPML_EXPERIMENT": directory.name, "HPML_WEIGHTS_GIB": str(runtime["model_weight_gib"]),
                         "HPML_SKIP_HELDOUT": "1" if args.skip_heldout else "0", "HPML_HELDOUT_TIMEOUT": "300"}
            if not args.skip_heldout:
                trial_env["HPML_HELDOUT_DATA"] = data["kpi_heldout.npz"]
            for seed in missing:
                seed_dir = directory / f"seed_{seed}"
                logfile = directory / f"seed_{seed}.launcher.log"
                rotate(seed_dir)
                rotate(logfile)
                checked_process(command("bash", SG / "run_baseline.sh", directory / "server.launch.json",
                                        seed, args.budget_seconds, seed_dir), logfile, trial_env,
                                args.budget_seconds + 480)
                if not seed_completed(seed_dir, not args.skip_heldout):
                    raise ValueError(f"Seed {seed} is incomplete. See {seed_dir}/heldout.log or {logfile}")
                wait_idle(args)
            (directory / "server_metrics_final.txt").write_bytes(api(args.api + "/metrics"))
    summarize_suite(directory, args.budget_seconds, args.seeds, SETTINGS["target_f1"])
    print(f"Timed suite: {directory}")


def profile(args, model, evidence, gpu, env, workers, data):
    directory = suite_path(args, workers)
    spec = suite_spec(args, model, evidence, gpu, workers, data)
    # profiling can be run before the timed suite and shares its evidence directory
    check_manifest(directory / "quantization.json", spec)
    write_json(directory / "checkpoint.json", evidence)
    profile_dir = directory / "diagnostic_profile"
    attempt = {"worker_count": workers, "seed": args.seeds[0], "seconds": args.profile_seconds}
    record = profile_dir / "complete.json"
    if record.is_file() and json.loads(record.read_text()) == attempt:
        print(f"Profile already complete: {profile_dir}")
        return
    for name in ("diagnostic_profile", "profile_server.log", "profile_server.launch.json",
                 "profile_server.startup.json", "profile_server.smoke.json", "profile_server.host.json"):
        rotate(directory / name)
    profile_dir.mkdir()
    with server(args, model, directory, env, profile=True):
        checked_process(profile_command(args, model, workers, directory), profile_dir / "run.log", env, 810)
    checked_process(python(SG / "analyze_kernel_trace.py", profile_dir / "gpu_kernel_trace", "--profile-status",
                           profile_dir / "evolution/traces/gpu_profile_status.json",
                           "--output", profile_dir / "kernel_summary.json"), profile_dir / "kernel_analysis.log",
                    env, 120)
    write_json(record, attempt)
    print(f"GPU profile: {profile_dir}")


def sweep_path(args):
    return args.out / f"{args.label}{args.model}-sweep-cap{args.max_num_seqs}" / "sweep.json"


def verify_replay(args):
    if not args.replay.is_file():
        raise ValueError(f"Missing {args.replay}. Use the original checkpoint prompt/length export from Patrick, "
                         "or finish minimum first.")
    prompts, lengths = load_replay(args.replay)
    if (len(prompts), len(lengths)) != (SETTINGS["replay_prompts"], 231) and not args.alternate_replay:
        raise ValueError(f"Expected original 126 prompts and 231 length pairs, found {len(prompts)} and {len(lengths)}. "
                         "Use --alternate-replay and a separate --label for a changed workload.")


def sweep(args, model, evidence, gpu, env):
    output = sweep_path(args)
    directory = output.parent
    spec = {"model": model["id"], "revision": model["revision"], "dtype": model["dtype"],
            "kv_cache_dtype": args.kv_cache_dtype, "max_num_seqs": args.max_num_seqs,
            "quantization_override": args.quantization, "replay_sha256": sha256(args.replay),
            "alternate_replay": args.alternate_replay, "sizes": args.sizes,
            "warmup_seconds": args.warmup_seconds, "measure_seconds": args.measure_seconds,
            "gpu_uuid": gpu["uuid"], "driver": gpu["driver"]}
    check_manifest(directory / "quantization.json", spec)
    write_json(directory / "checkpoint.json", evidence)
    if output.is_file() and (directory / "complete.json").is_file():
        print(f"Sweep already complete: {output}")
        return
    for name in ("server.log", "server.launch.json", "server.startup.json", "server.smoke.json", "server.host.json",
                 "sweep.json", "sweep.log"):
        rotate(directory / name)
    with server(args, model, directory, env):
        checked_process(sweep_command(args, model, output), directory / "sweep.log", env,
                        120 + (len(args.sizes.split(",")) + 1) * (args.warmup_seconds + args.measure_seconds + 130))
    selection = json.loads(output.read_text())["recommendation"]
    if not selection["batch_size"]:
        raise ValueError(f"No clean trial. See {output}")
    write_json(directory / "complete.json", selection)
    print(f"Sweep candidates: {selection}", flush=True)


def selected_workers(args, model, gpu):
    if args.selected is not None:
        return args.selected
    source = sweep_path(args)
    if not (source.parent / "complete.json").is_file():
        raise ValueError("Finish a sweep or supply the measured concurrency with --selected")
    sweep_config = json.loads((source.parent / "quantization.json").read_text())
    expected = {"model": model["id"], "revision": model["revision"], "dtype": model["dtype"],
                "kv_cache_dtype": args.kv_cache_dtype, "quantization_override": args.quantization,
                "gpu_uuid": gpu["uuid"], "driver": gpu["driver"]}
    if any(sweep_config.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Sweep model or serving environment differs: {source}")
    selection = json.loads(source.read_text())["recommendation"]
    if selection["throughput_still_rising"]:
        print("The fastest tested point was the last clean point. Report this as the selected tested setting, "
              "and extend the sweep if the budget and capacity allow.", flush=True)
    return selection["batch_size"]


def pack(root, destination):
    if not root.is_dir():
        raise ValueError(f"Run directory does not exist: {root}")
    if destination.is_relative_to(root):
        raise ValueError("Archive destination must be outside the run directory")
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / f"thetaevolve-{timestamp()}.zip"
    skips = {"checkpoints", "__pycache__", "visualizations", "wandb"}
    skip_extensions = {".npz", ".safetensors", ".bin", ".env", ".npz.tmp"}
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as out:
        for path in sorted(root.rglob("*")):
            relative = path.relative_to(root)
            if (path.is_file() and not path.is_symlink() and not skips.intersection(relative.parts)
                    and not any(part.startswith(".") for part in relative.parts)
                    and path.suffix not in skip_extensions and not path.name.endswith(".tmp")):
                out.write(path, Path(root.name) / relative)
    with zipfile.ZipFile(archive) as out:
        if not out.namelist() or out.testzip():
            raise ValueError(f"Archive integrity check failed: {archive}")
    checksum = archive.with_suffix(".zip.sha256")
    checksum.write_text(f"{sha256(archive)}  {archive.name}\n")
    print(f"Archive: {archive}\nSHA-256 file: {checksum}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=sorted(GPU_STAGES | {"check", "download", "pack", "analyze", "wandb"}))
    parser.add_argument("--execute", action="store_true", help="Run the requested model download or paid GPU stage")
    parser.add_argument("--dry-run", action="store_true", help="Show the resolved plan without launching anything")
    parser.add_argument("--model", default="fp8", choices=PRESETS)
    parser.add_argument("--model-id")
    parser.add_argument("--revision")
    parser.add_argument("--quantization", choices=("compressed-tensors", "gptq", "gptq_marlin", "awq", "awq_marlin"))
    parser.add_argument("--dtype", choices=("bfloat16", "half", "auto"))
    parser.add_argument("--kv-cache-dtype", default="auto", choices=("auto", "fp8", "fp8_e4m3", "fp8_e5m2"))
    parser.add_argument("--workers", type=int, default=SETTINGS["workers"])
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--selected", type=int, help="Use a measured sweep selection supplied by the operator")
    parser.add_argument("--seeds", default=SETTINGS["seeds"], type=lambda s: [int(x) for x in s.split(",")])
    parser.add_argument("--budget-seconds", type=int, default=SETTINGS["budget_seconds"])
    parser.add_argument("--profile-seconds", type=float, default=SETTINGS["profile_seconds"])
    parser.add_argument("--startup-timeout", type=int, default=300)
    parser.add_argument("--download-timeout", type=int, default=1800)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--label", default="")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--cache", type=Path, default=Path(os.environ.get("HF_HUB_CACHE",
                        Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub")))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--skip-heldout", action="store_true")
    parser.add_argument("--replay", type=Path, default=Path.home() / "thetaevolve-replay.json")
    parser.add_argument("--alternate-replay", action="store_true")
    parser.add_argument("--sizes", default=",".join(str(s) for s in SETTINGS["sweep_sizes"]))
    parser.add_argument("--warmup-seconds", type=float, default=SETTINGS["sweep_warmup_seconds"])
    parser.add_argument("--measure-seconds", type=float, default=SETTINGS["sweep_measure_seconds"])
    parser.add_argument("--archive-dir", type=Path, default=Path.home() / "thetaevolve-archives")
    parser.add_argument("stage_args", nargs="*", help="Extra analyze or W&B arguments follow --")
    args, extra = parser.parse_known_args(argv)
    if extra and args.stage not in {"analyze", "wandb"}:
        parser.error(f"Unrecognized arguments: {' '.join(extra)}")
    args.stage_args.extend(extra)
    if args.stage_args and args.stage not in {"analyze", "wandb"}:
        parser.error("Only analyze and wandb forward extra arguments")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{0,40}", args.label):
        parser.error("--label allows letters, numbers, - and _")
    args.label = args.label + "-" if args.label else ""
    if args.max_num_seqs is None:
        args.max_num_seqs = 1 if args.workers == 1 and args.stage not in {"sweep", "recommended"} else SETTINGS["max_num_seqs"]
    if (not 1 <= args.workers <= args.max_num_seqs or args.gpu < 0
            or not 1024 <= args.port <= 65535 or not 1 <= args.max_num_seqs <= 256):
        parser.error("Check --gpu, --port, --workers, and --max-num-seqs")
    if args.selected is not None and not 1 <= args.selected <= args.max_num_seqs:
        parser.error("--selected must fit the server cap")
    if (not args.seeds or len(args.seeds) != len(set(args.seeds)) or min(args.seeds) < 0
            or min(args.budget_seconds, args.profile_seconds, args.startup_timeout,
                   args.download_timeout, args.measure_seconds) <= 0 or args.warmup_seconds < 0):
        parser.error("Use unique nonnegative seeds, a nonnegative warm-up, and positive budgets/timeouts")
    if args.alternate_replay and not args.label:
        parser.error("--alternate-replay requires a separate --label")
    args.out = args.out.expanduser().resolve()
    args.cache = args.cache.expanduser().resolve()
    args.api = f"http://127.0.0.1:{args.port}"
    args.replay = args.replay.expanduser().resolve()
    return args


def interrupt(_signum, _frame):
    raise KeyboardInterrupt


def main(argv=None):
    args = parse_args(argv)
    try:
        model = model_options(args)
        if args.dry_run or (args.stage in GPU_STAGES | {"download"} and not args.execute):
            preview(args, model)
            return 0
        if args.stage == "pack":
            pack(args.out, args.archive_dir.expanduser().resolve())
            return 0
        if args.stage == "analyze":
            return subprocess.call(python(HERE / "analyze.py", *args.stage_args), cwd=ROOT)
        if args.stage == "wandb":
            return subprocess.call(python(SG / "upload_wandb.py", *args.stage_args), cwd=ROOT)
        if args.stage == "check":
            print(f"Python {platform.python_version()} · {platform.system()} · source {ROOT}")
            verify_data(args, required=False, need_heldout=not args.skip_heldout)
            if shutil.which("nvidia-smi"):
                info = gpu_status(args)
                print(json.dumps(info, indent=2))
                assert_gpu_available(args, info)
            else:
                print("CPU environment. GPU and vLLM checks run on the L4 VM.")
            if args.replay.is_file():
                verify_replay(args)
                print(f"Replay present: {args.replay}")
            else:
                print(f"Replay missing: {args.replay} (needed for sweep/recommended)")
            return 0
        args.out.mkdir(parents=True, exist_ok=True)
        if args.stage == "download":
            load_model(args, model)
            return 0
        if args.stage in {"sweep", "recommended"}:
            verify_replay(args)
        if (args.stage in {"optimized", "profile-opt"} and args.selected is None
                and not (sweep_path(args).parent / "complete.json").is_file()):
            raise ValueError("Finish a sweep or supply its measured concurrency with --selected")
        data = verify_data(args, install=True, need_heldout=not args.skip_heldout) if args.stage not in {"smoke", "sweep"} else {}
        if shutil.disk_usage(args.out).free < 2 * 1024**3:
            raise ValueError(f"Keep at least 2 GiB free for logs and traces in {args.out}")
        gpu = gpu_status(args)
        with gpu_lock(gpu):
            assert_gpu_available(args, gpu)
            model, evidence = load_model(args, model)
            env = {**os.environ, "HF_HUB_CACHE": str(args.cache), "HF_HUB_OFFLINE": "1"}
            if args.stage == "smoke":
                directory = args.out / f"{args.label}{args.model}-smoke-{timestamp()}"
                directory.mkdir()
                write_json(directory / "checkpoint.json", evidence)
                with server(args, model, directory, env):
                    print(f"Smoke evidence: {directory}")
            if args.stage in {"fixed", "minimum", "recommended"}:
                timed(args, model, evidence, gpu, env, args.workers, data)
            if args.stage in {"profile", "minimum", "recommended"}:
                profile(args, model, evidence, gpu, env, args.workers, data)
            if args.stage in {"sweep", "recommended"}:
                sweep(args, model, evidence, gpu, env)
            if args.stage in {"optimized", "profile-opt", "recommended"}:
                workers = selected_workers(args, model, gpu)
                if args.stage in {"optimized", "recommended"}:
                    timed(args, model, evidence, gpu, env, workers, data)
                if args.stage in {"profile-opt", "recommended"}:
                    profile(args, model, evidence, gpu, env, workers, data)
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Existing artifacts can be inspected or resumed.", file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, subprocess.SubprocessError, metadata.PackageNotFoundError) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    raise SystemExit(main())
