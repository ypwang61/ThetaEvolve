"""Upload a finished suite to Weights & Biases, one W&B run per seed.

Usage:
  python upload_wandb.py <suite_dir> --configuration baseline --dry-run     # show what would be sent
  python upload_wandb.py <suite_dir> --configuration baseline --offline     # write locally, send nothing
  python upload_wandb.py <suite_dir> --configuration baseline --project <p> [--entity <team>]

Everything is read from files the run already wrote, after the run has ended, so
uploading cannot affect a timed run. Seeds of one configuration share a W&B group.

Metric names are split by what they are for:
  summary/...     did the run get faster, and did quality hold (compare across configurations)
  diagnostic/...  where the time went inside this run (find the bottleneck)
  progress/, requests/, gpu/, server/, timeline/   series over elapsed seconds

Not sent: file paths, the launch command lines, host and user names, the git remote,
and the source code. The evolved detector is sent only with --include-best-program.
"""

import argparse
import json
import re
import sys
from pathlib import Path

GENERATION, GRADING = "llm_generate", "candidate_evaluation"
# Series read from the sampled counters in loop_trace.json, averaged per second.
COUNTERS = {
    "GPU utilization %": "gpu/utilization_percent",
    "GPU memory-controller utilization %": "gpu/memory_controller_utilization_percent",
    "GPU memory used MiB": "gpu/memory_used_mib",
    "GPU power W": "gpu/power_watts",
    "vLLM requests_running": "server/requests_running",
    "vLLM requests_waiting": "server/requests_waiting",
    "vLLM kv_cache_usage": "server/kv_cache_usage",
    "vLLM generation tokens/s": "server/generation_tokens_per_second",
    "vLLM inter-token latency ms": "server/inter_token_latency_ms",
    "vLLM time to first token ms": "server/time_to_first_token_ms",
}


def _load(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def _flag(command, name, default=None):
    """Value following --name in a command line, True for a bare flag, else default."""
    if name not in command:
        return default
    index = command.index(name)
    following = command[index + 1] if index + 1 < len(command) else "--"
    return True if following.startswith("--") else following


def server_config(launch):
    """The serving settings that differ between configurations, without paths or host details."""
    command = (launch or {}).get("command") or []
    compilation = _flag(command, "--compilation-config")
    try:
        compilation = json.loads(compilation) if isinstance(compilation, str) else compilation
    except ValueError:
        pass
    return {
        "model": _flag(command, "--model"),
        "model_revision": _flag(command, "--revision"),
        "dtype": _flag(command, "--dtype"),
        "quantization": _flag(command, "--quantization"),
        "max_num_seqs": int(_flag(command, "--max-num-seqs", 0)) or None,
        "max_model_len": int(_flag(command, "--max-model-len", 0)) or None,
        "prefix_caching": "--enable-prefix-caching" in command,
        "chunked_prefill": "--enable-chunked-prefill" in command,
        "eager_execution": "--enforce-eager" in command,
        "compilation_config": compilation,
        "speculative_config": _flag(command, "--speculative-config"),
        "kv_cache_dtype": _flag(command, "--kv-cache-dtype"),
        "attention_backend": ((launch or {}).get("environment") or {}).get("VLLM_ATTENTION_BACKEND"),
        "vllm": (launch or {}).get("vllm"),
        "gpu": ((launch or {}).get("gpu") or "").split(",")[0] or None,
    }


def _series(events, origin, budget):
    """Rows of {elapsed_seconds, metric: value}, sorted by time and ending at the budget."""
    rows = []
    limit = budget if budget is not None else float("inf")

    def elapsed(ts):
        return (ts - origin) / 1e6

    # Sampled counters, averaged into one-second rows.
    buckets = {}
    for event in events:
        metric = COUNTERS.get(event.get("name")) if event.get("ph") == "C" else None
        if metric and event.get("args"):
            second = int(elapsed(event["ts"]))
            if 0 <= second < limit:
                buckets.setdefault(second, {}).setdefault(metric, []).append(next(iter(event["args"].values())))
    for second, metrics in buckets.items():
        row = {"elapsed_seconds": float(second)}
        row.update({metric: sum(values) / len(values) for metric, values in metrics.items()})
        rows.append(row)

    spans = sorted((e for e in events if e.get("ph") == "X"), key=lambda e: e["ts"] + e["dur"])
    counts = {"requests": 0, "completion_tokens": 0, "graded": 0, "valid": 0, "discarded": 0}
    for event in spans:
        finished = elapsed(event["ts"] + event["dur"])
        if finished > limit:
            continue
        args = event.get("args") or {}
        if event["name"] == "llm_request":
            seconds, tokens = event["dur"] / 1e6, args.get("completion_tokens") or 0
            counts["requests"] += 1
            counts["completion_tokens"] += tokens
            rows.append({
                "elapsed_seconds": finished, "requests/seconds": seconds,
                "requests/prompt_tokens": args.get("prompt_tokens"), "requests/completion_tokens": tokens,
                "requests/output_tokens_per_second": tokens / seconds if seconds else None,
                "progress/llm_requests": counts["requests"],
                "progress/completion_tokens": counts["completion_tokens"],
            })
        elif event["name"] == GRADING:
            rows.append({"elapsed_seconds": finished, "requests/grading_seconds": event["dur"] / 1e6})
        elif event["name"] == "iteration_result":
            outcome = args.get("outcome")
            if outcome == "graded":
                counts["graded"] += 1
                counts["valid"] += bool(args.get("valid"))
            elif outcome == "discarded":
                counts["discarded"] += 1
            point = args.get("elapsed_seconds", finished)
            rows.append({
                "elapsed_seconds": point, "progress/best_search_f1": args.get("best_score"),
                "progress/candidate_f1": args.get("score") if outcome == "graded" and args.get("valid") else None,
                "progress/programs_graded": counts["graded"], "progress/programs_valid": counts["valid"],
                "progress/replies_discarded": counts["discarded"],
            })
    # Carry the last best F1 to the end of the budget so curves from different runs end together.
    best = [row for row in rows if row.get("progress/best_search_f1") is not None]
    if best and budget is not None:
        rows.append({"elapsed_seconds": float(budget), "progress/best_search_f1": best[-1]["progress/best_search_f1"]})
    for row in rows:
        for key in [key for key, value in row.items() if value is None]:
            del row[key]
    return sorted(rows, key=lambda row: row["elapsed_seconds"])


def build_run(seed_dir, configuration, suite_name, target_f1=None, server_startup=None):
    """Everything one seed contributes: name, config, summary numbers and series."""
    seed_dir = Path(seed_dir)
    summary_file = _load(seed_dir / "summary.json") or {}
    meta = summary_file.get("run") or _load(seed_dir / "evolution/run_metadata.json") or {}
    trace = summary_file.get("trace_summary") or _load(seed_dir / "evolution/trace_summary.json") or {}
    best = (summary_file.get("best") or {}).get("metrics") or {}
    seed, budget = meta.get("seed"), meta.get("budget_seconds")
    commit = seed_dir / "git_commit.txt"

    config = {
        "configuration": configuration, "suite": suite_name, "seed": seed,
        "budget_seconds": budget, "target_search_f1": target_f1,
        "loop_workers": meta.get("workers"), "max_tokens": meta.get("max_tokens"),
        "warmup_outside_budget": meta.get("warmup_outside_budget"),
        "git_commit": commit.read_text().strip() if commit.exists() else None,
        "data_sha256": meta.get("data_sha256"),
        "software": _load(seed_dir / "software_versions.json"),
        "host": _load(seed_dir / "host.json"),
        "server": server_config(_load(seed_dir / "server_launch.json")),
        "summary_stops_at_deadline": "window" in trace,
    }

    stages = trace.get("stages") or {}
    share = lambda name: (stages.get(name) or {}).get("share_of_wall")
    latency = trace.get("serving_latency") or {}
    mean = lambda name: (latency.get(name) or {}).get("mean_seconds")
    llm, programs, gpu = trace.get("llm") or {}, trace.get("programs") or {}, trace.get("gpu") or {}
    limit = trace.get("hardware_limit") or {}
    curve = trace.get("best_f1_curve") or []
    to_target = next((p["elapsed_seconds"] for p in sorted(curve, key=lambda p: p["elapsed_seconds"])
                      if target_f1 is not None and p["elapsed_seconds"] <= (budget or float("inf"))
                      and p["best_f1"] >= target_f1), None)
    generation, grading = share(GENERATION), share(GRADING)
    peak = gpu.get("peak_memory_used_mib")

    heldout = ((_load(seed_dir / "heldout.json") or summary_file.get("heldout") or {}).get("pooled")) or {}
    summary = {
        # Did it get faster, and did quality hold.
        "summary/best_search_f1": best.get("combined_score", trace.get("final_best_f1")),
        "summary/precision": best.get("precision"), "summary/recall": best.get("recall"),
        "summary/heldout_f1": heldout.get("f1"), "summary/heldout_precision": heldout.get("precision"),
        "summary/heldout_recall": heldout.get("recall"),
        "summary/reached_target": to_target is not None if target_f1 is not None else None,
        "summary/target_status": ("hit" if to_target is not None else "miss") if curve and target_f1 is not None else "unknown",
        "summary/seconds_to_target_f1": to_target,
        "summary/output_tokens_per_second": llm.get("output_tokens_per_second_while_generating"),
        "summary/output_tokens_per_second_of_run": llm.get("output_tokens_per_second_of_wall"),
        "summary/time_to_first_token_seconds": mean("time_to_first_token"),
        "summary/inter_token_latency_seconds": mean("inter_token_latency"),
        "summary/request_seconds": mean("end_to_end_latency"),
        "summary/llm_requests": programs.get("llm_requests"),
        "summary/programs_graded": programs.get("graded"),
        "summary/programs_valid": programs.get("valid"),
        "summary/programs_distinct_valid": programs.get("distinct_valid_programs"),
        "summary/valid_programs_per_hour": programs.get("valid_programs_per_hour"),
        "summary/peak_gpu_memory_gib": peak / 1024 if peak else None,
        "summary/server_startup_seconds": (server_startup or {}).get("startup_seconds"),
        # Where the time went.
        "diagnostic/share_of_run_generating": generation,
        "diagnostic/share_of_run_grading": grading,
        "diagnostic/share_of_run_other": (
            max(0.0, 1 - generation - grading) if generation is not None and grading is not None else None),
        "diagnostic/request_queue_seconds": mean("queue_time"),
        "diagnostic/request_prefill_seconds": mean("prefill_time"),
        "diagnostic/request_decode_seconds": mean("decode_time"),
        "diagnostic/decode_tokens_per_second": limit.get("decode_tokens_per_s"),
        "diagnostic/tokens_per_decode_step": limit.get("tokens_per_decode_step"),
        "diagnostic/weight_gb_read_per_second": limit.get("weight_bytes_moved_gb_per_s"),
        "diagnostic/gpu_utilization_percent": gpu.get("mean_utilization_percent"),
        "diagnostic/gpu_utilization_during_requests_percent": gpu.get("mean_utilization_during_llm_requests"),
        "diagnostic/gpu_utilization_outside_requests_percent": gpu.get("mean_utilization_outside_llm_requests"),
        "diagnostic/replies_discarded": programs.get("replies_discarded"),
        "diagnostic/programs_failed_to_run": programs.get("failed_to_run"),
        "diagnostic/replies_truncated_at_max_tokens": llm.get("truncated_at_max_tokens"),
        "diagnostic/prompt_tokens": llm.get("prompt_tokens"),
        "diagnostic/completion_tokens": llm.get("completion_tokens"),
    }
    # Per-stage totals as plain numbers; a W&B table would record a local file path.
    for name, row in stages.items():
        summary[f"diagnostic/stage_seconds/{name}"] = row.get("total_seconds")
        summary[f"diagnostic/stage_share_of_run/{name}"] = row.get("share_of_wall")
        summary[f"diagnostic/stage_median_seconds/{name}"] = row.get("median_seconds")
    summary = {key: value for key, value in summary.items() if value is not None}

    events = (_load(seed_dir / "evolution/loop_trace.json") or {}).get("traceEvents") or []
    origin = next((e["ts"] - e["args"]["elapsed_seconds"] * 1e6 for e in events
                   if e.get("name") == "iteration_result" and (e.get("args") or {}).get("elapsed_seconds") is not None),
                  None)
    history = _series(events, origin, budget) if origin is not None else []
    for row in trace.get("timeline") or []:
        entry = {"elapsed_seconds": float(row["from_second"] + 60),
                 "timeline/output_tokens_per_second": row.get("output_tokens_per_second_while_generating"),
                 "timeline/requests_finished": row.get("requests_finished"),
                 "timeline/gpu_utilization_percent": row.get("mean_gpu_utilization_percent"),
                 "timeline/time_to_first_token_seconds": row.get("mean_time_to_first_token_seconds"),
                 "timeline/inter_token_latency_seconds": row.get("mean_inter_token_latency_seconds")}
        history.append({key: value for key, value in entry.items() if value is not None})
    history.sort(key=lambda row: row["elapsed_seconds"])

    manifest = _load(seed_dir.parent / "quantization.json") or {}
    config["run_type"] = "timed_run"
    config["model_revision"] = config["server"]["model_revision"]
    config["quantization"] = (server_startup or {}).get("runtime_method", config["server"]["quantization"] or "none")
    config["heldout_sha256"] = ((_load(seed_dir / "heldout.json") or summary_file.get("heldout")) or {}).get("data_sha256")
    if manifest:
        config["checkpoint_sha256"] = manifest.get("checkpoint_sha256")
        summary.update({key: value for key, value in {
            "summary/model_weight_gib": (server_startup or {}).get("model_weight_gib"),
            "summary/kv_cache_tokens": (server_startup or {}).get("kv_cache_tokens"),
            "summary/output_tokens_per_second_of_budget": (llm["completion_tokens"] / budget
                                                           if budget and "completion_tokens" in llm else None),
            "summary/valid_candidates_per_minute_of_budget": (programs["valid"] * 60 / budget
                                                               if budget and "valid" in programs else None),
        }.items() if value is not None})
    return {
        "name": f"{configuration}-seed{seed}", "id": re.sub(r"[^A-Za-z0-9_-]", "-", f"{suite_name}-seed{seed}"),
        "group": configuration, "job_type": "timed_run", "config": config, "summary": summary, "history": history,
        "best_program": seed_dir / "evolution/best/best_program.py",
    }


def build_kernel_profile(suite_dir, configuration, suite_name):
    """The separate, untimed kernel-profile run, if the suite has one."""
    kernel = _load(Path(suite_dir) / "diagnostic_profile/kernel_summary.json")
    if not kernel:
        return None
    families = kernel.get("kernel_time_share_by_family") or {}
    summary = {
        "diagnostic/kernel_window_seconds": kernel.get("window_seconds"),
        "diagnostic/gpu_busy_fraction": kernel.get("gpu_busy_fraction"),
        "diagnostic/gpu_idle_between_kernels_fraction": kernel.get("gpu_idle_between_kernels_fraction"),
        "diagnostic/kernel_launches_per_second": kernel.get("kernel_launches_per_second"),
    }
    summary.update({f"diagnostic/kernel_share/{name}": value for name, value in families.items()})
    directory = Path(suite_dir) / "diagnostic_profile/gpu_kernel_trace"
    launch = server_config(_load(directory / "server_launch.json"))
    effective = _load(Path(suite_dir) / "profile_server.startup.json") or {}
    return {
        "name": f"{configuration}-kernel-profile", "group": configuration, "job_type": "kernel_profile",
        "id": re.sub(r"[^A-Za-z0-9_-]", "-", f"{suite_name}-kernel-profile"),
        "config": {"configuration": configuration, "suite": suite_name,
                   "run_type": "kernel_profile", "server": launch,
                   "model_revision": launch["model_revision"],
                   "quantization": effective.get("runtime_method", launch["quantization"]),
                   "note": "Profiler on, not timed. Do not compare its speed with timed runs.",
                   "recording": kernel.get("recording"),
                   "top_kernels": [{"kernel": k.get("name"), "share_of_kernel_time": k.get("share")}
                                   for k in kernel.get("top_kernels") or []]},
        "summary": {key: value for key, value in summary.items() if value is not None}, "history": [],
        "best_program": None,
        "trace_paths": sorted(directory.glob("*.pt.trace.json*")),
    }


def build_suite(suite_dir, configuration):
    suite_dir = Path(suite_dir)
    cross = _load(suite_dir / "baseline_summary.json") or {}
    runs = [build_run(seed_dir, configuration, suite_dir.name, cross.get("target_search_f1"), cross.get("server_startup"))
            for seed_dir in sorted(suite_dir.glob("seed_*")) if seed_dir.is_dir()
            and re.fullmatch(r"seed_\d+", seed_dir.name)]
    profile = build_kernel_profile(suite_dir, configuration, suite_dir.name)
    return runs + ([profile] if profile else [])


def upload(payload, project, entity=None, offline=False, directory=None, include_best_program=False,
           include_traces=False, analysis_dir=None):
    import wandb

    # Post-hoc upload: W&B must not record this machine, this script or the repository.
    settings = wandb.Settings(
        disable_git=True, save_code=False, disable_code=True, disable_job_creation=True,
        x_disable_meta=True, x_disable_stats=True, x_disable_machine_info=True, x_save_requirements=False,
        console="off", host="single-gpu-vm", username="uploader",
        program="upload_wandb.py", program_relpath="upload_wandb.py",
    )
    run = wandb.init(
        project=project, entity=entity, id=payload["id"], name=payload["name"], group=payload["group"],
        job_type=payload["job_type"], config=payload["config"], mode="offline" if offline else "online",
        dir=str(directory) if directory else None, settings=settings, resume=None if offline else "never",
    )
    run.define_metric("elapsed_seconds")
    for prefix in ("progress", "requests", "gpu", "server", "timeline"):
        run.define_metric(f"{prefix}/*", step_metric="elapsed_seconds")
    for row in payload["history"]:
        run.log(row)
    run.summary.update(payload["summary"])
    program = payload.get("best_program")
    if include_best_program and program and Path(program).exists():
        artifact = wandb.Artifact(f"best-program-{payload['id']}", type="detector")
        artifact.add_file(str(program), name="best_program.py")
        run.log_artifact(artifact)
    if include_traces and payload.get("trace_paths"):
        artifact = wandb.Artifact(f"gpu-traces-{payload['id']}", type="profiler-trace")
        for path in payload["trace_paths"]:
            artifact.add_file(str(path), name=path.name)
        run.log_artifact(artifact)
    if analysis_dir:
        artifact = wandb.Artifact(f"analysis-{payload['id']}", type="benchmark-analysis")
        for name in ("per_seed.csv", "aggregate.csv", "matched_aggregate.csv", "sweep.csv",
                     "kernel_profiles.csv", "analysis_status.json"):
            path = analysis_dir / name
            if path.is_file():
                artifact.add_file(str(path), name=name)
        if (analysis_dir / "figures").is_dir():
            artifact.add_dir(str(analysis_dir / "figures"), name="figures")
        run.log_artifact(artifact)
    run.finish()


def describe(payload):
    """Plain-text account of one run's upload, for --dry-run."""
    keys = sorted({key for row in payload["history"] for key in row if key != "elapsed_seconds"})
    lines = [f"{payload['name']}  (group {payload['group']}, {payload['job_type']}, id {payload['id']})",
             "  config: " + json.dumps(payload["config"], sort_keys=True),
             f"  summary values: {len(payload['summary'])}"]
    lines += [f"    {key} = {value}" for key, value in sorted(payload["summary"].items())]
    lines.append(f"  series: {len(payload['history'])} rows over {len(keys)} metrics")
    lines += [f"    {key}: {sum(key in row for row in payload['history'])} points" for key in keys]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--configuration", required=True, help="Label shared by the seeds, e.g. baseline, batching")
    parser.add_argument("--project", default="thetaevolve-single-gpu")
    parser.add_argument("--entity", help="W&B user or team that owns the project")
    parser.add_argument("--offline", action="store_true", help="Write the W&B files locally; send with `wandb sync`")
    parser.add_argument("--dir", type=Path, help="Where W&B keeps its local files (default: <suite>/..)")
    parser.add_argument("--dry-run", action="store_true", help="Print what would be sent; W&B is not imported")
    parser.add_argument("--include-best-program", action="store_true", help="Also upload each seed's best detector")
    parser.add_argument("--include-traces", action="store_true", help="Attach raw GPU profiler traces")
    parser.add_argument("--analysis-dir", type=Path, help="Attach generated comparison tables/figures to the first run")
    parser.add_argument("--run-id", help="Only publish the listed run ID after inspecting a partial upload")
    args = parser.parse_args(argv)
    payloads = build_suite(args.suite, args.configuration)
    if args.run_id:
        payloads = [payload for payload in payloads if payload["id"] == args.run_id]
    if args.analysis_dir and not (args.analysis_dir / "aggregate.csv").is_file():
        parser.error("--analysis-dir must point to a completed offline analysis")
    if not payloads:
        print(f"No seed_* runs found in {args.suite}", file=sys.stderr)
        return 1
    if args.dry_run:
        print("\n\n".join(describe(payload) for payload in payloads))
        return 0
    directory = args.dir or args.suite.resolve().parent
    directory.mkdir(parents=True, exist_ok=True)
    for index, payload in enumerate(payloads):
        upload(payload, args.project, args.entity, args.offline, directory, args.include_best_program,
               args.include_traces, args.analysis_dir if index == 0 else None)
        print(f"{'Wrote' if args.offline else 'Uploaded'} {payload['name']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
