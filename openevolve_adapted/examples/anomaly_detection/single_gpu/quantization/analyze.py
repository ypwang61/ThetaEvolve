"""Read archived ThetaEvolve suites and produce report-ready CPU analysis."""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics as stats
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

TARGET = 0.5
PRIMARY = ("output_tps", "valid_per_min", "target_seconds", "search_f1", "heldout_f1", "heldout_precision",
           "heldout_recall", "ttft_s", "tpot_s", "itl_ms", "prefill_s", "decode_s", "peak_kv_pct",
           "weight_gib", "peak_gpu_mib", "kv_tokens", "gpu_mean_pct", "preemptions", "gpu_energy_wh",
           "cost_usd", "usd_per_valid", "usd_per_million_output_tokens")
LOWER = {"target_seconds", "ttft_s", "tpot_s", "itl_ms", "prefill_s", "decode_s", "weight_gib",
         "peak_gpu_mib", "preemptions", "gpu_energy_wh", "cost_usd", "usd_per_valid", "usd_per_million_output_tokens"}
CONTROLS = ("data_hashes", "heldout_sha256", "budget_s", "quantization", "revision", "model", "workers",
            "scheduler_cap", "dtype", "kv_dtype", "driver", "vllm", "torch", "transformers", "attention",
            "chunked_prefill", "prefix_cache_disabled", "context", "max_batched_tokens", "eager")


def load(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def flag(cmd, key):
    return cmd[cmd.index(key) + 1] if key in cmd else None


def number(value):
    try:
        val = float(value)
        return val if math.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def divide(top, bottom):
    return top / bottom if top is not None and bottom else None


def percentile(values, q, minimum):
    ordered = sorted(values)
    if len(ordered) < minimum:
        return None
    pos = q * (len(ordered) - 1)
    low, high = math.floor(pos), math.ceil(pos)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def read_samples(path, origin, budget):
    if not path.is_file():
        return []
    with path.open(newline="") as stream:
        return [row for row in csv.DictReader(stream)
                if origin is None or origin - 1 <= float(row["epoch_seconds"]) <= origin + budget]


def samples(rows, key):
    return [value for row in rows if (value := number(row.get(key))) is not None]


def counter(rows, key):
    series = samples(rows, key)
    return series[-1] - series[0] if len(series) > 1 and series[-1] >= series[0] else None


def log_evidence(path):
    text = path.read_text(errors="replace") if path.is_file() else ""
    matches = {
        "weight_gib": (r"Model loading took ([\d.]+) GiB", float),
        "model_load_s": (r"Model loading took [\d.]+ GiB and ([\d.]+) seconds", float),
        "kv_tokens": (r"GPU KV cache size: ([\d,]+) tokens", lambda t: int(t.replace(",", ""))),
        "chunked_prefill": (r"chunked_prefill_enabled=(True|False)", lambda t: t == "True"),
    }
    return {key: convert(m[1]) for key, (pattern, convert) in matches.items() if (m := re.search(pattern, text))}


def configuration(suite):
    return {"baseline_suite_20261122_v2": "bf16-w1", "batch34_suite_20261210": "bf16-w34"}.get(suite.name, suite.name)


def trace_progress(events, origin, budget, curve):
    if origin is None:
        return [(p["elapsed_seconds"], None, p["best_f1"]) for p in curve], []
    outcomes = [e["args"] for e in events if e.get("name") == "iteration_result"
                and 0 <= e.get("args", {}).get("elapsed_seconds", -1) <= budget]
    progress, evaluated = [], 0
    for point in sorted(outcomes, key=lambda p: p["elapsed_seconds"]):
        evaluated += point.get("outcome") == "graded"
        if point.get("best_score") is not None:
            progress.append((point["elapsed_seconds"], evaluated, point["best_score"]))
    request_times = [e["dur"] / 1e6 for e in events if e.get("name") == "llm_request" and e.get("ph") == "X"
                     and 0 <= e["ts"] / 1e6 + e["dur"] / 1e6 - origin <= budget]
    return progress, request_times


def seed_result(seed_dir, source, hourly, backfill):
    suite = seed_dir.parent
    s = load(seed_dir / "summary.json")
    run, best, trace = (s.get(key) or {} for key in ("run", "best", "trace_summary"))
    if run.get("mode") != "benchmark" or run.get("exit_code") not in (0, 124) or not best:
        return None
    launch = load(seed_dir / "server_launch.json", {})
    env, cmd = launch.get("environment", {}), launch.get("command", [])
    if launch.get("profiler_enabled") or env.get("VLLM_TORCH_PROFILER_DIR"):
        raise ValueError(f"Profiler-enabled timed input: {seed_dir}")
    startup = load(suite / "server.startup.json", {})
    software = load(seed_dir / "software_versions.json", {})
    model, workers, seed = run["model"], run["workers"], run["seed"]
    label = configuration(suite)
    budget, wall = run["budget_seconds"], run.get("wall_seconds_including_cleanup")
    expected_best = best.get("metrics", {}).get("combined_score")
    curve = sorted((p for p in trace.get("best_f1_curve", []) if 0 <= p["elapsed_seconds"] <= budget),
                   key=lambda p: p["elapsed_seconds"])
    reached = next((p["elapsed_seconds"] for p in curve if p["best_f1"] >= TARGET), None)
    heldout = load(seed_dir / "heldout.json") or s.get("heldout")
    provenance = "archived seed score" if heldout else None
    if (seed_dir / "heldout_source.txt").is_file():
        provenance = (seed_dir / "heldout_source.txt").read_text().strip()
    if not heldout and backfill and label == "bf16-w1":
        heldout = load(backfill / f"seed_{seed}.json")
        if heldout:
            winner = seed_dir / "evolution/best/best_program.py"
            if hashlib.sha256(winner.read_bytes()).hexdigest() != heldout["program_sha256"]:
                raise ValueError(f"Held-out backfill belongs to a different detector for {label} seed {seed}")
            provenance = "verified CPU backfill"
    heldout = heldout or {}
    pooled = heldout.get("pooled", {})
    in_window = curve[-1]["best_f1"] if curve else None
    same_winner = in_window is not None and expected_best is not None and abs(in_window - expected_best) <= 1e-10
    scored = pooled if same_winner else {}
    events = (load(seed_dir / "evolution/loop_trace.json", {}) or {}).get("traceEvents", [])
    origin = next((e["ts"] / 1e6 - e["args"]["elapsed_seconds"] for e in events
                   if e.get("name") == "iteration_result" and "elapsed_seconds" in e.get("args", {})), None)
    progress, request_times = trace_progress(events, origin, budget, curve)
    trace_dir = seed_dir / "evolution/traces"
    server = read_samples(trace_dir / "vllm_metrics.csv", origin, budget)
    device = read_samples(trace_dir / "gpu_samples.csv", origin, budget)
    watts = [(float(row["epoch_seconds"]), float(row["gpu_power_watts"])) for row in device
             if number(row.get("gpu_power_watts")) is not None]
    energy = (sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(watts, watts[1:])
                  if 0 < b[0] - a[0] < 3) / 3600 if len(watts) > 1 and origin is not None else None)
    lat, counts, llm, gpu, stages = (trace.get(k) or {} for k in ("serving_latency", "programs", "llm", "gpu", "stages"))
    weight = log_evidence(suite / "server.log")
    checkpoint = load(suite / "checkpoint.json", {})
    gpu_info = str(launch.get("gpu", "")).split(",")
    driver = gpu_info[2].strip() if len(gpu_info) == 3 else None

    def latency(key):
        return (lat.get(key) or {}).get("mean_seconds")

    kv = samples(server, "kv_cache_usage")
    inter = latency("inter_token_latency")
    valid, outputs, inputs = counts.get("valid"), llm.get("completion_tokens"), llm.get("prompt_tokens")
    reqs = llm.get("requests")
    cost = hourly * wall / 3600 if hourly is not None and wall else None
    row = {
        "configuration": label, "seed": seed, "source": source, "model": model,
        "revision": flag(cmd, "--revision"), "quantization": startup.get("runtime_method") or
        flag(cmd, "--quantization") or ("none" if model == "Qwen/Qwen2.5-Coder-7B-Instruct" else None),
        "dtype": startup.get("compute_dtype") or flag(cmd, "--dtype"),
        "kv_dtype": startup.get("kv_cache_dtype") or (flag(cmd, "--dtype") if flag(cmd, "--kv-cache-dtype") == "auto"
                                                      else flag(cmd, "--kv-cache-dtype")),
        "workers": workers, "scheduler_cap": number(flag(cmd, "--max-num-seqs")),
        "context": number(flag(cmd, "--max-model-len")), "max_batched_tokens": number(flag(cmd, "--max-num-batched-tokens")),
        "eager": "--enforce-eager" in cmd, "prefix_cache_disabled": "--no-enable-prefix-caching" in cmd,
        "attention": env.get("VLLM_ATTENTION_BACKEND"),
        "chunked_prefill": startup.get("chunked_prefill_enabled", weight.get("chunked_prefill")),
        "gpu_name": gpu_info[0] or None, "driver": driver, "vllm": software.get("vllm"), "torch": software.get("torch"),
        "transformers": software.get("transformers"),
        "commit": (seed_dir / "git_commit.txt").read_text().strip() if (seed_dir / "git_commit.txt").is_file() else None,
        "data_hashes": json.dumps(run["data_sha256"], sort_keys=True) if run.get("data_sha256") else None,
        "heldout_sha256": heldout.get("data_sha256"), "heldout_provenance": provenance,
        "budget_s": budget, "wall_s_including_cleanup": wall, "startup_s": startup.get("startup_seconds"),
        "search_f1": in_window if in_window is not None else expected_best, "saved_search_f1": expected_best,
        "search_precision_saved": best.get("metrics", {}).get("precision"),
        "search_recall_saved": best.get("metrics", {}).get("recall"),
        "heldout_f1": scored.get("f1"), "heldout_precision": scored.get("precision"), "heldout_recall": scored.get("recall"),
        "heldout_saved_f1": pooled.get("f1"), "saved_winner_matches_curve": same_winner,
        "target_seconds": reached, "target_observed": reached is not None if curve else None,
        "output_tokens": outputs, "input_tokens": inputs, "output_tps": divide(outputs, budget),
        "input_tps": divide(inputs, budget), "total_tps": divide(outputs + inputs, budget)
        if outputs is not None and inputs is not None else None,
        "output_tps_with_cleanup": divide(outputs, wall), "valid_candidates": valid,
        "valid_per_min": divide(valid, budget / 60), "valid_per_min_with_cleanup": divide(valid, divide(wall, 60)),
        "graded": counts.get("graded"), "invalid": counts.get("failed_to_run"),
        "distinct_valid": counts.get("distinct_valid_programs"), "discarded": counts.get("replies_discarded"),
        "validity_rate": divide(valid, counts.get("graded")), "requests_finished": reqs,
        "generated_replies": counts.get("llm_requests"), "iterations_started": (trace.get("loop") or {}).get("iterations_started"),
        "failed_request_attempts": sum(
            e.get("name") == "llm_request" and bool(e.get("args", {}).get("error"))
            and 0 <= (e["ts"] + e["dur"]) / 1e6 - origin <= budget for e in events
        ) if origin is not None else None,
        "generation_worker_s": (stages.get("llm_generate") or {}).get("total_seconds"),
        "evaluation_worker_s": (stages.get("candidate_evaluation") or {}).get("total_seconds"),
        "ttft_s": latency("time_to_first_token"),
        "tpot_s": None,
        "itl_ms": 1000 * inter if inter is not None else None, "prefill_s": latency("prefill_time"),
        "decode_s": latency("decode_time"), "server_e2e_mean_s": latency("end_to_end_latency"),
        "client_request_mean_s": stats.fmean(request_times) if request_times else None,
        "client_request_p50_s": percentile(request_times, 0.50, 1),
        "client_request_p95_s": percentile(request_times, 0.95, 20),
        "client_request_p99_s": percentile(request_times, 0.99, 100),
        "gpu_mean_pct": gpu.get("mean_utilization_percent"), "gpu_peak_pct": max(samples(device, "gpu_util_percent"), default=None),
        "peak_gpu_mib": gpu.get("peak_memory_used_mib"), "gpu_energy_wh": energy,
        "peak_kv_pct": 100 * max(kv) if kv else None, "preemptions": counter(server, "preemptions_total"),
        "peak_kv_pct_including_cleanup": 100 * max(samples(
            read_samples(trace_dir / "vllm_metrics.csv", None, budget), "kv_cache_usage"), default=0) if kv else None,
        "weight_gib": startup.get("model_weight_gib", weight.get("weight_gib")),
        "model_load_s": startup.get("model_loading_seconds", weight.get("model_load_s")),
        "kv_tokens": startup.get("kv_cache_tokens", weight.get("kv_tokens")),
        "checkpoint_bytes_on_disk": checkpoint.get("checkpoint_bytes_on_disk"),
        "named_quantization_metadata_bytes": checkpoint.get("named_quantization_metadata_bytes"),
        "cost_usd": cost, "usd_per_valid": divide(cost, valid), "usd_per_generated": divide(cost, reqs),
        "usd_per_million_output_tokens": divide(cost * 1e6 if cost is not None else None, outputs),
        "usd_to_target": hourly * reached / 3600 if hourly is not None and reached is not None else None,
    }
    identity = (model, workers, seed, run.get("started_at_utc"), best.get("id"))
    return identity, row, progress, heldout.get("per_kpi", {}) if same_winner else {}


def write_csv(path, rows, header=()):
    keys = list(dict.fromkeys([*header, *(key for row in rows for key in row)]))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["configuration"]].append(row)
    result = []
    for config, group in sorted(groups.items()):
        for metric in group[0]:
            values = [r[metric] for r in group if type(r[metric]) in (int, float)]
            if metric == "seed" or (metric not in PRIMARY and not values):
                continue
            result.append({"configuration": config, "metric": metric, "n": len(values), "seeds_total": len(group),
                           "mean": stats.fmean(values) if values else None,
                           "sample_sd": stats.stdev(values) if len(values) > 1 else None,
                           "median": stats.median(values) if values else None, "min": min(values) if values else None,
                           "max": max(values) if values else None})
    return result


def comparisons(rows):
    groups = defaultdict(dict)
    for row in rows:
        group = groups[row["configuration"]]
        seed = row["seed"]
        if seed in group:
            raise ValueError(f"Multiple distinct runs for {row['configuration']} seed {seed}. "
                             "Analyze repeated suites separately or name their directories differently.")
        group[seed] = row
    pairs = [("bf16-w1", "bf16-w34")] if {"bf16-w1", "bf16-w34"} <= groups.keys() else []
    for config, runs in sorted(groups.items()):
        if config in {"bf16-w1", "bf16-w34"}:
            continue
        workers = next(iter(runs.values()))["workers"]
        for ref in ("bf16-w1", "bf16-w34"):
            if ref in groups and (ref == f"bf16-w{workers}" or (ref == "bf16-w34" and workers != 1)):
                pairs.append((ref, config))
        if re.fullmatch(r"fp8-w\d+-cap\d+", config) and workers not in (1, 34) and "fp8-w34-cap64" in groups:
            pairs.append(("fp8-w34-cap64", config))
    output = []
    for ref, candidate in pairs:
        for seed in sorted(groups[ref].keys() & groups[candidate].keys()):
            a, b = groups[ref][seed], groups[candidate][seed]
            changes = [key for key in CONTROLS if a.get(key) != b.get(key)]
            for metric in PRIMARY:
                left, right = a.get(metric), b.get(metric)
                delta = right - left if left is not None and right is not None else None
                gain = -delta if delta is not None and metric in LOWER else delta
                output.append({"baseline": ref, "candidate": candidate, "seed": seed, "metric": metric,
                               "baseline_value": left, "candidate_value": right, "candidate_minus_baseline": delta,
                               "improvement_pct": divide(gain * 100 if gain is not None else None, left),
                               "speedup": (divide(left, right) if metric == "target_seconds" else
                                           divide(right, left) if metric in ("output_tps", "valid_per_min") else None),
                               "observed_setting_differences": ",".join(changes)})
    return output


def summarize_pairs(details):
    groups = defaultdict(list)
    for row in details:
        groups[row["baseline"], row["candidate"], row["metric"]].append(row)
    summary = []
    for (ref, candidate, metric), group in groups.items():
        item = {"baseline": ref, "candidate": candidate, "metric": metric, "matched_seeds": len(group)}
        for field in ("candidate_minus_baseline", "improvement_pct", "speedup"):
            values = [row[field] for row in group if row[field] is not None]
            item[field + "_n"] = len(values)
            item[field + "_mean"] = stats.fmean(values) if values else None
            item[field + "_sample_sd"] = stats.stdev(values) if len(values) > 1 else None
        summary.append(item)
    return summary


def extract(archive, destination):
    names = {"summary.json", "heldout.json", "heldout_source.txt", "server_launch.json", "server.startup.json",
             "server.host.json", "checkpoint.json", "server.log", "gpu_samples.csv", "vllm_metrics.csv",
             "loop_trace.json", "software_versions.json", "gpu_profile_status.json", "kernel_summary.json",
             "git_commit.txt", "best_program.py", "sweep.json", "sweep_fine.json", "quantization.json"}
    with zipfile.ZipFile(archive) as source:
        for item in source.infolist():
            path = Path(item.filename)
            if (not item.is_dir() and not path.is_absolute() and ".." not in path.parts and "__MACOSX" not in path.parts
                    and not any(part.endswith(".previous") for part in path.parts) and path.name in names):
                source.extract(item, destination)


def scan(root, source, hourly, backfill):
    seeds, profiles, sweeps = [], [], []
    for summary in sorted(root.rglob("summary.json")):
        if not re.fullmatch(r"seed_\d+", summary.parent.name) or ".previous" in str(summary.relative_to(root)):
            continue
        result = seed_result(summary.parent, source, hourly, backfill)
        if result:
            seeds.append(result)
    for trace in sorted(root.rglob("kernel_summary.json")):
        if trace.parent.name != "diagnostic_profile" or ".previous" in str(trace.relative_to(root)):
            continue
        data = load(trace)
        if not data or not data.get("gpu_events"):
            continue
        suite = trace.parent.parent
        status = data.get("recording") or load(trace.parent / "evolution/traces/gpu_profile_status.json", {})
        workers = 1 if configuration(suite) == "bf16-w1" else status.get("workers")
        profiles.append({
            "configuration": configuration(suite), "source": source, "workers": workers, "status": status.get("status"),
            "active_start": status.get("requests_decoding_at_start"), "active_stop": status.get("requests_decoding_at_stop"),
            "min_active": status.get("min_requests_decoding"),
            "valid_window": status.get("status") == "complete" and (workers == 1 or status.get("full_batch_throughout") is True),
            "window_s": data.get("window_seconds"), "busy_fraction": data.get("gpu_busy_fraction"),
            "idle_fraction": data.get("gpu_idle_between_kernels_fraction"), **data.get("kernel_time_share_by_family", {}),
        })
    for path in sorted(root.rglob("sweep*.json")):
        if ".previous" in str(path.relative_to(root)):
            continue
        report = load(path, {})
        config = "bf16-replay" if report.get("model") == "Qwen/Qwen2.5-Coder-7B-Instruct" else path.parent.name
        sweeps.extend({"configuration": config, "source": source, "record": path.name,
                       "selected_by_trial_set": report.get("recommendation", {}).get("batch_size"), **trial}
                      for trial in report.get("trials", []))
    return seeds, profiles, sweeps


def latex(out, rows, table, selected):
    metrics = (("Output tokens/s of budget", "output_tps", 2), ("Valid candidates/min of budget", "valid_per_min", 2),
               ("Target reached", "target_observed", 0), ("Time to target among hits (s)", "target_seconds", 1),
               ("Best search F1", "search_f1", 3), ("Held-out F1", "heldout_f1", 3),
               ("Mean TTFT (s)", "ttft_s", 3), ("Mean inter-token latency (ms)", "itl_ms", 2),
               ("Weights loaded (GiB)", "weight_gib", 2), ("GPU KV capacity (tokens)", "kv_tokens", 0))
    lookup = {(r["configuration"], r["metric"]): r for r in table}
    tabular = [r"\begin{tabular}{lrrr}", r"\toprule",
               r"Metric & BF16 (34) & FP8 (34) & FP8 selected \\", r"\midrule"]

    def cell(config, metric, precision):
        if metric == "target_observed":
            values = [r[metric] for r in rows if r["configuration"] == config and r[metric] is not None]
            return f"{sum(values)}/{len(values)}" if values else "--"
        stat = lookup.get((config, metric), {})
        mean, sd = stat.get("mean"), stat.get("sample_sd")
        if mean is None:
            return "--"
        return f"{mean:.{precision}f}" if not sd else rf"\({mean:.{precision}f}\pm{sd:.{precision}f}\)"

    for title, metric, precision in metrics:
        cells = [cell(config, metric, precision) for config in ("bf16-w34", "fp8-w34-cap64", selected)]
        tabular.append(" & ".join([title, *cells]) + r" \\")
    (out / "comparison_table.tex").write_text("\n".join(tabular + [r"\bottomrule", r"\end{tabular}"]) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Suite directories or ZIP archives")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--heldout-backfill", type=Path, help="Verified CPU scores named seed_N.json")
    parser.add_argument("--hourly-usd", type=float, help="Actual hourly VM price for cost estimates")
    parser.add_argument("--selected-config", help="Measured FP8 suite directory name for the generated LaTeX table")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    if args.hourly_usd is not None and (number(args.hourly_usd) is None or args.hourly_usd < 0):
        parser.error("--hourly-usd must be finite and nonnegative")
    seen, profiles, sweeps, duplicates = {}, {}, {}, []
    with tempfile.TemporaryDirectory(prefix="thetaevolve-analysis-") as tmp:
        for index, path in enumerate(args.inputs):
            if path.is_dir():
                directory = path
            elif path.is_file() and zipfile.is_zipfile(path):
                directory = Path(tmp) / str(index)
                extract(path, directory)
            else:
                parser.error(f"Missing or invalid input: {path}")
            results, kernels, replay = scan(directory, path.name, args.hourly_usd, args.heldout_backfill)
            for p in kernels:
                profiles.setdefault((p["configuration"], p["window_s"], p["busy_fraction"]), p)
            for p in replay:
                sweeps.setdefault((p["configuration"], p["size"], p.get("output_tokens_per_s")), p)
            for identity, row, curve, kpi in results:
                previous = seen.get(identity)
                if previous:
                    p = previous[0]
                    if any(p[m] is not None and row[m] is not None and p[m] != row[m]
                           for m in ("search_f1", "output_tokens", "heldout_f1", "target_seconds")):
                        parser.error(f"Conflicting copies of run {identity}")
                    duplicates.append({"configuration": row["configuration"], "seed": row["seed"], "source": path.name})
                    if p["heldout_f1"] is not None or row["heldout_f1"] is None:
                        continue
                seen[identity] = row, curve, kpi
    if not seen:
        parser.error("No complete, unprofiled timed runs found")
    rows = sorted((bundle[0] for bundle in seen.values()), key=lambda x: (x["configuration"], x["seed"]))
    configs = sorted({row["configuration"] for row in rows})
    if args.selected_config and args.selected_config not in configs:
        parser.error(f"No timed rows for {args.selected_config}")
    table, pairs = aggregate(rows), comparisons(rows)
    progress, heldout = [], []
    for row, curve, per_kpi in seen.values():
        key = {"configuration": row["configuration"], "seed": row["seed"]}
        progress.extend({**key, "elapsed_s": elapsed, "evaluated_candidates": n, "best_f1": f1} for elapsed, n, f1 in curve)
        heldout.extend({**key, "kpi": kpi, **score} for kpi, score in per_kpi.items())
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "per_seed.csv", rows)
    write_csv(args.out / "aggregate.csv", table)
    write_csv(args.out / "matched_seeds.csv", pairs, ("baseline", "candidate", "seed", "metric"))
    write_csv(args.out / "matched_aggregate.csv", summarize_pairs(pairs), ("baseline", "candidate", "metric"))
    write_csv(args.out / "convergence.csv", progress, ("configuration", "seed", "elapsed_s", "evaluated_candidates", "best_f1"))
    write_csv(args.out / "heldout_per_kpi.csv", heldout, ("configuration", "seed", "kpi", "f1", "precision", "recall"))
    write_csv(args.out / "sweep.csv", list(sweeps.values()), ("configuration", "size", "output_tokens_per_s", "stopped_early"))
    write_csv(args.out / "kernel_profiles.csv", list(profiles.values()), ("configuration", "window_s", "busy_fraction", "idle_fraction"))
    (args.out / "analysis_status.json").write_text(json.dumps({
        "unique_timed_seeds": len(rows), "duplicates_skipped": duplicates, "configurations": configs,
        "selected_config": args.selected_config, "target_f1": TARGET, "hourly_usd": args.hourly_usd,
        "review_win_after_budget": [(r["configuration"], r["seed"]) for r in rows if not r["saved_winner_matches_curve"]],
        "target_misses": [(r["configuration"], r["seed"]) for r in rows if r["target_observed"] is False],
        "target_status_unknown": [(r["configuration"], r["seed"]) for r in rows if r["target_observed"] is None],
    }, indent=2) + "\n")
    latex(args.out, rows, table, args.selected_config)
    if not args.no_plots:
        from plots import figures
        figures(args.out / "figures", rows, progress, list(profiles.values()), list(sweeps.values()), table)
    print(f"Wrote {len(rows)} unique timed seeds ({len(duplicates)} duplicate copies) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
