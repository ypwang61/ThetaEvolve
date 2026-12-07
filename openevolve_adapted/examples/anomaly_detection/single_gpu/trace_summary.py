"""Summarize a merged loop trace: where a step's time goes and how busy the GPU is.

Usage: python trace_summary.py <loop_trace.json> [--output summary.json]
Spans nest (iteration > llm_generate > llm_request), so shares do not add to 100%.

With --budget-seconds the summary stops at the run's deadline. The loop stops
recording results there, but work already handed to the worker carries on until
the process exits; without the cutoff that work is counted although none of it
reaches the results.
"""

import argparse
import csv
import json
import re
import statistics
from pathlib import Path

HISTOGRAMS = {
    "time_to_first_token": "vllm:time_to_first_token_seconds",
    "inter_token_latency": "vllm:time_per_output_token_seconds",
    "end_to_end_latency": "vllm:e2e_request_latency_seconds",
    "queue_time": "vllm:request_queue_time_seconds",
    "prefill_time": "vllm:request_prefill_time_seconds",
    "decode_time": "vllm:request_decode_time_seconds",
}
# Column prefixes of the same histograms in the once-a-second vllm_metrics.csv.
CSV_COLUMNS = {
    "time_to_first_token": "ttft", "inter_token_latency": "inter_token", "end_to_end_latency": "e2e",
    "queue_time": "queue", "prefill_time": "prefill", "decode_time": "decode",
}
SAMPLE = re.compile(r"^([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+([-+eE.\d]+)$")


def _histograms(text):
    """{metric: {"sum": x, "count": n, "buckets": [(upper_bound, cumulative_count), ...]}}"""
    found = {}
    for line in (text or "").splitlines():
        match = SAMPLE.match(line)
        if not match:
            continue
        name, labels, value = match.group(1), match.group(2) or "", float(match.group(3))
        for suffix in ("_sum", "_count", "_bucket"):
            base = name[: -len(suffix)]
            if name.endswith(suffix) and base in HISTOGRAMS.values():
                entry = found.setdefault(base, {"sum": 0.0, "count": 0.0, "buckets": []})
                if suffix == "_bucket":
                    bound = re.search(r'le="([^"]+)"', labels).group(1)
                    entry["buckets"].append((float("inf") if bound == "+Inf" else float(bound), value))
                else:
                    entry[suffix[1:]] = value
    return found


def _quantile(buckets, count, fraction):
    """Linear interpolation inside the bucket, as Prometheus does. Accuracy = bucket width."""
    rank, lower, below = fraction * count, 0.0, 0.0
    for index, (upper, cumulative) in enumerate(buckets):
        if cumulative >= rank:
            if index == 0:
                return None  # below the histogram's resolution; use the mean
            if upper == float("inf") or cumulative == below:
                return lower
            return lower + (upper - lower) * (rank - below) / (cumulative - below)
        lower, below = upper, cumulative
    return None


def _deadline_row(rows, cutoff_epoch, finished_requests, counted_at_start):
    """The once-a-second sample holding exactly the requests that finished by the deadline.

    vLLM records a request when it completes and the sampler lags by up to a second,
    so the last sample before the deadline can miss the final request. Prefer the
    sample whose completed-request count matches the trace; else the last one before.
    """
    before = [row for row in rows if float(row["epoch_seconds"]) <= cutoff_epoch]
    for row in rows:
        if float(row["epoch_seconds"]) >= cutoff_epoch - 2 and row.get("e2e_count") not in (None, ""):
            done = float(row["e2e_count"]) - counted_at_start
            if done == finished_requests:
                return row
            if done > finished_requests:
                break
    return before[-1] if before else None


def serving_latency(start_text, end_text, rows=None, cutoff_epoch=None, finished_requests=None):
    """Per-run latency statistics from the first and last vLLM /metrics pages.

    The last page is saved after the process exits. Given a deadline and the
    vllm_metrics.csv rows, counts, totals and means stop at the deadline instead.
    """
    start, end, result = _histograms(start_text), _histograms(end_text), {}
    cutoff_row = None
    if cutoff_epoch is not None and rows:
        counted = start.get(HISTOGRAMS["end_to_end_latency"], {}).get("count", 0.0)
        cutoff_row = _deadline_row(rows, cutoff_epoch, finished_requests, counted)
    for label, metric in HISTOGRAMS.items():
        if metric not in end:
            continue
        first = start.get(metric, {"sum": 0.0, "count": 0.0, "buckets": []})
        count = end[metric]["count"] - first["count"]
        if count <= 0:
            continue
        earlier = dict(first["buckets"])
        buckets = [(bound, value - earlier.get(bound, 0.0)) for bound, value in sorted(end[metric]["buckets"])]
        total = end[metric]["sum"] - first["sum"]
        p50, p90 = _quantile(buckets, count, 0.50), _quantile(buckets, count, 0.90)
        column = CSV_COLUMNS[label]
        if cutoff_row is not None and cutoff_row.get(column + "_count") not in (None, ""):
            count = float(cutoff_row[column + "_count"]) - first["count"]
            total = float(cutoff_row[column + "_seconds_sum"]) - first["sum"]
            if count <= 0:
                continue
        result[label] = {
            "count": count, "total_seconds": total, "mean_seconds": total / count,
            "p50_seconds": p50, "p90_seconds": p90,
        }
    if result:
        result["note"] = "Means are exact; p50/p90 are interpolated within vLLM's histogram buckets."
        if cutoff_row is not None:
            result["note"] += (" Counts, totals and means stop at the deadline; p50/p90 come from the page"
                               " saved after the process exited, so they include requests finished after it.")
    return result


def time_to_target(curve, target):
    """First elapsed second at which the best search F1 reached the target, else None."""
    return next((point["elapsed_seconds"] for point in curve if point["best_f1"] >= target), None)


def _percentile(values, fraction):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))]


def _clock_seconds(spans):
    """Seconds during which at least one of the spans was open; overlaps count once."""
    total, open_until = 0.0, None
    for low, high in sorted((event["ts"], event["ts"] + event["dur"]) for event in spans):
        if open_until is None or low > open_until:
            total, open_until = total + (high - low), high
        elif high > open_until:
            total, open_until = total + (high - open_until), high
    return total / 1e6


def _deadline(spans, budget_seconds):
    """Epoch microseconds at which the budget ran out, on the clock behind elapsed_seconds."""
    for event in spans:
        elapsed = event["args"].get("elapsed_seconds") if event["name"] == "iteration_result" else None
        if elapsed is not None:
            return event["ts"] + (budget_seconds - elapsed) * 1e6
    return None


def summarize(events, trace_dir=None, weights_gib=None, bandwidth_gb_per_s=300.0, bin_seconds=60,
              budget_seconds=None):
    spans = [event for event in events if event.get("ph") == "X"]
    gpu = sorted((event["ts"], event["args"]["util"]) for event in events
                 if event.get("ph") == "C" and event["name"] == "GPU utilization %")
    memory = [(event["ts"], event["args"]["used"]) for event in events
              if event.get("ph") == "C" and event["name"] == "GPU memory used MiB"]
    if not spans:
        return {"span_count": 0, "gpu_sample_count": len(gpu)}
    start = min(event["ts"] for event in spans)
    end = max(event["ts"] + event["dur"] for event in spans)
    cutoff = _deadline(spans, budget_seconds) if budget_seconds is not None else None
    window = None
    if cutoff is not None and cutoff < end:
        # Spans still running at the deadline keep only the time before it and are
        # marked unfinished; spans that started after it are dropped.
        traced_until = (end - start) / 1e6
        spans = [event if event["ts"] + event["dur"] <= cutoff
                 else dict(event, dur=cutoff - event["ts"], unfinished=True)
                 for event in spans if event["ts"] < cutoff]
        gpu = [(ts, util) for ts, util in gpu if ts <= cutoff]
        memory = [(ts, used) for ts, used in memory if ts <= cutoff]
        end = cutoff
        window = {
            "budget_seconds": budget_seconds, "seconds_traced_before_cutoff": traced_until,
            "spans_cut_short": sum(bool(event.get("unfinished")) for event in spans),
            "note": "Everything below stops at the deadline. A stage running at that moment counts toward "
                    "total_seconds and share_of_wall up to the deadline, but not toward counts or medians.",
        }
    else:
        cutoff = None
    summary = {"span_count": len(spans), "gpu_sample_count": len(gpu)}
    if window:
        summary["window"] = window
    wall = (end - start) / 1e6
    summary["traced_wall_seconds"] = wall
    finished = [event for event in spans if not event.get("unfinished")]

    stages = {}
    for event in spans:
        row = stages.setdefault(event["name"], {"total": 0.0, "finished": []})
        row["total"] += event["dur"] / 1e6
        if not event.get("unfinished"):
            row["finished"].append(event["dur"] / 1e6)
    summary["stages"] = {
        name: {
            "count": len(row["finished"]), "total_seconds": row["total"],
            "share_of_wall": row["total"] / wall if wall else None,
            "median_seconds": statistics.median(row["finished"]) if row["finished"] else None,
            "p10_seconds": _percentile(row["finished"], 0.10) if row["finished"] else None,
            "p90_seconds": _percentile(row["finished"], 0.90) if row["finished"] else None,
        }
        for name, row in sorted(stages.items(), key=lambda item: -item[1]["total"])
    }

    # Token counts exist only for completed requests, so rates use those alone.
    requests = [event for event in finished if event["name"] == "llm_request"]
    open_requests = [event for event in spans if event["name"] == "llm_request"]
    completion = sum(event["args"].get("completion_tokens") or 0 for event in requests)
    prompt = sum(event["args"].get("prompt_tokens") or 0 for event in requests)
    request_seconds = sum(event["dur"] for event in requests) / 1e6
    summary["llm"] = {
        "requests": len(requests), "prompt_tokens": prompt, "completion_tokens": completion,
        "request_seconds": request_seconds,
        "output_tokens_per_second_while_generating": completion / request_seconds if request_seconds else None,
        "output_tokens_per_second_of_wall": completion / wall if wall else None,
        "truncated_at_max_tokens": sum(event["args"].get("finish_reason") == "length" for event in requests),
    }
    iterations = [event for event in spans if event["name"] == "iteration"]
    evaluations = [event for event in finished if event["name"] == "candidate_evaluation"]
    summary["loop"] = {
        "iterations_started": len(iterations),
        "candidates_evaluated": len(evaluations),
        "candidates_evaluated_per_hour": len(evaluations) / wall * 3600 if wall else None,
    }

    results = sorted((event for event in finished if event["name"] == "iteration_result"), key=lambda e: e["ts"])
    graded = [event["args"] for event in results if event["args"].get("outcome") == "graded"]
    discarded = [event["args"] for event in results if event["args"].get("outcome") == "discarded"]
    reasons = {}
    for item in discarded:
        reasons[item.get("reason")] = reasons.get(item.get("reason"), 0) + 1
    summary["programs"] = {
        "llm_requests": len(requests),
        # A reply that arrived in time but whose step was still being graded at the deadline.
        "replies_without_recorded_outcome": max(0, len(requests) - len(graded) - len(discarded)),
        "replies_discarded": len(discarded), "discard_reasons": reasons,
        "graded": len(graded),
        "valid": sum(bool(item.get("valid")) for item in graded),
        "failed_to_run": sum(not item.get("valid") for item in graded),
        "improved_on_parent": sum(bool(item.get("improved_on_parent")) for item in graded),
        "distinct_valid_programs": len({item.get("code_hash") for item in graded if item.get("valid")}),
        "valid_programs_per_hour": sum(bool(i.get("valid")) for i in graded) / wall * 3600 if wall else None,
    }
    curve, best = [], None
    for event in results:
        score = event["args"].get("best_score")
        if score is not None and (best is None or score > best):
            best = score
            elapsed = event["args"].get("elapsed_seconds")
            curve.append({
                "elapsed_seconds": elapsed if elapsed is not None else (event["ts"] - start) / 1e6,
                "best_f1": score, "iteration": event["args"].get("iteration"),
            })
    summary["best_f1_curve"] = curve
    summary["final_best_f1"] = best

    # Minute-by-minute view, e.g. to compare the first minute with steady state.
    bins = {}
    for event in requests:
        index = int((event["ts"] + event["dur"] - start) / 1e6 // bin_seconds)
        row = bins.setdefault(index, {"requests": 0, "completion_tokens": 0, "request_seconds": 0.0})
        row["requests"] += 1
        row["completion_tokens"] += event["args"].get("completion_tokens") or 0
        row["request_seconds"] += event["dur"] / 1e6
    for ts, util in gpu:
        index = int((ts - start) / 1e6 // bin_seconds)
        if index in bins:
            bins[index].setdefault("gpu_utils", []).append(util)
    metric_rows = []
    if trace_dir and (Path(trace_dir) / "vllm_metrics.csv").exists():
        with (Path(trace_dir) / "vllm_metrics.csv").open() as stream:
            metric_rows = [row for row in csv.DictReader(stream) if row.get("ttft_count")]
    number = lambda row, key: float(row[key]) if row.get(key) not in (None, "") else 0.0
    timeline = []
    for index in sorted(bins):
        row = bins[index]
        entry = {
            "from_second": index * bin_seconds, "requests_finished": row["requests"],
            "completion_tokens": row["completion_tokens"],
            "output_tokens_per_second_while_generating": (
                row["completion_tokens"] / row["request_seconds"] if row["request_seconds"] else None),
            "mean_gpu_utilization_percent": statistics.fmean(row["gpu_utils"]) if row.get("gpu_utils") else None,
        }
        inside = [m for m in metric_rows
                  if index * bin_seconds <= float(m["epoch_seconds"]) - start / 1e6 < (index + 1) * bin_seconds]
        if len(inside) >= 2:
            for short, label in (("ttft", "mean_time_to_first_token_seconds"), ("inter_token", "mean_inter_token_latency_seconds")):
                count = number(inside[-1], short + "_count") - number(inside[0], short + "_count")
                total = number(inside[-1], short + "_seconds_sum") - number(inside[0], short + "_seconds_sum")
                entry[label] = total / count if count > 0 else None
        timeline.append(entry)
    summary["timeline"] = timeline

    if trace_dir:
        read = lambda name: (Path(trace_dir) / name).read_text() if (Path(trace_dir) / name).exists() else None
        summary["serving_latency"] = serving_latency(
            read("vllm_metrics_start.txt"), read("vllm_metrics_end.txt"), metric_rows,
            cutoff / 1e6 if cutoff else None, len(requests))
        step = (summary["serving_latency"].get("inter_token_latency") or {}).get("mean_seconds")
        decode = (summary["serving_latency"].get("decode_time") or {}).get("total_seconds")
        # vLLM reports decode time per request, so requests decoded in the same steps each
        # count those steps. Dividing by how many requests were open at once, taken from
        # the request spans, leaves each second of decoding counted once.
        clock_seconds = _clock_seconds(requests)
        concurrency = request_seconds / clock_seconds if clock_seconds else None
        decode_clock = decode / concurrency if decode and concurrency else None
        if weights_gib and step:
            weights_gb = weights_gib * 2**30 / 1e9
            ceiling = bandwidth_gb_per_s / weights_gb
            summary["hardware_limit"] = {
                "weights_gb": weights_gb, "assumed_memory_bandwidth_gb_per_s": bandwidth_gb_per_s,
                "decode_step_seconds": step,
                "weight_bytes_moved_gb_per_s": weights_gb / step,
                "fraction_of_memory_bandwidth": weights_gb / step / bandwidth_gb_per_s,
                "single_sequence_ceiling_tokens_per_s": ceiling,
                "mean_concurrent_requests": concurrency,
                "decode_clock_seconds": decode_clock,
                "tokens_per_decode_step": completion / (decode_clock / step) if decode_clock else None,
                "decode_tokens_per_s": completion / decode_clock if decode_clock else None,
                "note": "One decode step reads all weights once. Batching raises tokens per step; "
                        "smaller weights shorten the step. KV-cache reads are not counted. "
                        "Decode time shared by concurrent requests is counted once, assuming "
                        "decoding is the same share of every request.",
            }

    if gpu:
        windows = [(event["ts"], event["ts"] + event["dur"]) for event in open_requests]
        in_run = [(ts, util) for ts, util in gpu if start <= ts <= end]
        inside = [util for ts, util in in_run if any(low <= ts <= high for low, high in windows)]
        outside = [util for ts, util in in_run if not any(low <= ts <= high for low, high in windows)]
        all_utils = [util for _, util in in_run]
        mean = lambda values: statistics.fmean(values) if values else None
        summary["gpu"] = {
            "mean_utilization_percent": mean(all_utils),
            "mean_utilization_during_llm_requests": mean(inside),
            "mean_utilization_outside_llm_requests": mean(outside),
            "fraction_of_samples_idle_below_5_percent": (
                sum(util < 5 for util in all_utils) / len(all_utils) if all_utils else None),
            "fraction_of_wall_inside_llm_requests": (
                sum(event["dur"] for event in open_requests) / 1e6 / wall if wall else None),
            "peak_memory_used_mib": max(used for _, used in memory) if memory else None,
            "note": "nvidia-smi utilization = share of time any kernel was running; not arithmetic intensity.",
        }
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trace-dir", type=Path, help="Run's traces/ directory (vLLM metrics pages and CSV)")
    parser.add_argument("--weights-gib", type=float, help="Model weight size, from the server log")
    parser.add_argument("--bandwidth-gb-per-s", type=float, default=300.0, help="GPU memory bandwidth (L4: 300)")
    parser.add_argument("--target-f1", type=float, help="Also print the time this run took to reach the target")
    parser.add_argument("--budget-seconds", type=float, help="Stop the summary at the run's deadline")
    args = parser.parse_args(argv)
    summary = summarize(json.loads(args.trace.read_text())["traceEvents"], args.trace_dir,
                        args.weights_gib, args.bandwidth_gb_per_s, budget_seconds=args.budget_seconds)
    if args.target_f1 is not None:
        summary["time_to_target"] = {"target_f1": args.target_f1,
                                     "seconds": time_to_target(summary["best_f1_curve"], args.target_f1)}
    text = json.dumps(summary, indent=2)
    if args.output:
        args.output.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
