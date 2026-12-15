"""Batch sweep: find the batch size worth running the loop at, without running the search.

Replays the prompts saved by earlier runs against a running vLLM server at
several batch sizes and measures candidate programs per second at each one.

A batch size here is a number of stand-in workers. Like a loop worker, each one
sends a request, waits for the reply, pauses for as long as grading takes, and
sends the next. Start the server with --max-num-seqs at or above the largest
size, so that the worker count alone decides the batch.

A trial is stopped at once, and larger sizes are skipped, when the server
evicts a request (the KV cache is full) or requests stay queued. The suggested
size is the smallest clean one within --close-enough of the fastest.

What this does not measure: the search. More workers also means each prompt is
built from an older copy of the program database, so confirm the suggested size
with full runs of the loop and compare time to target. The grading pause is a
sleep, so the CPU load of real grading is not reproduced either.

    # No server needed: how many requests fit in the KV cache.
    python batch_sweep.py outputs/baseline_suite_20261122_v2 --estimate-only
    # Server up with --max-num-seqs 64:
    python batch_sweep.py outputs/baseline_suite_20261122_v2
"""

import argparse
import asyncio
import itertools
import json
import random
import re
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from gpu_monitor import parse_metrics

OPENEVOLVE_DIR = Path(__file__).resolve().parents[3]


def load_prompts(paths):
    """Distinct (system, user) prompts saved in the checkpoints under the given run or suite folders."""
    prompts = {}
    for path in paths:
        for bulk in sorted(Path(path).rglob("checkpoint_*/programs_bulk.json")):
            for program in json.loads(bulk.read_text()).values():
                for saved in (program.get("prompts") or {}).values():
                    if saved.get("system") and saved.get("user"):
                        prompts[(saved["system"], saved["user"])] = None
    return list(prompts)


def load_request_tokens(paths):
    """(prompt tokens, reply tokens) of every LLM request in the loop traces under the given folders."""
    lengths = []
    for path in paths:
        for trace in sorted(Path(path).rglob("traces/client-*.jsonl")):
            for line in trace.read_text().splitlines():
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                details = event.get("args") or {}
                if event.get("name") == "llm_request" and details.get("prompt_tokens") is not None:
                    lengths.append((details["prompt_tokens"], details.get("completion_tokens") or 0))
    return lengths


def load_replay(path):
    """Load the compact prompt/length export from the original local checkpoints."""
    bundle = json.loads(Path(path).read_text())
    prompts, lengths = bundle["prompts"], bundle["lengths"]
    if (not prompts or not lengths or any(len(p) != 2 or not all(isinstance(v, str) and v for v in p)
                                          for p in prompts)
            or any(len(pair) != 2 or not all(type(v) is int and v >= 0 for v in pair) for pair in lengths)):
        raise ValueError("Replay file must contain nonempty system/user prompts and recorded token lengths")
    if len({tuple(p) for p in prompts}) != len(prompts):
        raise ValueError("Replay file contains duplicate prompts")
    return prompts, lengths


def gpu_sample(index):
    sample = subprocess.check_output(
        ["nvidia-smi", "-i", str(index), "--query-gpu=memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=5)
    return tuple(float(value) for value in sample.strip().split(","))


def kv_tokens_from_log(paths):
    """KV cache capacity in tokens, as vLLM printed it at startup in a saved server.log."""
    for path in paths:
        for log in sorted(Path(path).rglob("server.log")):
            match = re.search(r"GPU KV cache size: ([\d,]+) tokens", log.read_text(errors="replace"))
            if match:
                return int(match.group(1).replace(",", ""))
    return None


def kv_tokens_from_metrics(text):
    """KV cache capacity in tokens, from the cache_config_info line of a live /metrics page."""
    blocks = re.search(r'cache_config_info\{[^}]*num_gpu_blocks="(\d+)"', text)
    block_size = re.search(r'cache_config_info\{[^}]*block_size="(\d+)"', text)
    return int(blocks.group(1)) * int(block_size.group(1)) if blocks and block_size else None


def estimate(kv_tokens, lengths, max_tokens):
    """How many requests fit in the KV cache at once, under three assumptions about their length."""
    totals = [prompt + reply for prompt, reply in lengths]
    longest_prompt = max(prompt for prompt, _ in lengths)
    return {
        "kv_cache_tokens": kv_tokens,
        "requests_seen": len(totals),
        "mean_tokens_per_request": round(statistics.fmean(totals), 1),
        "longest_request_tokens": max(totals),
        "fits_at_mean_length": int(kv_tokens // statistics.fmean(totals)),
        "fits_at_longest_seen": kv_tokens // max(totals),
        "fits_if_every_reply_hits_the_cap": kv_tokens // (longest_prompt + max_tokens),
    }


def default_sizes(fit):
    """A quarter, half, three quarters and all of the safe ceiling, plus the size that fits only on average."""
    ceiling = max(1, fit["fits_at_longest_seen"])
    sizes = {max(1, round(ceiling * share)) for share in (0.25, 0.5, 0.75, 1.0)}
    return sorted(sizes | {max(1, fit["fits_at_mean_length"])})


def cpu_times():
    """(busy, total) CPU jiffies for the whole machine, or None off Linux."""
    try:
        fields = [int(value) for value in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
    except (OSError, ValueError, IndexError):
        return None
    return sum(fields) - fields[3] - fields[4], sum(fields)


async def read_metrics(client, args):
    response = await client.get(args.api_base[: -len("/v1")] + "/metrics", timeout=10)
    response.raise_for_status()
    return response.text


async def run_trial(client, args, prompts, size, request_numbers):
    """Keep `size` workers busy for the warm-up plus the measured window; return the measurements."""
    stop = asyncio.Event()
    finished, errors = [], []

    async def worker():
        while not stop.is_set():
            number = next(request_numbers)
            system, user = prompts[number % len(prompts)]
            began = time.monotonic()
            try:
                response = await client.post(args.api_base + "/chat/completions", json={
                    "model": args.model,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    "temperature": args.temperature, "top_p": args.top_p, "max_tokens": args.max_tokens,
                    "seed": args.seed * 1_000_003 + number,
                })
                response.raise_for_status()
                reply_tokens = response.json()["usage"]["completion_tokens"]
            except Exception as error:  # cancellation is not an Exception and passes through
                errors.append(f"{type(error).__name__}: {error}")
                stop.set()
                return
            finished.append((time.monotonic(), time.monotonic() - began, reply_tokens))
            await asyncio.sleep(args.think_seconds)

    first = parse_metrics(await read_metrics(client, args))
    start = time.monotonic()
    tasks = [asyncio.create_task(worker()) for _ in range(size)]
    window, samples, gpu_samples, waiting_since, reason = None, [], [], None, None
    try:
        while True:
            try:
                await asyncio.wait_for(stop.wait(), timeout=args.poll_seconds)
            except asyncio.TimeoutError:
                pass
            now = time.monotonic()
            metrics = parse_metrics(await read_metrics(client, args))
            if errors:
                reason = "request_error"
            elif metrics.get("preemptions_total", 0) > first.get("preemptions_total", 0):
                reason = "eviction"
            elif window is None:
                # Every worker sends at once at the start, so a queue during warm-up is expected.
                if now - start >= args.warmup_seconds:
                    window = (now, metrics, cpu_times())
            else:
                samples.append(metrics)
                if args.gpu is not None:
                    gpu_samples.append(await asyncio.to_thread(gpu_sample, args.gpu))
                if metrics.get("requests_waiting", 0) > 0:
                    waiting_since = waiting_since or now
                    if now - waiting_since >= args.queue_seconds:
                        reason = "queueing"
                else:
                    waiting_since = None
            if reason or now - start >= args.warmup_seconds + args.measure_seconds:
                break
    finally:
        stop.set()
        for task in tasks:
            task.cancel()  # closing the connection makes vLLM abort the request
        await asyncio.gather(*tasks, return_exceptions=True)

    result = {
        "size": size, "stopped_early": reason, "error": errors[0] if errors else None,
        "failed_requests": len(errors),
        "preemptions": metrics.get("preemptions_total", 0) - first.get("preemptions_total", 0),
        "seconds_measured": 0.0,
    }
    if window is None or now <= window[0]:
        return result
    began, before, cpu_before = window
    seconds = now - began

    def change(key):
        return metrics.get(key, 0) - before.get(key, 0)

    def server_mean(name):
        count = change(name + "_count")
        return change(name + "_seconds_sum") / count if count > 0 else None

    done = [entry for entry in finished if entry[0] >= began]
    latencies = sorted(entry[1] for entry in done)
    def percentile(percent, minimum):
        return latencies[int(percent * (len(latencies) - 1))] if len(latencies) >= minimum else None

    gap = server_mean("inter_token")
    tokens_per_s = change("generation_tokens_total") / seconds
    cpu_after = cpu_times()
    result.update({
        "seconds_measured": round(seconds, 1),
        "requests_finished": len(done),
        "requests_per_s": len(done) / seconds,
        "output_tokens_per_s": tokens_per_s,
        "prompt_tokens_per_s": change("prompt_tokens_total") / seconds,
        "mean_request_seconds": statistics.fmean(latencies) if latencies else None,
        "p90_request_seconds": latencies[int(0.9 * (len(latencies) - 1))] if latencies else None,
        "p50_request_seconds": statistics.median(latencies) if latencies else None,
        "p95_request_seconds": percentile(0.95, 20),
        "p99_request_seconds": percentile(0.99, 100),
        "mean_reply_tokens": statistics.fmean(entry[2] for entry in done) if done else None,
        "server_queue_seconds": server_mean("queue"),
        "server_prefill_seconds": server_mean("prefill"),
        "server_decode_seconds": server_mean("decode"),
        "mean_ttft_seconds": server_mean("ttft"),
        "inter_token_ms": 1000 * gap if gap is not None else None,
        # Tokens produced per pass through the model: the arithmetic done per read of the weights.
        "output_tokens_per_step": tokens_per_s * gap if gap is not None else None,
        "mean_requests_running": statistics.fmean(s.get("requests_running", 0) for s in samples) if samples else None,
        "peak_requests_waiting": max((s.get("requests_waiting", 0) for s in samples), default=None),
        "peak_kv_cache_usage": max((s["kv_cache_usage"] for s in samples if "kv_cache_usage" in s), default=None),
        "peak_gpu_memory_mib": max((used for used, _, _ in gpu_samples), default=None),
        "peak_gpu_memory_fraction": max((used / total for used, total, _ in gpu_samples), default=None),
        "mean_gpu_utilization_percent": statistics.fmean(s[2] for s in gpu_samples) if gpu_samples else None,
        "cpu_busy_fraction": ((cpu_after[0] - cpu_before[0]) / max(1, cpu_after[1] - cpu_before[1])
                              if cpu_before and cpu_after else None),
    })
    return result


async def wait_until_idle(client, args, limit=120):
    """Cancelled requests take a moment to leave the server; the next trial must not overlap them."""
    deadline = time.monotonic() + limit
    while True:
        metrics = parse_metrics(await read_metrics(client, args))
        if metrics.get("requests_running", 0) == 0 and metrics.get("requests_waiting", 0) == 0:
            return
        if time.monotonic() > deadline:
            raise SystemExit("The server still has requests in flight; is something else using it?")
        await asyncio.sleep(1)


def recommend(trials, close_enough):
    """The smallest clean size whose programs per second are within `close_enough` of the fastest."""
    clean = [trial for trial in trials if trial["stopped_early"] is None and trial.get("requests_per_s")]
    failed = next((trial for trial in trials if trial["stopped_early"]), None)
    advice = {
        "batch_size": None, "fastest_size": None, "close_enough": close_enough,
        "first_failed_size": failed["size"] if failed else None,
        "first_failure": failed["stopped_early"] if failed else None,
        "throughput_still_rising": False,
    }
    if not clean:
        return advice
    fastest = max(clean, key=lambda trial: trial["requests_per_s"])
    pick = min((trial for trial in clean if trial["requests_per_s"] >= close_enough * fastest["requests_per_s"]),
               key=lambda trial: trial["size"])
    advice.update(
        batch_size=pick["size"], fastest_size=fastest["size"],
        # The fastest size is the largest one tried and nothing failed: the sweep has not found the top.
        throughput_still_rising=failed is None and fastest["size"] == max(trial["size"] for trial in clean),
    )
    return advice


def table(trials):
    columns = (("size", "size", "{:.0f}"), ("programs/s", "requests_per_s", "{:.3f}"),
               ("tokens/s", "output_tokens_per_s", "{:.1f}"), ("tokens/step", "output_tokens_per_step", "{:.1f}"),
               ("request s", "mean_request_seconds", "{:.1f}"), ("gap ms", "inter_token_ms", "{:.1f}"),
               ("KV peak", "peak_kv_cache_usage", "{:.0%}"), ("CPU", "cpu_busy_fraction", "{:.0%}"),
               ("stopped", "stopped_early", "{}"))
    lines = ["  ".join(f"{title:>11}" for title, _, _ in columns)]
    for trial in trials:
        lines.append("  ".join(
            f"{'-' if trial.get(key) is None else style.format(trial[key]):>11}" for _, key, style in columns))
    return "\n".join(lines)


async def sweep(args, prompts, lengths, output):
    import httpx

    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(timeout=httpx.Timeout(args.request_timeout), limits=limits,
                                 headers={"Authorization": "Bearer EMPTY"}) as client:
        served = [model["id"] for model in (await client.get(args.api_base + "/models")).json()["data"]]
        args.model = args.model or served[0]
        if args.model not in served:
            raise SystemExit(f"Server is not serving {args.model}; it serves {served}")
        kv_tokens = args.kv_tokens or kv_tokens_from_metrics(await read_metrics(client, args))
        if not kv_tokens:
            raise SystemExit("Could not read the KV cache size from /metrics; pass --kv-tokens")
        fit = estimate(kv_tokens, lengths, args.max_tokens)
        sizes = sorted(set(args.sizes or default_sizes(fit)))
        if args.max_seqs:
            # Use the live average-length capacity as a probe ceiling. The
            # watchdog still aborts earlier if actual replies exhaust memory.
            ceiling = min(args.max_seqs, max(sizes), max(1, fit["fits_at_mean_length"]))
            sizes = sorted({size for size in sizes if size <= ceiling} | {ceiling})
        await wait_until_idle(client, args, limit=0)
        # Same fixed warm-up as run.py, outside every trial.
        (await client.post(args.api_base + "/chat/completions", json={
            "model": args.model, "messages": [{"role": "user", "content": "Reply with OK."}],
            "max_tokens": 8, "temperature": 0, "seed": args.seed,
        })).raise_for_status()
        report = {
            "started_at_utc": datetime.now(timezone.utc).isoformat(), "model": args.model,
            "settings": {key: value for key, value in vars(args).items() if key not in ("runs", "output", "replay")},
            "prompts_replayed": len(prompts), "sizes": sizes, "fit_estimate": fit, "trials": [],
        }
        print(json.dumps(fit, indent=2), f"\nSizes to test: {sizes}", flush=True)
        request_numbers = itertools.count()
        for size in sizes:
            print(f"Batch size {size}: warm-up {args.warmup_seconds}s, measuring {args.measure_seconds}s", flush=True)
            trial = await run_trial(client, args, prompts, size, request_numbers)
            report["trials"].append(trial)
            report["recommendation"] = recommend(report["trials"], args.close_enough)
            output.write_text(json.dumps(report, indent=2))
            await wait_until_idle(client, args)
            if trial["stopped_early"]:
                print(f"Stopped: {trial['stopped_early']} {trial['error'] or ''}. Larger sizes skipped.", flush=True)
                break
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", type=Path,
                        help="Finished run or suite folders: their checkpoints give the prompts, their traces the lengths")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", help="Defaults to the model the server reports")
    parser.add_argument("--sizes", type=lambda text: [int(part) for part in text.split(",")],
                        help="Batch sizes to test, e.g. 8,16,24,32. Default: chosen from the KV cache estimate")
    parser.add_argument("--warmup-seconds", type=float, default=60.0, help="Discarded start of each trial")
    parser.add_argument("--measure-seconds", type=float, default=180.0, help="Measured part of each trial")
    parser.add_argument("--think-seconds", type=float, default=1.3,
                        help="Pause between a worker's reply and its next request (median grading time: 1.3)")
    parser.add_argument("--poll-seconds", type=float, default=2.0, help="How often the watchdog reads /metrics")
    parser.add_argument("--queue-seconds", type=float, default=15.0,
                        help="Stop a trial when requests have been waiting this long without a break")
    parser.add_argument("--close-enough", type=float, default=0.90,
                        help="Suggest the smallest size reaching this share of the best programs per second")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=4096, help="Reply cap per request, as in run.py")
    parser.add_argument("--seed", type=int, default=42, help="Fixes the prompt order and each request's sampling seed")
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--kv-tokens", type=int, help="KV cache size in tokens, if it cannot be read automatically")
    parser.add_argument("--replay", type=Path, help="Prompt/length bundle exported with --export-replay")
    parser.add_argument("--export-replay", type=Path, help="Export prompts and lengths to JSON without contacting vLLM")
    parser.add_argument("--max-seqs", type=int, help="Limit replay probes using the launch cap and estimated live KV capacity")
    parser.add_argument("--gpu", type=int, help="Enable nvidia-smi sampling of this GPU during replay")
    parser.add_argument("--estimate-only", action="store_true", help="Print the KV cache estimate; contacts nothing")
    parser.add_argument("--output", type=Path, help="Result JSON (default outputs/batch_sweep_<UTC time>.json)")
    args = parser.parse_args(argv)
    args.api_base = args.api_base.rstrip("/")
    if not args.api_base.endswith("/v1"):
        parser.error("--api-base must end in /v1")
    if args.sizes and min(args.sizes) < 1 or not 0 < args.close_enough <= 1:
        parser.error("Sizes must be positive and --close-enough must lie in (0, 1]")
    if args.max_seqs is not None and args.max_seqs < 1:
        parser.error("--max-seqs must be positive")
    if args.replay and (args.runs or args.export_replay):
        parser.error("Use either original run folders or --replay")
    if args.replay:
        prompts, lengths = load_replay(args.replay)
    else:
        lengths = load_request_tokens(args.runs)
        prompts = load_prompts(args.runs) if not args.estimate_only else []
    if not lengths:
        parser.error("No LLM requests found in traces/client-*.jsonl under the given folders")
    if args.estimate_only:
        kv_tokens = args.kv_tokens or kv_tokens_from_log(args.runs)
        if not kv_tokens:
            parser.error("No server.log with the KV cache size under the given folders; pass --kv-tokens")
        fit = estimate(kv_tokens, lengths, args.max_tokens)
        print(json.dumps({**fit, "sizes_a_sweep_would_test": default_sizes(fit)}, indent=2))
        return 0
    if not prompts:
        parser.error("No saved prompts found in checkpoint_*/programs_bulk.json under the given folders")
    if args.export_replay:
        args.export_replay.parent.mkdir(parents=True, exist_ok=True)
        with args.export_replay.open("x") as stream:
            json.dump({"prompts": prompts, "lengths": lengths}, stream)
        print(f"Saved {len(prompts)} distinct prompts and {len(lengths)} token-length pairs to {args.export_replay}")
        return 0
    random.Random(args.seed).shuffle(prompts)
    output = args.output or OPENEVOLVE_DIR / "outputs" / f"batch_sweep_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    if output.exists():
        parser.error(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = asyncio.run(sweep(args, prompts, lengths, output))
    advice = report["recommendation"]
    print(table(report["trials"]))
    if advice["batch_size"] is None:
        print("No tested size ran cleanly.")
    else:
        print(f"Suggested batch size: {advice['batch_size']} (smallest within {1 - args.close_enough:.0%} of the "
              f"fastest, {advice['fastest_size']}). Confirm with full runs of the loop.")
        if advice["throughput_still_rising"]:
            print("The largest size tested was the fastest and nothing failed: test larger sizes.")
    print(f"Results: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
