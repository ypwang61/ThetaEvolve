"""Summarize a vLLM torch-profiler trace: how busy the GPU was and on what.

Usage: python analyze_kernel_trace.py <dir or *.pt.trace.json.gz> [--output kernel_summary.json]
"""

import argparse
import gzip
import json
from pathlib import Path

FAMILIES = (
    ("quantization", ("dynamic_scaled_fp8_quant", "static_scaled_fp8_quant", "scaled_int8_quant",
                      "per_token_group_quant", "per_token_quant", "dynamic_per_token_scaled_fp8_quant")),
    ("dequantization", ("awq_dequantize", "gptq_dequant", "dequantize", "dequant_kernel")),
    ("fp8_matrix_multiply", ("sm89_fp8", "fp8_gemm", "f8f8")),
    ("quantized_matrix_multiply", ("marlin_gemm", "gptq_gemm", "awq_gemm")),
    ("kv_cache", ("reshape_and_cache", "copy_blocks", "concat_and_cache")),
    ("matrix_times_vector_gemv", ("gemv",)),
    ("matrix_times_matrix_gemm", ("gemm",)),
    ("attention", ("flash", "attention")),
    ("memory_copy", ("memcpy", "memset")),
    ("activation_and_norm", ("act_and_mul", "rms_norm", "norm", "silu")),
)


def family(name):
    lowered = name.lower()
    if "gemm" in lowered and any(t in lowered for t in ("float_e4m3_t", "float_e5m2_t", "__nv_fp8_e4m3")):
        return "fp8_matrix_multiply"
    return next((label for label, keys in FAMILIES if any(key in lowered for key in keys)), "other")


def analyze(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    gpu = sorted((e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")), key=lambda e: e["ts"])
    if not gpu:
        return {"file": str(path), "gpu_events": 0}
    start, end = gpu[0]["ts"], max(e["ts"] + e["dur"] for e in gpu)
    busy, low, high = 0.0, gpu[0]["ts"], gpu[0]["ts"] + gpu[0]["dur"]
    for event in gpu[1:]:
        if event["ts"] > high:
            busy, low, high = busy + high - low, event["ts"], event["ts"] + event["dur"]
        else:
            high = max(high, event["ts"] + event["dur"])
    busy += high - low
    by_family, by_name, unknown = {}, {}, {}
    for event in gpu:
        name = event["name"]
        label = ("memory_copy" if event["cat"] in ("gpu_memcpy", "gpu_memset") else family(name))
        by_family[label] = by_family.get(label, 0.0) + event["dur"]
        by_name[name] = by_name.get(name, 0.0) + event["dur"]
        if label == "other":
            unknown[name] = unknown.get(name, 0.0) + event["dur"]
    total = sum(by_family.values())
    launches = [e for e in events if e.get("cat") == "cuda_runtime" and e["name"] == "cudaLaunchKernel"]
    window = (end - start) / 1e6
    return {
        "file": str(path), "window_seconds": window, "gpu_events": len(gpu),
        "gpu_busy_fraction": busy / (end - start) if window else None,
        "gpu_idle_between_kernels_fraction": 1 - busy / (end - start) if window else None,
        "gpu_busy_seconds": busy / 1e6,
        "summed_gpu_event_seconds": total / 1e6,
        "kernel_launches_per_second": len(launches) / window if window else None,
        "cpu_seconds_in_kernel_launch_calls": sum(e["dur"] for e in launches) / 1e6,
        "cpu_seconds_in_cuda_sync_calls": sum(e.get("dur", 0) for e in events if e.get("cat") == "cuda_runtime"
                                              and "synchronize" in e["name"].lower()) / 1e6,
        "kernel_time_share_by_family": {k: v / total for k, v in sorted(by_family.items(), key=lambda i: -i[1])}
                                        if total else {},
        "top_kernels": [{"name": k, "share": v / total} for k, v in sorted(by_name.items(), key=lambda i: -i[1])[:8]]
                       if total else [],
        "unknown_kernel_seconds": {k: v / 1e6 for k, v in sorted(unknown.items(), key=lambda i: -i[1])},
        "note": "gemv = one token's vector per weight matrix (batch of 1); a batched server shifts this to gemm. "
                "Idle-between-kernels bounds what CUDA graphs can remove.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--profile-status", type=Path, help="gpu_profile_status.json of the run, copied into the summary")
    args = parser.parse_args(argv)
    files = sorted(args.path.glob("*.pt.trace.json*")) if args.path.is_dir() else [args.path]
    if not files:
        parser.error(f"No PyTorch trace files in {args.path}")
    # The engine-core process holds the CUDA events; the API process trace is tiny.
    summary = max((analyze(path) for path in files), key=lambda item: item.get("gpu_events", 0))
    if not summary["gpu_events"]:
        parser.error("No CUDA work in the supplied PyTorch traces")
    if args.profile_status and args.profile_status.exists():
        # Says when the recording was taken and, for a batch, how many requests were decoding.
        summary["recording"] = json.loads(args.profile_status.read_text())
    text = json.dumps(summary, indent=2)
    if args.output:
        args.output.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
