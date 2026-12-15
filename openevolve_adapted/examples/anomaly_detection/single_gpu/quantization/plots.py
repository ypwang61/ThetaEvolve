"""Make matched report figures when the underlying measurements are available."""

from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

COLORS = ("#24476a", "#d77e2d", "#15847b", "#8d5294", "#b5473e", "#76833d", "#4a9fc5")
KERNELS = {
    "matrix_times_vector_gemv": "GEMV", "matrix_times_matrix_gemm": "GEMM",
    "fp8_matrix_multiply": "FP8 matrix multiply", "quantized_matrix_multiply": "Packed matrix multiply",
    "quantization": "Quantization", "dequantization": "Dequantization", "attention": "Attention",
    "kv_cache": "KV cache", "activation_and_norm": "Activation / norm", "memory_copy": "Memory",
    "other": "Other",
}
KERNEL_COLORS = ("#24476a", "#d77e2d", "#15847b", "#8d5294", "#66a544", "#b5473e",
                 "#4a9fc5", "#4e746c", "#ad923d", "#677588", "#a29aa4")


def label(name):
    return name.replace("bf16-", "BF16 ").replace("fp8-", "FP8 ").replace("-cap64", "").replace("-replay", " replay")


def figures(out, seeds, progress, profiles, sweeps, table):
    out.mkdir()
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#1b2e41", "text.color": "#132a3b", "pdf.fonttype": 42,
                         "figure.dpi": 150, "savefig.dpi": 300})
    configs = sorted({entry["configuration"] for entry in seeds})
    colors = {key: COLORS[i % len(COLORS)] for i, key in enumerate(configs)}
    summary = {(entry["configuration"], entry["metric"]): entry for entry in table}

    def save(fig, name):
        fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(out / f"{name}.png", bbox_inches="tight")
        plt.close(fig)

    def metric_bars(fig, axes, name, specifications):
        visible = 0
        for ax, (metric, title, units) in zip(axes.flat, specifications):
            recorded = [(k, summary.get((k, metric), {})) for k in configs]
            recorded = [(k, s) for k, s in recorded if s.get("mean") is not None]
            if not recorded:
                ax.set_visible(False)
                continue
            keys = [k for k, _ in recorded]
            ax.bar(range(len(keys)), [s["mean"] for _, s in recorded], color=[colors[k] for k in keys],
                   yerr=[s["sample_sd"] or 0 for _, s in recorded], capsize=3, alpha=0.87, width=0.63)
            for i, config in enumerate(keys):
                samples = [entry[metric] for entry in seeds if entry["configuration"] == config and entry[metric] is not None]
                ax.scatter([i + (j - (len(samples) - 1) / 2) * 0.055 for j in range(len(samples))], samples,
                           s=13, color="#172b3a", edgecolor="white", linewidth=0.3, zorder=4)
            ax.set(title=title, ylabel=units)
            if units in {"F1", "Precision", "Recall"}:
                ax.set_ylim(0, 1)
            if metric == "peak_kv_pct":
                ax.set_ylim(0, 100)
            ax.set_xticks(range(len(keys)), [label(c) for c in keys], rotation=20, ha="right")
            ax.grid(axis="y", alpha=0.17)
            visible += 1
        if visible:
            save(fig, name)
        else:
            plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), layout="constrained")
    metric_bars(fig, axes, "throughput", (("output_tps", "Aggregate output throughput", "Output tokens/s"),
                                    ("valid_per_min", "Valid candidates", "Candidates/min")))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), layout="constrained")
    metric_bars(fig, axes, "detector_quality", (("search_f1", "Search-set F1", "F1"), ("heldout_f1", "Held-out F1", "F1"),
                                         ("heldout_precision", "Held-out precision", "Precision"),
                                         ("heldout_recall", "Held-out recall", "Recall")))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), layout="constrained")
    metric_bars(fig, axes, "memory", (("weight_gib", "Model load allocation", "GiB"),
                                ("peak_gpu_mib", "Peak total GPU allocation", "MiB"),
                                ("kv_tokens", "GPU KV capacity", "Tokens"),
                                ("peak_kv_pct", "Peak KV usage", "% of slot capacity")))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), layout="constrained")
    latency_metric = ("tpot_s", "Time per output token", "s/token") if any(r["tpot_s"] is not None for r in seeds) else (
        "itl_ms", "Inter-token latency", "ms")
    metric_bars(fig, axes, "server_phases", (("ttft_s", "Time to first token", "s/request"),
                                      latency_metric, ("prefill_s", "Prefill", "s/request"),
                                      ("decode_s", "Decode", "s/request")))
    if any(entry["cost_usd"] is not None for entry in seeds):
        fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.8), layout="constrained")
        metric_bars(fig, axes, "cost", (("cost_usd", "Per timed run", "USD"), ("usd_per_valid", "Per valid candidate", "USD"),
                                    ("usd_per_million_output_tokens", "Per million output tokens", "USD")))

    fig, ax = plt.subplots(figsize=(5, 2.9), layout="constrained")
    shown, miss = set(), False
    for r in seeds:
        if r["target_observed"] is None:
            continue
        key = r["configuration"]
        offset = 0.10 * (configs.index(key) - (len(configs) - 1) / 2)
        if r["target_observed"]:
            ax.scatter(r["seed"] + offset, r["target_seconds"], color=colors[key],
                       label=label(key) if key not in shown else None)
            shown.add(key)
        else:
            ax.scatter(r["seed"] + offset, r["budget_s"], marker="v", color=colors[key], facecolors="none",
                       label="Miss at budget" if not miss else None)
            miss = True
    if shown or miss:
        ax.set(xlabel="Seed", ylabel="Seconds to search F1 ≥ 0.50", ylim=(0, None))
        ax.set_xticks(sorted({r["seed"] for r in seeds}))
        ax.legend(frameon=False)
        save(fig, "target_time")
    else:
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8), layout="constrained", sharey=True)
    curves = defaultdict(list)
    for p in progress:
        curves[p["configuration"], p["seed"]].append(p)
    for ax, xkey, units in zip(axes, ("elapsed_s", "evaluated_candidates"), ("Elapsed search seconds", "Candidates evaluated")):
        shown = set()
        for (config, seed), points in sorted(curves.items()):
            series = [(p[xkey], p["best_f1"]) for p in points if p[xkey] is not None]
            if series:
                ax.step(*zip(*series), where="post", alpha=0.6, color=colors[config],
                        label=label(config) if config not in shown else None)
                shown.add(config)
        ax.axhline(0.50, linestyle="--", linewidth=0.7, color="#595959")
        ax.set(xlabel=units, ylabel="Best search F1" if ax is axes[0] else "")
        if shown and ax is axes[0]:
            ax.legend(frameon=False, loc="lower right")
    save(fig, "search_convergence")

    if sweeps:
        grouped = defaultdict(list)
        for row in sweeps:
            grouped[row["configuration"]].append(row)
        fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.8), layout="constrained")
        for i, (key, trials) in enumerate(sorted(grouped.items())):
            clean = sorted((v for v in trials if not v["stopped_early"]), key=lambda v: v["size"])
            failed = [v for v in trials if v["stopped_early"]]
            for ax, metric, title, unit in zip(axes, ("output_tokens_per_s", "mean_request_seconds", "peak_kv_cache_usage"),
                                              ("Throughput", "Per-request latency", "KV pressure"),
                                              ("Output tokens/s", "Seconds", "Peak fraction")):
                pts = [(v["size"], v[metric]) for v in clean if v.get(metric) is not None]
                if pts:
                    ax.plot(*zip(*pts), color=COLORS[i % len(COLORS)], marker="o", markersize=3, label=label(key))
                for v in failed:
                    if v.get(metric) is not None:
                        ax.scatter(v["size"], v[metric], marker="x", color=COLORS[i % len(COLORS)], s=29)
                ax.set(title=title, xlabel="Concurrent replay workers", ylabel=unit)
        if axes[0].get_legend_handles_labels()[0]:
            axes[0].legend(frameon=False)
        save(fig, "batch_sweep")

    valid_profiles = [r for r in profiles if r["valid_window"] or
                      (r["configuration"] == "bf16-w1" and r["busy_fraction"] is not None)]
    if valid_profiles:
        fig, axes = plt.subplots(1, 2, figsize=(8.1, 2.8), layout="constrained")
        names = [label(p["configuration"]) for p in valid_profiles]
        left = [0.0] * len(names)
        for i, (key, legend) in enumerate(KERNELS.items()):
            fractions = [p.get(key, 0) for p in valid_profiles]
            if any(fractions):
                axes[0].barh(names, fractions, left=left, label=legend, color=KERNEL_COLORS[i])
                left = [a + b for a, b in zip(left, fractions)]
        axes[0].set(xlabel="Fraction of summed GPU event time", xlim=(0, 1))
        axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncols=2, fontsize=7)
        busy = [p["busy_fraction"] or 0 for p in valid_profiles]
        idle = [p["idle_fraction"] or 0 for p in valid_profiles]
        axes[1].barh(names, busy, label="Busy", color="#24476a")
        axes[1].barh(names, idle, left=busy, label="Idle", color="#e19d58")
        axes[1].set(xlabel="Fraction of diagnostic window", xlim=(0, 1))
        axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncols=2, fontsize=7)
        save(fig, "kernel_profile")

    fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
    for config in configs:
        group = [r for r in seeds if r["configuration"] == config and r["heldout_f1"] is not None
                 and r["output_tps"] is not None]
        if group:
            ax.scatter([r["output_tps"] for r in group], [r["heldout_f1"] for r in group], color=colors[config],
                       label=label(config), s=24)
    if ax.get_legend_handles_labels()[0]:
        ax.set(xlabel="Aggregate output tokens/s", ylabel="Held-out F1")
        ax.legend(frameon=False)
        save(fig, "performance_quality")
    else:
        plt.close(fig)
