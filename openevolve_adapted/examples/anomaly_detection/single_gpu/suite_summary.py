"""Write a suite's cross-seed table: baseline_summary.json and baseline_summary.csv.

Usage: python suite_summary.py <suite_dir> <budget_seconds> <seed> [<seed> ...]
Environment: HPML_TARGET_F1, the search F1 whose first crossing is reported as time
to target. Without it the target is the median best search F1 across the seeds.

Reads each seed's summary.json and, when present, its heldout.json (written by
score_heldout.py after the run ended). Can be rerun on a finished suite.
"""

import csv
import json
import os
import statistics
import sys
from pathlib import Path


def summarize_suite(suite, budget, seeds, target_f1=None):
    suite, rows, curves = Path(suite), [], {}
    for seed in seeds:
        s = json.loads((suite / f"seed_{seed}/summary.json").read_text())
        m, r, t = s["best"]["metrics"], s["run"], s.get("trace_summary") or {}
        assert m.get("validity") == 1, f"Invalid best program for seed {seed}"
        g, lat, hw = t.get("programs") or {}, t.get("serving_latency") or {}, t.get("hardware_limit") or {}
        heldout_path = suite / f"seed_{seed}/heldout.json"
        heldout = (json.loads(heldout_path.read_text()) if heldout_path.exists() else s.get("heldout")) or {}
        pooled = heldout.get("pooled") or {}
        curves[seed] = t.get("best_f1_curve") or []
        rows.append({
            "seed": seed, "search_f1": m["combined_score"], "precision": m["precision"], "recall": m["recall"],
            "heldout_f1": pooled.get("f1"), "heldout_precision": pooled.get("precision"),
            "heldout_recall": pooled.get("recall"),
            "best_iteration": s["best"]["iteration"], "budget_seconds": r["budget_seconds"],
            "wall_seconds_including_cleanup": r["wall_seconds_including_cleanup"], "stop_reason": r["stop_reason"],
            "candidates_evaluated": (t.get("loop") or {}).get("candidates_evaluated"),
            "llm_requests": (t.get("llm") or {}).get("requests"),
            "replies_discarded": g.get("replies_discarded"), "programs_graded": g.get("graded"),
            "programs_valid": g.get("valid"), "programs_distinct_valid": g.get("distinct_valid_programs"),
            "mean_time_to_first_token_seconds": (lat.get("time_to_first_token") or {}).get("mean_seconds"),
            "mean_inter_token_latency_seconds": (lat.get("inter_token_latency") or {}).get("mean_seconds"),
            "decode_tokens_per_second": hw.get("decode_tokens_per_s"),
            "tokens_per_decode_step": hw.get("tokens_per_decode_step"),
            "fraction_of_memory_bandwidth": hw.get("fraction_of_memory_bandwidth"),
            "output_tokens_per_second_while_generating": (t.get("llm") or {}).get(
                "output_tokens_per_second_while_generating"),
            "mean_gpu_utilization_percent": (t.get("gpu") or {}).get("mean_utilization_percent"),
            "peak_gpu_memory_mib": (t.get("gpu") or {}).get("peak_memory_used_mib"),
        })
    scores = [row["search_f1"] for row in rows]
    # Time to target: a target fixed in advance, else the median best search F1 across the seeds.
    target = target_f1 if target_f1 is not None else statistics.median(scores)
    for row in rows:
        row["seconds_to_target_f1"] = next(
            (c["elapsed_seconds"] for c in sorted(curves[row["seed"]], key=lambda c: c["elapsed_seconds"])
             if c["elapsed_seconds"] <= row["budget_seconds"] and c["best_f1"] >= target), None)
    reached = [row["seconds_to_target_f1"] for row in rows if row["seconds_to_target_f1"] is not None]
    heldout_scores = [row["heldout_f1"] for row in rows if row["heldout_f1"] is not None]
    summary = {
        "budget_seconds_per_seed": budget, "seeds": seeds, "results": rows,
        "mean_search_f1": statistics.mean(scores),
        "target_search_f1": target, "target_fixed_in_advance": target_f1 is not None,
        "seeds_reaching_target": len(reached),
        "median_seconds_to_target_counting_misses_as_budget": statistics.median(
            [row["seconds_to_target_f1"] if row["seconds_to_target_f1"] is not None else budget for row in rows]),
        "sample_std_search_f1": statistics.stdev(scores) if len(scores) > 1 else None,
        "server_startup": (json.loads((suite / "server.startup.json").read_text())
                           if (suite / "server.startup.json").is_file() else None),
        # True only when every seed's best detector was scored on the held-out set.
        "heldout_evaluated": len(heldout_scores) == len(rows),
        "mean_heldout_f1": statistics.mean(heldout_scores) if len(heldout_scores) == len(rows) else None,
    }
    (suite / "baseline_summary.json").write_text(json.dumps(summary, indent=2))
    with (suite / "baseline_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return summary


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    target = os.environ.get("HPML_TARGET_F1")
    summary = summarize_suite(argv[0], int(argv[1]), [int(seed) for seed in argv[2:]], float(target) if target else None)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
