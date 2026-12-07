import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "single_gpu"))
from upload_wandb import build_suite, describe, server_config


def span(name, start, seconds, **fields):
    return {"name": name, "ph": "X", "ts": start * 1e6, "dur": seconds * 1e6, "args": fields}


class UploadWandbTest(unittest.TestCase):
    def test_server_config_keeps_settings_and_drops_paths(self):
        config = server_config({
            "command": ["/home/someone/venv/bin/python", "-m", "vllm", "--model", "org/model", "--max-num-seqs", "8",
                        "--dtype", "bfloat16", "--enable-prefix-caching", "--no-enable-chunked-prefill",
                        "--compilation-config", '{"level": 3}'],
            "environment": {"VLLM_ATTENTION_BACKEND": "FLASH_ATTN"}, "gpu": "NVIDIA L4, 23034 MiB, 580",
        })
        self.assertEqual((config["model"], config["max_num_seqs"], config["dtype"]), ("org/model", 8, "bfloat16"))
        self.assertTrue(config["prefix_caching"])
        self.assertFalse(config["chunked_prefill"])
        self.assertFalse(config["eager_execution"])
        self.assertEqual(config["compilation_config"], {"level": 3})
        self.assertEqual(config["gpu"], "NVIDIA L4")
        self.assertNotIn("/home/", json.dumps(config))

    def test_suite_becomes_one_run_per_seed_ending_at_the_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            suite = Path(directory) / "suite_x"
            seed = suite / "seed_7"
            (seed / "evolution").mkdir(parents=True)
            (suite / "baseline_summary.json").write_text(json.dumps(
                {"target_search_f1": 0.5, "server_startup": {"startup_seconds": 20.0}}))
            trace = {
                "window": {}, "best_f1_curve": [{"elapsed_seconds": 1.0, "best_f1": 0.1},
                                                {"elapsed_seconds": 6.0, "best_f1": 0.6}],
                "stages": {"llm_generate": {"share_of_wall": 0.9, "total_seconds": 9.0, "median_seconds": 4.0},
                           "candidate_evaluation": {"share_of_wall": 0.08, "total_seconds": 0.8, "median_seconds": 1.0}},
                "llm": {"output_tokens_per_second_while_generating": 16.0},
                "programs": {"llm_requests": 2, "graded": 1, "valid": 1},
                "serving_latency": {"queue_time": {"mean_seconds": 0.0}, "decode_time": {"mean_seconds": 4.0}},
                "timeline": [{"from_second": 0, "requests_finished": 2, "output_tokens_per_second_while_generating": 16.0}],
            }
            (seed / "summary.json").write_text(json.dumps({
                "run": {"seed": 7, "budget_seconds": 10, "workers": 1, "command": ["/home/someone/python"]},
                "best": {"metrics": {"combined_score": 0.6, "precision": 0.7, "recall": 0.5}}, "trace_summary": trace}))
            (seed / "server_launch.json").write_text(json.dumps({"command": ["/home/someone/python", "--max-num-seqs", "1"]}))
            events = [
                span("iteration_result", 101, 0, iteration=0, outcome="initial", best_score=0.1, elapsed_seconds=1.0),
                span("llm_request", 101, 4, completion_tokens=40, prompt_tokens=100),
                span("candidate_evaluation", 105, 1),
                span("iteration_result", 106, 0, iteration=1, outcome="graded", best_score=0.6, score=0.6, valid=True,
                     elapsed_seconds=6.0),
                span("llm_request", 108, 4, completion_tokens=40),  # finishes after the 10 s budget
                {"name": "GPU utilization %", "ph": "C", "ts": 102.2e6, "args": {"util": 90.0}},
                {"name": "GPU utilization %", "ph": "C", "ts": 102.7e6, "args": {"util": 100.0}},
                {"name": "GPU utilization %", "ph": "C", "ts": 111.0e6, "args": {"util": 50.0}},  # after the budget
            ]
            (seed / "evolution/loop_trace.json").write_text(json.dumps({"traceEvents": events}))
            runs = build_suite(suite, "baseline")
        self.assertEqual(len(runs), 1)
        run = runs[0]
        self.assertEqual((run["name"], run["group"], run["id"]), ("baseline-seed7", "baseline", "suite_x-seed7"))
        self.assertEqual(run["summary"]["summary/seconds_to_target_f1"], 6.0)
        self.assertEqual(run["summary"]["summary/best_search_f1"], 0.6)
        self.assertAlmostEqual(run["summary"]["diagnostic/share_of_run_other"], 0.02)
        self.assertEqual(run["summary"]["diagnostic/stage_seconds/llm_generate"], 9.0)
        history = run["history"]
        self.assertEqual(history, sorted(history, key=lambda row: row["elapsed_seconds"]))
        self.assertLessEqual(max(row["elapsed_seconds"] for row in history), 60.0)  # only the minute row is later
        self.assertEqual(sum("requests/seconds" in row for row in history), 1)
        self.assertEqual([row["gpu/utilization_percent"] for row in history if "gpu/utilization_percent" in row], [95.0])
        self.assertEqual([row for row in history if row["elapsed_seconds"] == 10.0][0]["progress/best_search_f1"], 0.6)
        self.assertNotIn("/home/", json.dumps(run["config"]) + json.dumps(run["summary"]) + describe(run))


if __name__ == "__main__":
    unittest.main()
