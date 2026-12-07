import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "single_gpu"))
from suite_summary import summarize_suite


def write_seed(suite, seed, search_f1, crossed_at, heldout_f1=None):
    directory = suite / f"seed_{seed}"
    directory.mkdir(parents=True)
    (directory / "summary.json").write_text(json.dumps({
        "best": {"iteration": 3, "metrics": {"combined_score": search_f1, "precision": 0.6, "recall": 0.5, "validity": 1}},
        "run": {"budget_seconds": 900, "wall_seconds_including_cleanup": 913.0, "stop_reason": "wall_timeout"},
        "trace_summary": {"best_f1_curve": [{"elapsed_seconds": 2.0, "best_f1": 0.1},
                                            {"elapsed_seconds": crossed_at, "best_f1": search_f1}],
                          "programs": {"graded": 5, "valid": 4}, "llm": {"requests": 6}},
    }))
    if heldout_f1 is not None:
        (directory / "heldout.json").write_text(json.dumps(
            {"pooled": {"f1": heldout_f1, "precision": 0.3, "recall": 0.2}}))


class SuiteSummaryTest(unittest.TestCase):
    def test_reports_time_to_target_and_heldout_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            suite = Path(directory)
            (suite / "server.startup.json").write_text(json.dumps({"startup_seconds": 28.0}))
            write_seed(suite, 42, 0.55, 100.0, heldout_f1=0.30)
            write_seed(suite, 43, 0.45, 50.0, heldout_f1=0.20)
            summary = summarize_suite(suite, 900, [42, 43], target_f1=0.5)
            saved = json.loads((suite / "baseline_summary.json").read_text())
            header = (suite / "baseline_summary.csv").read_text().splitlines()[0]
        self.assertEqual(summary, saved)
        self.assertEqual([row["seconds_to_target_f1"] for row in summary["results"]], [100.0, None])
        self.assertEqual(summary["seeds_reaching_target"], 1)
        self.assertEqual(summary["median_seconds_to_target_counting_misses_as_budget"], 500.0)
        self.assertEqual([row["heldout_f1"] for row in summary["results"]], [0.30, 0.20])
        self.assertTrue(summary["heldout_evaluated"])
        self.assertAlmostEqual(summary["mean_heldout_f1"], 0.25)
        self.assertIn("heldout_f1", header)

    def test_heldout_is_not_claimed_when_a_seed_was_not_scored(self):
        with tempfile.TemporaryDirectory() as directory:
            suite = Path(directory)
            (suite / "server.startup.json").write_text(json.dumps({"startup_seconds": 28.0}))
            write_seed(suite, 42, 0.55, 100.0, heldout_f1=0.30)
            write_seed(suite, 43, 0.45, 50.0)
            summary = summarize_suite(suite, 900, [42, 43], target_f1=0.5)
        self.assertFalse(summary["heldout_evaluated"])
        self.assertIsNone(summary["mean_heldout_f1"])
        self.assertEqual([row["heldout_f1"] for row in summary["results"]], [0.30, None])


if __name__ == "__main__":
    unittest.main()
