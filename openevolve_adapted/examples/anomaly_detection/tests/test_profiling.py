"""CPU-only checks for traces and vLLM profiler lifecycle; no model download."""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from openevolve.config import LLMConfig, LLMModelConfig
from openevolve.llm.openai import OpenAILLM
from openevolve.utils.trace_utils import (
    _profile_endpoint, merge_traces, profile_vllm_request, trace_span,
)


class ProfilingTests(unittest.TestCase):
    def test_merge_retains_worker_spans_and_errors_after_a_partial_write(self):
        with tempfile.TemporaryDirectory() as directory:
            environment = dict(os.environ, HPML_TRACE_DIR=directory)
            subprocess.run([
                sys.executable, "-c",
                "from openevolve.utils.trace_utils import trace_span\n"
                "with trace_span('worker', iteration=1): pass\n",
            ], env=environment, check=True)
            with patch.dict(os.environ, {"HPML_TRACE_DIR": directory}):
                with self.assertRaises(ValueError):
                    with trace_span("failed_evaluation"):
                        raise ValueError("synthetic failure")
            with (Path(directory) / f"client-{os.getpid()}.jsonl").open("a") as stream:
                stream.write('{"incomplete":')
            destination = Path(directory) / "loop.json"
            events = merge_traces(directory, destination)
            self.assertEqual({event["name"] for event in events}, {"worker", "failed_evaluation"})
            self.assertEqual(len({event["pid"] for event in events}), 2)
            failed = next(event for event in events if event["name"] == "failed_evaluation")
            self.assertEqual(failed["args"]["error"], "ValueError")
            self.assertEqual(json.loads(destination.read_text())["traceEvents"], events)

    def test_client_profiles_once_and_does_not_change_chat_responses(self):
        paths = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                paths.append(self.path)
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                payload = {"choices": [{"message": {"role": "assistant", "content": "a diff"}}]}
                encoded = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as directory:
                base = f"http://127.0.0.1:{server.server_port}/v1"
                config = LLMConfig(models=[LLMModelConfig(name="mock")], api_base=base, api_key="EMPTY", retries=0)
                client = OpenAILLM(config.models[0])
                with patch.dict(os.environ, {"HPML_TRACE_DIR": directory, "HPML_VLLM_PROFILE": "1", "NO_PROXY": "127.0.0.1,localhost"}):
                    for _ in range(2):
                        response = asyncio.run(client.generate("edit this code"))
                        self.assertEqual(response, "a diff")
                self.assertEqual(paths, ["/start_profile", "/v1/chat/completions", "/stop_profile", "/v1/chat/completions"])
                status = json.loads((Path(directory) / "gpu_profile_status.json").read_text())
                self.assertEqual(status["status"], "complete")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_generation_error_stops_the_gpu_profiler(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"HPML_TRACE_DIR": directory, "HPML_VLLM_PROFILE": "1"}):
                with patch("openevolve.utils.trace_utils._profile_endpoint") as endpoint:
                    with self.assertRaises(RuntimeError):
                        with profile_vllm_request("http://localhost:8000/v1", "EMPTY"):
                            raise RuntimeError("generation failed")
                self.assertEqual([call.args[1] for call in endpoint.call_args_list], ["start_profile", "stop_profile"])
                status = json.loads((Path(directory) / "gpu_profile_status.json").read_text())
                self.assertEqual(status["status"], "error")

    def test_profile_window_stops_the_profiler_once_before_the_call_ends(self):
        import time
        with tempfile.TemporaryDirectory() as directory:
            variables = {"HPML_TRACE_DIR": directory, "HPML_VLLM_PROFILE": "1", "HPML_VLLM_PROFILE_SECONDS": "0.05"}
            with patch.dict(os.environ, variables):
                with patch("openevolve.utils.trace_utils._profile_endpoint") as endpoint:
                    with profile_vllm_request("http://localhost:8000/v1", "EMPTY"):
                        time.sleep(0.3)
                        self.assertEqual([call.args[1] for call in endpoint.call_args_list], ["start_profile", "stop_profile"])
                self.assertEqual([call.args[1] for call in endpoint.call_args_list], ["start_profile", "stop_profile"])
                status = json.loads((Path(directory) / "gpu_profile_status.json").read_text())
                self.assertEqual((status["status"], status["stop_reason"]), ("complete", "window_elapsed"))

    def test_full_batch_profile_waits_until_every_request_is_decoding(self):
        import threading
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "single_gpu"))
        from run import profile_full_batch, requests_decoding

        def page(first_tokens, finished):
            return (f'vllm:time_to_first_token_seconds_count{{engine="0"}} {first_tokens}.0\n'
                    f'vllm:request_success_total{{finished_reason="stop"}} {finished}.0\n'
                    f'vllm:request_success_total{{finished_reason="length"}} 1.0\n'
                    'vllm:num_requests_running{engine="0"} 4.0\n')

        self.assertEqual(requests_decoding(page(6, 2)), 3)
        # Warm-up finished, then 2 of 4 decoding, then all 4, and still 4 at the end of the window.
        pages = iter([page(1, 0), page(3, 0), page(5, 0), page(5, 0)])
        with tempfile.TemporaryDirectory() as directory:
            status_path = Path(directory) / "traces/gpu_profile_status.json"
            with patch("openevolve.utils.trace_utils._profile_endpoint") as endpoint:
                profile_full_batch("http://localhost:8000/v1", 4, 0.01, status_path, threading.Event(),
                                   read_metrics=lambda: next(pages))
            self.assertEqual([call.args[1] for call in endpoint.call_args_list], ["start_profile", "stop_profile"])
            status = json.loads(status_path.read_text())
            self.assertEqual((status["status"], status["requests_decoding_at_start"], status["requests_decoding_at_stop"]),
                             ("complete", 4, 4))
            replaced = iter([page(5, 0), page(6, 1)])
            with patch("openevolve.utils.trace_utils._profile_endpoint"):
                profile_full_batch("http://localhost:8000/v1", 4, 0.01, status_path, threading.Event(),
                                   read_metrics=lambda: next(replaced))
            self.assertFalse(json.loads(status_path.read_text())["full_batch_throughout"])
            # A batch that never fills is reported, and the profiler is never started.
            with patch("openevolve.utils.trace_utils._profile_endpoint") as endpoint:
                profile_full_batch("http://localhost:8000/v1", 4, 0.01, status_path, threading.Event(),
                                   wait_seconds=0.0, read_metrics=lambda: page(3, 0))
            endpoint.assert_not_called()
            self.assertEqual(json.loads(status_path.read_text())["status"], "error")

    def test_counters_merge_with_spans_and_summarize_gpu_use(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "single_gpu"))
        from gpu_monitor import parse_metrics
        from trace_summary import summarize
        text = ('# HELP x\nvllm:num_requests_running{model_name="m"} 1.0\n'
                'vllm:generation_tokens_total{model_name="m"} 250.0\nother_metric 3\n')
        self.assertEqual(parse_metrics(text), {"requests_running": 1.0, "generation_tokens_total": 250.0})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            span = {"name": "llm_request", "ph": "X", "ts": 1_000_000, "dur": 2_000_000, "pid": 5, "tid": 1,
                    "args": {"completion_tokens": 40, "prompt_tokens": 10, "finish_reason": "stop"}}
            outer = dict(span, name="iteration", dur=4_000_000, args={})
            (root / "client-5.jsonl").write_text(json.dumps(outer) + "\n" + json.dumps(span) + "\n")
            counters = [{"name": "GPU utilization %", "ph": "C", "ts": ts, "pid": 0, "tid": 0, "args": {"util": util}}
                        for ts, util in ((2_000_000, 90.0), (4_000_000, 0.0))]
            (root / "client-gpu-monitor.jsonl").write_text("".join(json.dumps(event) + "\n" for event in counters))
            summary = summarize(merge_traces(root, root / "loop.json"))
        self.assertEqual(summary["llm"]["output_tokens_per_second_while_generating"], 20.0)
        self.assertEqual(summary["gpu"]["mean_utilization_during_llm_requests"], 90.0)
        self.assertEqual(summary["gpu"]["mean_utilization_outside_llm_requests"], 0.0)
        self.assertEqual(summary["stages"]["llm_request"]["share_of_wall"], 0.5)

    def test_summary_stops_at_the_deadline(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "single_gpu"))
        from trace_summary import summarize
        second = 1_000_000

        def span(name, start, seconds, **fields):
            return {"name": name, "ph": "X", "ts": start * second, "dur": seconds * second, "args": fields}

        # The run clock starts at 100 s; with a 10 s budget the deadline is at 110 s.
        events = [
            span("iteration_result", 101, 0, iteration=0, outcome="initial", best_score=0.1, elapsed_seconds=1.0),
            span("llm_request", 101, 4, completion_tokens=40),
            span("candidate_evaluation", 105, 1),
            span("iteration_result", 106, 0, iteration=1, outcome="graded", best_score=0.2, valid=True,
                 elapsed_seconds=6.0),
            span("llm_request", 106, 3, completion_tokens=30),   # reply in time,
            span("candidate_evaluation", 109, 2),                # still grading at the deadline
            span("llm_request", 111, 4, completion_tokens=40),   # started after the deadline
            span("candidate_evaluation", 115, 1),
        ]
        whole = summarize(events)
        self.assertEqual((whole["programs"]["llm_requests"], whole["loop"]["candidates_evaluated"]), (3, 3))
        self.assertNotIn("window", whole)
        cut = summarize(events, budget_seconds=10)
        self.assertEqual(cut["traced_wall_seconds"], 9.0)
        self.assertEqual(cut["window"]["spans_cut_short"], 1)
        self.assertEqual(cut["programs"]["llm_requests"], 2)
        self.assertEqual(cut["programs"]["graded"], 1)
        self.assertEqual(cut["programs"]["replies_without_recorded_outcome"], 1)
        self.assertEqual(cut["llm"]["completion_tokens"], 70)
        self.assertEqual(cut["loop"]["candidates_evaluated"], 1)
        # The grading cut short counts for its one second before the deadline only.
        self.assertEqual(cut["stages"]["candidate_evaluation"]["total_seconds"], 2.0)
        self.assertEqual(cut["stages"]["candidate_evaluation"]["count"], 1)
        self.assertEqual(cut["final_best_f1"], 0.2)
        # A run that ends before its budget is summarized whole.
        self.assertEqual(summarize(events, budget_seconds=60), whole)

    def test_tokens_per_decode_step_counts_shared_decode_time_once(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "single_gpu"))
        from trace_summary import summarize
        second = 1_000_000

        def page(tokens, decode_seconds, requests):
            return ("vllm:time_per_output_token_seconds_sum %s\nvllm:time_per_output_token_seconds_count %s\n"
                    "vllm:request_decode_time_seconds_sum %s\nvllm:request_decode_time_seconds_count %s\n"
                    % (tokens * 0.05, tokens, decode_seconds, requests))

        def per_step(starts):
            # Four requests of 10 s, each 200 tokens at 50 ms a step, all of it decoding.
            events = [{"name": "llm_request", "ph": "X", "ts": start * second, "dur": 10 * second,
                       "args": {"completion_tokens": 200}} for start in starts]
            with tempfile.TemporaryDirectory() as directory:
                (Path(directory) / "vllm_metrics_start.txt").write_text(page(0, 0, 0))
                (Path(directory) / "vllm_metrics_end.txt").write_text(page(800, 40, 4))
                return summarize(events, trace_dir=directory, weights_gib=14.0)["hardware_limit"]

        one_at_a_time = per_step([0, 10, 20, 30])
        self.assertAlmostEqual(one_at_a_time["tokens_per_decode_step"], 1.0)
        self.assertAlmostEqual(one_at_a_time["decode_tokens_per_s"], 20.0)
        four_at_once = per_step([0, 0, 0, 0])
        self.assertAlmostEqual(four_at_once["tokens_per_decode_step"], 4.0)
        self.assertAlmostEqual(four_at_once["decode_tokens_per_s"], 80.0)
        self.assertAlmostEqual(four_at_once["mean_concurrent_requests"], 4.0)
        # Two pairs, each pair half overlapping: 30 s of clock time for 40 s of requests.
        self.assertAlmostEqual(per_step([0, 5, 20, 25])["tokens_per_decode_step"], 4 / 3)

    def test_opt_out_makes_no_profiler_calls(self):
        with patch.dict(os.environ, {"HPML_VLLM_PROFILE": "0"}):
            with patch("openevolve.utils.trace_utils._profile_endpoint") as endpoint:
                with profile_vllm_request("https://openrouter.ai/api/v1", "fake-key"):
                    pass
            endpoint.assert_not_called()

    def test_remote_providers_cannot_receive_gpu_profiler_calls(self):
        with self.assertRaises(ValueError):
            _profile_endpoint("https://openrouter.ai/api/v1", "start_profile", "fake-key")


if __name__ == "__main__":
    unittest.main()
