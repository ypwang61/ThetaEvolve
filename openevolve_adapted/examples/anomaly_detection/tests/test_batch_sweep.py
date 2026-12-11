"""CPU-only checks for the batch sweep against a mock server; no GPU or model."""

import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "single_gpu"))
import batch_sweep


def write_run(folder, prompts=6):
    """A run folder with saved prompts, a loop trace and a server log, as a real run leaves them."""
    checkpoint = folder / "seed_42/evolution/checkpoints/checkpoint_10"
    checkpoint.mkdir(parents=True)
    programs = {f"p{n}": {"prompts": {"diff_user": {"system": "task", "user": f"program {n}"}}} for n in range(prompts)}
    programs["initial"] = {"prompts": None}
    programs["repeat"] = {"prompts": {"diff_user": {"system": "task", "user": "program 0"}}}
    (checkpoint / "programs_bulk.json").write_text(json.dumps(programs))
    traces = folder / "seed_42/evolution/traces"
    traces.mkdir()
    spans = [{"name": "llm_request", "args": {"prompt_tokens": 1500, "completion_tokens": 100}},
             {"name": "llm_request", "args": {"prompt_tokens": 2000, "completion_tokens": 400}},
             {"name": "candidate_evaluation", "args": {"iteration": 1}}]
    (traces / "client-1.jsonl").write_text("\n".join(json.dumps(span) for span in spans) + '\n{"incomplete":')
    (folder / "server.log").write_text("INFO [kv_cache_utils.py:1087] GPU KV cache size: 9,600 tokens\n")


class MockServer:
    """Answers like vLLM; reports an eviction once more than `evict_above` requests are open at once."""

    def __init__(self, evict_above):
        state = self.state = {"running": 0, "tokens": 0, "prompt": 0, "preemptions": 0, "seeds": []}
        lock = threading.Lock()

        class Handler(BaseHTTPRequestHandler):
            def reply(self, body, content_type="application/json"):
                encoded = body.encode()
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def do_GET(self):
                if self.path == "/v1/models":
                    return self.reply(json.dumps({"data": [{"id": "mock-model"}]}))
                with lock:
                    page = (
                        'vllm:cache_config_info{block_size="16",num_gpu_blocks="600"} 1.0\n'
                        f'vllm:num_requests_running{{engine="0"}} {state["running"]}\n'
                        'vllm:num_requests_waiting{engine="0"} 0.0\n'
                        f'vllm:num_preemptions_total{{engine="0"}} {state["preemptions"]}\n'
                        f'vllm:generation_tokens_total{{engine="0"}} {state["tokens"]}\n'
                        f'vllm:prompt_tokens_total{{engine="0"}} {state["prompt"]}\n'
                    )
                self.reply(page, "text/plain")

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                with lock:
                    state["running"] += 1
                    state["seeds"].append(request.get("seed"))
                    if state["running"] > evict_above:
                        state["preemptions"] += 1
                time.sleep(0.05)
                with lock:
                    state["running"] -= 1
                    state["tokens"] += 10
                    state["prompt"] += 100
                try:
                    self.reply(json.dumps({"choices": [{"message": {"content": "code"}}],
                                           "usage": {"prompt_tokens": 100, "completion_tokens": 10}}))
                except OSError:
                    pass  # the sweep closed the connection at the end of a trial

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.api_base = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class BatchSweepTests(unittest.TestCase):
    def test_estimate_reads_saved_run_and_divides_the_kv_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            write_run(folder)
            self.assertEqual(len(batch_sweep.load_prompts([folder])), 6)  # the repeat is dropped
            lengths = batch_sweep.load_request_tokens([folder])
            self.assertEqual(lengths, [(1500, 100), (2000, 400)])
            self.assertEqual(batch_sweep.kv_tokens_from_log([folder]), 9600)
            fit = batch_sweep.estimate(9600, lengths, max_tokens=4096)
            self.assertEqual(fit["fits_at_mean_length"], 4)       # 9600 // 2000
            self.assertEqual(fit["fits_at_longest_seen"], 4)      # 9600 // 2400
            self.assertEqual(fit["fits_if_every_reply_hits_the_cap"], 1)  # 9600 // (2000 + 4096)
            self.assertEqual(batch_sweep.default_sizes(fit), [1, 2, 3, 4])

    def test_recommendation_takes_the_smallest_size_close_to_the_fastest(self):
        trials = [{"size": 4, "stopped_early": None, "requests_per_s": 0.40},
                  {"size": 8, "stopped_early": None, "requests_per_s": 0.92},
                  {"size": 16, "stopped_early": None, "requests_per_s": 1.00},
                  {"size": 32, "stopped_early": "eviction", "requests_per_s": 1.20}]
        advice = batch_sweep.recommend(trials, 0.90)
        self.assertEqual((advice["batch_size"], advice["fastest_size"]), (8, 16))
        self.assertEqual((advice["first_failed_size"], advice["first_failure"]), (32, "eviction"))
        self.assertFalse(advice["throughput_still_rising"])
        self.assertTrue(batch_sweep.recommend(trials[:3], 0.90)["throughput_still_rising"])
        self.assertIsNone(batch_sweep.recommend(trials[3:], 0.90)["batch_size"])

    def test_sweep_measures_each_size_and_stops_at_the_first_eviction(self):
        mock = MockServer(evict_above=4)
        try:
            with tempfile.TemporaryDirectory() as directory:
                folder = Path(directory)
                write_run(folder)
                output = folder / "sweep.json"
                code = batch_sweep.main([
                    str(folder), "--api-base", mock.api_base, "--sizes", "2,4,8,16",
                    "--warmup-seconds", "0.3", "--measure-seconds", "1.0", "--poll-seconds", "0.1",
                    "--think-seconds", "0", "--output", str(output),
                ])
                report = json.loads(output.read_text())
        finally:
            mock.close()
        self.assertEqual(code, 0)
        self.assertEqual(report["fit_estimate"]["kv_cache_tokens"], 9600)  # 600 blocks of 16, from /metrics
        two, four, eight = report["trials"]  # 16 is never started
        self.assertEqual([two["stopped_early"], four["stopped_early"], eight["stopped_early"]], [None, None, "eviction"])
        # Each mock request takes 0.05 s and returns 10 tokens: about 20 requests/s per worker.
        self.assertAlmostEqual(two["requests_per_s"], 40, delta=12)
        self.assertAlmostEqual(four["requests_per_s"], 80, delta=24)
        self.assertAlmostEqual(four["output_tokens_per_s"], 10 * four["requests_per_s"], delta=80)
        self.assertGreater(eight["preemptions"], 0)
        self.assertEqual(report["recommendation"]["batch_size"], 4)
        seeds = mock.state["seeds"][1:]  # after the warm-up request
        self.assertEqual(len(seeds), len(set(seeds)))  # every request has its own sampling seed


if __name__ == "__main__":
    unittest.main()
