"""CPU checks for the quantization runner and its offline tools."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SG = Path(__file__).resolve().parents[1] / "single_gpu"
sys.path[:0] = [str(SG / "quantization"), str(SG)]
import analyze
import analyze_kernel_trace
import model
import runner
import upload_wandb
from batch_sweep import load_replay


class QuantizationTests(unittest.TestCase):
    def test_preset_pin_and_launch_flags(self):
        for name, method, dtype in (("fp8", "compressed-tensors", "bfloat16"),
                                    ("bf16", None, "bfloat16"), ("gptq-int4", None, "half"),
                                    ("gptq-int8", None, "half"), ("awq", None, "half")):
            with self.subTest(name=name):
                args = runner.parse_args(["fixed", "--model", name, "--port", "8021", "--seeds", "43,44"])
                self.assertEqual(args.seeds, [43, 44])
                checkpoint = runner.model_options(args)
                call = runner.server_command(args, checkpoint, Path("/tmp/test"))
                self.assertEqual(analyze.flag(call, "--revision"), model.PRESETS[name]["revision"])
                self.assertEqual(analyze.flag(call, "--tokenizer-revision"), model.PRESETS[name]["revision"])
                self.assertEqual(analyze.flag(call, "--quantization"), method)
                self.assertEqual(analyze.flag(call, "--dtype"), dtype)
                self.assertEqual(analyze.flag(call, "--port"), "8021")
                self.assertEqual(analyze.flag(call, "--kv-cache-dtype"), "auto")

    def test_model_override_needs_its_own_revision(self):
        with self.assertRaisesRegex(ValueError, "requires"):
            runner.model_options(runner.parse_args(["fixed", "--model-id", "Qwen/alternate"]))
        with self.assertRaisesRegex(ValueError, "cannot be reused"):
            runner.model_options(runner.parse_args(["fixed", "--revision", model.PRESETS["bf16"]["revision"]]))

    def test_fp8_config_uses_dynamic_input_and_static_weight_scaling(self):
        config = {"architecture": "qwen2", "model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"],
                  "quantization_config": {"format": "float-quantized", "quant_method": "compressed-tensors",
                                           "config_groups": {"group": {
                                               "weights": {"num_bits": 8, "type": "float", "strategy": "channel", "dynamic": False},
                                               "input_activations": {"num_bits": 8, "type": "float", "strategy": "token",
                                                                     "dynamic": True},
                                           }}}}
        model.validate_config(config, model.PRESETS["fp8"])
        config["quantization_config"]["kv_cache_scheme"] = {"num_bits": 8}
        with self.assertRaisesRegex(ValueError, "KV scheme"):
            model.validate_config(config, model.PRESETS["fp8"])

    def test_dry_run_leaves_no_output_and_stage_names_are_unambiguous(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as stdout:
            out = Path(tmp) / "with spaces"
            result = runner.main(["recommended", "--out", str(out), "--label", "pilot", "--dry-run"])
            self.assertEqual(result, 0)
            self.assertFalse(out.exists())
            self.assertIn("pilot-fp8-w34-cap64", stdout.getvalue())
            self.assertIn("Dry run complete", stdout.getvalue())

    def test_server_evidence_rejects_wrong_runtime_method(self):
        checkpoint = model.PRESETS["fp8"]
        rev = checkpoint["revision"]
        startup = "\n".join([
            "non-default args: {'max_num_seqs': 64}",
            "Using Flash Attention backend on V1 engine.",
            f"Initializing a V1 LLM engine (v0.11.0) with config: revision={rev}, tokenizer_revision={rev}, "
            "dtype=torch.bfloat16, quantization=compressed-tensors, kv_cache_dtype=auto, "
            "enforce_eager=True, enable_prefix_caching=False, chunked_prefill_enabled=True, "
            "max_seq_len=8192, speculative_config=None",
            "Model loading took 8.121 GiB and 4.500 seconds",
            "GPU KV cache size: 120,000 tokens",
        ])
        self.assertEqual(runner.runtime_evidence(startup, checkpoint, "auto", 64)["kv_cache_tokens"], 120000)
        with self.assertRaisesRegex(ValueError, "quantization"):
            runner.runtime_evidence(startup.replace("quantization=compressed-tensors", "quantization=None"), checkpoint, "auto", 64)
        with self.assertRaisesRegex(ValueError, "sequence limit"):
            runner.runtime_evidence(startup, checkpoint, "auto", 32)

    def test_checkpoint_missing_replay_fails_without_a_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = runner.parse_args(["recommended", "--replay", str(Path(tmp) / "missing")])
            with self.assertRaisesRegex(ValueError, "original checkpoint"):
                runner.verify_replay(args)
            replay = Path(tmp) / "replay.json"
            replay.write_text(json.dumps({"prompts": [["sys", "user"], ["sys", "user"]], "lengths": [[1, 2]]}))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_replay(replay)

    @unittest.skipUnless(os.name == "posix", "requires POSIX process groups")
    def test_failing_process_keeps_log_and_pack_excludes_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            root.mkdir()
            log = root / "failure.log"
            with self.assertRaisesRegex(ValueError, "Exit 4"):
                runner.checked_process([sys.executable, "-c", "print('test log'); raise SystemExit(4)"],
                                       log, os.environ.copy(), 5)
            self.assertIn("test log", log.read_text())
            (root / "model.safetensors").write_bytes(b"fixture")
            destination = Path(tmp) / "archives"
            runner.pack(root, destination)
            from zipfile import ZipFile
            archive = next(destination.glob("*.zip"))
            with ZipFile(archive) as zipped:
                self.assertEqual(zipped.namelist(), ["run/failure.log"])
            self.assertIn(model.sha256(archive), archive.with_suffix(".zip.sha256").read_text())

    def test_kernel_preserves_unknown_names_and_unions_overlaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.pt.trace.json"
            named = "unsupported " + "x" * 120
            path.write_text(json.dumps({"traceEvents": [
                {"cat": "kernel", "name": "gemm<cutlass::float_e4m3_t>", "ts": 0, "dur": 4},
                {"cat": "kernel", "name": "dynamic_scaled_fp8_quant", "ts": 3, "dur": 4},
                {"cat": "kernel", "name": named, "ts": 9, "dur": 1},
            ]}))
            out = analyze_kernel_trace.analyze(path)
            self.assertEqual(out["gpu_busy_fraction"], 0.8)
            self.assertEqual(out["kernel_time_share_by_family"]["fp8_matrix_multiply"], 4 / 9)
            self.assertIn(named, out["unknown_kernel_seconds"])
            self.assertEqual(analyze_kernel_trace.family("cutlass_scaled_mm_sm89"), "other")

    def test_missing_results_stay_missing_and_zero_is_measured(self):
        table = analyze.aggregate([{"configuration": "fp8", "seed": 42, "target_seconds": None, "preemptions": 0}])
        keyed = {r["metric"]: r for r in table}
        self.assertEqual(keyed["target_seconds"]["n"], 0)
        self.assertIsNone(keyed["target_seconds"]["mean"])
        self.assertEqual(keyed["preemptions"]["mean"], 0)

    def test_wandb_offline_routes_without_network(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules) as modules:
            from unittest.mock import Mock
            fake = Mock()
            modules["wandb"] = fake
            entry = {"id": "suite-seed42", "name": "fp8-seed42", "group": "fp8", "job_type": "timed_run",
                     "config": {"quantization": "compressed-tensors"}, "summary": {"summary/heldout_f1": 0.0},
                     "history": [{"elapsed_seconds": 4, "progress/best_search_f1": 0.1}]}
            upload_wandb.upload(entry, "thetaevolve-single-gpu", offline=True, directory=Path(tmp))
            self.assertEqual(fake.init.call_args.kwargs["mode"], "offline")
            fake.init.return_value.summary.update.assert_called_once_with(entry["summary"])
            fake.init.return_value.finish.assert_called_once()

    def test_fixed_budget_has_no_controller_target(self):
        run = subprocess.check_output(
            [sys.executable, str(SG / "run.py"), "--mode", "benchmark", "--fixed-budget", "--print-command"],
            text=True)
        self.assertNotIn("--target-score", run.splitlines()[0])


if __name__ == "__main__":
    unittest.main()
