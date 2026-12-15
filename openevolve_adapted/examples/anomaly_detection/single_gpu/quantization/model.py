"""Resolve pinned checkpoint metadata and check the exact files used by vLLM."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRESETS = json.loads((HERE / "models.json").read_text())
FULL_SHA = re.compile(r"[a-f0-9]{40}")
PATTERNS = ("*.safetensors", "*.json", "*.txt", "*.jinja", "*.model", "*.tiktoken")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_config(config, model):
    if config.get("model_type") != "qwen2" or "Qwen2ForCausalLM" not in config.get("architectures", []):
        raise ValueError("Expected the Qwen2ForCausalLM architecture")
    quant = config.get("quantization_config") or {}
    if quant.get("quant_method") != model["checkpoint_method"]:
        raise ValueError(f"Checkpoint metadata says {quant.get('quant_method')!r}; expected {model['checkpoint_method']!r}")
    if model.get("bits") is not None and quant.get("bits") != model["bits"]:
        raise ValueError("Unexpected checkpoint weight bit width")
    if model["checkpoint_method"] == "compressed-tensors":
        groups = list(quant.get("config_groups", {}).values())
        valid = bool(groups) and all(
            g["weights"].get("num_bits") == 8 and g["weights"].get("type") == "float"
            and g["weights"].get("strategy") == "channel" and g["weights"].get("dynamic") is False
            and g["input_activations"].get("num_bits") == 8 and g["input_activations"].get("type") == "float"
            and g["input_activations"].get("strategy") == "token" and g["input_activations"].get("dynamic") is True
            for g in groups
        )
        if quant.get("format") != "float-quantized" or quant.get("kv_cache_scheme") is not None or not valid:
            raise ValueError("Expected static channel-wise FP8 weights, dynamic token-wise FP8 activations, and no FP8 KV scheme")
    return quant


def inspect_snapshot(snapshot, model):
    """Audit declared format and inventory shards and scales from safetensors headers."""
    if not FULL_SHA.fullmatch(snapshot.name) or not snapshot.name.startswith(model["revision"]):
        raise ValueError(f"Unexpected model snapshot revision in {snapshot}")
    config = json.loads((snapshot / "config.json").read_text())
    quant = validate_config(config, model)
    index = snapshot / "model.safetensors.index.json"
    shards = (sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.is_file()
              else sorted(p.name for p in snapshot.glob("*.safetensors")))
    if not shards:
        raise ValueError("The snapshot has no safetensors weight shards")
    total_bytes, metadata_bytes, types = 0, 0, {}
    for shard in shards:
        path = snapshot / shard
        with path.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 0 < size <= 100_000_000:
                raise ValueError(f"Invalid safetensors header: {path}")
            header = json.loads(stream.read(size))
        total_bytes += path.stat().st_size
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            begin, end = tensor["data_offsets"]
            types[tensor["dtype"]] = types.get(tensor["dtype"], 0) + end - begin
            if re.search(r"(\.weight_scale|\.input_scale|\.scales|\.qzeros|\.g_idx)$", name):
                metadata_bytes += end - begin
            if end + size + 8 > path.stat().st_size:
                raise ValueError(f"Incomplete shard: {path}")
    if model["checkpoint_method"] == "compressed-tensors" and not types.get("F8_E4M3"):
        raise ValueError("FP8 checkpoint had no F8_E4M3 tensors")
    return {
        "model": model["id"], "revision": snapshot.name, "quantization_config": quant,
        "checkpoint_bytes_on_disk": total_bytes, "tensor_bytes_by_dtype": types,
        "named_quantization_metadata_bytes": metadata_bytes, "safetensors_shards": shards,
        "tokenizer_file_sha256": {name: sha256(snapshot / name) for name in
                                  ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
                                  if (snapshot / name).is_file()},
        "config_sha256": sha256(snapshot / "config.json"),
    }


def cached_snapshot(cache, model):
    if not FULL_SHA.fullmatch(model["revision"]):
        raise ValueError("Resolve the model revision with download before looking up a snapshot")
    return cache / ("models--" + model["id"].replace("/", "--")) / "snapshots" / model["revision"]


def download(cache, model):
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoTokenizer

    cache.mkdir(parents=True, exist_ok=True)
    snapshot = cached_snapshot(cache, model) if FULL_SHA.fullmatch(model["revision"]) else None
    if snapshot is not None and snapshot.is_dir():
        try:
            inspect_snapshot(snapshot, model)
            AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
        except (OSError, ValueError):
            snapshot = None
    else:
        snapshot = None
    if snapshot is None:
        info = HfApi().model_info(model["id"], revision=model["revision"], timeout=30, files_metadata=True)
        if not FULL_SHA.fullmatch(info.sha or "") or not info.sha.startswith(model["revision"]):
            raise ValueError("Hub did not resolve the requested revision")
        remote_bytes = sum(s.size or 0 for s in info.siblings if s.rfilename.endswith(".safetensors"))
        if shutil.disk_usage(cache).free < remote_bytes + 2 * 1024**3:
            raise ValueError(f"Reserve at least {(remote_bytes + 2 * 1024**3) / 1024**3:.1f} GiB in {cache}")
        snapshot = Path(snapshot_download(model["id"], revision=info.sha, cache_dir=cache,
                                          allow_patterns=PATTERNS, max_workers=4, etag_timeout=20))
    evidence = inspect_snapshot(snapshot, model)
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    probe = [{"role": "system", "content": "You edit Python detectors."},
             {"role": "user", "content": "Return an edit for detect_anomalies."}]
    tokens = tokenizer.apply_chat_template(probe, tokenize=True, add_generation_prompt=True, return_dict=False)
    evidence["tokenizer_probe_ids"] = tokens
    if model["id"] != PRESETS["bf16"]["id"]:
        baseline = Path(snapshot_download(PRESETS["bf16"]["id"], revision=PRESETS["bf16"]["revision"],
                                          cache_dir=cache, allow_patterns=["*.json", "*.txt", "*.jinja"],
                                          max_workers=4, etag_timeout=20,
                                          local_files_only=(cached_snapshot(cache, PRESETS["bf16"]) /
                                                            "tokenizer_config.json").is_file()))
        reference = AutoTokenizer.from_pretrained(str(baseline), local_files_only=True)
        evidence["matches_bf16_tokenizer"] = (
            tokenizer.get_vocab() == reference.get_vocab()
            and tokenizer.special_tokens_map == reference.special_tokens_map
            and tokenizer.apply_chat_template(probe, tokenize=False, add_generation_prompt=True)
            == reference.apply_chat_template(probe, tokenize=False, add_generation_prompt=True)
            and tokens == reference.apply_chat_template(probe, tokenize=True, add_generation_prompt=True,
                                                        return_dict=False)
        )
        if not evidence["matches_bf16_tokenizer"]:
            raise ValueError("Tokenizer, special tokens or chat template differ from the BF16 reference")
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--model-json", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    evidence = download(args.cache, json.loads(args.model_json))
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(evidence, indent=2) + "\n")
    tmp.replace(args.output)
    print(f"Verified {evidence['model']}@{evidence['revision']} ({args.output})")


if __name__ == "__main__":
    main()
