#!/usr/bin/env python3
"""Evaluate the pinned post-trained reference models with the canonical V15 scorer."""

import argparse
from contextlib import ExitStack
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import time

import torch
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1] / "src" / "fjpt"
sys.path.insert(0, str(ROOT))

from run_fjpt import MODEL_FILES, exclusive_files, model_fingerprint
from runtime import K2_REPO, device_context, final_tokenizer, load_final_model
from storage import atomic_json
from eval_suite import (
    BENCHMARK_KEYS, MC_NORMALIZED, evaluate_all, evaluation_contract, load_hf_benchmarks, require_canonical_data,
)
from eval_suite.validation import valid_metrics


TARGETS = {
    "k2_sft": dict(repo=K2_REPO, revision="sft_2_2500", commit="ea391f036235748ba1f61c9a16d3a2da4a985abf",
                   model_type="k2_horizon"),
    "k2_rl": dict(repo=K2_REPO, revision="main", commit="364e884e27fad049a325b9246902a28d25f2da11",
                  model_type="k2_horizon"),
    "qwen35_4b_post": dict(repo="Qwen/Qwen3.5-4B", revision="main", commit="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
                          model_type="qwen3_5"),
}
RESULT_NAME = "EVAL_V15_REF.json"
DUMP_NAME = "gsm8k_v15_ref.jsonl"
SHA256 = re.compile(r"[0-9a-f]{64}")
METRICS = dict.fromkeys(BENCHMARK_KEYS, "acc") | dict.fromkeys(MC_NORMALIZED, "acc_norm") | {"wikitext103": "ppl"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", nargs="+", choices=tuple(TARGETS), default=tuple(TARGETS))
    parser.add_argument("--save-root", type=Path, required=True)
    parser.add_argument("--model-cache-dir", type=Path, help="Hub cache or parent directory for temporary downloads")
    parser.add_argument("--clean-model-cache", action="store_true", help="Use and remove a private cache for each model")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--allow-any-cuda", action="store_true", help="Allow Colab L4 or another BF16 CUDA host")
    return parser.parse_args(argv)


def external7_average(scores):
    keys = BENCHMARK_KEYS[:7]
    return sum(scores[key][METRICS[key]] for key in keys) / len(keys)


def valid_dump(path, info, rows):
    if not isinstance(info, dict) or info.get("file") != path.name or info.get("rows") != rows:
        return False
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        return False
    return len(payload.splitlines()) == rows and hashlib.sha256(payload).hexdigest() == info.get("sha256")


def eval_complete(path, dump, target, contract):
    """Return a verified result, even if its pinned model snapshot has been cleaned up."""
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    if not isinstance(result, dict) or result.get("contract") != contract:
        return None
    identity = result.get("identity")
    if not isinstance(identity, dict) or any(identity.get(key) != value for key, value in target.items()):
        return None
    files = identity.get("files")
    if (not isinstance(files, dict) or not {"config.json", "tokenizer.json"} <= files.keys()
            or not any(name.endswith(".safetensors") for name in files)
            or not all(isinstance(sha, str) and SHA256.fullmatch(sha) for sha in files.values())):
        return None
    scores = result.get("benchmarks")
    if not valid_metrics(scores, contract["counts"]):
        return None
    average, seconds = result.get("external7_avg"), result.get("eval_seconds")
    if type(average) not in (int, float) or average != external7_average(scores):
        return None
    if type(seconds) not in (int, float) or not 0 <= seconds < math.inf:
        return None
    return result if valid_dump(dump, scores["gsm8k"].get("generation_dump"), contract["gsm8k_n"]) else None


def run_evaluation(args, target, data, contract, device, output, dump):
    tag, repo, commit = target["label"], target["repo"], target["commit"]
    print(f"[{tag}] Loading {repo} ({target['revision']} @ {commit})", flush=True)
    with ExitStack() as cleanup:
        cache_dir = args.model_cache_dir
        if args.clean_model_cache:
            if cache_dir is not None:
                cache_dir.mkdir(parents=True, exist_ok=True)
            cache_dir = cleanup.enter_context(tempfile.TemporaryDirectory(prefix=f"fjpt-v15-{tag}-", dir=cache_dir))
        base = Path(snapshot_download(repo, revision=commit, cache_dir=cache_dir, token=False,
                                      allow_patterns=[*MODEL_FILES, "*.safetensors"]))
        if base.name != commit:
            raise ValueError(f"{tag}: expected snapshot {commit}, got {base}")
        model_type = json.loads((base / "config.json").read_text(encoding="utf-8"))["model_type"]
        if model_type != target["model_type"]:
            raise ValueError(f"{tag}: unexpected snapshot model type {model_type}")
        identity = model_fingerprint(base, target)
        tok = final_tokenizer(base)
        model = load_final_model(base, device)
        try:
            print(f"[{tag}] Evaluating all {len(BENCHMARK_KEYS)} V15 benchmarks on {device} in BF16", flush=True)
            started = time.monotonic()
            scores = evaluate_all(model, tok, data, device, dump_path=dump)
            seconds = time.monotonic() - started
        finally:
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if not valid_metrics(scores, contract["counts"]):
        raise ValueError(f"{tag}: invalid V15 metrics")
    if not valid_dump(dump, scores["gsm8k"].get("generation_dump"), contract["gsm8k_n"]):
        raise ValueError(f"{tag}: invalid GSM8K generation dump")
    result = dict(contract=contract, identity=identity, benchmarks=scores,
                  external7_avg=external7_average(scores), eval_seconds=seconds)
    atomic_json(output, result)
    print(f"[{tag}] Saved {output} ({seconds:.1f}s)", flush=True)
    return result


def print_summary(results):
    print("\n| Benchmark | " + " | ".join(results) + " |")
    print("| --- | " + " | ".join(["---:"] * len(results)) + " |")
    for key, metric in METRICS.items():
        label = "WikiText-103 PPL" if metric == "ppl" else key
        spec = ".4f" if metric == "ppl" else ".2%"
        values = [format(result["benchmarks"][key][metric], spec) for result in results.values()]
        print("| " + " | ".join([label, *values]) + " |")
    print("| external7_avg | " + " | ".join(f"{r['external7_avg']:.2%}" for r in results.values()) + " |")


def main(argv=None):
    args = parse_args(argv)
    results = {}
    with exclusive_files([args.save_root / ".v15-references.lock"]), ExitStack() as runtime:
        print("[V15] Loading canonical benchmark data", flush=True)
        data = load_hf_benchmarks()
        contract = evaluation_contract(data)
        require_canonical_data(contract)
        print(f"[V15] Verified data SHA-256 {contract['data_sha256']}", flush=True)
        device = None
        for tag in dict.fromkeys(args.targets):
            target = dict(TARGETS[tag], label=tag)
            directory = args.save_root / tag
            output, dump = directory / RESULT_NAME, directory / DUMP_NAME
            result = eval_complete(output, dump, target, contract)
            if result is None:
                if device is None:
                    device = runtime.enter_context(device_context(args.device, allow_any_cuda=args.allow_any_cuda,
                                                                  cpu_threads=2))
                    runtime.enter_context(torch.inference_mode())
                    torch.use_deterministic_algorithms(True)
                    torch.set_float32_matmul_precision("highest")
                result = run_evaluation(args, target, data, contract, device, output, dump)
            else:
                print(f"[{tag}] Skipping completed V15 result at {output}", flush=True)
            results[tag] = result
    print_summary(results)


if __name__ == "__main__":
    main()
