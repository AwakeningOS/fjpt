#!/usr/bin/env python3
"""Run the same FJPT training and V15 evaluation on RTX 3090 or Colab."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import tempfile
import time

import numpy as np
import torch
import transformers
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1] / "src" / "fjpt"
sys.path.insert(0, str(ROOT))

from trust_region import FJPT, resolve_cooldown
from runtime import K2_COMMIT, K2_REPO, K2_REVISION, VRAM_CAP, device_context, emit, final_tokenizer, load_final_model
from storage import atomic_checkpoint, atomic_json, sync_directory
from stream import Stream, digest, final_stream_audit, load_final_stream
from eval_suite import BENCHMARK_KEYS, MC_NORMALIZED, evaluate_all, evaluation_contract, load_hf_benchmarks, require_canonical_data
from eval_suite.validation import valid_metrics


BASE_REVISIONS = {
    "openbmb/minicpm5-1b-base": "777abd79fbb0d0d60c7c7b6d69d3f2c904b2f987",
    K2_REPO.casefold(): K2_COMMIT,
    "qwen/qwen3.5-4b-base": "daa9c16f371249f9ad1c75a9ed6f956c08ea08f5",
}
COMMIT = re.compile(r"[\da-f]{40}")
MODEL_FILES = ["*.json", "*.py", "*.jinja", "*.model", "*.tiktoken", "merges.txt", "vocab.*"]


def parse_args(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", default="openbmb/MiniCPM5-1B-Base")
    cli.add_argument("--revision", help="Hub model revision or local snapshot commit")
    cli.add_argument("--omni-dir", type=Path, required=True, help="OMNI V3 directory containing banks and tokenizer.json")
    cli.add_argument("--stream-cache", type=Path, help="Prepared stream JSON (default: SAVE_DIR/stream_cache.json)")
    cli.add_argument("--save-dir", type=Path, required=True)
    cli.add_argument("--ckpt-dir", type=Path, help="Location of checkpoint_latest.pt (default: SAVE_DIR)")
    masters = cli.add_mutually_exclusive_group()
    masters.add_argument("--master-mmap-dir", type=Path, help="FP32 scratch on local disk (default: SAVE_DIR/master-mmap)")
    masters.add_argument("--in-memory-master", action="store_true")
    cli.add_argument("--hf-cache-dir", type=Path)
    cli.add_argument("--offline", action="store_true", help="Use the local model and dataset caches")
    cli.add_argument("--steps", type=int, default=3000)
    cli.add_argument("--eval-every", type=int, default=1000)
    cli.add_argument("--probe-batch", "--wave-batch", type=int, choices=(1, 2, 3, 4), default=1)
    cli.add_argument("--bank-balanced", action=argparse.BooleanOptionalAction, default=True)
    cooldown = cli.add_mutually_exclusive_group()
    cooldown.add_argument("--cooldown-start-step", type=int)
    cooldown.add_argument("--cooldown-start-frac", type=float)
    cooldown.add_argument("--no-cooldown", action="store_true")
    cli.add_argument("--cooldown-min-ratio", type=float, default=0.25)
    cli.add_argument("--skip-step0-eval", action="store_true")
    cli.add_argument("--auto-resume", action="store_true")
    cli.add_argument("--export-hf", action="store_true")
    cli.add_argument("--allow-any-cuda", action="store_true", help="Allow Colab A100 or another BF16 CUDA host")
    cli.add_argument("--vram-cap-gb", type=float, help="Allocator cap in decimal GB (RTX 3090 default: 22)")
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli.add_argument("--preflight-only", action="store_true", help="Build or check the stream and write its audit")
    args = cli.parse_args(argv)
    if min(args.steps, args.eval_every) < 1:
        cli.error("--steps and --eval-every must be positive")
    if args.vram_cap_gb is not None and not (math.isfinite(args.vram_cap_gb) and args.vram_cap_gb >= 0.001):
        cli.error("--vram-cap-gb must be at least 0.001 and finite")
    if args.vram_cap_gb is not None and not args.allow_any_cuda and args.vram_cap_gb * 1_000_000_000 > VRAM_CAP:
        cli.error("The RTX 3090 profile permits at most 22 GB")
    cfg = json.loads((ROOT / "config.json").read_text())
    # The model identity is resolved separately, including for local copies.
    del cfg["model"], cfg["revision"]
    cfg.update(target_steps=args.steps, wave_batch=args.probe_batch, bank_balanced=args.bank_balanced)
    if not args.no_cooldown:
        cfg["cooldown_min_ratio"] = args.cooldown_min_ratio
        if args.cooldown_start_step is not None:
            cfg["cooldown_start_step"] = args.cooldown_start_step
        else:
            cfg["cooldown_start_frac"] = 2 / 3 if args.cooldown_start_frac is None else args.cooldown_start_frac
    try:
        resolve_cooldown(cfg)
    except ValueError as err:
        cli.error(str(err))
    return args, cfg


def resolve_base(args):
    base = Path(args.model)
    repo = None
    if base.is_dir():
        base = base.resolve()
        commit = base.name if COMMIT.fullmatch(base.name) else args.revision
        marker = base / "K2_MODEL_IDENTITY.json"
        if marker.is_file():
            identity = json.loads(marker.read_text(encoding="utf-8"))
            repo, commit = identity["repo_id"], identity["commit"]
            if repo != K2_REPO or commit != K2_COMMIT:
                raise ValueError("K2_MODEL_IDENTITY.json must identify the pinned K2 Base snapshot")
    else:
        repo = args.model
        revision = args.revision or BASE_REVISIONS.get(repo.casefold(), "main")
        if repo.casefold() == K2_REPO.casefold():
            if revision not in (K2_COMMIT, K2_REVISION):
                raise ValueError(f"K2 Base is pinned to {K2_REVISION} ({K2_COMMIT})")
            revision = K2_COMMIT
        files = MODEL_FILES if args.preflight_only else [*MODEL_FILES, "model*.safetensors"]
        base = Path(snapshot_download(repo, revision=revision, cache_dir=args.hf_cache_dir,
                                      local_files_only=args.offline, allow_patterns=files))
        commit = base.name
    raw = json.loads((base / "config.json").read_text(encoding="utf-8"))
    if raw["model_type"] == "k2_horizon" or (repo is not None and repo.casefold() == K2_REPO.casefold()):
        if commit == K2_REVISION:
            commit = K2_COMMIT
        if raw["model_type"] != "k2_horizon" or commit != K2_COMMIT or args.revision not in (None, K2_COMMIT, K2_REVISION):
            raise ValueError(f"Use the pinned K2 Base snapshot ({K2_COMMIT}) or identify the local copy with --revision")
        repo = K2_REPO
    return base, {"repo": repo or raw.get("_name_or_path"), "commit": commit, "model_type": raw["model_type"]}


def model_fingerprint(base, identity):
    index = base / "model.safetensors.index.json"
    if index.is_file():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        names = ["model.safetensors"]
    if not names or any(not (base / name).is_file() for name in names):
        raise ValueError(f"Missing model safetensor shard in {base}")
    files = sorted(set(names) | {
        p.name for p in base.iterdir() if p.suffix in (".py", ".json", ".jinja") and p.is_file()
        and p.name.startswith(("config", "generation_config", "tokenizer", "special_tokens", "model", "configuration", "chat_template"))
    })
    hashes = {}
    for name in files:
        path = base / name
        blob = path.resolve()
        # The Hub LFS cache already addresses safetensor blobs by SHA-256.
        hashes[name] = (blob.name if path.suffix == ".safetensors" and blob.parent.name == "blobs"
                        and re.fullmatch(r"[\da-f]{64}", blob.name) else digest(path))
    return dict(identity, files=hashes)


def omni_layout(path):
    if (path / "tokenizer.json").is_file() and (path / "banks").is_dir():
        return path
    choices = [p.parent for p in path.glob("*/tokenizer.json") if (p.parent / "banks").is_dir()]
    if len(choices) == 1:
        return choices[0]
    raise ValueError(f"Point --omni-dir at a single OMNI V3 bank directory with tokenizer.json: {path}")


@contextmanager
def exclusive_files(paths):
    with ExitStack() as stack:
        for path in sorted({p.resolve() for p in paths}):
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = stack.enter_context(path.open("a"))
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as err:
                raise ValueError(f"Another FJPT process owns {path}") from err
        yield


def preflight(args, cfg, base, tok):
    cache = args.stream_cache or args.save_dir / "stream_cache.json"
    with exclusive_files([cache.with_name(f".{cache.name}.lock")]):
        data = load_final_stream(omni_layout(args.omni_dir), base, tok, cache)
        stream_sha = digest(cache)
    feeder = Stream(data, cfg["batch"], bank_balanced=cfg["bank_balanced"])
    audit = final_stream_audit(data, feeder, cfg["target_steps"])
    audit["stream_sha256"] = stream_sha
    return feeder, audit


def report_preflight(save_dir, audit):
    atomic_json(save_dir / "STREAM_AUDIT.json", audit)
    print(f"[preflight] {len(audit['banks'])} banks, {audit['pairs']} pairs in {audit['steps']} steps, "
          f"limit={audit['limit']}, pretokenized={audit['pretokenized']}", flush=True)
    for name, bank in audit["banks"].items():
        print(f"  {name:20s} train={bank['train']:4d} holdout={bank['holdout']:2d} "
              f"over_256={bank['over_256']:4d} pairs={bank['pairs']:4d} share={bank['share']:.4%}", flush=True)
    print(f"  BoolQ {json.dumps(audit['boolq'])}", flush=True)


def stable_id(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def checkpoint_id(signature, step):
    return stable_id({"signature": signature, "step": step})


def save_checkpoint(path, fjpt, signature):
    state = fjpt.state(signature)
    state["checkpoint_id"] = checkpoint_id(signature, fjpt.step)
    try:
        # The path-based ZIP writer serializes one tensor storage at a time.
        atomic_checkpoint(path, state)
    finally:
        fjpt.weights.release_master_pages()
    return state["checkpoint_id"]


def restore_checkpoint(path, fjpt, signature):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not 0 < state["step"] <= signature["config"]["target_steps"]:
        raise ValueError(f"Checkpoint step is outside the run schedule: {state['step']}")
    expected = checkpoint_id(signature, state["step"])
    if state["signature"] != signature or state.get("checkpoint_id") != expected:
        raise ValueError("Checkpoint identity differs from the requested model, stream, code, or settings")
    fjpt.restore(state, signature)
    return expected


def eval_complete(path, dump, identity, contract):
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return False
    if (not isinstance(result, dict) or result.get("identity") != identity or result.get("contract") != contract
            or result.get("step") != identity["step"] or not valid_metrics(result.get("benchmarks"), contract["counts"])):
        return False
    info = result["benchmarks"]["gsm8k"].get("generation_dump")
    return (isinstance(info, dict) and info.get("file") == dump.name and info.get("rows") == contract["gsm8k_n"]
            and dump.is_file() and info.get("sha256") == digest(dump))


def run_evaluation(fjpt, tok, data, contract, model_id, save_dir, log, state_id):
    step = fjpt.step
    out = save_dir / f"EVAL_V15_{step:06d}.json"
    dump = save_dir / f"gsm8k_v15_{step:06d}.jsonl"
    identity = dict(model_id, label=f"FJPT @{step}", step=step, checkpoint_id=state_id)
    if eval_complete(out, dump, identity, contract):
        emit(dict(event="full_eval_cached", step=step), log)
        return
    started = time.monotonic()
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        devices = [fjpt.device] if fjpt.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            scores = evaluate_all(fjpt.model, tok, data, fjpt.device, dump_path=dump)
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
    if not valid_metrics(scores, contract["counts"]):
        raise ValueError("The evaluator did not produce valid metrics for all 11 suites")
    external = BENCHMARK_KEYS[:7]
    average = sum(scores[key]["acc_norm" if key in MC_NORMALIZED else "acc"] for key in external) / len(external)
    atomic_json(out, dict(step=step, contract=contract, identity=identity, benchmarks=scores, external7_avg=average,
                          eval_seconds=time.monotonic() - started))
    emit(dict(event="full_eval", step=step, external7_avg=average, path=out.name), log)


def export_model(fjpt, tok, directory, state_id):
    export = directory / "hf-export"
    marker = export / "FJPT_EXPORT.json"
    if export.exists():
        if marker.is_file() and json.loads(marker.read_text()).get("checkpoint_id") == state_id:
            return
        raise FileExistsError(f"A different model already exists at {export}")
    with tempfile.TemporaryDirectory(prefix=".hf-export.", dir=directory) as staging:
        target = Path(staging) / export.name
        fjpt.model.save_pretrained(target, max_shard_size="1GB")
        tok.save_pretrained(target)
        atomic_json(target / marker.name, {"checkpoint_id": state_id, "step": fjpt.step})
        target.rename(export)
        sync_directory(directory)


def run(args, cfg, base, tok, feeder, audit, identity, latest):
    save_dir = args.save_dir
    log = save_dir / "metrics.jsonl"
    if latest.exists() and not args.auto_resume:
        raise FileExistsError(f"{latest} already exists. Use --auto-resume or a new --ckpt-dir.")
    if log.exists() and not args.auto_resume:
        raise FileExistsError(f"{log} already exists. Use --auto-resume or a new --save-dir.")
    data = load_hf_benchmarks(cache_dir=args.hf_cache_dir, local_files_only=args.offline)
    contract = evaluation_contract(data)
    require_canonical_data(contract)
    model_id = model_fingerprint(base, identity)
    cap = None if args.vram_cap_gb is None else int(args.vram_cap_gb * 1_000_000_000)
    if cap is None and not args.allow_any_cuda:
        cap = VRAM_CAP
    master_dir = None if args.in_memory_master else (args.master_mmap_dir or (save_dir / "master-mmap"))
    with (device_context(args.device, allow_any_cuda=args.allow_any_cuda, vram_cap_bytes=cap, cpu_threads=2) as device,
          torch.inference_mode(), ExitStack() as cleanup):
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        signature = dict(
            mode="fjpt-v5-final", config=cfg, model=model_id, stream_sha256=audit["stream_sha256"], pad=tok.pad_token_id,
            eval_every=args.eval_every, eval_contract=contract,
            runtime=(torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"),
            code={p.name: digest(p) for p in [Path(__file__), *sorted(ROOT.glob("*.py"))]},
            torch=str(torch.__version__), transformers=transformers.__version__,
        )
        contract_path = save_dir / "RUN_CONTRACT.json"
        if contract_path.is_file() and json.loads(contract_path.read_text()) != signature:
            raise ValueError(f"Run contract already differs at {contract_path}")
        report_preflight(save_dir, audit)
        model = load_final_model(base, device)
        fjpt = FJPT(model, cfg, tok.pad_token_id, master_mmap_dir=master_dir)
        cleanup.callback(fjpt.weights.close)
        resumed = latest.is_file()
        state_id = restore_checkpoint(latest, fjpt, signature) if resumed else checkpoint_id(signature, 0)
        atomic_json(contract_path, signature)
        emit(dict(event="resume" if resumed else "start", step=fjpt.step, next_stream_step=fjpt.step + 1,
                  checkpoint_id=state_id, resumed_from_base=bool(not resumed and log.exists()),
                  total_parameters=sum(p.numel() for p in model.parameters()),
                  updated_parameters=sum(m.master.numel() for m in fjpt.weights.matrices),
                  cuda_allocator_cap_bytes=cap if device.type == "cuda" else None,
                  master_storage="mmap" if master_dir is not None else "device"), log)

        def evaluate_now():
            run_evaluation(fjpt, tok, data, contract, model_id, save_dir, log, state_id)

        if resumed or not args.skip_step0_eval:
            evaluate_now()
        while fjpt.step < args.steps:
            started = time.monotonic()
            propose, verify = feeder.paired_at(fjpt.step + 1)
            record = fjpt.update([r["example"] for r in propose], [r["example"] for r in verify])
            if device.type == "cuda":
                record["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
            emit(dict(event="step", seconds=time.monotonic() - started,
                      propose_ids=[r["example"]["id"] for r in propose], verify_ids=[r["example"]["id"] for r in verify],
                      propose_banks=[r["name"] for r in propose], verify_banks=[r["name"] for r in verify], **record), log)
            if fjpt.step % args.eval_every == 0 or fjpt.step == args.steps:
                state_id = save_checkpoint(latest, fjpt, signature)
                emit(dict(event="checkpoint", step=fjpt.step, checkpoint_id=state_id, path=str(latest)), log)
                evaluate_now()
        if args.export_hf:
            export_model(fjpt, tok, save_dir, state_id)
        emit(dict(event="complete", step=fjpt.step, words=fjpt.words, tokens=fjpt.tokens), log)


def main(argv=None):
    args, cfg = parse_args(argv)
    latest = (args.ckpt_dir or args.save_dir) / "checkpoint_latest.pt"
    locks = [args.save_dir / ".fjpt-final.lock"]
    if not args.preflight_only:
        locks.append(latest.parent / ".fjpt-final.lock")
    with exclusive_files(locks):
        base, identity = resolve_base(args)
        tok = final_tokenizer(base)
        feeder, audit = preflight(args, cfg, base, tok)
        if args.preflight_only:
            report_preflight(args.save_dir, audit)
        else:
            run(args, cfg, base, tok, feeder, audit, identity, latest)


if __name__ == "__main__":
    main()
