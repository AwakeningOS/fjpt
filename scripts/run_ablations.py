#!/usr/bin/env python3
"""Run controlled subtractive FJPT ablations with atomic resume, per-item V15 dumps, and mmap/RAM telemetry.

Leaves src/fjpt/*.py and scripts/run_fjpt.py completely unmodified on disk so
existing code/evaluator SHA-256 contracts remain intact.

Supported modes (--ablation):
  - full                 : Unmodified FJPT Full (for extra seeds, mmap profiling, or per-item capture)
  - no_jacobian          : B_m = 0, tau_m = 0, nu = 0 fixed; w=4 uses rank-1 filter fallback (same 10 forwards/step)
  - random_feedback      : Fixed random DFA feedback B_m^(0) with active K=128 rank-K correlation updates, no online calibration
  - no_annealing         : FJPT Full with constant max_step_multiple=2.0 through step 3,000 (no cosine cooldown)
  - frozen_jacobian_500  : Online Jacobian calibration for steps 1..500, then frozen B_m/tau_m/nu/Q_top for steps 501..3,000
"""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import transformers

REPO_ROOT = Path(__file__).resolve().parents[1]
FJPT_ROOT = REPO_ROOT / "src" / "fjpt"
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(FJPT_ROOT))

from trust_region import FJPT, resolve_cooldown
from paired_benchmark_stats import evaluate_with_per_item, load_final_model_compat, load_plan_checkpoint, per_item_eval_complete
from run_fjpt import (
    checkpoint_id,
    exclusive_files,
    export_model,
    model_fingerprint,
    preflight,
    report_preflight,
    resolve_base,
    save_checkpoint,
)
from runtime import VRAM_CAP, device_context, emit, final_tokenizer
from storage import atomic_json
from stream import digest
from eval_suite import evaluation_contract, load_hf_benchmarks, require_canonical_data
from jacobian import orthobasis


ABLATIONS = ("full", "no_jacobian", "random_feedback", "no_annealing", "frozen_jacobian_500")


def build_full_dfa_matrix(weights, seed: int, device: torch.device) -> torch.Tensor:
    """Build fixed row-normalized random DFA matrix R_dfa in R^(width x hidden) with unit entry RMS under any orthonormal Q."""
    dfa_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    hidden = weights.q_top.shape[0]
    r_dfa = torch.empty((weights.feedback.shape[0], hidden), dtype=dfa_dtype, device=device)
    dfa_rng = torch.Generator(device=device).manual_seed(seed + 7777)
    offset = 0
    for m in weights.matrices:
        rows = m.fb.shape[0]
        raw = torch.randn((rows, hidden), device=device, generator=dfa_rng)
        raw.mul_(math.sqrt(hidden) / raw.norm(dim=1, keepdim=True).clamp_min(1e-12))
        r_dfa[offset : offset + rows].copy_(raw.to(dfa_dtype))
        offset += rows
    return r_dfa


def host_rss_bytes() -> int:
    try:
        fields = Path("/proc/self/statm").read_text().split()
        return int(fields[1]) * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        return 0


def directory_bytes(path: Path | None) -> int:
    if path is None or not path.is_dir():
        return 0
    return sum(f.stat().st_size for f in path.iterdir() if f.is_file())


def verify_mmap_profile(log, steps, cap, device):
    """A checkpoint alone cannot establish that the requested memory profile ran."""
    measured = set()
    active = False
    with log.open(encoding="utf-8") as records:
        for line in records:
            row = json.loads(line)
            if row.get("event") in ("start", "resume"):
                measured = {s for s in measured if s <= row["step"]}
                active = (row["master_storage"] == "mmap" and row["master_mmap_bytes"] > 0
                          and row["cuda_allocator_cap_bytes"] == (cap if device.type == "cuda" else None))
            elif active and row.get("event") == "step" and row["host_rss_bytes"] > 0:
                if device.type == "cpu" or 0 < row.get("peak_reserved_bytes", 0) <= cap:
                    measured.add(row["step"])
    if measured != set(range(1, steps + 1)):
        raise ValueError(f"Incomplete mmap/RSS profile at {log} for steps 1..{steps}")


def empirical_probe_align(waves, projections, observed) -> torch.Tensor:
    """Measure global cosine similarity between predicted probe responses and observed finite differences."""
    a_norms = torch.stack([a[:-1].norm(dim=1) for a, _ in waves.factors], dim=1)
    inv_a = torch.where(a_norms > 0, 1.0 / a_norms.clamp_min(1e-8), torch.zeros_like(a_norms))
    tilde_p = projections * a_norms[:, None, :]
    tilde_dirs = waves.directions * inv_a[:, :, None]
    total = tilde_p @ tilde_dirs
    if total.abs().sum() == 0 or observed.abs().sum() == 0:
        return observed.new_zeros(())
    return F.cosine_similarity(total.flatten(), observed.flatten(), dim=0)


class AblationFJPT(FJPT):
    """Subclass of fjpt isolating Jacobian estimation, random DFA feedback, and annealing."""

    def __init__(self, model, cfg, pad, *, ablation: str, master_mmap_dir=None):
        super().__init__(model, cfg, pad, master_mmap_dir=master_mmap_dir)
        self.ablation = ablation
        w = self.weights

        if ablation == "no_jacobian":
            def noop_calibrate(waves, projections, observed, unit_errors, move):
                return empirical_probe_align(waves, projections, observed)

            w.calibrate_feedback = noop_calibrate

        elif ablation == "random_feedback":
            # Fixed random Direct Feedback Alignment R_m^DFA in R^(d_out x d), projected onto live Oja Q_top^(t)
            self.r_dfa = build_full_dfa_matrix(w, cfg["seed"], self.device)
            w.feedback.copy_((self.r_dfa @ w.q_top.to(self.r_dfa.dtype)).to(w.feedback.dtype))
            w.confidence.fill_(0.25)   # Uniform positive trust -> gain = 1.0 across all hooked matrices
            w.chan_conf.fill_(1.0)     # All K=128 subspace channels active (R_eff = 128)
            w.fb_steps = 3

            def fixed_dfa_calibrate(waves, projections, observed, unit_errors, move):
                align = empirical_probe_align(waves, projections, observed)
                z = unit_errors @ w.q_top
                tangent = unit_errors.T @ z - w.q_top @ (z.T @ z)
                q_new = orthobasis(w.q_top + (0.15 / len(unit_errors)) * tangent)
                w.q_top.copy_(q_new)
                w.feedback.copy_((self.r_dfa @ q_new.to(self.r_dfa.dtype)).to(w.feedback.dtype))
                w.feedback_batches += 1
                w.fb_steps += waves.probe_count
                return align

            w.calibrate_feedback = fixed_dfa_calibrate

        elif ablation == "frozen_jacobian_500":
            orig_calibrate = w.calibrate_feedback

            def freeze_after_500(waves, projections, observed, unit_errors, move):
                if self.step < 500:
                    return orig_calibrate(waves, projections, observed, unit_errors, move)
                return empirical_probe_align(waves, projections, observed)

            w.calibrate_feedback = freeze_after_500

        elif ablation in ("full", "no_annealing"):
            pass
        else:
            raise ValueError(f"Unknown ablation: {ablation}")


def parse_args(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ablation", choices=ABLATIONS, required=True)
    cli.add_argument("--seed", type=int, help="Override optimization seed (default: 20261129 from config.json)")
    cli.add_argument("--model", default="openbmb/MiniCPM5-1B-Base")
    cli.add_argument("--revision", help="Hub model revision or local snapshot commit")
    cli.add_argument("--omni-dir", type=Path, required=True)
    cli.add_argument("--stream-cache", type=Path)
    cli.add_argument("--save-dir", type=Path, required=True)
    cli.add_argument("--ckpt-dir", type=Path)
    masters = cli.add_mutually_exclusive_group()
    masters.add_argument("--master-mmap-dir", type=Path)
    masters.add_argument("--in-memory-master", action="store_true")
    cli.add_argument("--hf-cache-dir", type=Path)
    cli.add_argument("--offline", action="store_true")
    cli.add_argument("--steps", type=int, default=3000)
    cli.add_argument("--target-steps", type=int, help="Schedule horizon for a shorter prefix/profile run")
    cli.add_argument("--eval-every", type=int, default=1000)
    cli.add_argument("--probe-batch", "--wave-batch", type=int, choices=(1, 2, 3, 4), default=1)
    cooldown = cli.add_mutually_exclusive_group()
    cooldown.add_argument("--cooldown-start-step", type=int)
    cooldown.add_argument("--cooldown-start-frac", type=float)
    cli.add_argument("--cooldown-min-ratio", type=float, default=0.25)
    cli.add_argument("--skip-step0-eval", action="store_true")
    cli.add_argument("--skip-eval", action="store_true", help="Skip external V15 evaluation (for fast smoke tests)")
    cli.add_argument("--auto-resume", action="store_true")
    cli.add_argument("--export-hf", action="store_true")
    cli.add_argument("--allow-any-cuda", action="store_true")
    cli.add_argument("--vram-cap-gb", type=float)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli.add_argument("--preflight-only", action="store_true")
    args = cli.parse_args(argv)

    if min(args.steps, args.eval_every) < 1:
        cli.error("--steps and --eval-every must be positive")
    if args.target_steps is not None and args.target_steps < args.steps:
        cli.error("--target-steps must cover --steps")
    if args.vram_cap_gb is not None and not (math.isfinite(args.vram_cap_gb) and args.vram_cap_gb >= 0.001):
        cli.error("--vram-cap-gb must be finite and at least 0.001")
    if args.vram_cap_gb is not None and not args.allow_any_cuda and args.vram_cap_gb * 1_000_000_000 > VRAM_CAP:
        cli.error("The RTX 3090 profile permits at most 22 GB")

    cfg = json.loads((FJPT_ROOT / "config.json").read_text())
    del cfg["model"], cfg["revision"]
    if args.seed is not None:
        cfg["seed"] = args.seed
    cfg.update(target_steps=args.target_steps or args.steps, wave_batch=args.probe_batch, bank_balanced=True,
               ablation=args.ablation)
    if args.ablation != "no_annealing":
        cfg["cooldown_min_ratio"] = args.cooldown_min_ratio
        if args.cooldown_start_step is not None:
            cfg["cooldown_start_step"] = args.cooldown_start_step
        else:
            cfg["cooldown_start_frac"] = 2 / 3 if args.cooldown_start_frac is None else args.cooldown_start_frac
    resolve_cooldown(cfg)
    return args, cfg


def run_ablation_eval(fjpt, tok, data, contract, model_id, save_dir: Path, log: Path, state_id: str, ablation: str):
    step = fjpt.step
    out_eval = save_dir / f"EVAL_V15_{step:06d}.json"
    out_dump = save_dir / f"gsm8k_v15_{step:06d}.jsonl"
    out_items = save_dir / f"PER_ITEM_V15_{step:06d}.json"
    identity = dict(model_id, label=f"FJPT ({ablation}) @{step}", ablation=ablation, step=step, checkpoint_id=state_id)
    if per_item_eval_complete(out_eval, out_dump, out_items, contract, identity, step):
        emit(dict(event="full_eval_cached", step=step, ablation=ablation), log)
        return
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        devices = [fjpt.device] if fjpt.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            payload, _ = evaluate_with_per_item(
                fjpt.model, tok, data, contract, identity, fjpt.device, out_eval, out_dump, out_items, step=step
            )
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
    emit(dict(event="full_eval", step=step, ablation=ablation, external7_avg=payload["external7_avg"], path=out_eval.name), log)


def run(args, cfg, base, tok, feeder, audit, identity, latest: Path):
    save_dir = args.save_dir
    log = save_dir / "metrics.jsonl"
    if (latest.exists() or log.exists()) and not args.auto_resume:
        raise FileExistsError(f"Existing run files in {save_dir}. Pass --auto-resume or choose a fresh directory.")

    data = contract = None
    if not args.skip_eval:
        data = load_hf_benchmarks(cache_dir=args.hf_cache_dir, local_files_only=args.offline)
        contract = evaluation_contract(data)
        require_canonical_data(contract)

    model_id = model_fingerprint(base, identity)
    cap = None if args.vram_cap_gb is None else int(args.vram_cap_gb * 1_000_000_000)
    if cap is None and not args.allow_any_cuda:
        cap = VRAM_CAP
    master_dir = None if args.in_memory_master else (args.master_mmap_dir or (save_dir / "master-mmap"))

    with (
        device_context(args.device, allow_any_cuda=args.allow_any_cuda, vram_cap_bytes=cap, cpu_threads=2) as device,
        torch.inference_mode(),
        ExitStack() as cleanup,
    ):
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])

        signature = dict(
            mode=f"fjpt-ablation-{args.ablation}",
            config=cfg,
            model=model_id,
            stream_sha256=audit["stream_sha256"],
            pad=tok.pad_token_id,
            eval_every=args.eval_every,
            eval_contract=contract,
            runtime=(torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"),
            master_storage="mmap" if master_dir is not None else "device",
            requested_cap_bytes=cap,
            code={p.name: digest(p) for p in [Path(__file__), REPO_ROOT / "scripts" / "run_fjpt.py",
                                               REPO_ROOT / "scripts" / "paired_benchmark_stats.py", *sorted(FJPT_ROOT.glob("*.py"))]},
            torch=str(torch.__version__),
            transformers=transformers.__version__,
        )
        contract_path = save_dir / "RUN_CONTRACT.json"
        if contract_path.is_file():
            previous = json.loads(contract_path.read_text())
            if previous != signature:
                # The preceding release stored the same training state with fewer provenance fields.
                legacy = dict(signature)
                legacy.pop("master_storage")
                legacy.pop("requested_cap_bytes")
                legacy["code"] = {p: sha for p, sha in signature["code"].items()
                                  if p not in ("run_fjpt.py", "paired_benchmark_stats.py")}
                legacy["code"][Path(__file__).name] = "c685aba5d5cbc7255ce4961a202aaf76c08a81b248264daa4496a9b2390980a6"
                if previous != legacy:
                    raise ValueError(f"Run contract mismatch at {contract_path}")
                signature = previous

        report_preflight(save_dir, audit)
        resumed = latest.is_file()
        state = load_plan_checkpoint(latest) if resumed else None
        if resumed and (state["signature"] != signature or state["step"] > args.steps):
            raise ValueError(f"Checkpoint differs from the requested run at {latest}")
        state_id = state["checkpoint_id"] if resumed else checkpoint_id(signature, 0)
        profile = args.skip_eval and master_dir is not None and args.vram_cap_gb is not None
        if resumed and state["step"] == args.steps and not args.export_hf:
            step = args.steps
            identity = dict(model_id, label=f"FJPT ({args.ablation}) @{step}", ablation=args.ablation,
                            step=step, checkpoint_id=state_id)
            if args.skip_eval or per_item_eval_complete(
                save_dir / f"EVAL_V15_{step:06d}.json", save_dir / f"gsm8k_v15_{step:06d}.jsonl",
                save_dir / f"PER_ITEM_V15_{step:06d}.json", contract, identity, step,
            ):
                if profile:
                    verify_mmap_profile(log, step, cap, device)
                emit(dict(event="complete", ablation=args.ablation, step=step, words=state["words"],
                          tokens=state["tokens"], reused_checkpoint=state_id), log)
                return

        model = load_final_model_compat(base, device)
        fjpt = AblationFJPT(model, cfg, tok.pad_token_id, ablation=args.ablation, master_mmap_dir=master_dir)
        cleanup.callback(fjpt.weights.close)

        if resumed:
            fjpt.restore(state, signature)
            del state
        atomic_json(contract_path, signature)
        mmap_bytes = directory_bytes(master_dir)
        emit(
            dict(
                event="resume" if resumed else "start",
                ablation=args.ablation,
                step=fjpt.step,
                next_stream_step=fjpt.step + 1,
                checkpoint_id=state_id,
                total_parameters=sum(p.numel() for p in model.parameters()),
                updated_parameters=sum(m.master.numel() for m in fjpt.weights.matrices),
                cuda_allocator_cap_bytes=cap if device.type == "cuda" else None,
                master_storage="mmap" if master_dir is not None else "device",
                master_mmap_bytes=mmap_bytes,
                host_rss_bytes=host_rss_bytes(),
            ),
            log,
        )

        if not args.skip_eval and (resumed or not args.skip_step0_eval):
            run_ablation_eval(fjpt, tok, data, contract, model_id, save_dir, log, state_id, args.ablation)

        while fjpt.step < args.steps:
            started = time.monotonic()
            propose, verify = feeder.paired_at(fjpt.step + 1)
            record = fjpt.update([r["example"] for r in propose], [r["example"] for r in verify])
            if device.type == "cuda":
                record["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
            record["host_rss_bytes"] = host_rss_bytes()
            record["valve_mean"] = float(fjpt.weights.valve.mean().item())
            record["valve_sum"] = float(fjpt.weights.valve.sum().item())
            emit(
                dict(
                    event="step",
                    ablation=args.ablation,
                    seconds=time.monotonic() - started,
                    propose_ids=[r["example"]["id"] for r in propose],
                    verify_ids=[r["example"]["id"] for r in verify],
                    propose_banks=[r["name"] for r in propose],
                    verify_banks=[r["name"] for r in verify],
                    **record,
                ),
                log,
            )
            if fjpt.step % args.eval_every == 0 or fjpt.step == args.steps:
                state_id = save_checkpoint(latest, fjpt, signature)
                emit(dict(event="checkpoint", step=fjpt.step, checkpoint_id=state_id, path=str(latest)), log)
                if not args.skip_eval:
                    run_ablation_eval(fjpt, tok, data, contract, model_id, save_dir, log, state_id, args.ablation)

        if args.export_hf:
            export_model(fjpt, tok, save_dir, state_id)
        if profile:
            verify_mmap_profile(log, fjpt.step, cap, device)
        emit(dict(event="complete", ablation=args.ablation, step=fjpt.step, words=fjpt.words, tokens=fjpt.tokens), log)


def main(argv=None):
    args, cfg = parse_args(argv)
    latest = (args.ckpt_dir or args.save_dir) / "checkpoint_latest.pt"
    locks = [args.save_dir / ".fjpt-final.lock"]
    if not args.preflight_only:
        locks.append(latest.parent / ".fjpt-final.lock")
    with exclusive_files(locks):
        base, identity = resolve_base(args)
        tok = final_tokenizer(base)
        feeder, audit = preflight(args, dict(cfg, target_steps=args.steps), base, tok)
        if args.preflight_only:
            report_preflight(args.save_dir, audit)
        else:
            run(args, cfg, base, tok, feeder, audit, identity, latest)


if __name__ == "__main__":
    main()
