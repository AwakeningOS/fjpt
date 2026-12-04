#!/usr/bin/env python3
"""Canonical V15 evaluation with zero-overhead per-item capture, McNemar tests, and paired bootstrap CIs.

Leaves src/fjpt/eval_suite/*.py untouched on disk so evaluation_contract()['sources'] SHA-256
matches all existing results/main_experiments/ JSON files bit-for-bit.
"""

import argparse
from contextlib import contextmanager
import gc
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from huggingface_hub import snapshot_download

REPO_ROOT = Path(__file__).resolve().parents[1]
FJPT_ROOT = REPO_ROOT / "src" / "fjpt"
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(FJPT_ROOT))

from trust_region import CHECKPOINT_SCHEMA, resolve_cooldown
from run_fjpt import MODEL_FILES, checkpoint_id, exclusive_files, model_fingerprint
from runtime import device_context, final_tokenizer, k2_config, load_final_model
from storage import atomic_json
from stream import digest
from transformers import AutoModelForCausalLM
from eval_suite import (
    BENCHMARK_KEYS, MC_NORMALIZED, evaluate_all, evaluation_contract,
    load_hf_benchmarks, require_canonical_data, scoring,
)
from eval_suite.validation import valid_metrics


def load_plan_checkpoint(path):
    # Schema 11 stores native-orientation FP32 masters and uses portable CPU storage tags.
    try:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except (OSError, RuntimeError) as err:
        if "mmap" not in str(err).lower() and "not supported" not in str(err).lower():
            raise
        state = torch.load(path, map_location="cpu", weights_only=True)
    required = {"schema", "signature", "checkpoint_id", "cooldown", "model", "scales", "fb",
                "fb_confidence", "chan_conf", "q_top", "fb_steps", "feedback_batches", "knob_filter",
                "probe_base", "step", "words", "tokens", "next_stream_step", "python", "numpy", "torch", "cuda"}
    if not isinstance(state, dict) or not required.issubset(state) or state["schema"] != CHECKPOINT_SCHEMA:
        raise ValueError(f"Expected a complete schema-{CHECKPOINT_SCHEMA} FJPT checkpoint at {path}")
    signature, step = state["signature"], state["step"]
    if (not 0 < step <= signature["config"]["target_steps"] or state["next_stream_step"] != step + 1
            or state["cooldown"] != resolve_cooldown(signature["config"])
            or state["checkpoint_id"] != checkpoint_id(signature, step)):
        raise ValueError(f"Checkpoint identity, step, stream position or cooldown differs at {path}")
    return state


def load_final_model_compat(base: Path, device: torch.device):
    """Call load_final_model, falling back cleanly on CPU if 'accelerate' is not installed."""
    try:
        return load_final_model(base, device)
    except ValueError as err:
        if torch.device(device).type != "cpu" or "accelerate" not in str(err):
            raise
        raw = json.loads((base / "config.json").read_text(encoding="utf-8"))
        is_k2 = raw["model_type"] == "k2_horizon"
        kwargs = {"config": k2_config(base, raw)} if is_k2 else {}
        model, report = AutoModelForCausalLM.from_pretrained(
            base,
            dtype=torch.bfloat16,
            use_safetensors=True,
            local_files_only=True,
            trust_remote_code=is_k2,
            attn_implementation="sdpa",
            output_loading_info=True,
            **kwargs,
        )
        if report["missing_keys"] or report["mismatched_keys"] or report.get("error_msgs"):
            raise ValueError(f"Base weights did not load completely: {report}") from err
        return model.to(device).eval().requires_grad_(False)


TARGETS_1B = {
    "minicpm5_1b_base": dict(
        repo="openbmb/MiniCPM5-1B-Base",
        revision="777abd79fbb0d0d60c7c7b6d69d3f2c904b2f987",
        commit="777abd79fbb0d0d60c7c7b6d69d3f2c904b2f987",
    ),
    "minicpm5_1b_instruct": dict(
        repo="openbmb/MiniCPM5-1B",
        revision="ac83f813ba7da263c51a9f3ec37c2072597e54af",
        commit="ac83f813ba7da263c51a9f3ec37c2072597e54af",
    ),
}

EXTERNAL7 = BENCHMARK_KEYS[:7]
ACCURACY_SUITES = (*EXTERNAL7, "lambada", "blimp", "gsm8k")


@contextmanager
def capture_per_item_v15(data):
    """Intercept raw continuation/choice likelihood arrays during evaluate_all without modifying v15_eval files."""
    captured_calls = []
    orig_cont = scoring.score_continuations
    orig_single = scoring.score_single_token_choices

    def wrapped_cont(model, tok, pairs, device, *args, **kwargs):
        logp, tok_counts, exact = orig_cont(model, tok, pairs, device, *args, **kwargs)
        captured_calls.append(("cont", np.array(logp, copy=True), np.array(exact, copy=True)))
        return logp, tok_counts, exact

    def wrapped_single(model, tok, prompts, choice_ids, device, *args, **kwargs):
        lp = orig_single(model, tok, prompts, choice_ids, device, *args, **kwargs)
        captured_calls.append(("single", np.array(lp, copy=True), None))
        return lp

    scoring.score_continuations = wrapped_cont
    scoring.score_single_token_choices = wrapped_single
    box = {}
    try:
        yield box
    finally:
        scoring.score_continuations = orig_cont
        scoring.score_single_token_choices = orig_single

    # Reconstruct exact 0/1 item correctness in the canonical BENCHMARK_KEYS order (excluding wikitext103 & gsm8k)
    non_gen_keys = [k for k in BENCHMARK_KEYS if k not in ("wikitext103", "gsm8k")]
    if len(captured_calls) != len(non_gen_keys):
        raise RuntimeError(f"Expected {len(non_gen_keys)} scoring calls, observed {len(captured_calls)}")

    for key, (kind, arr, exact) in zip(non_gen_keys, captured_calls, strict=True):
        items = data[key]
        if key in MC_NORMALIZED:
            offsets = []
            byte_lens = []
            cur = 0
            for it in items:
                chs = it["choices"]
                offsets.append((cur, cur + len(chs), it["gold"]))
                for c in chs:
                    byte_lens.append(max(1, len(c.encode("utf-8"))))
                cur += len(chs)
            norm_logp = arr / np.asarray(byte_lens, dtype=np.float64)
            raw_hits = [int(int(np.argmax(arr[s0:s1])) == gold) for s0, s1, gold in offsets]
            norm_hits = [int(int(np.argmax(norm_logp[s0:s1])) == gold) for s0, s1, gold in offsets]
            box[key] = norm_hits
            box[f"{key}_raw"] = raw_hits
        elif key == "winogrande":
            hits = []
            for i, it in enumerate(items):
                pred = 0 if arr[2 * i] >= arr[2 * i + 1] else 1
                hits.append(int(pred == it["gold"]))
            box[key] = hits
        elif key in ("boolq", "mmlu"):
            lp = arr if kind == "single" else arr.reshape(len(items), -1)
            preds = np.argmax(lp, axis=1)
            box[key] = [int(int(preds[i]) == int(items[i]["gold"])) for i in range(len(items))]
        elif key == "lambada":
            box[key] = [int(bool(x)) for x in exact]
        elif key == "blimp":
            box[key] = [int(arr[2 * i] > arr[2 * i + 1]) for i in range(len(items))]
        else:
            raise ValueError(f"Unhandled suite {key}")


def outcome_vector(values, key):
    arr = np.asarray(values)
    if arr.ndim != 1 or not arr.size or arr.dtype.kind not in "biu" or not ((arr == 0) | (arr == 1)).all():
        raise ValueError(f"Expected a nonempty vector of binary outcomes for {key}")
    return arr.astype(np.int8, copy=False)


def attach_and_verify_per_item(box, scores, gsm_dump_path: Path):
    """Attach GSM8K per-item outcomes from dump_path and assert 100% exact count match on all 10 suites."""
    gsm_rows = [json.loads(line) for line in gsm_dump_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    box["gsm8k"] = [int(bool(r["correct"])) for r in gsm_rows]

    for key in ACCURACY_SUITES:
        arr = outcome_vector(box[key], key)
        expected_total = scores[key]["total"]
        expected_correct = scores[key]["correct_norm" if key in MC_NORMALIZED else "correct"]
        if len(arr) != expected_total or arr.sum() != expected_correct:
            raise AssertionError(
                f"Per-item mismatch on {key}: len={len(arr)} vs {expected_total}, "
                f"sum={sum(arr)} vs {expected_correct}"
            )
    for key in MC_NORMALIZED:
        raw_arr = outcome_vector(box[f"{key}_raw"], key)
        if len(raw_arr) != scores[key]["total"] or raw_arr.sum() != scores[key]["correct_raw"]:
            raise AssertionError(f"Raw per-item mismatch on {key}: {sum(raw_arr)} vs {scores[key]['correct_raw']}")
    return box


def per_item_eval_complete(out_eval, out_dump, out_items, contract, identity, step, *, legacy_export=False):
    """Validate the three files together, including older dumps with a compact identity."""
    try:
        result = json.loads(out_eval.read_text(encoding="utf-8"))
        items = json.loads(out_items.read_text(encoding="utf-8"))
        saved_id = result["identity"]
        if legacy_export and "checkpoint_id" not in saved_id and identity.get("files") == saved_id.get("files"):
            identity = {k: v for k, v in identity.items() if k != "checkpoint_id"}
        if (any(saved_id.get(k) != v for k, v in identity.items())
                or result.get("step") != step or items.get("step") != step
                or result["contract"] != contract or items["data_sha256"] != contract["data_sha256"]
                or not valid_metrics(result["benchmarks"], contract["counts"])):
            return False
        scores = result["benchmarks"]
        info = scores["gsm8k"]["generation_dump"]
        if (info["file"] != out_dump.name or info["rows"] != contract["gsm8k_n"] or info["sha256"] != digest(out_dump)
                or any(items["identity"].get(k) != saved_id.get(k) for k in ("label", "repo", "commit"))
                or any(saved_id.get(k) != v for k, v in items["identity"].items())
                or items["wikitext103_ppl"] != scores["wikitext103"]["ppl"]):
            return False
        outcomes = dict(items["outcomes"])
        saved_gsm = outcomes["gsm8k"]
        attach_and_verify_per_item(outcomes, scores, out_dump)
        avg = sum(scores[k]["acc_norm" if k in MC_NORMALIZED else "acc"] for k in EXTERNAL7) / len(EXTERNAL7)
        return (saved_gsm == outcomes["gsm8k"] and result["external7_avg"] == items["external7_avg"]
                and math.isclose(items["external7_avg"], avg))
    except (FileNotFoundError, ValueError, TypeError, KeyError, AttributeError, AssertionError):
        return False


def evaluate_with_per_item(model, tok, data, contract, identity, device, out_eval: Path, out_dump: Path, out_items: Path, *, step=None):
    out_eval.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with torch.inference_mode(), capture_per_item_v15(data) as per_item:
        scores = evaluate_all(model, tok, data, device, dump_path=out_dump)
    seconds = time.monotonic() - started
    if not valid_metrics(scores, contract["counts"]):
        raise ValueError("Invalid V15 benchmark metrics")
    attach_and_verify_per_item(per_item, scores, out_dump)
    ext7 = sum(scores[k]["acc_norm" if k in MC_NORMALIZED else "acc"] for k in EXTERNAL7) / len(EXTERNAL7)
    payload = dict(
        **({"step": step} if step is not None else {}),
        contract=contract,
        identity=identity,
        benchmarks=scores,
        external7_avg=ext7,
        eval_seconds=seconds,
    )
    atomic_json(out_eval, payload)
    item_payload = dict(
        **({"step": step} if step is not None else {}),
        data_sha256=contract["data_sha256"],
        identity=identity,
        external7_avg=ext7,
        wikitext103_ppl=scores["wikitext103"]["ppl"],
        outcomes=per_item,
    )
    atomic_json(out_items, item_payload)
    return payload, item_payload


def mcnemar_exact_pvalue(b01: int, b10: int) -> float:
    """Exact two-sided binomial McNemar p-value on discordant counts (b01 = A wrong/B right, b10 = A right/B wrong)."""
    n = b01 + b10
    if n == 0:
        return 1.0
    k = min(b01, b10)
    # Sum exact binomial tail probabilities 2 * sum_{i=0..k} C(n, i) * 0.5^n in log-space for large n
    log_half_n = -n * math.log(2.0)
    log_terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n for i in range(k + 1)]
    m = max(log_terms)
    tail = math.exp(m) * sum(math.exp(t - m) for t in log_terms)
    return min(1.0, 2.0 * tail)


def paired_comparison(item_a: dict, item_b: dict, *, n_boot: int = 10000, seed: int = 20261202) -> dict:
    """Compute per-suite discordant counts, exact McNemar p-values, and stratified paired bootstrap CIs."""
    if item_a["data_sha256"] != item_b["data_sha256"]:
        raise ValueError("Cannot run paired test across mismatched V15 data_sha256")
    if n_boot < 1:
        raise ValueError("The number of bootstrap resamples must be positive")
    rng = np.random.default_rng(seed)
    per_suite = {}
    boot_ext7_deltas = np.zeros(n_boot, dtype=np.float64)

    pooled_01 = pooled_10 = pooled_11 = pooled_00 = 0
    for key in ACCURACY_SUITES:
        a = outcome_vector(item_a["outcomes"][key], key)
        b = outcome_vector(item_b["outcomes"][key], key)
        if a.shape != b.shape:
            raise ValueError(f"Shape mismatch on {key}: {a.shape} vs {b.shape}")
        n = len(a)
        n11 = int(((a == 1) & (b == 1)).sum())
        n00 = int(((a == 0) & (b == 0)).sum())
        n01 = int(((a == 0) & (b == 1)).sum())  # gained by B over A
        n10 = int(((a == 1) & (b == 0)).sum())  # lost by B vs A
        diffs = (b - a).astype(np.float64)
        # Preserve the seeded resamples while bounding memory on the 14,042-item MMLU suite.
        boot_diff = np.empty(n_boot, dtype=np.float64)
        block = max(1, 1_000_000 // n)
        for start in range(0, n_boot, block):
            size = min(block, n_boot - start)
            idx = rng.integers(0, n, size=(size, n))
            boot_diff[start:start + size] = diffs[idx].mean(axis=1)
        if key in EXTERNAL7:
            boot_ext7_deltas += boot_diff / len(EXTERNAL7)
            pooled_01 += n01
            pooled_10 += n10
            pooled_11 += n11
            pooled_00 += n00
        ci_lo, ci_hi = np.percentile(boot_diff * 100.0, [2.5, 97.5]).tolist()
        p_boot = 2.0 * min(float((boot_diff <= 0).mean()), float((boot_diff >= 0).mean()))
        per_suite[key] = dict(
            total=n,
            acc_a_pct=round(float(a.mean()) * 100.0, 3),
            acc_b_pct=round(float(b.mean()) * 100.0, 3),
            delta_pct=round(float(diffs.mean()) * 100.0, 3),
            both_correct=n11,
            both_wrong=n00,
            gained_by_b=n01,
            lost_by_b=n10,
            net_items=n01 - n10,
            ci95_delta_pct=[round(ci_lo, 3), round(ci_hi, 3)],
            mcnemar_p_two_sided=round(mcnemar_exact_pvalue(n01, n10), 6),
            bootstrap_p_two_sided=round(min(1.0, p_boot), 6),
        )

    ext7_obs = (item_b["external7_avg"] - item_a["external7_avg"]) * 100.0
    ext7_ci = np.percentile(boot_ext7_deltas * 100.0, [2.5, 97.5]).tolist()
    ext7_p_boot = min(1.0, 2.0 * min(float((boot_ext7_deltas <= 0).mean()), float((boot_ext7_deltas >= 0).mean())))
    return dict(
        model_a=item_a.get("identity"),
        model_b=item_b.get("identity"),
        bootstrap_resamples=n_boot,
        seed=seed,
        external7_macro_avg=dict(
            acc_a_pct=round(item_a["external7_avg"] * 100.0, 3),
            acc_b_pct=round(item_b["external7_avg"] * 100.0, 3),
            delta_pct=round(ext7_obs, 3),
            ci95_delta_pct=[round(ext7_ci[0], 3), round(ext7_ci[1], 3)],
            stratified_bootstrap_p_two_sided=round(ext7_p_boot, 6),
            pooled_ext7_gained=pooled_01,
            pooled_ext7_lost=pooled_10,
            pooled_ext7_mcnemar_p_two_sided=round(mcnemar_exact_pvalue(pooled_01, pooled_10), 6),
        ),
        wikitext103_ppl=dict(
            ppl_a=item_a.get("wikitext103_ppl"),
            ppl_b=item_b.get("wikitext103_ppl"),
            delta_ppl=(
                round(item_b["wikitext103_ppl"] - item_a["wikitext103_ppl"], 4)
                if item_a.get("wikitext103_ppl") is not None and item_b.get("wikitext103_ppl") is not None
                else None
            ),
        ),
        benchmarks=per_suite,
    )


def cmd_eval_model(args):
    with exclusive_files([args.out_eval.parent / ".v15-model.lock"]):
        eval_model(args)


def eval_model(args):
    data = load_hf_benchmarks(cache_dir=args.hf_cache_dir, local_files_only=args.offline)
    contract = evaluation_contract(data)
    require_canonical_data(contract)

    model_arg = Path(args.model)
    if model_arg.is_dir():
        base = model_arg.resolve()
        commit = args.commit or base.name
        repo = args.repo_label or str(base.name)
    else:
        repo = args.model
        rev = args.revision or "main"
        base = Path(
            snapshot_download(
                repo,
                revision=rev,
                cache_dir=args.hf_cache_dir,
                local_files_only=args.offline,
                allow_patterns=[*MODEL_FILES, "*.safetensors"],
            )
        )
        commit = base.name
    raw_cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    meta = dict(repo=repo, commit=commit, model_type=raw_cfg["model_type"], label=args.label)
    marker = base / "FJPT_EXPORT.json"
    if marker.is_file():
        exported = json.loads(marker.read_text(encoding="utf-8"))
        if args.step is not None and exported["step"] != args.step:
            raise ValueError(f"Requested step {args.step} differs from {marker} step {exported['step']}")
        meta["checkpoint_id"] = exported["checkpoint_id"]
    identity = model_fingerprint(base, meta)
    state = None
    if args.checkpoint is not None:
        state = load_plan_checkpoint(args.checkpoint)
        source = state["signature"]
        if (marker.is_file() or source["model"]["files"] != identity["files"] or state["step"] != args.step
                or (args.checkpoint_seed is not None and source["config"]["seed"] != args.checkpoint_seed)):
            raise ValueError(f"Checkpoint differs from the requested base, step or seed at {args.checkpoint}")
        identity["checkpoint_id"] = state["checkpoint_id"]
    if args.reuse_complete and per_item_eval_complete(
        args.out_eval, args.out_dump, args.out_items, contract, identity, args.step, legacy_export=marker.is_file()
    ):
        print(f"[{args.label}] Reusing verified {args.out_items}", flush=True)
        return

    with device_context(args.device, allow_any_cuda=args.allow_any_cuda, cpu_threads=2) as device, torch.inference_mode():
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        tok = final_tokenizer(base)
        model = load_final_model_compat(base, device)
        try:
            if state is not None:
                model.load_state_dict(state["model"])
                del state
            evaluate_with_per_item(
                model,
                tok,
                data,
                contract,
                identity,
                device,
                args.out_eval,
                args.out_dump,
                args.out_items,
                step=args.step,
            )
        finally:
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    print(f"[paired_benchmark_stats] Saved {args.out_eval} and {args.out_items}", flush=True)


def cmd_eval_1b_refs(args):
    """Re-evaluate 1B Base and 1B Official Instruct under canonical v15_eval with full SHA contracts & per-item dumps."""
    rfin = args.results_root
    tasks = [
        (
            "minicpm5_1b_base",
            TARGETS_1B["minicpm5_1b_base"]["repo"],
            TARGETS_1B["minicpm5_1b_base"]["commit"],
            rfin / "minicpm5_1b" / "EVAL_V15_000000.json",
            rfin / "minicpm5_1b" / "gsm8k_v15_000000.jsonl",
            rfin / "minicpm5_1b" / "PER_ITEM_V15_000000.json",
            0,
        ),
        (
            "minicpm5_1b_instruct",
            TARGETS_1B["minicpm5_1b_instruct"]["repo"],
            args.instruct_revision,
            rfin / "references" / "minicpm5_1b_instruct" / "EVAL_V15_REF.json",
            rfin / "references" / "minicpm5_1b_instruct" / "gsm8k_v15_ref.jsonl",
            rfin / "references" / "minicpm5_1b_instruct" / "PER_ITEM_V15_REF.json",
            None,
        ),
    ]
    data = load_hf_benchmarks(cache_dir=args.hf_cache_dir, local_files_only=args.offline)
    contract = evaluation_contract(data)
    require_canonical_data(contract)
    with (
        exclusive_files([rfin / ".v15-1b-refs.lock"]),
        device_context(args.device, allow_any_cuda=args.allow_any_cuda, cpu_threads=2) as device,
        torch.inference_mode(),
    ):
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        for label, repo, rev, out_eval, out_dump, out_items, step in tasks:
            expected = dict(repo=repo, label=label, commit=rev)
            if not args.overwrite and per_item_eval_complete(out_eval, out_dump, out_items, contract, expected, step):
                print(f"[{label}] Skipping existing {out_eval}", flush=True)
                continue
            base = Path(
                snapshot_download(
                    repo,
                    revision=rev,
                    cache_dir=args.hf_cache_dir,
                    local_files_only=args.offline,
                    allow_patterns=[*MODEL_FILES, "*.safetensors"],
                )
            )
            raw_cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
            target_meta = dict(repo=repo, revision=rev, commit=base.name, model_type=raw_cfg["model_type"], label=label)
            if step is not None:
                target_meta["step"] = step
            identity = model_fingerprint(base, target_meta)
            tok = final_tokenizer(base)
            model = load_final_model_compat(base, device)
            try:
                res, _ = evaluate_with_per_item(
                    model, tok, data, contract, identity, device, out_eval, out_dump, out_items, step=step
                )
                print(f"[{label}] ext7={res['external7_avg']:.4%} ppl={res['benchmarks']['wikitext103']['ppl']:.2f}", flush=True)
            finally:
                del model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()


def cmd_compare(args):
    a = json.loads(args.items_a.read_text(encoding="utf-8"))
    b = json.loads(args.items_b.read_text(encoding="utf-8"))
    report = paired_comparison(a, b, n_boot=args.bootstrap, seed=args.seed)
    if args.output:
        atomic_json(args.output, report)
    ext = report["external7_macro_avg"]
    print(
        f"7-Task Avg: {ext['acc_a_pct']:.2f}% -> {ext['acc_b_pct']:.2f}% "
        f"(Delta {ext['delta_pct']:+.2f} pt, 95% CI [{ext['ci95_delta_pct'][0]:+.2f}, {ext['ci95_delta_pct'][1]:+.2f}], "
        f"p_boot={ext['stratified_bootstrap_p_two_sided']:.4g}, "
        f"pooled +{ext['pooled_ext7_gained']}/-{ext['pooled_ext7_lost']} items, "
        f"p_mcnemar={ext['pooled_ext7_mcnemar_p_two_sided']:.4g})"
    )
    for k, v in report["benchmarks"].items():
        print(
            f"  {k:14s}: {v['acc_a_pct']:6.2f}% -> {v['acc_b_pct']:6.2f}% ({v['delta_pct']:+6.2f} pt) "
            f"+{v['gained_by_b']:3d}/-{v['lost_by_b']:3d}  CI[{v['ci95_delta_pct'][0]:+6.2f},{v['ci95_delta_pct'][1]:+6.2f}]  "
            f"p_mcnemar={v['mcnemar_p_two_sided']:.4g}"
        )


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    e1 = sub.add_parser("eval-model", help="Evaluate any local/Hub model with canonical V15 + per-item dump")
    e1.add_argument("--model", required=True)
    e1.add_argument("--revision")
    e1.add_argument("--commit")
    e1.add_argument("--repo-label")
    e1.add_argument("--label", required=True)
    e1.add_argument("--step", type=int)
    e1.add_argument("--checkpoint", type=Path, help="Evaluate a schema-11 checkpoint against its base snapshot")
    e1.add_argument("--checkpoint-seed", type=int)
    e1.add_argument("--out-eval", type=Path, required=True)
    e1.add_argument("--out-dump", type=Path, required=True)
    e1.add_argument("--out-items", type=Path, required=True)
    e1.add_argument("--hf-cache-dir", type=Path)
    e1.add_argument("--offline", action="store_true")
    e1.add_argument("--reuse-complete", action="store_true")
    e1.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    e1.add_argument("--allow-any-cuda", action="store_true")
    e1.set_defaults(func=cmd_eval_model)

    er = sub.add_parser("eval-1b-refs", help="Canonical V15 re-evaluation of 1B Base and 1B Official Instruct")
    er.add_argument("--results-root", type=Path, default=REPO_ROOT / "results" / "main_experiments")
    er.add_argument("--instruct-revision", default=TARGETS_1B["minicpm5_1b_instruct"]["commit"])
    er.add_argument("--hf-cache-dir", type=Path)
    er.add_argument("--offline", action="store_true")
    er.add_argument("--overwrite", action="store_true")
    er.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    er.add_argument("--allow-any-cuda", action="store_true")
    er.set_defaults(func=cmd_eval_1b_refs)

    cp = sub.add_parser("compare", help="Run paired bootstrap & exact McNemar tests between two PER_ITEM_V15 JSONs")
    cp.add_argument("--items-a", type=Path, required=True)
    cp.add_argument("--items-b", type=Path, required=True)
    cp.add_argument("--output", type=Path)
    cp.add_argument("--bootstrap", type=int, default=10000)
    cp.add_argument("--seed", type=int, default=20261202)
    cp.set_defaults(func=cmd_compare)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
