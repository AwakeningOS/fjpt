#!/usr/bin/env python3
"""Audit evaluation harness SHA-256s, stream parity across runs, and public module mapping.

Runs using only the Python standard library so external auditors can execute it in any
minimal environment without PyTorch or Hugging Face packages installed.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "src" / "fjpt" / "eval_suite"
MAIN_RES = ROOT / "results" / "main_experiments"
DIAG_RES = ROOT / "results" / "diagnostics_and_ablations"

PUBLIC_MODULE_MAP = {
    "filter.py": "src/fjpt/proposal_filter.py",
    "forage.py": "src/fjpt/trust_region.py",
    "metabolism.py": "src/fjpt/hooks.py",
    "wave.py": "src/fjpt/jacobian.py",
    "rank_cuda.py": "src/fjpt/rank_cuda.py",
    "runtime.py": "src/fjpt/runtime.py",
    "storage.py": "src/fjpt/storage.py",
    "stream.py": "src/fjpt/stream.py",
    "run_fjpt.py": "scripts/run_fjpt.py",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_eval_harness_hashes() -> dict[str, str]:
    actual = {
        name: sha256_file(EVAL_DIR / name)
        for name in ("__init__.py", "benchmark_data.py", "scoring.py", "blimp_fixed_670.jsonl")
    }
    checked = 0
    for p in sorted(ROOT.glob("results/**/EVAL_V15_*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        recorded = rec["contract"]["sources"]
        if recorded != actual:
            raise AssertionError(f"Eval harness SHA-256 mismatch in {p}")
        checked += 1
    return {"checked_eval_files": str(checked), **actual}


def verify_stream_audit_and_pre_annealing_parity() -> dict[str, object]:
    s1_audit = json.loads((MAIN_RES / "minicpm5_1b" / "STREAM_AUDIT.json").read_text(encoding="utf-8"))
    abl_audits = {
        sub: json.loads((DIAG_RES / "ablations" / sub / "STREAM_AUDIT.json").read_text(encoding="utf-8"))
        for sub in ("full_seed20261130", "no_annealing", "no_jacobian", "random_feedback")
    }
    for sub, aud in abl_audits.items():
        for key in ("banks", "boolq", "limit", "pairs", "steps"):
            if key in s1_audit and key in aud and s1_audit[key] != aud[key]:
                raise AssertionError(f"STREAM_AUDIT {key} mismatch in {sub}")

    # Verify exact pre-annealing (Step 1,000 and Step 2,000) benchmark identity between Seed 1 and No Annealing
    parity = {}
    for step in (1000, 2000):
        s1 = json.loads((MAIN_RES / "minicpm5_1b" / f"EVAL_V15_{step:06d}.json").read_text(encoding="utf-8"))["benchmarks"]
        na = json.loads((DIAG_RES / "ablations" / "no_annealing" / f"EVAL_V15_{step:06d}.json").read_text(encoding="utf-8"))["benchmarks"]
        max_diff = 0.0
        for k in s1:
            metric = "ppl" if k == "wikitext103" else ("acc_norm" if "acc_norm" in s1[k] else "acc")
            diff = abs(float(s1[k][metric]) - float(na[k][metric]))
            max_diff = max(max_diff, diff)
        if not math.isclose(max_diff, 0.0, abs_tol=1e-9):
            raise AssertionError(f"Pre-annealing mismatch at step {step}: max_diff={max_diff}")
        parity[f"step_{step}_max_abs_diff"] = max_diff

    return {
        "seed1_stream_cache_sha256_prefix": s1_audit.get("stream_sha256", "")[:16],
        "ablation_stream_cache_sha256_prefix": abl_audits["no_annealing"].get("stream_sha256", "")[:16],
        "bank_counts_and_boolq_balance_identical": True,
        "seed1_vs_no_annealing_pre_fork_parity": parity,
    }


def verify_public_module_mapping() -> dict[str, object]:
    contract = json.loads((MAIN_RES / "minicpm5_1b" / "RUN_CONTRACT.json").read_text(encoding="utf-8"))
    recorded = contract["code"]
    report = {}
    for orig_name, rel_public in PUBLIC_MODULE_MAP.items():
        pub_path = ROOT / rel_public
        if not pub_path.is_file():
            raise FileNotFoundError(f"Missing public module {pub_path}")
        pub_sha = sha256_file(pub_path)
        rec_sha = recorded.get(orig_name)
        report[orig_name] = {
            "public_path": rel_public,
            "recorded_exec_sha256": rec_sha,
            "public_refactored_sha256": pub_sha,
            "byte_identical": (pub_sha == rec_sha),
        }
    assert report["rank_cuda.py"]["byte_identical"], "rank_cuda.py should be byte-identical"
    return report


def main() -> None:
    eval_res = verify_eval_harness_hashes()
    stream_res = verify_stream_audit_and_pre_annealing_parity()
    mod_res = verify_public_module_mapping()

    prov = json.loads((MAIN_RES / "CORPUS_PROVENANCE.json").read_text(encoding="utf-8"))
    banks = prov["banks"]
    total_bank_rows = sum(b["bank_total_rows"] for b in banks)
    loaded_train_1b = sum(b["loaded_train_rows_1b_37b"] for b in banks)
    loaded_holdout = sum(b["loaded_holdout_rows"] for b in banks)
    stage2_names = {"gsm_contrast", "math_contrast"}
    stage1_rows = sum(b["bank_total_rows"] for b in banks if b["name"] not in stage2_names)
    stage2_rows = sum(b["bank_total_rows"] for b in banks if b["name"] in stage2_names)
    assert (total_bank_rows, stage1_rows, stage2_rows, loaded_train_1b, loaded_holdout) == (
        409457, 300448, 109009, 93273, 348
    )

    print(json.dumps({
        "status": "PASS",
        "eval_harness_verification": eval_res,
        "stream_and_pre_annealing_parity": stream_res,
        "corpus_row_accounting": {
            "active_29_banks_total_rows": total_bank_rows,
            "stage1_27_base_banks_rows": stage1_rows,
            "stage2_2_contrastive_banks_rows": stage2_rows,
            "loaded_train_rows_1b_37b": loaded_train_1b,
            "loaded_holdout_rows": loaded_holdout,
        },
        "training_module_mapping": mod_res,
    }, indent=2))


if __name__ == "__main__":
    main()
