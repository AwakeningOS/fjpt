#!/usr/bin/env python3
"""Validate bundled 11-benchmark evaluation JSONs, GSM8K dumps, and Plan A diagnostics, and render Markdown tables."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RESULTS_1B = ROOT / "results" / "1b_dev_series"
RESULTS_FINAL = ROOT / "results" / "main_experiments"
RESULTS_PLAN_A = ROOT / "results" / "diagnostics_and_ablations"
CANONICAL_DATA_SHA256 = "873833dfd5bdfbb50e56b79477cfc7370ee7d567b663e0f14d9784828b83438a"

METRICS = (
    ("arc_easy", "ARC-Easy*", "acc_norm"),
    ("arc_challenge", "ARC-Chal*", "acc_norm"),
    ("openbookqa", "OBQA*", "acc_norm"),
    ("hellaswag", "HellaSwag*", "acc_norm"),
    ("winogrande", "WinoG", "acc"),
    ("boolq", "BoolQ", "acc"),
    ("mmlu", "MMLU", "acc"),
    ("lambada", "LAMBADA", "acc"),
    ("blimp", "BLiMP", "acc"),
    ("wikitext103", "WT103 PPL ↓", "ppl"),
    ("gsm8k", "GSM8K", "acc"),
)

DEV_SERIES_LABELS = {
    "v3_001000": "Dev: Rank-1 ZO @ 1,000",
    "v3_011000": "Dev: Rank-1 ZO @ 11,000",
    "v4_001000": "Dev: + Unsplit Rank-K @ 1,000",
    "v4_002000": "Dev: + Unsplit Rank-K @ 2,000",
    "v4_003000": "Dev: + Unsplit Rank-K @ 3,000",
    "v5r3_001000": "Dev: + Split PV & Layer Trust @ 1,000",
    "v5r3_002000": "Dev: + Split PV & Layer Trust @ 2,000",
    "v5r3_003000": "Dev: + Split PV & Layer Trust @ 3,000",
    "v5r3_004000": "Dev: + Split PV & Layer Trust @ 4,000",
}


def extract_row(record, *, eval_path: Path | None = None, check_sha=True, check_dump=False):
    if check_sha:
        sha = record.get("contract", {}).get("data_sha256")
        if sha != CANONICAL_DATA_SHA256:
            raise ValueError(f"Canonical data_sha256 mismatch at {eval_path}: {sha}")
    benchmarks = record["benchmarks"]
    if check_dump and eval_path is not None:
        info = benchmarks["gsm8k"]["generation_dump"]
        dump_path = eval_path.parent / info["file"]
        if not dump_path.is_file():
            raise FileNotFoundError(f"Missing GSM8K dump {dump_path}")
        actual_sha = hashlib.sha256(dump_path.read_bytes()).hexdigest()
        if actual_sha != info["sha256"]:
            raise ValueError(f"GSM8K dump SHA-256 mismatch at {dump_path}")
    values = []
    for key, _, metric in METRICS:
        entry = benchmarks[key]
        value = entry[metric]
        if metric == "ppl":
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key}: invalid perplexity {value}")
        else:
            count = entry["correct_norm" if metric == "acc_norm" else "correct"]
            total = entry["total"]
            if not 0 <= count <= total or not math.isclose(value, count / total, abs_tol=5.01e-6, rel_tol=0):
                raise ValueError(f"{key}: accuracy disagrees with {count}/{total}")
        values.append(value)
    external = mean(values[:7])
    if "external7_avg" in record and not math.isclose(external, record["external7_avg"], abs_tol=1e-9, rel_tol=0):
        raise ValueError(f"Stored external7_avg disagrees with computed mean ({external})")
    return values, external


def print_table(title, rows):
    print(f"### {title}\n")
    print("| Model / Checkpoint | 7-Task Avg | " + " | ".join(label for _, label, _ in METRICS) + " |")
    print("| --- | ---: | " + " | ".join(["---:"] * len(METRICS)) + " |")
    for label, values, external in rows:
        cells = [f"{v:.2f}" if metric == "ppl" else f"{v:.2%}" for v, (_, _, metric) in zip(values, METRICS, strict=True)]
        print(f"| {label} | {external:.2%} | " + " | ".join(cells) + " |")
    print()


def main():
    # Table 1: MiniCPM5-1B-Base Canonical V15 + Controlled Subtractive Ablations + Multi-Seed
    t1 = []
    base_1b = RESULTS_FINAL / "minicpm5_1b" / "EVAL_V15_000000.json"
    inst_1b = RESULTS_FINAL / "references" / "minicpm5_1b_instruct" / "EVAL_V15_REF.json"
    for lbl, p in [("Base (Step 0)", base_1b), ("Official Instruct", inst_1b)]:
        rec = json.loads(p.read_text(encoding="utf-8"))
        vals, ext = extract_row(rec, eval_path=p, check_sha=True, check_dump=True)
        t1.append((lbl, vals, ext))

    for p in sorted((RESULTS_FINAL / "minicpm5_1b").glob("EVAL_V15_*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec["step"] == 0:
            continue
        vals, ext = extract_row(rec, eval_path=p, check_sha=True, check_dump=True)
        t1.append((f"FJPT Full (Seed 1) @ {rec['step']:,}", vals, ext))

    if RESULTS_PLAN_A.is_dir():
        for short, title_prefix in [
            ("full_seed20261130", "FJPT Full (Seed 2)"),
            ("no_annealing", "Subtractive: No Annealing"),
            ("random_feedback", "Subtractive: Fixed Random DFA"),
            ("no_jacobian", "Subtractive: No Jacobian (B_m=0)"),
        ]:
            for p in sorted((RESULTS_PLAN_A / "ablations" / short).glob("EVAL_V15_*.json")):
                rec = json.loads(p.read_text(encoding="utf-8"))
                vals, ext = extract_row(rec, eval_path=p, check_sha=True, check_dump=True)
                t1.append((f"{title_prefix} @ {rec['step']:,}", vals, ext))

    for stem, label in DEV_SERIES_LABELS.items():
        path = RESULTS_1B / f"{stem}.json"
        if path.is_file():
            rec = json.loads(path.read_text(encoding="utf-8"))
            vals, ext = extract_row(rec, eval_path=path, check_sha=True, check_dump=False)
            t1.append((label, vals, ext))

    print_table("Table 1: MiniCPM5-1B-Base (Dense 1B) — Controlled Subtractive Ablations, Multi-Seed & Dev Series", t1)

    # Table 2: Scale & Architecture-Agnostic Evaluation (3.7B Dense & 4B Hybrid Gated DeltaNet)
    for folder, title, refs in [
        ("k2_37b", "Table 2A: IFM/K2-Horizon-3.7B (Dense 3.7B)", [("k2_sft", "Official SFT"), ("k2_rl", "Official RL")]),
        ("qwen35_4b", "Table 2B: Qwen/Qwen3.5-4B-Base (Hybrid Gated DeltaNet 4B)", [("qwen35_4b_post", "Official Post-Trained")]),
    ]:
        rows = []
        for path in sorted((RESULTS_FINAL / folder).glob("EVAL_V15_*.json")):
            rec = json.loads(path.read_text(encoding="utf-8"))
            vals, ext = extract_row(rec, eval_path=path, check_sha=True, check_dump=True)
            label = "Base (Step 0)" if rec["step"] == 0 else f"FJPT Full @ {rec['step']:,}"
            rows.append((label, vals, ext))
        for ref_tag, ref_label in refs:
            rpath = RESULTS_FINAL / "references" / ref_tag / "EVAL_V15_REF.json"
            if rpath.is_file():
                rec = json.loads(rpath.read_text(encoding="utf-8"))
                vals, ext = extract_row(rec, eval_path=rpath, check_sha=True, check_dump=True)
                rows.insert(1, (ref_label, vals, ext))
        if rows:
            print_table(title, rows)

    # Table 3: Oracle Backpropagation Alignment & Jacobian Diagnostics
    diag_path = RESULTS_PLAN_A / "DIAGNOSTICS_SUMMARY.json"
    if diag_path.is_file():
        diag = json.loads(diag_path.read_text(encoding="utf-8"))
        print("### Table 3: MiniCPM5-1B Oracle Backpropagation Gradient & Jacobian Diagnostics\n")
        print("| Step | Error Energy Capture | Trusted Rank-K BP Cos | Raw Jac BP Cos | Gated Unit-RMS BP Cos | Random DFA BP Cos | Readout Layer BP Cos | Nonlinear Layer BP Cos | Layer Trust vs BP r / ρ | Ridge Cond (raw → reg) |")
        print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for m in diag["milestones"]:
            sc = m["subspace_channel_stats"]
            oc = m["oracle_bp_alignment"]["propose_batch_global_cos"]
            br = m["oracle_bp_alignment"]["by_role_propose_mean_cos"]
            lc = m["layer_confidence_stats"]
            ri = m["ridge_identifiability"]
            print(
                f"| {m['step']:,} | {sc['top_k_output_error_energy_capture']:.2%} | "
                f"{oc['fjpt_trusted_rank_k']:+.5f} | {oc['fjpt_raw_jacobian']:+.5f} | "
                f"{oc['fjpt_gated_unit_rms']:+.5f} | {oc['random_dfa_rank_k']:+.5f} | "
                f"{br['linear_readout']['fjpt_raw_jacobian']:+.5f} | "
                f"{br['nonlinear_routing_gating']['fjpt_raw_jacobian']:+.5f} | "
                f"{lc['conf_vs_true_bp_cos_pearson']:+.3f} / {lc['conf_vs_true_bp_cos_spearman']:+.3f} | "
                f"{ri['gram_cond_unregularized_median']:.2e} → {ri['gram_cond_ridge_regularized_mean']:.1f} |"
            )
        print()


if __name__ == "__main__":
    main()
