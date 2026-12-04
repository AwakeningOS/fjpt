#!/usr/bin/env python3
"""Generate publication-quality vector PDF and PNG figures for the FJPT paper from bundled results."""
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R1B = ROOT / "results" / "1b_dev_series"
RFIN = ROOT / "results" / "main_experiments"
RPA = ROOT / "results" / "diagnostics_and_ablations"
FIG_DIR = ROOT / "paper" / "figures"

EXT7_KEYS = (
    ("arc_easy", "acc_norm"),
    ("arc_challenge", "acc_norm"),
    ("openbookqa", "acc_norm"),
    ("hellaswag", "acc_norm"),
    ("winogrande", "acc"),
    ("boolq", "acc"),
    ("mmlu", "acc"),
)


def load_eval(path: Path):
    d = json.loads(path.read_text(encoding="utf-8"))
    b = d["benchmarks"]
    ext7 = d.get("external7_avg")
    if ext7 is None:
        ext7 = mean(b[k][m] for k, m in EXT7_KEYS)
    return {
        "step": d.get("step", 0),
        "ext7": ext7 * 100.0,
        "ppl": b["wikitext103"]["ppl"],
        "mmlu": b["mmlu"]["acc"] * 100.0,
        "gsm8k": b["gsm8k"]["acc"] * 100.0,
        "boolq": b["boolq"]["acc"] * 100.0,
    }


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
    })


def plot_fig1_pareto():
    """Fig 1: 7-Task Macro-Average vs WikiText-103 Perplexity across all 3 models (canonical V15)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))

    panels = [
        (
            axes[0],
            "MiniCPM5-1B (Dense 1B)",
            load_eval(RFIN / "minicpm5_1b" / "EVAL_V15_000000.json"),
            [("Official Instruct", load_eval(RFIN / "references" / "minicpm5_1b_instruct" / "EVAL_V15_REF.json"), "#d95f02", "X")],
            [load_eval(RFIN / "minicpm5_1b" / f"EVAL_V15_{s:06d}.json") for s in (1000, 2000, 3000)],
        ),
        (
            axes[1],
            "IFM/K2-Horizon-3.7B (Dense 3.7B)",
            load_eval(RFIN / "k2_37b" / "EVAL_V15_000000.json"),
            [
                ("Official SFT", load_eval(RFIN / "references" / "k2_sft" / "EVAL_V15_REF.json"), "#d95f02", "X"),
                ("Official RL", load_eval(RFIN / "references" / "k2_rl" / "EVAL_V15_REF.json"), "#e7298a", "P"),
            ],
            [load_eval(RFIN / "k2_37b" / f"EVAL_V15_{s:06d}.json") for s in (1000, 2000, 3000)],
        ),
        (
            axes[2],
            "Qwen3.5-4B (Hybrid Gated DeltaNet 4B)",
            load_eval(RFIN / "qwen35_4b" / "EVAL_V15_000000.json"),
            [("Official Post-Trained", load_eval(RFIN / "references" / "qwen35_4b_post" / "EVAL_V15_REF.json"), "#d95f02", "X")],
            [load_eval(RFIN / "qwen35_4b" / f"EVAL_V15_{s:06d}.json") for s in (1000, 2000, 3000)],
        ),
    ]

    for ax, title, base, refs, fjpt_pts in panels:
        traj = [base, *fjpt_pts]
        ax.plot([p["ppl"] for p in traj], [p["ext7"] for p in traj],
                color="#1b9e77", lw=1.8, alpha=0.75, zorder=2)

        ax.scatter(base["ppl"], base["ext7"], s=85, color="#4d4d4d", marker="o",
                   label="Pretrained Base", zorder=4)
        ax.annotate("Base", (base["ppl"], base["ext7"]), xytext=(6, -12),
                    textcoords="offset points", fontsize=8.5, color="#333333", fontweight="bold")

        for rlabel, rpt, rcol, rmk in refs:
            ax.scatter(rpt["ppl"], rpt["ext7"], s=95, color=rcol, marker=rmk,
                       label=f"{rlabel} (Backprop)", zorder=4)
            ax.annotate("", xy=(rpt["ppl"], rpt["ext7"]), xytext=(base["ppl"], base["ext7"]),
                        arrowprops=dict(arrowstyle="->", ls=":", color=rcol, alpha=0.55, lw=1.2))
            offset = (-68, -14) if rpt["ppl"] > base["ppl"] + 1.5 else (-48, -13)
            if rlabel == "Official RL":
                offset = (-56, 7)
            elif rlabel == "Official SFT":
                offset = (-56, -13)
            ax.annotate(rlabel, (rpt["ppl"], rpt["ext7"]), xytext=offset,
                        textcoords="offset points", fontsize=8, color=rcol, fontweight="bold")

        best = max(fjpt_pts, key=lambda x: x["ext7"])
        for pt in fjpt_pts:
            is_best = pt["step"] == best["step"]
            ax.scatter(pt["ppl"], pt["ext7"], s=(125 if is_best else 65),
                       color="#1b9e77", marker=("*" if is_best else "^"),
                       edgecolor="black" if is_best else "none", linewidth=0.6,
                       label=f"FJPT @{pt['step']//1000}k (Zero-Backprop)" if is_best else None, zorder=5)
            if is_best:
                ax.annotate(f"FJPT @{pt['step']//1000}k\n({pt['ext7']:.2f}%)",
                            (pt["ppl"], pt["ext7"]), xytext=(7, 3),
                            textcoords="offset points", fontsize=8.2, color="#0f6b4f", fontweight="bold")

        ax.set_title(title)
        ax.set_xlabel("WikiText-103 Perplexity (lower is better → left)")
        if ax is axes[0]:
            ax.set_ylabel("7-Task Reasoning & Knowledge Avg (%) ↑")
        x_vals = [base["ppl"], *(r[1]["ppl"] for r in refs), *(p["ppl"] for p in fjpt_pts)]
        y_vals = [base["ext7"], *(r[1]["ext7"] for r in refs), *(p["ext7"] for p in fjpt_pts)]
        x_pad = max(0.35, (max(x_vals) - min(x_vals)) * 0.22)
        y_pad = max(0.25, (max(y_vals) - min(y_vals)) * 0.28)
        ax.set_xlim(min(x_vals) - x_pad * 0.6, max(x_vals) + x_pad)
        ax.set_ylim(min(y_vals) - y_pad, max(y_vals) + y_pad * 1.15)
        leg_loc = "lower right" if ax is axes[0] else "lower left"
        ax.legend(loc=leg_loc, frameon=True, facecolor="white", framealpha=0.88)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_pareto_alignment_tax.{ext}")
    plt.close(fig)


def plot_fig2_ablation_and_annealing():
    """Fig 2: (Left) 1B Development progression; (Right) Scale & architecture Δ vs Base."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.1))

    base_1b = load_eval(RFIN / "minicpm5_1b" / "EVAL_V15_000000.json")
    r1_1k = load_eval(R1B / "v3_001000.json")
    r1_11k = load_eval(R1B / "v3_011000.json")
    v4 = [base_1b, *[load_eval(R1B / f"v4_{s:06d}.json") for s in (1000, 2000, 3000)]]
    v5r3 = [base_1b, *[load_eval(R1B / f"v5r3_{s:06d}.json") for s in (1000, 2000, 3000, 4000)]]
    full_s1 = [base_1b, *[load_eval(RFIN / "minicpm5_1b" / f"EVAL_V15_{s:06d}.json") for s in (1000, 2000, 3000)]]

    ax1.axhline(base_1b["ext7"], color="#666666", ls=":", lw=1.2, label=f"Pretrained Base ({base_1b['ext7']:.2f}%)")
    ax1.plot([0, 1000, 3000], [base_1b["ext7"], r1_1k["ext7"], r1_11k["ext7"]],
             "o--", color="#8c6bb1", lw=1.5, label="Dev: Rank-1 ZO (1k -> 11k endpoint)")
    ax1.plot([p["step"] for p in v4], [p["ext7"] for p in v4],
             "s-.", color="#d95f02", lw=1.7, label="Dev: + Unsplit Rank-K (same-batch leak)")
    ax1.plot([p["step"] for p in v5r3], [p["ext7"] for p in v5r3],
             "^-", color="#377eb8", lw=1.7, label="Dev: + Split Propose-Verify & Layer Trust")
    ax1.plot([p["step"] for p in full_s1], [p["ext7"] for p in full_s1],
             "*-", color="#1b9e77", lw=2.4, markersize=10, label="FJPT Full (+ 29-Bank Balanced Stream)")
    ax1.set_title("A. 1B Development Progression (MiniCPM5-1B)")
    ax1.set_xlabel("Optimization Steps")
    ax1.set_ylabel("7-Task Macro-Average (%) ↑")
    ax1.set_xticks([0, 1000, 2000, 3000, 4000])
    ax1.set_ylim(50.1, 52.35)
    ax1.legend(loc="lower left", fontsize=8, frameon=True, facecolor="white", framealpha=0.9)

    k2 = [load_eval(RFIN / "k2_37b" / f"EVAL_V15_{s:06d}.json") for s in (0, 1000, 2000, 3000)]
    qw = [load_eval(RFIN / "qwen35_4b" / f"EVAL_V15_{s:06d}.json") for s in (0, 1000, 2000, 3000)]
    ax2.axhline(0.0, color="#666666", ls=":", lw=1.2)
    ax2.axvspan(2000, 3000, color="#fee8c8", alpha=0.42, label="Cosine Trust-Region Annealing (2.0 → 0.5)")
    for pts, lbl, col, mk in [
        (full_s1, "MiniCPM5-1B (Dense 1B, Seed 1)", "#1b9e77", "o"),
        (k2, "IFM/K2-Horizon-3.7B (Dense 3.7B)", "#377eb8", "s"),
        (qw, "Qwen3.5-4B (Hybrid DeltaNet 4B)", "#7570b3", "^"),
    ]:
        b0 = pts[0]["ext7"]
        ax2.plot([p["step"] for p in pts], [p["ext7"] - b0 for p in pts],
                 marker=mk, lw=2.1, markersize=7, color=col, label=lbl)
    ax2.set_title("B. Cross-Architecture Gain vs. Base (Δ 7-Task Avg)")
    ax2.set_xlabel("Optimization Steps")
    ax2.set_ylabel("Δ 7-Task Macro-Average vs. Base (% pt)")
    ax2.set_xticks([0, 1000, 2000, 3000])
    ax2.set_ylim(-0.22, 0.55)
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.9)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_ablation_and_annealing.{ext}")
    plt.close(fig)


def plot_fig3_internal_dynamics():
    """Fig 3: Online Jacobian identification confidence & effective subspace rank from telemetry."""
    tel = json.loads((RFIN / "telemetry_summary.json").read_text(encoding="utf-8"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.9))

    specs = [
        ("1b", "MiniCPM5-1B (168 linear layers)", "#1b9e77"),
        ("k2", "IFM/K2-Horizon-3.7B (252 linear layers)", "#377eb8"),
        ("qwen", "Qwen3.5-4B Hybrid (248 linear layers)", "#7570b3"),
    ]
    for tag, lbl, col in specs:
        s = tel[tag]["series_50step"]
        steps = [x["step"] for x in s]
        ax1.plot(steps, [x["blend_max"] for x in s], lw=2.0, color=col, label=f"{lbl} (max)")
        ax1.plot(steps, [x["blend_mean"] * 5.0 for x in s], lw=1.2, ls="--", alpha=0.65, color=col)
        ax2.plot(steps, [x["pipe_rank"] for x in s], lw=2.0, color=col, label=lbl)

    ax1.set_title("A. Online Layer-wise Jacobian Confidence")
    ax1.set_xlabel("Optimization Steps")
    ax1.set_ylabel("Max Layer Confidence (solid) / 5× Mean (dashed)")
    ax1.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.9)

    s_1b = tel["1b"]["series_50step"]
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot([x["step"] for x in s_1b], [x["step_limit"] for x in s_1b],
               color="#d95f02", ls=":", lw=1.8, label="Trust-Region Limit")
    ax2_r.set_ylabel("Trust-Region Limit (max_step_multiple)", color="#d95f02")
    ax2_r.tick_params(axis="y", labelcolor="#d95f02")
    ax2_r.set_ylim(0.0, 2.35)
    ax2_r.grid(False)

    ax2.set_title("B. Effective Subspace Rank (Participation Ratio, K=128)")
    ax2.set_xlabel("Optimization Steps")
    ax2.set_ylabel("Effective Subspace Rank (/ 128)")
    ax2.set_ylim(0, 128)
    ax2.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.9)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_internal_jacobian_dynamics.{ext}")
    plt.close(fig)


def plot_fig4_causal_diagnostics_and_ablations():
    """Fig 4: (A) Oracle BP gradient alignment; (B) Subtractive ablations on ext7; (C) MMLU vs PPL trade-off."""
    diag = json.loads((RPA / "DIAGNOSTICS_SUMMARY.json").read_text(encoding="utf-8"))["milestones"]
    base = load_eval(RFIN / "minicpm5_1b" / "EVAL_V15_000000.json")
    inst = load_eval(RFIN / "references" / "minicpm5_1b_instruct" / "EVAL_V15_REF.json")

    def series(folder_path: Path):
        return [base, *[load_eval(folder_path / f"EVAL_V15_{s:06d}.json") for s in (1000, 2000, 3000)]]

    s_full1 = series(RFIN / "minicpm5_1b")
    s_full2 = series(RPA / "ablations" / "full_seed20261130")
    s_noann = series(RPA / "ablations" / "no_annealing")
    s_dfa = series(RPA / "ablations" / "random_feedback")
    s_nojac = series(RPA / "ablations" / "no_jacobian")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.1))

    # Panel A: Oracle BP alignment (using categorical/non-uniform x positions so 0..500 and 3000 are both readable)
    x_pos = list(range(len(diag)))
    x_lbls = [str(m["step"]) for m in diag]
    c_trust = [m["oracle_bp_alignment"]["propose_batch_global_cos"]["fjpt_trusted_rank_k"] * 1e3 for m in diag]
    c_raw = [m["oracle_bp_alignment"]["propose_batch_global_cos"]["fjpt_raw_jacobian"] * 1e3 for m in diag]
    c_unit = [m["oracle_bp_alignment"]["propose_batch_global_cos"]["fjpt_gated_unit_rms"] * 1e3 for m in diag]
    c_dfa = [m["oracle_bp_alignment"]["propose_batch_global_cos"]["random_dfa_rank_k"] * 1e3 for m in diag]
    c_comb = [m["oracle_bp_alignment"]["propose_batch_global_cos"]["fjpt_combined_step"] * 1e3 for m in diag]
    r_conf = [m["layer_confidence_stats"]["conf_vs_true_bp_cos_pearson"] for m in diag]

    ax1.axhline(0.0, color="#666666", ls=":", lw=1.0)
    ax1.plot(x_pos, c_trust, "o-", color="#1b9e77", lw=2.2, label="FJPT Trusted Rank-K (Dir. 4)")
    ax1.plot(x_pos, c_raw, "s--", color="#377eb8", lw=1.6, label="FJPT Raw Jacobian")
    ax1.plot(x_pos, c_unit, "^:", color="#7570b3", lw=1.5, label="Inside-Norm Unit-RMS Only")
    ax1.plot(x_pos, c_dfa, "x-.", color="#d95f02", lw=1.5, label="Fixed Random DFA (Live Oja)")
    ax1.plot(x_pos, c_comb, "v-", color="#111111", lw=1.4, markersize=5, label="Realized Composite Step")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_lbls)
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Global Cosine w/ Oracle BP (×10⁻³)")
    ax1.set_title("A. Oracle Backprop Gradient Alignment")
    ax1.set_ylim(-1.2, 11.2)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(x_pos, r_conf, "d:", color="#e7298a", lw=1.5, alpha=0.8, label="Layer Trust vs BP r")
    ax1_r.set_ylabel("Layer Trust vs. BP Cosine (Pearson r)", color="#e7298a", fontsize=8.8)
    ax1_r.tick_params(axis="y", labelcolor="#e7298a")
    ax1_r.set_ylim(-0.08, 0.88)
    ax1_r.grid(False)
    ax1.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.9)

    # Panel B: Subtractive causal ablations on 7-task macro-average
    ax2.axhline(base["ext7"], color="#666666", ls=":", lw=1.2, label=f"Base ({base['ext7']:.2f}%)")
    ax2.axhline(inst["ext7"], color="#d95f02", ls="--", lw=1.2, alpha=0.75, label=f"Official Instruct ({inst['ext7']:.2f}%)")
    for s, lbl, col, mk, ls in [
        (s_nojac, "No Jacobian (B_m=0, Rank-1)", "#e6ab02", "D", "-"),
        (s_dfa, "Fixed Random DFA (Live Oja)", "#e7298a", "P", "-."),
        (s_noann, "No Annealing (Const L=2.0)", "#7570b3", "^", "--"),
        (s_full1, "FJPT Full (Seed 1)", "#1b9e77", "o", "-"),
        (s_full2, "FJPT Full (Seed 2)", "#66a61e", "s", "-"),
    ]:
        ax2.plot([p["step"] for p in s], [p["ext7"] for p in s],
                 marker=mk, ls=ls, lw=1.9, markersize=6, color=col, label=lbl)
    ax2.set_title("B. Subtractive Ablations (7-Task Avg)")
    ax2.set_xlabel("Optimization Steps")
    ax2.set_ylabel("7-Task Macro-Average (%) ↑")
    ax2.set_xticks([0, 1000, 2000, 3000])
    ax2.set_ylim(50.6, 52.95)
    ax2.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.9)

    # Panel C: Knowledge Acquisition (MMLU) vs Distribution Drift (WikiText-103 PPL) at Step 3,000
    pts_3k = [
        ("Base", base, "#4d4d4d", "o", (6, -11)),
        ("No Jacobian @3k\n(GSM8K 35.0%)", s_nojac[-1], "#e6ab02", "D", (6, -15)),
        ("Random DFA @3k", s_dfa[-1], "#e7298a", "P", (-65, -15)),
        ("FJPT Full s1 @3k", s_full1[-1], "#1b9e77", "o", (-78, -14)),
        ("FJPT Full s2 @3k", s_full2[-1], "#66a61e", "s", (-82, 6)),
        ("No Annealing @3k", s_noann[-1], "#7570b3", "^", (-84, 5)),
    ]
    for lbl, pt, col, mk, off in pts_3k:
        ax3.scatter(pt["ppl"], pt["mmlu"], s=95, color=col, marker=mk, edgecolor="black", linewidth=0.5, zorder=4)
        ax3.annotate(lbl, (pt["ppl"], pt["mmlu"]), xytext=off, textcoords="offset points",
                     fontsize=7.8, color=col, fontweight="bold")
    ax3.set_title("C. MMLU Accuracy vs. PPL Drift")
    ax3.set_xlabel("WikiText-103 Perplexity (lower → less drift)")
    ax3.set_ylabel("MMLU 57-Subject Accuracy (%) ↑")
    ax3.set_xlim(13.92, 15.14)
    ax3.set_ylim(38.8, 42.25)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_causal_diagnostics_and_ablations.{ext}")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    plot_fig1_pareto()
    plot_fig2_ablation_and_annealing()
    plot_fig3_internal_dynamics()
    plot_fig4_causal_diagnostics_and_ablations()
    print("Generated figures in", FIG_DIR)


if __name__ == "__main__":
    main()
