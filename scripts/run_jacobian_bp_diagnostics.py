#!/usr/bin/env python3
"""Diagnostic audit for FJPT: Oracle Backprop Gradient Alignment, Ridge Conditioning,
Held-Out Probe Generalization, and Combined 4-Direction Update Verification.

Optimized for Colab A100/L4 and RTX 3090:
  - Streams per-matrix candidate inner products directly on GPU (zero 680M-float CPU transfers,
    <3-5.5 GB extra VRAM instead of 16+ GB of materialized dense candidate lists).
  - Single-pass response-only head_logits in oracle backpropagation with warn_only deterministic
    guard around SDPA backward so CUDA never raises non-deterministic kernel errors.
  - Zero side effects on FJPT's training trajectory or RNG states.
"""

import argparse
from contextlib import ExitStack
import gc
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
FJPT_ROOT = REPO_ROOT / "src" / "fjpt"
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(FJPT_ROOT))

from trust_region import FJPT, merge, resolve_cooldown
from hooks import batch_for, forward, head_logits, hidden_forward, judge, paired_forward, score_hidden
from paired_benchmark_stats import load_final_model_compat, load_plan_checkpoint
from run_ablations import build_full_dfa_matrix
from run_fjpt import exclusive_files, model_fingerprint, preflight, report_preflight, resolve_base
from runtime import VRAM_CAP, device_context, final_tokenizer
from storage import atomic_json
from stream import digest
from jacobian import Waves


READOUT_TOKENS = ("v_proj", "o_proj", "down_proj", "out_proj", "c_proj", "dense_4h_to_h", "wo", "wv", "w2")
CANDIDATE_NAMES = (
    "isotropic_random",
    "random_dfa_rank_k",
    "fjpt_raw_jacobian",
    "fjpt_gated_unit_rms",
    "fjpt_trusted_rank_k",
    "fjpt_combined_step",
)


def classify_matrix_role(name: str) -> str:
    low = name.lower()
    if any(tok in low for tok in READOUT_TOKENS):
        return "linear_readout"
    return "nonlinear_routing_gating"


def rankdata_simple(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    sorted_vals = values[order]
    i = 0
    while i < len(sorted_vals):
        j = i + 1
        while j < len(sorted_vals) and sorted_vals[j] == sorted_vals[i]:
            j += 1
        if j > i + 1:
            ranks[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return ranks


def safe_corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0, 0.0
    pearson = float(np.corrcoef(x, y)[0, 1])
    rx, ry = rankdata_simple(x), rankdata_simple(y)
    spearman = float(np.corrcoef(rx, ry)[0, 1]) if np.std(rx) > 1e-12 and np.std(ry) > 1e-12 else 0.0
    return pearson, spearman


@torch.inference_mode(False)
def compute_oracle_neg_bp_gradients(
    model,
    matrices,
    batch,
    response_nll,
    device: torch.device,
    grad_dtype: torch.dtype,
) -> list[torch.Tensor]:
    """Compute exact negative backpropagation gradients -d(L_rel)/d(W_m) in (rows, cols) orientation on device."""
    prev_flags = [m.parameter.requires_grad for m in matrices]
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    prev_grads = [m.parameter.grad for m in matrices]
    try:
        for m in matrices:
            m.parameter.requires_grad_(True)
            m.parameter.grad = None
        # Allow CUDA SDPA backward kernels that warn under strict deterministic mode without failing
        if prev_det:
            torch.use_deterministic_algorithms(True, warn_only=True)
        with torch.enable_grad():
            # Batch indices from the inference pass cannot be saved by autograd.
            hidden = hidden_forward(model, batch.ids.clone(), batch.valid.clone())
            hidden_grad = torch.zeros_like(hidden)
            denom = batch.size * batch.counts[1::2].float() * response_nll.clamp_min(0.5)
            for chunk in batch.chunks:
                if not chunk.response:
                    continue
                sl, idx = chunk.tokens, chunk.response
                rows, pos = batch.row[sl][idx], batch.pos[sl][idx]
                targets = batch.target[sl][idx]
                selected = hidden.detach()[rows, pos].requires_grad_(True)
                losses = F.cross_entropy(head_logits(model, selected).float(), targets, reduction="none")
                # Each (example, token position) occurs once. Release the vocab-wide
                # graph per chunk, then backpropagate through the transformer once.
                hidden_grad[rows, pos] = torch.autograd.grad((losses / denom[rows]).sum(), selected)[0]
            hidden.backward(hidden_grad)

        neg_grads = []
        for m in matrices:
            g = m.parameter.grad
            if g is None:
                cols = m.parameter.numel() // m.fb.shape[0]
                neg_grads.append(torch.zeros((m.fb.shape[0], cols), dtype=grad_dtype, device=device))
            else:
                g_oriented = (g.detach().T if m.transposed else g.detach())
                neg_grads.append((-g_oriented.to(torch.float32)).to(grad_dtype).contiguous())
            m.parameter.grad = None
        return neg_grads
    finally:
        if prev_det:
            torch.use_deterministic_algorithms(True, warn_only=prev_warn)
        for m, flg, grad in zip(matrices, prev_flags, prev_grads, strict=True):
            m.parameter.requires_grad_(flg)
            m.parameter.grad = grad


def run_diagnostic_suite(fjpt: fjpt, r_dfa: torch.Tensor, diag_pairs: list, seed: int) -> dict:
    """Run full multi-batch read-only diagnostics on GPU without mutating fjpt or RNGs."""
    py_rng, np_rng = random.getstate(), np.random.get_state()
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(fjpt.device) if fjpt.device.type == "cuda" else None

    cfg = fjpt.cfg
    w = fjpt.weights
    kf = fjpt.knob_filter
    device = fjpt.device
    matrices = w.matrices
    scales = [float(m.scale.item()) for m in matrices]
    roles = [classify_matrix_role(m.name) for m in matrices]
    dfa_fb_all = (r_dfa @ w.q_top.to(r_dfa.dtype)).to(w.feedback.dtype)
    dfa_offsets = []
    off = 0
    for m in matrices:
        rows_m = m.fb.shape[0]
        dfa_offsets.append((off, off + rows_m))
        off += rows_m

    # Full FP32 gradients on CPU or >=35 GB GPUs (A100 40/80GB); BF16 on 22-24 GB GPUs (L4 / 3090) to keep peak VRAM <12 GB
    grad_dtype = torch.float32
    if device.type == "cuda":
        total_mem = torch.cuda.get_device_properties(device).total_memory
        if total_mem < 35_000_000_000:
            grad_dtype = torch.bfloat16

    prop_global = {k: [] for k in CANDIDATE_NAMES}
    ver_global = {k: [] for k in CANDIDATE_NAMES}
    prop_per_mat_accum = {k: np.zeros(len(matrices), dtype=np.float64) for k in CANDIDATE_NAMES}
    subspace_capture_list = []

    cond_raw_list, cond_reg_list, eff_p_rank_list, retained_var_list = [], [], [], []
    sv_max_list, sv_med_list, sv_min_list = [], [], []
    heldout_full_cos, heldout_top_cos, heldout_loss_corr = [], [], []

    pred_lin_gains, pred_quad_gains, actual_comb_gains, cross_gaps = [], [], [], []
    actual_resp_nll_deltas = []

    try:
        for b_idx, (prop_rows, ver_rows) in enumerate(diag_pairs):
            prop_ex = [r["example"] for r in prop_rows]
            ver_ex = [r["example"] for r in ver_rows]

            # 1. Read-only FJPT propose & verify evaluation under inference_mode first (so paired_forward activations free before BP)
            with torch.inference_mode():
                diag_rng = torch.Generator(device=device).manual_seed(seed + 900_000 + fjpt.step * 100 + b_idx)
                noises = torch.randn((cfg["waves"], w.lines), device=device, generator=diag_rng)

                prop_batch = batch_for(prop_ex, fjpt.pad, device, cfg["lm_chunk"])
                prop_orig = forward(fjpt.model, prop_batch, weights=w, keep_reference=False, capture_error=True)
                nll_scale = prop_orig.nll[:, 1].clamp_min(0.5)[prop_batch.response_row, None]
                rel_errors = prop_orig.token_top_error / nll_scale
                z_rel = rel_errors @ w.q_top

                err_energy = float(rel_errors.double().square().sum().item())
                proj_energy = float(z_rel.double().square().sum().item())
                subspace_capture_list.append(proj_energy / max(err_energy, 1e-30))

                plan, _, _ = kf.plan(w.samples, w.difficulty, cfg["waves"], diag_rng)
                alpha = float(fjpt.probe_base if isinstance(fjpt.probe_base, (int, float)) else fjpt.probe_base.item())

                resp_counts = prop_batch.counts[1::2].to(z_rel.dtype)
                ex_weights = (1.0 / (prop_batch.size * resp_counts))[prop_batch.response_row, None]
                z_weighted = z_rel * ex_weights
                saved_fb_steps = w.fb_steps
                dummy_cols = [torch.zeros((1, m.cols.stop - m.cols.start), device=device, dtype=z_rel.dtype) for m in matrices]
                try:
                    w.fb_steps = max(1, saved_fb_steps)
                    _, raw_corrs = w.input_products(dummy_cols, z_weighted)
                finally:
                    w.fb_steps = saved_fb_steps

                waves = w.factors(plan, noises, z_rel, prop_batch, diag_rng)
                w.token_inputs.clear()

                # Pre-draw isotropic random seeds per matrix using diag_rng in deterministic order
                iso_seeds = torch.randint(0, 2**31 - 1, (len(matrices),), device=device, generator=diag_rng).tolist()

                # Verify batch forward & held-out random test probe projections
                ver_batch = batch_for(ver_ex, fjpt.pad, device, cfg["lm_chunk"])
                ver_orig = forward(fjpt.model, ver_batch, weights=w, keep_reference=True, capture_error=True)
                ver_proj = w.probe_projections(waves)

                held_a_list, held_b_list = [], []
                blends_now = w.blend
                q75 = float(torch.quantile(blends_now, 0.75).item()) if len(blends_now) > 0 else 0.0
                for i, m in enumerate(matrices):
                    r_len = m.rows.stop - m.rows.start
                    c_len = m.cols.stop - m.cols.start
                    ha_p = torch.randn((2, r_len), device=device, generator=diag_rng)
                    hb_p = torch.randn((2, c_len), device=device, generator=diag_rng)
                    ha_p = ha_p / ha_p.square().mean(dim=1, keepdim=True).clamp_min(1e-12).sqrt()
                    hb_p = hb_p / hb_p.square().mean(dim=1, keepdim=True).clamp_min(1e-12).sqrt()
                    if float(blends_now[i].item()) < max(q75, 1e-4):
                        ha_p[1].zero_()
                    ha = torch.cat([ha_p, torch.zeros((1, r_len), device=device, dtype=ha_p.dtype)], dim=0)
                    hb = torch.cat([hb_p, torch.zeros((1, c_len), device=device, dtype=hb_p.dtype)], dim=0)
                    held_a_list.append(ha)
                    held_b_list.append(hb)
                held_waves = Waves(
                    factors=list(zip(held_a_list, held_b_list, strict=True)),
                    high=[None] * len(matrices),
                    directions=torch.stack([ha[:-1] @ m.fb for ha, m in zip(held_a_list, matrices, strict=True)], dim=1),
                    high_mode=False,
                )
                held_proj = w.probe_projections(held_waves)
                w.token_inputs.clear()

                candidates, observed = paired_forward(
                    fjpt.model, ver_batch, w, waves, alpha, ver_orig.reference, cfg["wave_batch"]
                )
                metrics = torch.stack(
                    [judge(ver_orig, c, cfg["context"], cfg["action"]) for c in candidates]
                ).view(waves.count, 2, 4, ver_batch.size)
                del candidates
                step_limit = fjpt.step_limit(fjpt.step + 1)
                co, _, _, _ = merge(metrics, cfg["action"], step_limit)
                amplitudes = alpha * co

            # 2. Exact negative oracle BP gradients (-G_m^BP) computed after paired_forward activations are released
            neg_g_prop = compute_oracle_neg_bp_gradients(
                fjpt.model, matrices, prop_batch, prop_orig.nll[:, 1], device, grad_dtype
            )
            neg_g_ver = compute_oracle_neg_bp_gradients(
                fjpt.model, matrices, ver_batch, ver_orig.nll[:, 1], device, grad_dtype
            )

            with torch.inference_mode():
                # Stream all 6 candidate matrices ONE MATRIX AT A TIME on GPU (zero host transfers, minimal VRAM)
                valve = w.valve
                active = valve > 1e-4
                has_open = bool(active.any().item()) and (w.fb_steps > 0)
                v_open = valve[active] if has_open else None
                gate4 = plan.aperture.sqrt()[-1]

                n_cand = len(CANDIDATE_NAMES)
                dot_p_tot = torch.zeros(n_cand, dtype=torch.float64, device=device)
                dot_v_tot = torch.zeros(n_cand, dtype=torch.float64, device=device)
                csq_tot = torch.zeros(n_cand, dtype=torch.float64, device=device)
                gp_sq_tot = torch.zeros((), dtype=torch.float64, device=device)
                gv_sq_tot = torch.zeros((), dtype=torch.float64, device=device)
                per_mat_cos = torch.zeros((n_cand, len(matrices)), dtype=torch.float64, device=device)

                iso_gen = torch.Generator(device=device)
                for i, (m, corr, (a, b), hi) in enumerate(
                    zip(matrices, raw_corrs, waves.factors, waves.high, strict=True)
                ):
                    ng_p = neg_g_prop[i].float()
                    ng_v = neg_g_ver[i].float()
                    gp_n2 = torch.sum(ng_p * ng_p, dtype=torch.float64)
                    gv_n2 = torch.sum(ng_v * ng_v, dtype=torch.float64)
                    gp_sq_tot += gp_n2
                    gv_sq_tot += gv_n2

                    rows_len = m.rows.stop - m.rows.start
                    cols_len = m.cols.stop - m.cols.start
                    iso_gen.manual_seed(iso_seeds[i])
                    c_iso = torch.randn((rows_len, cols_len), device=device, generator=iso_gen)
                    s0, s1 = dfa_offsets[i]
                    c_dfa = -(dfa_fb_all[s0:s1] @ corr) if corr is not None else None
                    if has_open and corr is not None:
                        u_raw = -(m.fb[:, active] * v_open[None, :])
                        v_raw = corr[active, :]
                        c_raw = u_raw @ v_raw
                        mat_g = (gate4[m.rows, None] * u_raw) @ (gate4[None, m.cols] * v_raw)
                        c_unit = mat_g / mat_g.square().mean().clamp_min(1e-24).sqrt()
                    else:
                        c_raw = None
                        c_unit = None
                    c_trust = (hi.u @ hi.v) if hi is not None else None
                    c_comb = (a.T * amplitudes) @ b
                    if hi is not None:
                        c_comb = c_comb + (hi.u * amplitudes[-1]) @ hi.v

                    sc = scales[i]
                    sc2 = sc * sc
                    gp_norm = gp_n2.clamp_min(1e-60).sqrt()
                    for c_idx, cand in enumerate((c_iso, c_dfa, c_raw, c_unit, c_trust, c_comb)):
                        if cand is None:
                            continue
                        cf = cand.float()
                        cn2 = torch.sum(cf * cf, dtype=torch.float64) * sc2
                        if float(cn2.item()) <= 1e-30:
                            continue
                        dp = torch.sum(cf * ng_p, dtype=torch.float64) * sc
                        dv = torch.sum(cf * ng_v, dtype=torch.float64) * sc
                        dot_p_tot[c_idx] += dp
                        dot_v_tot[c_idx] += dv
                        csq_tot[c_idx] += cn2
                        if float(gp_n2.item()) > 1e-30:
                            per_mat_cos[c_idx, i] = dp / (cn2.sqrt() * gp_norm)

                del neg_g_prop, neg_g_ver
                gp_tot_norm = float(gp_sq_tot.item())
                gv_tot_norm = float(gv_sq_tot.item())
                per_mat_np = per_mat_cos.cpu().numpy()
                for c_idx, cname in enumerate(CANDIDATE_NAMES):
                    cn2_val = float(csq_tot[c_idx].item())
                    dp_val = float(dot_p_tot[c_idx].item())
                    dv_val = float(dot_v_tot[c_idx].item())
                    prop_global[cname].append(
                        dp_val / math.sqrt(cn2_val * gp_tot_norm) if cn2_val > 1e-30 and gp_tot_norm > 1e-30 else 0.0
                    )
                    ver_global[cname].append(
                        dv_val / math.sqrt(cn2_val * gv_tot_norm) if cn2_val > 1e-30 and gv_tot_norm > 1e-30 else 0.0
                    )
                    prop_per_mat_accum[cname] += per_mat_np[c_idx]

                # 3. Ridge unmixing spectrum & conditioning
                a_norms = torch.stack([a[:-1].norm(dim=1) for a, _ in waves.factors], dim=1)
                tp64 = (ver_proj * a_norms[:, None, :]).double()
                n_tok = max(observed.shape[1], 1)
                for w_idx in range(tp64.shape[0]):
                    sv = torch.linalg.svdvals(tp64[w_idx]).cpu().numpy()
                    # The calibration Gram matrix has one eigenvalue per matrix.
                    sv = np.pad(sv, (0, len(matrices) - len(sv)))
                    sv2 = sv ** 2
                    lam = max(float(sv2.sum()) / n_tok, 1e-8)
                    sv_max_list.append(float(sv[0]))
                    sv_med_list.append(float(np.median(sv)))
                    sv_min_list.append(float(sv[-1]))
                    cond_raw_list.append(float(sv2[0] / max(sv2[-1], 1e-30)))
                    cond_reg_list.append(float((sv2[0] + lam) / (sv2[-1] + lam)))
                    eff_p_rank_list.append(float((sv2.sum() ** 2) / max(float((sv2 ** 2).sum()), 1e-30)))
                    retained_var_list.append(float(np.sum((sv2 ** 2) / (sv2 + lam)) / max(float(sv2.sum()), 1e-30)))

                # 4. Held-out probe generalization & error-aligned scalar prediction
                held_scores, held_obs = paired_forward(
                    fjpt.model, ver_batch, w, held_waves, alpha, ver_orig.reference, min(2, cfg["wave_batch"])
                )
                ha_norms = torch.stack([ha[:-1].norm(dim=1) for ha in held_a_list], dim=1)
                inv_ha = torch.where(ha_norms > 0, 1.0 / ha_norms.clamp_min(1e-8), torch.zeros_like(ha_norms))
                held_tp = held_proj * ha_norms[:, None, :]
                held_pred = held_tp @ (held_waves.directions * inv_ha[:, :, None])
                for p_i, bucket in ((0, heldout_full_cos), (1, heldout_top_cos)):
                    pr, ob = held_pred[p_i].flatten(), held_obs[p_i].flatten()
                    cos_val = float(F.cosine_similarity(pr, ob, dim=0).item()) if pr.abs().sum() > 0 else 0.0
                    bucket.append(cos_val)

                ver_nll_scale = ver_orig.nll[:, 1].clamp_min(0.5)[ver_batch.response_row, None]
                ver_z_rel = (ver_orig.token_top_error / ver_nll_scale) @ w.q_top
                ver_resp_counts = ver_batch.counts[1::2].float()
                pred_tok_dot = (held_pred[0] * ver_z_rel).sum(dim=-1)
                pred_ex_slope = torch.zeros(ver_batch.size, dtype=torch.float32, device=device)
                pred_ex_slope.index_add_(0, ver_batch.response_row, -pred_tok_dot)
                pred_ex_slope = (pred_ex_slope / ver_resp_counts).cpu().numpy()
                h_plus = judge(ver_orig, held_scores[0], cfg["context"], cfg["action"])[1]
                h_minus = judge(ver_orig, held_scores[1], cfg["context"], cfg["action"])[1]
                actual_ex_slope = ((h_plus - h_minus) / (2.0 * alpha)).cpu().numpy()
                r_loss, _ = safe_corr(pred_ex_slope, actual_ex_slope)
                heldout_loss_corr.append(r_loss)

                # 5. Combined 4-direction update verification vs additive quadratic model
                gains = metrics[:, :, 0]
                delta = (gains[:, 0] - gains[:, 1]) / 2.0
                g_mean = delta.mean(dim=1)
                curv = (-gains.sum(dim=1)).clamp_min(0.0)
                kl_ex = metrics[:, :, 3].mean(dim=1)
                var_floor = delta.std(dim=1, correction=1, keepdim=True)
                pos_curv = torch.maximum(torch.maximum(curv, 2.0 * cfg["action"] * kl_ex), var_floor).clamp_min(1e-8).mean(dim=1)
                p_lin = float((co * g_mean).sum().item())
                p_quad = float((co * g_mean - 0.5 * co.square() * pos_curv).sum().item())

                try:
                    for m, (a, b), hi in zip(matrices, waves.factors, waves.high, strict=True):
                        scales_m = m.scale * amplitudes
                        left = a.T * scales_m
                        if hi is not None:
                            left = torch.cat((left, hi.u * scales_m[-1]), dim=1)
                            b = torch.cat((b, hi.v), dim=0)
                        trial = m.master.to(device, copy=True)
                        trial.addmm_(left, b)
                        m.parameter.copy_(m.native(trial))
                        del trial
                    comb_hidden = hidden_forward(fjpt.model, ver_batch.ids, ver_batch.valid)
                    comb_score = score_hidden(fjpt.model, ver_batch, comb_hidden, reference=ver_orig.reference)
                    comb_judged = judge(ver_orig, comb_score, cfg["context"], cfg["action"])
                    act_gain = float(comb_judged[0].mean().item())
                    act_nll_delta = float((ver_orig.nll[:, 1] - comb_score.nll[:, 1]).mean().item())
                finally:
                    for m in matrices:
                        m.parameter.copy_(m.native(m.master))
                        m.release_pages()

                pred_lin_gains.append(p_lin)
                pred_quad_gains.append(p_quad)
                actual_comb_gains.append(act_gain)
                cross_gaps.append(act_gain - p_quad)
                actual_resp_nll_deltas.append(act_nll_delta)

            if device.type == "cuda":
                torch.cuda.empty_cache()

        n_b = max(len(diag_pairs), 1)
        blends_np = w.blend.detach().float().cpu().numpy()
        raw_per_mat = prop_per_mat_accum["fjpt_raw_jacobian"] / n_b
        trusted_per_mat = prop_per_mat_accum["fjpt_trusted_rank_k"] / n_b
        dfa_per_mat = prop_per_mat_accum["random_dfa_rank_k"] / n_b

        r_conf_pearson, r_conf_spearman = safe_corr(blends_np, raw_per_mat)
        readout_idx = np.array([r == "linear_readout" for r in roles], dtype=bool)
        nonlin_idx = ~readout_idx

        valve_np = w.valve.detach().float().cpu().numpy()
        pred_q_arr = np.asarray(pred_quad_gains, dtype=np.float64)
        act_g_arr = np.asarray(actual_comb_gains, dtype=np.float64)
        r_comb_pearson, _ = safe_corr(pred_q_arr, act_g_arr)

        return dict(
            step=fjpt.step,
            num_diagnostic_batches=n_b,
            subspace_channel_stats=dict(
                pipe_rank_participation=round(float(w.pipe_rank.item()), 4),
                open_channels=int((valve_np > 1e-4).sum()),
                valve_mean=round(float(valve_np.mean()), 5),
                valve_sum=round(float(valve_np.sum()), 4),
                valve_max=round(float(valve_np.max()), 5),
                valve_p50=round(float(np.percentile(valve_np, 50)), 5),
                valve_p90=round(float(np.percentile(valve_np, 90)), 5),
                top_k_output_error_energy_capture=round(float(np.mean(subspace_capture_list)), 5),
            ),
            layer_confidence_stats=dict(
                blend_mean=round(float(blends_np.mean()), 5),
                blend_max=round(float(blends_np.max()), 5),
                positive_layers=int((blends_np > 0).sum()),
                total_layers=len(blends_np),
                readout_blend_mean=round(float(blends_np[readout_idx].mean()), 5) if readout_idx.any() else 0.0,
                nonlinear_blend_mean=round(float(blends_np[nonlin_idx].mean()), 5) if nonlin_idx.any() else 0.0,
                conf_vs_true_bp_cos_pearson=round(r_conf_pearson, 5),
                conf_vs_true_bp_cos_spearman=round(r_conf_spearman, 5),
            ),
            oracle_bp_alignment=dict(
                propose_batch_global_cos={k: round(float(np.mean(v)), 6) for k, v in prop_global.items()},
                verify_batch_global_cos={k: round(float(np.mean(v)), 6) for k, v in ver_global.items()},
                propose_per_layer_mean_cos={
                    k: round(float((prop_per_mat_accum[k] / n_b).mean()), 6) for k in CANDIDATE_NAMES
                },
                by_role_propose_mean_cos=dict(
                    linear_readout=dict(
                        count=int(readout_idx.sum()),
                        fjpt_raw_jacobian=round(float(raw_per_mat[readout_idx].mean()), 6) if readout_idx.any() else 0.0,
                        fjpt_trusted_rank_k=round(float(trusted_per_mat[readout_idx].mean()), 6) if readout_idx.any() else 0.0,
                        random_dfa_rank_k=round(float(dfa_per_mat[readout_idx].mean()), 6) if readout_idx.any() else 0.0,
                    ),
                    nonlinear_routing_gating=dict(
                        count=int(nonlin_idx.sum()),
                        fjpt_raw_jacobian=round(float(raw_per_mat[nonlin_idx].mean()), 6) if nonlin_idx.any() else 0.0,
                        fjpt_trusted_rank_k=round(float(trusted_per_mat[nonlin_idx].mean()), 6) if nonlin_idx.any() else 0.0,
                        random_dfa_rank_k=round(float(dfa_per_mat[nonlin_idx].mean()), 6) if nonlin_idx.any() else 0.0,
                    ),
                ),
            ),
            ridge_identifiability=dict(
                num_hooked_matrices=len(matrices),
                sv_max_mean=round(float(np.mean(sv_max_list)), 5),
                sv_median_mean=round(float(np.mean(sv_med_list)), 5),
                sv_min_mean=round(float(np.mean(sv_min_list)), 6),
                gram_cond_unregularized_median=round(float(np.median(cond_raw_list)), 2),
                gram_cond_ridge_regularized_mean=round(float(np.mean(cond_reg_list)), 3),
                effective_spectral_rank_mean=round(float(np.mean(eff_p_rank_list)), 3),
                retained_signal_fraction_mean=round(float(np.mean(retained_var_list)), 5),
            ),
            heldout_probe_generalization=dict(
                all_layers_hidden_cos_mean=round(float(np.mean(heldout_full_cos)), 5),
                top_quartile_trusted_layers_hidden_cos_mean=round(float(np.mean(heldout_top_cos)), 5),
                example_loss_slope_corr_mean=round(float(np.mean(heldout_loss_corr)), 5),
            ),
            combined_update_verification=dict(
                predicted_linear_gain_mean=round(float(np.mean(pred_lin_gains)), 6),
                predicted_quadratic_gain_mean=round(float(np.mean(pred_quad_gains)), 6),
                actual_realized_gain_mean=round(float(np.mean(actual_comb_gains)), 6),
                cross_term_discrepancy_mean=round(float(np.mean(cross_gaps)), 6),
                pred_vs_actual_pearson=round(r_comb_pearson, 5),
                positive_realized_gain_rate=round(float(np.mean(act_g_arr > 0)), 4),
                actual_verify_resp_nll_reduction_mean=round(float(np.mean(actual_resp_nll_deltas)), 6),
            ),
        )
    finally:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        random.setstate(py_rng)
        np.random.set_state(np_rng)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, device)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="openbmb/MiniCPM5-1B-Base")
    p.add_argument("--revision")
    p.add_argument("--omni-dir", type=Path, required=True)
    p.add_argument("--stream-cache", type=Path)
    p.add_argument("--save-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, help="Optional saved checkpoint_latest.pt to diagnose directly")
    p.add_argument("--steps", type=int, default=500, help="Trajectory steps when running without --checkpoint")
    p.add_argument("--target-steps", type=int, help="Total schedule horizon for cooldown (default: 3000)")
    p.add_argument("--diag-steps", type=int, nargs="+")
    p.add_argument("--diag-batches", type=int, default=12, help="Disjoint stream pairs per diagnostic evaluation")
    p.add_argument("--diag-step-offset", type=int, default=2500, help="Stream step offset for held-out diagnostic pairs")
    p.add_argument("--probe-batch", "--wave-batch", type=int, choices=(1, 2, 3, 4), default=4)
    masters = p.add_mutually_exclusive_group()
    masters.add_argument("--in-memory-master", action="store_true")
    masters.add_argument("--master-mmap-dir", type=Path)
    p.add_argument("--hf-cache-dir", type=Path)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--allow-any-cuda", action="store_true")
    p.add_argument("--vram-cap-gb", type=float)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--preflight-only", action="store_true")
    p.add_argument("--checkpoint-step", type=int, help="Require the checkpoint to be at this milestone")
    p.add_argument("--export-marker", type=Path, help="Require the checkpoint ID of this FJPT_EXPORT.json")
    p.add_argument("--checkpoint-seed", type=int, help="Require this optimization seed in the saved contract")
    p.add_argument("--reuse-complete", action="store_true")
    p.add_argument("--rebuild-stale-stream-cache", action="store_true",
                   help="Rebuild an incompatible local --stream-cache atomically from the current inputs")
    args = p.parse_args(argv)
    if args.rebuild_stale_stream_cache and args.stream_cache is None:
        p.error("--rebuild-stale-stream-cache requires --stream-cache")
    if (args.checkpoint_step is not None or args.checkpoint_seed is not None or args.export_marker) and args.checkpoint is None:
        p.error("--checkpoint-step and --checkpoint-seed require --checkpoint")
    if args.diag_batches < 1 or args.diag_step_offset < 0 or args.steps < 0:
        p.error("Require positive --diag-batches and nonnegative --steps and --diag-step-offset")
    if args.vram_cap_gb is not None and not (math.isfinite(args.vram_cap_gb) and args.vram_cap_gb >= 0.001):
        p.error("--vram-cap-gb must be finite and at least 0.001")
    if args.vram_cap_gb and not args.allow_any_cuda and args.vram_cap_gb * 1e9 > VRAM_CAP:
        p.error("The RTX 3090 profile permits at most 22 GB")
    if args.diag_steps is None:
        args.diag_steps = sorted({s for s in (0, 50, 100, 250, 500, args.steps) if s <= args.steps})
    if args.checkpoint is None and (min(args.diag_steps) < 0 or max(args.diag_steps) > args.steps
                                    or args.steps > (args.target_steps if args.target_steps is not None else 3000)):
        p.error("Diagnostic milestones must lie within --steps and the target schedule")
    return args


def prepare_stream(args, cfg, base, tok):
    try:
        return preflight(args, cfg, base, tok)
    except ValueError as err:
        stale = isinstance(err, json.JSONDecodeError) or str(err).startswith("Stream cache inputs differ.")
        if not (args.rebuild_stale_stream_cache and stale):
            raise
    cache = args.stream_cache
    print(f"[preflight] Rebuilding stale local cache {cache}", flush=True)
    with (exclusive_files([cache.with_name(f".{cache.name}.lock")]),
          tempfile.TemporaryDirectory(dir=cache.parent) as staging):
        pending = Path(staging) / cache.name
        build_args = argparse.Namespace(**{**vars(args), "stream_cache": pending})
        feeder, audit = preflight(build_args, cfg, base, tok)
        pending.replace(cache)
        return feeder, audit


def main(argv=None):
    args = parse_args(argv)
    with exclusive_files([args.save_dir / ".fjpt-diag.lock"]):
        run(args)


def run(args):
    state = load_plan_checkpoint(args.checkpoint) if args.checkpoint is not None else None
    if state is None:
        cfg = json.loads((FJPT_ROOT / "config.json").read_text())
        del cfg["model"], cfg["revision"]
        cfg.update(target_steps=args.target_steps if args.target_steps is not None else 3000,
                   bank_balanced=True, cooldown_start_frac=2 / 3, cooldown_min_ratio=0.25)
        expected = sorted(set(args.diag_steps))
    else:
        cfg = dict(state["signature"]["config"])
        if ((args.checkpoint_step is not None and state["step"] != args.checkpoint_step)
                or (args.checkpoint_seed is not None and cfg["seed"] != args.checkpoint_seed)
                or (args.target_steps is not None and cfg["target_steps"] != args.target_steps)):
            raise ValueError(f"Checkpoint step, seed or schedule differs at {args.checkpoint}")
        if args.export_marker:
            marker = json.loads(args.export_marker.read_text())
            if (marker["step"], marker["checkpoint_id"]) != (state["step"], state["checkpoint_id"]):
                raise ValueError(f"Checkpoint differs from HF export {args.export_marker}")
        expected = [state["step"]]
    cfg["wave_batch"] = args.probe_batch
    resolve_cooldown(cfg)
    base, identity = resolve_base(args)
    tok = final_tokenizer(base)
    feeder, audit = prepare_stream(args, cfg, base, tok)
    report_preflight(args.save_dir, audit)
    if args.preflight_only:
        return
    model_id = model_fingerprint(base, identity)
    if state is not None:
        source = state["signature"]
        if (source["model"]["files"] != model_id["files"] or source["model"]["model_type"] != model_id["model_type"]
                or source["pad"] != tok.pad_token_id):
            raise ValueError(f"Base model or tokenizer differs from {args.checkpoint}")
    contract = dict(model=model_id, stream_sha256=audit["stream_sha256"], diag_batches=args.diag_batches,
                    diag_step_offset=args.diag_step_offset, config=cfg, diagnostic_sha256=digest(Path(__file__)),
                    device=args.device, checkpoint_id=state["checkpoint_id"] if state is not None else None,
                    checkpoint_stream_sha256=state["signature"]["stream_sha256"] if state is not None else None)
    out = args.save_dir / "DIAGNOSTICS_BP_JACOBIAN.json"
    if args.reuse_complete and out.is_file():
        try:
            previous = json.loads(out.read_text())
            valid = (all(previous.get(k) == v for k, v in contract.items())
                     and [m["step"] for m in previous["milestones"]] == expected
                     and all(m["num_diagnostic_batches"] == args.diag_batches and m["oracle_bp_alignment"]
                             for m in previous["milestones"]))
        except (ValueError, TypeError, KeyError, AttributeError):
            valid = False
        if valid:
            print(f"[diag] Reusing verified milestones {expected} at {out}", flush=True)
            return

    cap = None if args.vram_cap_gb is None else int(args.vram_cap_gb * 1_000_000_000)
    if cap is None and not args.allow_any_cuda:
        cap = VRAM_CAP
    master_dir = None if args.in_memory_master else (args.master_mmap_dir or args.save_dir / "master-mmap")
    with (device_context(args.device, allow_any_cuda=args.allow_any_cuda, vram_cap_bytes=cap, cpu_threads=2) as device,
          torch.inference_mode(False), ExitStack() as cleanup):
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        with torch.no_grad():
            model = load_final_model_compat(base, device)
            fjpt = FJPT(model, cfg, tok.pad_token_id, master_mmap_dir=master_dir)
            cleanup.callback(fjpt.weights.close)
            if state is not None:
                # Diagnostics use their own generators. A CPU-produced archive has no CUDA RNG.
                if device.type == "cuda" and state["cuda"] is None:
                    state["cuda"] = torch.cuda.get_rng_state(device)
                fjpt.restore(state, state["signature"])
                del state
            r_dfa = build_full_dfa_matrix(fjpt.weights, cfg["seed"], device)

        diag_pairs = [feeder.paired_at(args.diag_step_offset + i + 1) for i in range(args.diag_batches)]
        milestones = []
        for step in expected:
            while fjpt.step < step:
                propose, verify = feeder.paired_at(fjpt.step + 1)
                fjpt.update([r["example"] for r in propose], [r["example"] for r in verify])
            started = time.monotonic()
            rec = run_diagnostic_suite(fjpt, r_dfa, diag_pairs, cfg["seed"])
            milestones.append(rec)
            print(f"[diag] Step {step} ({time.monotonic() - started:.1f}s), "
                  f"BP raw cosine {rec['oracle_bp_alignment']['propose_batch_global_cos']['fjpt_raw_jacobian']:+.4f}",
                  flush=True)
        atomic_json(out, dict(**contract, milestones=milestones))
        print(f"[diag] Saved complete diagnostics to {out}", flush=True)


if __name__ == "__main__":
    main()
