"""Train a Hugging Face host with split-experience propose/verify and layer-trusted rank-K waves."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from proposal_filter import SubspaceProposalFilter, rms
from hooks import batch_for, forward, judge, paired_forward
from runtime import atomic, device_context, emit, evaluate, load_model, tokenizer_at
from stream import Stream, digest
from jacobian import Weights

ROOT = Path(__file__).resolve().parent
MILESTONE = 10_000_000
CHECKPOINT_SCHEMA = 11


def preserve_context(coefficients, differences):
    """Remove predicted context damage in proportion to the precision of its slope."""
    slope = differences.mean(dim=1)
    slope_variance = differences.var(dim=1, correction=1).sum() / differences.shape[1]
    damage = (coefficients @ slope).clamp_max(0.0)
    energy = slope.square().sum() + slope_variance
    return coefficients - damage * slope / energy.clamp_min(torch.finfo(slope.dtype).tiny)


def merge(metrics, weight, limit):
    gains = metrics[:, :, 0]
    delta = (gains[:, 0] - gains[:, 1]) / 2
    g = delta.mean(1)
    _W, B = delta.shape
    curv = (-gains.sum(1)).clamp_min(0.0)
    kl_ex = metrics[:, :, 3].mean(1)
    var_floor = delta.std(1, correction=1, keepdim=True)
    pos_curv = torch.maximum(torch.maximum(curv, 2 * weight * kl_ex), var_floor).clamp_min(1e-8)

    sum_d = delta.sum(1, keepdim=True)
    sum_d2 = delta.square().sum(1, keepdim=True)
    loo_g = (sum_d - delta) / (B - 1)
    loo_s2 = (sum_d2 - delta.square() - (B - 1) * loo_g.square()).clamp_min(0.0) / ((B - 1) * (B - 2))
    loo_std = ((B - 1) * loo_s2).sqrt()
    base_curv = torch.maximum(curv, 2 * weight * kl_ex)
    loo_base_curv = (base_curv.sum(1, keepdim=True) - base_curv) / (B - 1)
    loo_res = torch.maximum(loo_base_curv, loo_std).clamp_min(1e-8)
    loo_rel = loo_g.square() / (loo_g.square() + loo_s2).clamp_min(torch.finfo(g.dtype).tiny)
    c_loo = loo_rel * limit * torch.tanh(loo_g / (limit * loo_res))

    lin_b = (c_loo * delta).sum(0)
    quad_b = (c_loo.square() * pos_curv).sum(0)
    mu_lin = lin_b.mean()
    se2_lin = lin_b.var(correction=1) / B
    wiener_eta = (1.0 - se2_lin / mu_lin.square().clamp_min(torch.finfo(g.dtype).tiny)).clamp_min(0.0)
    eta_opt = (
        torch.where(mu_lin > 0, wiener_eta * (mu_lin / quad_b.mean().clamp_min(1e-12)), torch.zeros_like(mu_lin))
        .clamp(0.0, 1.0)
    )

    se2 = delta.var(1, correction=1) / B
    rel = g.square() / (g.square() + se2).clamp_min(torch.finfo(g.dtype).tiny)
    raw_c = rel * limit * torch.tanh(g / (limit * pos_curv.mean(1)))
    context = metrics[:, :, 2]
    final_c = preserve_context(eta_opt * raw_c, (context[:, 0] - context[:, 1]) / 2)
    # Radius feedback uses SNR-weighted batch-mean signal bounded below by the host dtype quantization floor.
    odd = (g.square() * rel).mean().sqrt()
    even = (-gains.sum(1).mean(1)).clamp_min(0.0).mean()
    scale = odd + even
    balance = (odd - even) / scale.clamp_min(torch.finfo(g.dtype).tiny)
    curv_fit = torch.where(scale > 0, balance, 1.0)
    return final_c / (final_c.abs().sum() / limit).clamp_min(1.0), eta_opt, wiener_eta, curv_fit


def adapt_probe_base(current, eta_opt, snr, curv_fit, floor):
    """Follow the stencil balance down to the host dtype's hardware quantization resolution floor."""
    confidence = (1.0 + snr + eta_opt) / 3.0
    return (current * torch.exp(confidence * curv_fit / 8.0)).clamp_min(floor)


def resolve_cooldown(cfg):
    start, fraction = cfg.get("cooldown_start_step"), cfg.get("cooldown_start_frac")
    if start is None and fraction is None:
        return None
    if start is not None and fraction is not None:
        raise ValueError("Use one cooldown start setting")
    target = cfg.get("target_steps")
    if type(target) is not int or target < 1:
        raise ValueError("Cooldown requires a positive integer target_steps")
    if fraction is not None:
        if not 0 <= fraction < 1:
            raise ValueError("cooldown_start_frac must be in [0, 1)")
        start = math.floor(target * fraction)
    ratio = cfg.get("cooldown_min_ratio", 0.25)
    if type(start) is not int or not 0 <= start < target or not 0 < ratio <= 1:
        raise ValueError("Cooldown requires 0 <= start < target and 0 < min_ratio <= 1")
    return dict(start=start, target=target, min_ratio=ratio)


class FJPT:
    def __init__(self, model, cfg, pad, *, master_mmap_dir=None):
        self.model = model.eval().requires_grad_(False)
        self.cfg = cfg
        self.pad = pad
        self.device = next(model.parameters()).device
        if cfg["waves"] != 4:
            raise ValueError("FJPT uses three identification probes and one rank-K candidate")
        if min(cfg["waves"], cfg["wave_batch"], cfg["lm_chunk"], cfg["filter_dim"], cfg["fb_dim"]) < 1:
            raise ValueError("Waves, chunk sizes, and feedback dimensions must be positive")
        if cfg["batch"] < 3:
            raise ValueError("Leave-one-out wave fitting requires at least three verification examples")
        self.cooldown = resolve_cooldown(cfg)
        if not math.isfinite(cfg["max_step_multiple"]) or cfg["max_step_multiple"] <= 0:
            raise ValueError("max_step_multiple must be finite and positive")
        rng = torch.Generator(device=self.device).manual_seed(cfg["seed"])
        self.weights = Weights(model, fb_dim=cfg["fb_dim"], seed=cfg["seed"], master_mmap_dir=master_mmap_dir)
        self.knob_filter = SubspaceProposalFilter(self.weights.lines, cfg["filter_dim"], self.device, rng)
        host_dtype = next(p.dtype for p in model.parameters() if p.is_floating_point())
        self.probe_floor = torch.finfo(host_dtype).eps / 8.0
        self.probe_base = max(cfg["amplitude"], self.probe_floor)
        self.step = self.words = self.tokens = 0

    def step_limit(self, step):
        limit = self.cfg["max_step_multiple"]
        if self.cooldown is None or step <= self.cooldown["start"]:
            return limit
        start, target, minimum = (self.cooldown[key] for key in ("start", "target", "min_ratio"))
        progress = (min(step, target) - start) / (target - start)
        return limit * (minimum + 0.5 * (1.0 - minimum) * (1.0 + math.cos(math.pi * progress)))

    @torch.inference_mode()
    def update(self, propose_examples, verify_examples):
        cfg = self.cfg
        w = self.weights
        kf = self.knob_filter
        if len(propose_examples) < 2 or len(verify_examples) < 3:
            raise ValueError("Propose/verify split requires >=2 propose and >=3 verify examples")
        rng = torch.Generator(device=self.device).manual_seed(cfg["seed"] + self.step + 1)
        noises = torch.randn((cfg["waves"], w.lines), device=self.device, generator=rng)

        # Phase 1: Propose waves strictly from propose_examples.
        prop_batch = batch_for(propose_examples, self.pad, self.device, cfg["lm_chunk"])
        prop_orig = forward(self.model, prop_batch, weights=w, keep_reference=False, capture_error=True)
        nll_scale = prop_orig.nll[:, 1].clamp_min(0.5)[prop_batch.response_row, None]
        rel_errors = prop_orig.token_top_error / nll_scale
        z_rel = rel_errors @ w.q_top

        plan, z_hat, batch_stats = kf.plan(w.samples, w.difficulty, cfg["waves"], rng)
        alpha = self.probe_base
        fb_blend = w.blend.mean()
        waves = w.factors(plan, noises, z_rel, prop_batch, rng)
        shared_inputs = len(w.token_inputs)
        input_bytes = sum(x.numel() * x.element_size() for x in w.token_inputs)
        prop_captures = sum(map(len, w.input_refs))
        w.token_inputs.clear()

        # Phase 2: Judge and calibrate strictly on disjoint verify_examples.
        ver_batch = batch_for(verify_examples, self.pad, self.device, cfg["lm_chunk"])
        ver_orig = forward(self.model, ver_batch, weights=w, keep_reference=True, capture_error=True)
        ver_projections = w.probe_projections(waves)
        ver_unit_err = F.normalize(ver_orig.token_top_error, dim=1)
        w.token_inputs.clear()

        candidates, observed = paired_forward(
            self.model, ver_batch, w, waves, alpha, ver_orig.reference, cfg["wave_batch"]
        )
        metrics = torch.stack([judge(ver_orig, c, cfg["context"], cfg["action"])
                               for c in candidates]).view(waves.count, 2, 4, ver_batch.size)
        step_limit = self.step_limit(self.step + 1)
        co, eta_opt, snr, curv_fit = merge(metrics, cfg["action"], step_limit)
        amplitudes = alpha * co
        move = amplitudes.abs().sum()
        radius = adapt_probe_base(alpha, eta_opt, snr, curv_fit, self.probe_floor)
        valid = (torch.isfinite(metrics).all() & torch.isfinite(observed).all()
                 & torch.isfinite(ver_projections).all() & torch.isfinite(ver_unit_err).all()
                 & torch.isfinite(co).all() & torch.isfinite(radius))
        decision = torch.cat((torch.stack((valid.to(co.dtype), radius)), co)).tolist()
        if not decision[0]:
            raise ValueError("Non-finite FJPT trial, coefficient, or radius")
        vec_align = w.calibrate_feedback(waves, ver_projections, observed, ver_unit_err, move)
        self.probe_base = decision[1]
        coefficients = decision[2:]
        kl = metrics[:, :, 3].mean((1, 2))
        kf.observe(plan, waves, co, kl, alpha, z_hat, batch_stats)
        if any(coefficients):
            w.install(waves, amplitudes)

        all_examples = list(propose_examples) + list(verify_examples)
        self.step += 1
        self.words += sum(x["words"] for x in all_examples)
        self.tokens += sum(len(x["ids"]) - 1 for x in all_examples)
        memberships = [[i for i, inside in enumerate(row) if inside] for row in plan.peers.tolist()]
        scalars = torch.stack((eta_opt, snr, curv_fit, vec_align, fb_blend, w.blend.mean(),
                               w.blend.std(correction=0), w.blend.max(), move, waves.high_count(),
                               w.pipe_rank, (w.valve > 1e-4).sum().to(co.dtype))).tolist()
        return dict(
            step=self.step,
            words=self.words,
            tokens=self.tokens,
            alpha=alpha,
            step_limit=step_limit,
            probe_base=alpha,
            next_probe_base=self.probe_base,
            eta_opt=scalars[0],
            snr=scalars[1],
            curv_fit=scalars[2],
            fb_align=scalars[3],
            vec_align=scalars[3],
            fb_blend=scalars[4],
            next_fb_blend=scalars[5],
            fb_blend_std=scalars[6],
            fb_blend_max=scalars[7],
            move=scalars[8],
            high_rank_co=coefficients[-1],
            high_rank_matrices=int(scalars[9]),
            high_rank_installed=bool(scalars[9] and coefficients[-1]),
            pipe_rank=scalars[10],
            open_channels=int(scalars[11]),
            propose_tokens=len(z_rel),
            verify_tokens=observed.shape[1],
            input_captures=prop_captures,
            shared_inputs=shared_inputs,
            token_input_bytes=input_bytes,
            kl=kl.tolist(),
            coefficients=coefficients,
            bundles=memberships,
            trial_means=metrics.mean(-1).tolist(),
        )

    def state(self, sig):
        state = self.model.state_dict()
        state.update({m.name: m.native(m.master) for m in self.weights.matrices})
        alg, keys, pos, cached, gauss = np.random.get_state()
        return dict(
            schema=CHECKPOINT_SCHEMA,
            signature=sig,
            cooldown=self.cooldown,
            model=state,
            scales={m.name: m.scale for m in self.weights.matrices},
            fb=self.weights.feedback,
            fb_confidence=self.weights.confidence,
            chan_conf=self.weights.chan_conf,
            q_top=self.weights.q_top,
            fb_steps=self.weights.fb_steps,
            feedback_batches=self.weights.feedback_batches,
            knob_filter=self.knob_filter.state_dict(),
            probe_base=self.probe_base,
            step=self.step,
            words=self.words,
            tokens=self.tokens,
            next_stream_step=self.step + 1,
            python=random.getstate(),
            numpy=(alg, keys.tolist(), pos, cached, gauss),
            torch=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        )

    def restore(self, state, signature):
        if state["schema"] != CHECKPOINT_SCHEMA or state["signature"] != signature:
            raise ValueError("Training checkpoint and run signature differ")
        if state.get("cooldown") != self.cooldown:
            raise ValueError("Training checkpoint and trust-region cooldown differ")
        if state["next_stream_step"] != state["step"] + 1:
            raise ValueError("Training checkpoint has an invalid stream position")
        self.model.load_state_dict(state["model"])
        for m in self.weights.matrices:
            m.master.copy_(m.native(state["model"][m.name]))
            m.scale.copy_(state["scales"][m.name])
            m.release_pages()
        self.weights.feedback.copy_(state["fb"])
        self.weights.confidence.copy_(state["fb_confidence"])
        self.weights.chan_conf.copy_(state["chan_conf"])
        self.weights.q_top.copy_(state["q_top"])
        self.weights.fb_steps = state["fb_steps"]
        self.weights.feedback_batches = state["feedback_batches"]
        self.knob_filter.load_state_dict(state["knob_filter"])
        self.probe_base = state["probe_base"]
        self.step, self.words, self.tokens = (state[k] for k in ("step", "words", "tokens"))
        random.setstate(state["python"])
        algorithm, keys, pos, cached, gauss = state["numpy"]
        np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), pos, cached, gauss))
        torch.set_rng_state(state["torch"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda"], self.device)


def panel(fjpt, data, collect):
    banks = defaultdict(list)
    for row in data:
        banks[row["name"]].append(row["example"])
    order = [
        (name, bank[i])
        for i in range(max(map(len, banks.values())))
        for name, bank in banks.items()
        if i < len(bank)
    ]
    all_samples = []
    totals = defaultdict(lambda: [0.0, 0])
    for start in range(0, len(order), fjpt.cfg["batch"]):
        rows = order[start:start + fjpt.cfg["batch"]]
        batch = batch_for([x for _, x in rows], fjpt.pad, fjpt.device, fjpt.cfg["lm_chunk"])
        score = forward(fjpt.model, batch, weights=fjpt.weights if collect else None)
        if collect:
            all_samples.append(fjpt.weights.samples.clone())
        for i, (key, x) in enumerate(rows):
            n = len(x["ids"]) - x["cut"]
            total = totals[key]
            total[0] += score.nll[i, 1].item() * n
            total[1] += n
    features = {}
    if collect:
        H = torch.cat(all_samples, dim=0)
        H_z = ((H - H.mean(0)) / H.std(0, correction=0).clamp_min(1e-6)).clamp(-5.0, 5.0)
        H_z = H_z / rms(H_z, dim=1, keepdim=True)
        for key in sorted(banks.keys()):
            idx = [k for k, (nm, _) in enumerate(order) if nm == key]
            features[key] = H_z[idx].mean(0)
        common = torch.stack(list(features.values())).mean(0)
        features = {k: v - common for k, v in features.items()}
    return {k: {"tokens": n, "ppl": math.exp(s / n)} for k, (s, n) in totals.items()}, features


def save_full_eval(path, step, contract, identity, scores, benchmark_keys, normalized):
    external = benchmark_keys[:7]
    avg = sum(scores[k]["acc_norm" if k in normalized else "acc"] for k in external) / len(external)
    saved = dict(step=step, contract=contract, external7_avg=avg, identity=identity, benchmarks=scores)
    atomic(path, lambda stream: stream.write(json.dumps(saved, indent=2, allow_nan=False).encode("utf-8")))
    return avg


def main():
    cli = argparse.ArgumentParser()
    for k in ("base", "stream", "bench", "run"):
        cli.add_argument("--" + k, required=True, type=Path)
    cli.add_argument("--steps", type=int, default=64)
    cli.add_argument("--eval-every", type=int, default=0)
    cli.add_argument("--full-bench-every", type=int, default=0)
    cli.add_argument("--export-hf", action="store_true")
    cli.add_argument("--resume", type=Path)
    a = cli.parse_args()
    cfg = json.loads((ROOT / "config.json").read_text())
    if a.eval_every > 0:
        cfg["eval_every"] = a.eval_every
    stream = json.loads(a.stream.read_text())
    bench = json.loads(a.bench.read_text())
    sig = dict(
        mode="fjpt-v5",
        config=cfg,
        stream=digest(a.stream),
        bench=digest(a.bench),
        base_config=digest(a.base / "config.json"),
        base_path=str(a.base.resolve()),
        code={f.name: digest(f) for f in sorted(ROOT.glob("*.py"))},
        torch=str(torch.__version__),
        transformers=__import__("transformers").__version__,
    )
    feeder = Stream(stream, cfg["batch"])
    with device_context("cuda") as device, torch.inference_mode():
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        torch.set_float32_matmul_precision("highest")
        model = load_model(a.base, device)
        tokenizer = tokenizer_at(a.base)
        fjpt = FJPT(model, cfg, bench["meta"]["pad"])
        if a.resume:
            fjpt.restore(torch.load(a.resume, map_location="cpu", weights_only=True), sig)
            if fjpt.step >= a.steps:
                raise ValueError("--steps must exceed the resumed checkpoint step")
        held_init, features = panel(fjpt, stream["holdout"], True)
        a.run.mkdir(parents=True, exist_ok=False)
        log = a.run / "metrics.jsonl"
        emit(dict(event="start", signature=sig, step=fjpt.step, target=a.steps), log)
        emit(dict(event="heldout", step=fjpt.step, heldout=held_init), log)

        def evaluate_now():
            held, _ = panel(fjpt, stream["holdout"], False)
            emit(dict(event="eval", step=fjpt.step, heldout=held, **evaluate(model, bench, cfg, device, tokenizer)), log)

        full_bench_ctx = None
        if a.full_bench_every > 0:
            import eval_suite as ev
            fb_data = ev.load_hf_benchmarks()
            fb_contract = ev.evaluation_contract(fb_data)
            ev.require_canonical_data(fb_contract)
            full_bench_ctx = (ev, fb_data, fb_contract)

        def full_bench_now():
            if full_bench_ctx is None:
                return
            ev, fb_data, fb_contract = full_bench_ctx
            held, _ = panel(fjpt, stream["holdout"], False)
            scores = ev.evaluate_all(model, tokenizer, fb_data, device, dump_path=a.run / f"gsm8k_v15_{fjpt.step:06d}.jsonl")
            identity = dict(
                label=f"FJPT @{fjpt.step}", base_config_sha256=sig["base_config"],
                revision=cfg["revision"] if a.base.resolve().name == cfg["revision"] else getattr(model.config, "_commit_hash", None),
            )
            avg = save_full_eval(
                a.run / f"EVAL_V15_{fjpt.step:06d}.json", fjpt.step, fb_contract, identity,
                scores, ev.BENCHMARK_KEYS, ev.MC_NORMALIZED,
            )
            emit(dict(
                event="full_eval", step=fjpt.step, external7_avg=avg,
                gsm8k=scores["gsm8k"]["acc"], mmlu=scores["mmlu"]["acc"],
                boolq=scores["boolq"]["acc"], blimp=scores["blimp"]["acc"],
                lambada=scores["lambada"]["acc"], wt103_ppl=scores["wikitext103"]["ppl"],
                heldout=held,
            ), log)

        emit(dict(event="filter", step=fjpt.step, **fjpt.knob_filter.diagnostics(features)), log)
        if cfg["eval_every"] > 0:
            evaluate_now()
        while fjpt.step < a.steps:
            old_words = fjpt.words
            started = time.monotonic()
            prop_rows, ver_rows = feeder.paired_at(fjpt.step + 1)
            rows = prop_rows + ver_rows
            record = fjpt.update([r["example"] for r in prop_rows], [r["example"] for r in ver_rows])
            emit(
                dict(
                    event="step",
                    seconds=time.monotonic() - started,
                    peak_reserved=torch.cuda.max_memory_reserved(),
                    propose_ids=[r["example"]["id"] for r in prop_rows],
                    verify_ids=[r["example"]["id"] for r in ver_rows],
                    sources=[r["name"] for r in rows],
                    **record,
                ),
                log,
            )
            milestone = fjpt.words // MILESTONE
            if milestone > old_words // MILESTONE:
                atomic(a.run / f"checkpoint-{milestone * MILESTONE}-words.pt", lambda f: torch.save(fjpt.state(sig), f))
            if fjpt.step % 8 == 0 or fjpt.step == a.steps:
                emit(dict(event="filter", step=fjpt.step, **fjpt.knob_filter.diagnostics(features)), log)
            if cfg["eval_every"] > 0 and (fjpt.step % cfg["eval_every"] == 0 or fjpt.step == a.steps):
                evaluate_now()
            if a.full_bench_every > 0 and (fjpt.step % a.full_bench_every == 0 or fjpt.step == a.steps):
                full_bench_now()
        if a.export_hf:
            model.save_pretrained(a.run / "hf-export")
            tokenizer.save_pretrained(a.run / "hf-export")
        emit(dict(event="complete", step=fjpt.step, words=fjpt.words, tokens=fjpt.tokens), log)


if __name__ == "__main__":
    main()
