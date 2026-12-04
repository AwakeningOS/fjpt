"""CPU checks for split-experience propose/verify, unmixed Jacobian calibration, layer-trusted rank-K, and export."""
import io
import json
from pathlib import Path
import sys
import tempfile

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import (
    AutoModelForCausalLM,
    GPT2Config, GPT2LMHeadModel,
    GPTNeoXConfig, GPTNeoXForCausalLM,
    LlamaConfig, LlamaForCausalLM,
    Qwen2Config, Qwen2ForCausalLM,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trust_region import FJPT, save_full_eval
from hooks import Score, batch_for, forward, head_logits, hidden_forward, judge, paired_forward
from stream import Stream
from jacobian import Waves, add_rank_k, rank_k, rank_waves_cpu, scale_high_rank


def toy_examples(step, count):
    examples = []
    for i in range(step, step + count):
        prefix = [0] if i % 4 == 0 else [0, 4, 5 + i % 7] + [6] * (i % 3)
        reply = [14 + i % 19, 33 + i % 5] + [10, 11][:i % 3]
        examples.append(dict(ids=prefix + reply, cut=len(prefix), words=len(prefix) + len(reply)))
    return examples


def check_kernel_reference():
    gen = torch.Generator().manual_seed(4)
    waves, rows, inputs, outputs = 3, 7, 13, 9
    x = torch.randn((2 * waves, rows, inputs), generator=gen).bfloat16()
    y = torch.randn((2 * waves, rows, outputs), generator=gen).bfloat16()
    a = torch.randn((waves, outputs), generator=gen)
    b = torch.randn((waves, inputs), generator=gen)
    actual = rank_waves_cpu(x, y, a, b, rows)
    expected = torch.stack([
        (y[i].float() + (1 if i % 2 == 0 else -1) * (x[i].float() @ b[i // 2])[:, None] * a[i // 2]).bfloat16()
        for i in range(len(x))
    ])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    high = rank_k(torch.randn(outputs, 4, generator=gen), torch.randn(4, inputs, generator=gen))
    dense = high.u @ high.v
    torch.testing.assert_close(dense.square().mean(), torch.ones(()))
    torch.testing.assert_close(high.row_power, dense.square().mean(dim=1))
    torch.testing.assert_close(high.col_power, dense.square().mean(dim=0))
    assert torch.linalg.matrix_rank(dense) == 4

    gain = torch.tensor(0.35)
    scaled = scale_high_rank(high, gain)
    scaled_dense = scaled.u @ scaled.v
    torch.testing.assert_close(scaled_dense, gain * dense)
    torch.testing.assert_close(scaled_dense.square().mean(), gain.square())
    torch.testing.assert_close(scaled.row_power, scaled_dense.square().mean(dim=1))
    torch.testing.assert_close(scaled.col_power, scaled_dense.square().mean(dim=0))
    assert not scale_high_rank(high, torch.zeros(())).enabled
    assert not rank_k(torch.zeros_like(high.u), high.v).enabled

    output = y[:2].clone()
    alpha = torch.tensor(0.005)
    add_rank_k(x[:2], output, scaled, alpha, rows)
    expected = (y[:2].float() + (x[:2].float() @ scaled_dense.T) * torch.tensor([0.005, -0.005])[:, None, None]).bfloat16()
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def check_relative_judge():
    zero = torch.zeros(3)
    original = Score(torch.tensor([[5.0, 5.0], [0.8, 0.8], [0.0, 0.25]]), zero)
    trial = Score(torch.tensor([[4.5, 4.5], [0.72, 0.72], [0.0, 0.225]]), zero)
    _, food, context, kl = judge(original, trial, 0.25, 0.35)
    torch.testing.assert_close(food, torch.tensor([0.1, 0.1, 0.05]))
    torch.testing.assert_close(context, torch.tensor([0.1, 0.1, 0.0]))
    torch.testing.assert_close(kl, zero)


def check_scoring_and_airgap(model, fjpt, prop_ex, ver_ex):
    prop_batch = batch_for(prop_ex, fjpt.pad, fjpt.device, fjpt.cfg["lm_chunk"])
    native = model(input_ids=prop_batch.ids, attention_mask=prop_batch.valid, use_cache=False).logits
    hidden = hidden_forward(model, prop_batch.ids, prop_batch.valid)
    torch.testing.assert_close(head_logits(model, hidden), native, rtol=0, atol=0)
    prop_base = forward(model, prop_batch, weights=fjpt.weights, keep_reference=False, capture_error=True)
    logp = F.log_softmax(native, dim=-1, dtype=torch.float32)
    losses = -logp[prop_batch.row, prop_batch.pos, prop_batch.target]
    expected = torch.stack([
        losses[prop_batch.group == g].sum() / prop_batch.counts[g]
        for g in range(2 * prop_batch.size)
    ]).view(prop_batch.size, 2)
    torch.testing.assert_close(prop_base.nll, expected, atol=1e-5, rtol=1e-6)

    weights = fjpt.weights
    rng = torch.Generator().manual_seed(7)
    nll_scale = prop_base.nll[:, 1].clamp_min(0.5)[prop_batch.response_row, None]
    z_rel = (prop_base.token_top_error / nll_scale) @ weights.q_top
    plan, _, _ = fjpt.knob_filter.plan(weights.samples, weights.difficulty, fjpt.cfg["waves"], rng)
    noise = torch.randn((fjpt.cfg["waves"], weights.lines), generator=rng)
    waves = weights.factors(plan, noise, z_rel, prop_batch, rng)

    # Check layer trust scaling when high_mode is active.
    if waves.high_mode:
        blends = weights.blend
        rms_vals = []
        for i, h in enumerate(waves.high):
            a_last, b_last = waves.factors[i][0][-1], waves.factors[i][1][-1]
            assert torch.equal(a_last, torch.zeros_like(a_last))
            assert torch.equal(b_last, torch.zeros_like(b_last))
            if blends[i] <= 0:
                assert h is None
            elif h is not None and h.enabled:
                d_rms = (h.u @ h.v).square().mean().sqrt()
                rms_vals.append((blends[i].item(), d_rms.item()))
        if len(rms_vals) >= 2:
            rms_vals.sort()
            if rms_vals[-1][0] > rms_vals[0][0] * 1.05 and rms_vals[0][1] < 1.99:
                assert rms_vals[-1][1] > rms_vals[0][1]

    weights.token_inputs.clear()
    ver_batch = batch_for(ver_ex, fjpt.pad, fjpt.device, fjpt.cfg["lm_chunk"])
    ver_base = forward(model, ver_batch, weights=weights, keep_reference=True, capture_error=True)
    p_ver = weights.probe_projections(waves)
    assert p_ver.shape == (3, len(ver_batch.response_row), len(weights.matrices))
    weights.token_inputs.clear()

    together, observed = paired_forward(model, ver_batch, weights, waves, fjpt.probe_base, ver_base.reference, 4)
    split, observed_split = paired_forward(model, ver_batch, weights, waves, fjpt.probe_base, ver_base.reference, 3)
    assert len(together) == len(split) == 8
    assert observed.shape == (3, len(ver_batch.response_row), weights.fb_dim)
    torch.testing.assert_close(observed, observed_split, atol=1e-4, rtol=1e-5)
    for a, b in zip(together, split, strict=True):
        torch.testing.assert_close(a.nll, b.nll, atol=2e-4, rtol=1e-5)
        torch.testing.assert_close(a.kl, b.kl, atol=2e-4, rtol=1e-5)


def verify_install(weights, waves, amplitudes, install):
    witness = None
    if amplitudes[-1] != 0:
        for m, (a, b), high in zip(weights.matrices, waves.factors, waves.high, strict=True):
            if high is not None and high.enabled:
                dense = high.u @ high.v
                rank = int(torch.linalg.matrix_rank(dense))
                if rank > 1:
                    poles = (a.T * (m.scale * amplitudes)) @ b
                    old = m.master.clone()
                    step = (m.scale * amplitudes[-1]) * dense
                    witness = (m, old + poles, old + poles + step, rank)
                    break
    install(waves, amplitudes)
    if witness is None:
        return 0
    m, rank_one_only, expected, rank = witness
    assert not torch.equal(m.master, rank_one_only)
    torch.testing.assert_close(m.master, expected, atol=1e-7, rtol=1e-6)
    return rank


def check_transport(weights):
    initial = weights.feedback.clone()
    init_conf = weights.confidence.clone()
    basis = weights.q_top.clone()
    new_q = basis.flip(1)
    weights.transport(new_q, torch.zeros(()))
    torch.testing.assert_close(weights.feedback @ new_q.T, initial @ basis.T)
    torch.testing.assert_close(weights.confidence, init_conf)
    move = torch.tensor(0.25)
    weights.transport(basis, move)
    torch.testing.assert_close(weights.feedback, initial * (-move).exp())
    torch.testing.assert_close(weights.confidence, init_conf * (-move).exp())


def check_export(model, initial_keys, path):
    actual = model.state_dict()
    assert set(actual) == initial_keys
    assert all(value.dtype == torch.bfloat16 for value in actual.values() if value.is_floating_point())
    model.save_pretrained(path, safe_serialization=True)
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as saved:
        assert all(saved.get_tensor(name).dtype == torch.bfloat16 for name in saved.keys())
        count = len(saved.keys())
    reopened = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True).eval()
    assert set(reopened.state_dict()) == initial_keys
    assert sum(p.numel() for p in reopened.parameters()) == sum(p.numel() for p in model.parameters())
    x = torch.tensor([[0, 4, 5, 6], [0, 5, 6, 7]])
    torch.testing.assert_close(model(input_ids=x, use_cache=False).logits,
                               reopened(input_ids=x, use_cache=False).logits, rtol=0, atol=0)
    return count


def verify_host(factory, config, cfg, work):
    torch.manual_seed(12)
    model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16).eval()
    assert isinstance(model, factory)
    initial_keys = set(model.state_dict())
    head = model.get_output_embeddings()
    head_before = head.weight.clone()
    fjpt = FJPT(model, cfg, 1)
    start = [m.parameter.clone() for m in fjpt.weights.matrices]
    q_before = fjpt.weights.q_top.clone()
    b = cfg["batch"]
    check_scoring_and_airgap(model, fjpt, toy_examples(0, b), toy_examples(100, b))
    installed_ranks = []
    install = fjpt.weights.install

    def check_install(waves, amplitudes):
        installed_ranks.append(verify_install(fjpt.weights, waves, amplitudes, install))

    fjpt.weights.install = check_install

    calls = []
    logits_widths = []

    def count_call(_model, _args, kwargs):
        calls.append(len(kwargs["input_ids"]))

    handle = model.register_forward_pre_hook(count_call, with_kwargs=True)
    head_handle = model.register_forward_hook(lambda _m, _a, output: logits_widths.append(output.logits.shape[-1]))
    records = []
    steps = 24
    for i in range(steps):
        calls.clear()
        logits_widths.clear()
        prop_ex = toy_examples(2 * i * b, b)
        ver_ex = toy_examples((2 * i + 1) * b, b)
        records.append(fjpt.update(prop_ex, ver_ex))
        assert calls == [b, b, 2 * cfg["waves"] * b], calls
        assert logits_widths == [1, 1, 1]
    handle.remove()
    head_handle.remove()
    del fjpt.weights.install
    assert fjpt.weights.fb_steps == steps * 3
    assert records[0]["vec_align"] == records[0]["high_rank_matrices"] == 0
    assert max(r["vec_align"] for r in records) > 0.0
    assert any(r["high_rank_installed"] for r in records)
    assert max(installed_ranks) > 1
    assert all(r["high_rank_co"] == r["coefficients"][3] for r in records)
    if config.model_type in ("llama", "qwen2"):
        assert all(r["shared_inputs"] < r["input_captures"] for r in records)
    assert all(torch.isfinite(m.fb).all() for m in fjpt.weights.matrices)
    assert any(not torch.equal(m.parameter, before) for m, before in zip(fjpt.weights.matrices, start, strict=True))
    assert torch.equal(head.weight, head_before)
    assert "forward" not in head.__dict__
    q = fjpt.weights.q_top
    assert (q @ q.T - q_before @ q_before.T).abs().max() > 1e-5
    torch.testing.assert_close(q.T @ q, torch.eye(q.shape[1]), rtol=0, atol=2e-6)
    assert any(record["fb_blend_std"] > 0.0 for record in records)
    assert any(record["move"] > 0.0 for record in records)
    for m in fjpt.weights.matrices:
        torch.testing.assert_close(m.fb_blend, m.fb_conf.clamp(0.0, 0.85))
    check_scoring_and_airgap(model, fjpt, toy_examples(900, b), toy_examples(950, b))

    signature = {"arch": config.model_type}
    checkpoint = io.BytesIO()
    torch.save(fjpt.state(signature), checkpoint)
    p_next, v_next = toy_examples(1000, b), toy_examples(1050, b)
    expected = fjpt.update(p_next, v_next)
    resumed = FJPT(AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16), cfg, 1)
    checkpoint.seek(0)
    resumed.restore(torch.load(checkpoint, map_location="cpu", weights_only=True), signature)
    assert resumed.update(p_next, v_next) == expected
    for actual, other in zip(fjpt.weights.matrices, resumed.weights.matrices, strict=True):
        torch.testing.assert_close(actual.master, other.master, rtol=0, atol=0)
    torch.testing.assert_close(fjpt.weights.feedback, resumed.weights.feedback, rtol=0, atol=0)
    assert (fjpt.step, fjpt.words, fjpt.tokens) == (resumed.step, resumed.words, resumed.tokens)
    check_transport(fjpt.weights)

    return dict(model=type(model).__name__, internal_matrices=len(start), steps=len(records),
                identification_pairs=fjpt.weights.fb_steps - 3, native_calls_per_step=3,
                max_vec_align=round(max(r["vec_align"] for r in records), 6),
                high_rank_installs=sum(r["high_rank_installed"] for r in records),
                witnessed_rank=max(installed_ranks),
                unique_inputs=records[0]["shared_inputs"],
                input_captures=records[0]["input_captures"],
                max_blend_std=round(max(r["fb_blend_std"] for r in records), 6),
                max_blend=round(max(r["fb_blend_max"] for r in records), 6),
                bf16_export_tensors=check_export(model, initial_keys, work / config.model_type),
                resume_identical=True)


def check_collinear_and_seam():
    # Stream seam & duplicate-ID check: duplicate row IDs and epoch seams must never repeat IDs within a step.
    rows = [dict(name=f"src-{i % 2}", from_step=1, example=dict(id=f"id-{i % 12}", ids=[0, i + 4], cut=1, words=2)) for i in range(16)]
    feeder = Stream(dict(seed=7, train=rows), 4)
    for step in range(1, 25):
        picked = feeder.at(step)
        assert len({r["example"]["id"] for r in picked}) == 4
        prop, ver = feeder.paired_at(step)
        assert len(prop) == len(ver) == 4
        assert len({r["example"]["id"] for r in prop + ver}) == 8
        assert [r["name"] for r in prop] == [r["name"] for r in ver]
    # Stateless random-access resume check for paired_at.
    fresh = Stream(dict(seed=7, train=rows), 4)
    assert fresh.paired_at(19) == feeder.paired_at(19)

    # Collinear & nearly-collinear unequal-shrinkage check: must strictly contract toward 0 without overshoot.
    cfg_m = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
                        num_attention_heads=2, num_key_value_heads=2, pad_token_id=1, bos_token_id=0, eos_token_id=2)
    model = AutoModelForCausalLM.from_config(cfg_m, dtype=torch.bfloat16).eval()
    cfg = json.loads((ROOT / "config.json").read_text())
    cfg.update(batch=4, fb_dim=4, filter_dim=4, lm_chunk=16)
    for eps in (0.0, 0.01):
        fjpt = FJPT(model, cfg, 1)
        w = fjpt.weights
        for m in w.matrices:
            m.fb.zero_()
            m.fb[0, 0] = 1.0
        factors, directions = [], []
        for m in w.matrices:
            r, c = m.master.shape
            a = torch.zeros((4, r))
            a[:3, 0] = 1.0
            a[1, 1] = eps
            a[2, 2] = -eps
            b = torch.ones((4, c))
            factors.append((a, b))
            directions.append(a[:-1] @ m.fb)
        waves = Waves(factors, [None] * len(w.matrices), torch.stack(directions, dim=1), False)
        gen = torch.Generator().manual_seed(99)
        proj = torch.randn((3, 64, len(w.matrices)), generator=gen)
        # Force strongly unequal ridge shrinkage across the 3 probes (100x difference in probe 1/2 scale).
        proj[0, :, 0] *= 10.0
        proj[1, :, 0] *= 0.1
        obs = torch.zeros((3, 64, w.fb_dim))
        u_err = F.normalize(torch.randn((16, 16), generator=gen), dim=1)
        before_err = sum(m.fb.square().sum().item() for m in w.matrices)
        w.calibrate_feedback(waves, proj, obs, u_err, torch.zeros(()))
        after_err = sum(m.fb.square().sum().item() for m in w.matrices)
        assert after_err < before_err, (eps, before_err, after_err)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    check_kernel_reference()
    check_relative_judge()
    check_collinear_and_seam()
    cfg = json.loads((ROOT / "config.json").read_text())
    cfg.update(batch=8, fb_dim=12, filter_dim=8, lm_chunk=20)
    shared = dict(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                  num_attention_heads=4, pad_token_id=1, bos_token_id=0, eos_token_id=2)
    models = [
        (LlamaForCausalLM, LlamaConfig(**shared, num_key_value_heads=2)),
        (Qwen2ForCausalLM, Qwen2Config(**shared, num_key_value_heads=2)),
        (GPTNeoXForCausalLM, GPTNeoXConfig(**shared)),
        (GPT2LMHeadModel, GPT2Config(vocab_size=64, n_embd=32, n_inner=48, n_layer=2, n_head=4,
                                     pad_token_id=1, bos_token_id=0, eos_token_id=2)),
    ]
    with tempfile.TemporaryDirectory(prefix="fjpt-v5-cpu-") as tmp:
        work = Path(tmp)
        results = [verify_host(factory, config, cfg, work) for factory, config in models]
        out = work / "EVAL_V15_000008.json"
        keys = tuple(f"bench_{i}" for i in range(11))
        test_scores = {key: {"acc": 0.25, "acc_norm": 0.75} for key in keys}
        avg = save_full_eval(out, 8, {"test": True}, {"label": "fixture"}, test_scores, keys, {keys[0]})
        saved = json.loads(out.read_text())
        assert saved["step"] == 8 and saved["benchmarks"] == test_scores
        assert saved["external7_avg"] == avg == (0.75 + 6 * 0.25) / 7
    print(json.dumps({"status": "PASS", "hosts": results, "full_bench_json": "PASS"}, indent=2))


if __name__ == "__main__":
    main()
