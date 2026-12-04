"""CPU verification of FJPT, its real data contract, and the optional archived oracle."""

import argparse
import copy
import importlib.util
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import (
    AutoModelForCausalLM, AutoModelForImageTextToText, GPT2Config, LlamaConfig, PreTrainedTokenizerFast, Qwen3_5Config,
    Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig,
)

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
sys.path[:0] = [str(ROOT), str(REPO / "scripts")]

import run_fjpt as runner
from trust_region import FJPT, resolve_cooldown
from runtime import device_context, final_tokenizer, load_final_model, k2_config
from stream import FINAL_MANIFEST, Stream, digest, final_stream_audit, load_final_stream
from eval_suite import BENCHMARK_KEYS, MC_NORMALIZED, evaluate_all, evaluation_contract, load_hf_benchmarks, require_canonical_data, scoring

CPU = torch.device("cpu")
BF16 = torch.bfloat16
REFERENCE = REPO / "results" / "1b_dev_series" / "v5r3_002000.json"


def tokenizer(*, bos=True, single_labels=True):
    backend = Tokenizer(models.BPE(unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        [" a red fish jumped. A small ship went to the sea. 12 apples.\nQuestion: How many?\nAnswer:"] * 3,
        trainers.BpeTrainer(vocab_size=295, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                           special_tokens=["<s>", "</s>", "<pad>", "<unk>"], show_progress=False),
    )
    if bos:
        backend.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 0)])
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, bos_token="<s>" if bos else None,
                                  eos_token="</s>", pad_token="<pad>", unk_token="<unk>",
                                  model_input_names=["input_ids", "attention_mask"])
    if single_labels:
        tok.add_tokens([AddedToken(label, normalized=False) for label in (" yes", " no", " A", " B", " C", " D")])
    return tok


def model_configs(vocab):
    basic = dict(vocab_size=vocab, hidden_size=24, intermediate_size=32, num_hidden_layers=2,
                 num_attention_heads=3, num_key_value_heads=1, max_position_embeddings=1536,
                 pad_token_id=2, bos_token_id=0, eos_token_id=1, tie_word_embeddings=False)
    return {
        "llama": LlamaConfig(**basic),
        "gpt2": GPT2Config(vocab_size=vocab, n_embd=24, n_inner=32, n_layer=2, n_head=3,
                           n_positions=1536, pad_token_id=2, bos_token_id=0, eos_token_id=1),
        "qwen": Qwen3_5TextConfig(
            **basic, layer_types=["linear_attention", "full_attention"], head_dim=8,
            linear_conv_kernel_dim=3, linear_key_head_dim=8, linear_value_head_dim=8,
            linear_num_key_heads=2, linear_num_value_heads=2,
            rope_parameters={"partial_rotary_factor": 1.0, "mrope_section": [1, 1, 2]},
        ),
    }


def benchmark_fixture():
    mc = [
        dict(prompt="Answer:", choices=[" small fish", " fish", " åä"], gold=0),
        dict(prompt="A fish went", choices=[" out.", " out to sea.", " up"], gold=1),
        dict(prompt="Question: Where was it?", choices=[" the dock", " the sea"], gold=1),
    ]
    data = {name: mc for name in MC_NORMALIZED}
    data.update(
        winogrande=[dict(prefixes=["The fish", "The small ship"], continuation=" drifted away.", gold=1)],
        boolq=[dict(prompt="Was the fish red?\nAnswer:", gold=0),
               dict(prompt="Did it jump?\nAnswer:", gold=1)],
        mmlu=[dict(prompt="Question: Fish?\nA. red\nB. blue\nC. fish\nD. ship\nAnswer:",
                   gold=0, category="STEM"),
              dict(prompt="Question: Ships?\nAnswer:", gold=2, category="Other")],
        lambada=[dict(prefix="The very small", continuation=" ships"),
                 dict(prefix="They had", continuation=" 12"), dict(prefix="went to the s", continuation="ea")],
        blimp=[dict(good="Fish in the sea.", bad="Fish at sea is."),
               dict(good="Same sentence.", bad="Same sentence.")],
        wikitext103="A red fish jumped from a small ship. The ship went to sea.\n\n" * 69,
        gsm8k=[dict(id=3, question="How many apples are in a bag of 12 apples?", gold="12"),
               dict(id=7, question="What is two minus one?", gold="1")],
    )
    return data


def assert_same(a, b):
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(a.reshape(-1).contiguous().view(torch.uint8),
                           b.reshape(-1).contiguous().view(torch.uint8))
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_same(a[key], b[key])
    else:
        assert a == b, (a, b)


def check_cooldown():
    cfg = {"max_step_multiple": 2.0, "target_steps": 3000, "cooldown_start_frac": 2 / 3,
           "cooldown_min_ratio": 0.25}
    apply = SimpleNamespace(cfg=cfg, cooldown=resolve_cooldown(cfg))
    limits = [fjpt.step_limit(apply, step) for step in range(1, 3002)]
    assert limits[0] == limits[1999] == 2
    assert limits[2000] < 2 and limits[2499] == 1.25 and limits[2999] == limits[3000] == 0.5
    assert all(a >= b for a, b in zip(limits, limits[1:]))
    apply.cooldown = resolve_cooldown({"max_step_multiple": 2.0})
    assert fjpt.step_limit(apply, 3000) == 2
    for override in ({"cooldown_start_frac": -1}, {"target_steps": 0}, {"cooldown_min_ratio": 0},
                     {"cooldown_start_step": 2000}):
        with np.testing.assert_raises(ValueError):
            resolve_cooldown(dict(cfg, **override))


def examples(seed, size=8, vocab=64):
    rng = random.Random(seed)
    result = []
    for i in range(size):
        prefix = [0] + rng.choices(range(3, vocab), k=i % 4)
        answer = rng.choices(range(3, vocab), k=1 + i % 3)
        result.append(dict(ids=prefix + answer, cut=len(prefix), words=len(prefix) + len(answer)))
    return result


def check_mmap(work, config):
    cfg = json.loads((ROOT / "config.json").read_text())
    cfg.update(batch=8, fb_dim=8, filter_dim=6, lm_chunk=13, wave_batch=1,
               target_steps=7, cooldown_start_step=2, cooldown_min_ratio=0.25)
    signature = dict(config=cfg, test="storage parity")
    torch.manual_seed(12)
    initial = AutoModelForCausalLM.from_config(config, dtype=BF16).eval()
    memory = FJPT(copy.deepcopy(initial), cfg, 2)
    mapped = FJPT(copy.deepcopy(initial), cfg, 2, master_mmap_dir=work / "masters")
    with np.testing.assert_raises(ValueError):
        FJPT(copy.deepcopy(initial), cfg, 2, master_mmap_dir=work / "masters")
    assert memory.weights.master_buffer is mapped.weights.master_buffer is None
    assert all(m.mapping is not None and m.master.device.type == "cpu" for m in mapped.weights.matrices)
    assert {p.name: p.stat().st_size for p in (work / "masters").glob("*.f32")} == {
        f"matrix-{i:04d}.f32": 4 * m.master.numel() for i, m in enumerate(mapped.weights.matrices)
    }
    assert_same(memory.state(signature), mapped.state(signature))
    installed = 0
    for step in range(1, 8):
        propose, verify = examples(step), examples(step + 100)
        record = memory.update(propose, verify)
        installed += record["move"] > 0
        assert record == mapped.update(propose, verify)
        assert_same(memory.state(signature), mapped.state(signature))
        assert_same(memory.model.state_dict(), mapped.model.state_dict())
        if step == 4:
            memory_path = work / "heap" / "checkpoint_latest.pt"
            mmap_path = work / "disk" / "checkpoint_latest.pt"
            assert runner.save_checkpoint(memory_path, memory, signature) == runner.save_checkpoint(mmap_path, mapped, signature)
            checkpoint_sha = digest(memory_path)
            assert checkpoint_sha == digest(mmap_path), "CPU checkpoint ZIP differs byte-for-byte"

            def interrupt_write(_state, temporary):
                temporary.write_bytes(b"incomplete checkpoint")
                raise OSError("simulated write failure")

            with patch("storage.torch.save", side_effect=interrupt_write), np.testing.assert_raises(OSError):
                runner.save_checkpoint(memory_path, memory, signature)
            assert digest(memory_path) == checkpoint_sha
            mapped = FJPT(copy.deepcopy(initial), cfg, 2, master_mmap_dir=work / "restored")
            runner.restore_checkpoint(memory_path, mapped, signature)
            memory = FJPT(copy.deepcopy(initial), cfg, 2)
            runner.restore_checkpoint(mmap_path, memory, signature)
            bad = dict(cfg, cooldown_start_step=3)
            with np.testing.assert_raises(ValueError):
                wrong = FJPT(copy.deepcopy(initial), bad, 2)
                state = torch.load(memory_path, mmap=True, weights_only=True)
                wrong.restore(state, signature)
    assert installed, "Fixture never exercised install()"
    print(f"[CPU] {config.model_type} mmap and device master bits, checkpoint bytes and cross-restore PASS", flush=True)


def build_fixture_banks(directory, tok):
    directory.mkdir(parents=True)
    (directory / "banks").mkdir()
    tok.save_pretrained(directory)
    spec = json.loads(FINAL_MANIFEST.read_text())
    yes, no = (tok.encode(s, add_special_tokens=False) for s in (" yes", " no"))
    for index, source in enumerate(spec["sources"]):
        name = source["name"]
        with (directory / source["path"]).open("w", encoding="utf-8") as f:
            for row in range(33):
                prompt = [0] + tok.encode(f"Bank {index} row {row}?", add_special_tokens=False)
                reply = (no if row % 3 == 0 else yes) if name == "boolq" else tok.encode(
                    f" small fish {row}.", add_special_tokens=False)
                if index == 0 and row == 0:
                    prompt = [0] + tok.encode(" raw text", add_special_tokens=False)
                    reply = tok.encode(" fish", add_special_tokens=False) * 130
                if name == "wiki" and row == 0:
                    prompt, reply = [0], tok.encode("A raw unprompted document.", add_special_tokens=False)
                assert len(prompt + reply) <= 384
                f.write(json.dumps(dict(id=row, sequences=[[prompt + reply, len(prompt)]])) + "\n")
    return spec


def check_stream(work, tok, source_manifest):
    omni = work / "omni"
    spec = build_fixture_banks(omni, tok)
    if source_manifest is not None:
        reference = json.loads(source_manifest.read_text())
        fields = ("name", "take", "from_step", "format")
        assert [[e[f] for f in fields] for e in spec["sources"]] == [[e[f] for f in fields] for e in reference["sources"]]
        assert spec["seed"] == reference["seed"] and spec["holdout_per_source"] == reference["holdout_per_source"]
    native = load_final_stream(omni, omni, tok, work / "native.json")
    assert native["pretokenized"]
    assert load_final_stream(omni, omni, tok, work / "native.json") == native
    first = json.loads((omni / spec["sources"][0]["path"]).read_text().splitlines()[0])["sequences"][0]
    assert any((e["example"]["ids"], e["example"]["cut"]) == tuple(first) for e in native["train"] + native["holdout"])
    assert any(row["name"] == "wiki" and row["example"]["cut"] == 1 for row in native["train"] + native["holdout"])

    target = work / "target"
    other = tokenizer(bos=False, single_labels=False)
    other.save_pretrained(target)
    cross = load_final_stream(omni, target, other, work / "retokenized.json")
    assert not cross["pretokenized"]
    no_json = load_final_stream(omni, work / "no-tokenizer-json", other, work / "backend.json")
    assert not no_json["pretokenized"] and no_json["train"] == cross["train"]
    assert all(row["example"]["ids"][0] != 0 for row in cross["train"] + cross["holdout"])
    with np.testing.assert_raises(ValueError):
        load_final_stream(omni, target, other, work / "native.json")
    for stream in (native, cross):
        feeder = Stream(stream, 12, bank_balanced=True)
        audit = final_stream_audit(stream, feeder, 3000)
        assert len(audit["banks"]) == 29 and audit["pairs"] == 36000
        assert sorted(bank["pairs"] for bank in audit["banks"].values()) == [1241] * 18 + [1242] * 11
        assert audit["boolq"]["train"]["yes"] == audit["boolq"]["train"]["no"] == 5
        assert audit["boolq"]["holdout"] == {"yes": 6, "no": 6}
        assert abs(audit["boolq"]["propose"]["yes"] - audit["boolq"]["propose"]["no"]) <= 1
        for step in (1, 29, 30, 1009, 3000, 10**9, 3):
            assert feeder.paired_at(step) == Stream(stream, 12, bank_balanced=True).paired_at(step)

    # Force multiple visits per bank, pair-epoch seams, an activation boundary and duplicate IDs.
    rows = [dict(name=name, from_step=start, example={"id": f"{name}-{i}"})
            for name, start in (("a", 1), ("b", 12)) for i in range(13)]
    rows.append(dict(name="b", from_step=12, example=rows[0]["example"]))
    seam = Stream({"seed": 7, "train": rows}, 4, bank_balanced=True)
    for step in range(1, 41):
        p, v = seam.paired_at(step)
        assert len({e["example"]["id"] for e in p + v}) == 8
        assert [e["name"] for e in p] == [e["name"] for e in v]
    assert seam.paired_at(10**9) == Stream({"seed": 7, "train": rows}, 4, bank_balanced=True).paired_at(10**9)
    print("[CPU] 29 banks, native/cross-tokenizer boundaries, BoolQ and stateless quotas PASS", flush=True)
    return omni


def load_reference(reference_dir, expected):
    for name in ("eval_3way_benchmarks.py", "eval_v10_1b_colab.py"):
        assert digest(reference_dir / name) == expected["sources"][name]
    sys.path.insert(0, str(reference_dir))
    try:
        spec = importlib.util.spec_from_file_location("eval_3way_benchmarks", reference_dir / "eval_3way_benchmarks.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(reference_dir))


def oracle_scores(reference, model, tok, data, dump):
    # The archived scorer expects a .model decoder even for GPT-2's .transformer.
    adapter = SimpleNamespace(model=model.base_model, lm_head=model.get_output_embeddings(), generate=model.generate)
    result = {}
    for name in BENCHMARK_KEYS:
        if name == "gsm8k":
            result[name] = reference.eval_gsm8k_4shot(adapter, tok, data[name], CPU, batch_size=16, dump_path=dump)
        elif name == "wikitext103":
            result[name] = reference.score_sliding_ppl(adapter, tok, data[name], CPU, window=1024, stride=512, batch_size=4)
        else:
            score = reference.eval_mc_continuations if name in MC_NORMALIZED else getattr(reference, f"eval_{name}")
            result[name] = score(adapter, tok, data[name], CPU, max_tokens=4096)
    return result


def check_scorers(work, name, model, tok, reference):
    data = benchmark_fixture()
    dump = work / "new" / "gsm.jsonl"
    projection_sizes = []

    def trace(_head, inputs):
        hidden = inputs[0]
        projection_sizes.append(hidden.numel() // hidden.shape[-1])

    with model.get_output_embeddings().register_forward_pre_hook(trace):
        actual = evaluate_all(model, tok, data, CPU, dump_path=dump, logit_chunk=31)
    assert actual.keys() == data.keys() and max(projection_sizes) <= 31
    assert actual["wikitext103"]["tokens"] == len(tok.encode(data["wikitext103"])) - 1
    assert dump.is_file() and len(dump.read_text().splitlines()) == 2
    if reference is not None:
        expected = oracle_scores(reference, model, tok, data, work / "ref" / dump.name)
        for key in BENCHMARK_KEYS:
            assert actual[key] == expected[key], (name, key, actual[key], expected[key])
        assert (work / "ref" / dump.name).read_bytes() == dump.read_bytes()
        cases = ("#### 1,000.\n\nnext", "The answer is -0.75\nQuestion: next", "no value")
        for text in cases:
            assert scoring.gsm8k_extraction(text) == reference.gsm8k_extraction(text)
    print(f"[CPU] {name} all 11 scorers{' equal to archived outputs' if reference else ''} PASS", flush=True)


def check_projection_and_retry():
    tok = tokenizer()
    config = LlamaConfig(vocab_size=250624, hidden_size=8, intermediate_size=12, num_hidden_layers=1,
                         num_attention_heads=1, num_key_value_heads=1, pad_token_id=2)
    model = AutoModelForCausalLM.from_config(config, dtype=BF16).eval()
    inspections = []
    with model.get_output_embeddings().register_forward_pre_hook(lambda _m, x: inspections.append(x[0].shape)):
        scores, counts, _ = scoring.score_continuations(model, tok, [("A fish", " fish" * 380)], CPU)
    assert sum(shape[0] for shape in inspections) == counts[0] > 256
    assert max(shape[0] for shape in inspections) == 256 and np.isfinite(scores[0])

    attempted = []

    def simulate(items):
        attempted.append(len(items))
        if len(items) > 2:
            raise torch.OutOfMemoryError("synthetic CUDA OOM")
        return list(items)

    fake_cuda = SimpleNamespace(type="cuda")
    with patch.object(scoring, "release_memory") as release:
        retry = scoring._Backoff(fake_cuda, 8, "test batch or head chunk")
        results = list(retry.run(list(range(9)), simulate))
    assert attempted == [8, 4, 2, 2, 2, 2, 1] and sum(results, []) == list(range(9))
    assert release.call_count == 2
    with np.testing.assert_raises(torch.OutOfMemoryError):
        list(scoring._Backoff(CPU, 3, "CPU").run(list(range(3)), simulate))
    with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": ""}), patch("runtime.gpu_users") as users:
        with np.testing.assert_raises(RuntimeError), device_context("cuda"):
            raise AssertionError("Hidden CUDA device was activated")
        users.assert_not_called()
    print("[CPU] 250,624-token vocabulary head bound and OOM retry control flow PASS", flush=True)


def check_host_loading(work, tok, k2_source):
    text = model_configs(len(tok))["qwen"]
    text.tie_word_embeddings = True
    vision = dict(depth=1, hidden_size=16, intermediate_size=24, num_heads=2, out_hidden_size=text.hidden_size,
                  spatial_merge_size=2, num_position_embeddings=16)
    config = Qwen3_5Config(text_config=text.to_dict(), vision_config=vision, tie_word_embeddings=True)
    full = Qwen3_5ForConditionalGeneration(config).eval().bfloat16()
    target = work / "qwen-vlm"
    full.save_pretrained(target)
    full = AutoModelForImageTextToText.from_pretrained(target, dtype=BF16, attn_implementation="sdpa").eval()
    text_model = load_final_model(target, CPU)
    assert text_model.get_output_embeddings().weight is text_model.get_input_embeddings().weight
    ids = torch.tensor([[0, 5, 6, 7]])
    torch.testing.assert_close(text_model(ids, use_cache=False).logits, full(ids, use_cache=False).logits,
                               rtol=0, atol=0)
    for name, parameter in text_model.model.state_dict().items():
        assert_same(parameter, full.model.language_model.state_dict()[name])
    print("[CPU] Native Qwen3.5 multimodal checkpoint to text CausalLM weight mapping PASS", flush=True)
    if k2_source is None:
        return None

    target = work / "k2-horizon"
    target.mkdir(parents=True)
    for name in ("configuration_k2_horizon.py", "modeling_k2_horizon.py"):
        (target / name).write_bytes((k2_source / name).read_bytes())
    raw = json.loads((k2_source / "config.json").read_text())
    raw.update(router_scaling_factor=1)
    config = k2_config(target, raw)
    assert isinstance(config.router_scaling_factor, float)
    with torch.device("meta"):
        shape_model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    assert sum(p.numel() for p in shape_model.parameters()) == 5058255360
    head = shape_model.get_output_embeddings()
    assert sum(m.weight.numel() for m in shape_model.modules()
               if isinstance(m, torch.nn.Linear) and m is not head) == 3774873600
    with (target / "config.json").open("w") as stream:
        json.dump(dict(raw, vocab_size=len(tok), hidden_size=24, intermediate_size=32, num_hidden_layers=2,
                       num_attention_heads=3, num_key_value_heads=1, head_dim=8, rope_head_dim=8,
                       mlp_only_layers=[0, 1], max_position_embeddings=1536), stream)
    tiny_raw = json.loads((target / "config.json").read_text())
    model = AutoModelForCausalLM.from_config(k2_config(target, tiny_raw), trust_remote_code=True, dtype=BF16)
    model.save_pretrained(target)
    # Exercise the exact official serialized integer field on the normal loading path.
    (target / "config.json").write_text(json.dumps(tiny_raw))
    return load_final_model(target, CPU)


def check_runner(work, tok, omni):
    base = work / "tiny-llama"
    model = AutoModelForCausalLM.from_config(model_configs(len(tok))["llama"], dtype=BF16).eval()
    model.save_pretrained(base)
    tok.save_pretrained(base)
    assert final_tokenizer(base).model_input_names == ["input_ids", "attention_mask"]
    save, ckpt = work / "run", work / "ckpt"
    args = ["--model", str(base), "--omni-dir", str(omni), "--save-dir", str(save),
            "--ckpt-dir", str(ckpt), "--steps", "3", "--eval-every", "2",
            "--device", "cpu", "--offline", "--skip-step0-eval", "--export-hf"]
    latest = ckpt / "checkpoint_latest.pt"
    data = benchmark_fixture()

    def interrupt(*_args, **_kwargs):
        saved = torch.load(latest, map_location="cpu", weights_only=True, mmap=True)
        assert saved["step"] == 2 and saved["next_stream_step"] == 3
        raise InterruptedError("simulated evaluation interruption")

    with patch.object(runner, "load_hf_benchmarks", return_value=data), patch.object(runner, "require_canonical_data"):
        with patch.object(runner, "evaluate_all", side_effect=interrupt):
            with np.testing.assert_raises(InterruptedError):
                runner.main(args)
        assert not (save / "EVAL_V15_000002.json").exists()
        runner.main([*args, "--auto-resume"])
        with patch.object(runner, "evaluate_all", side_effect=AssertionError("completed evaluation was replayed")):
            runner.main([*args, "--auto-resume"])
    records = [json.loads(line) for line in (save / "metrics.jsonl").read_text().splitlines()]
    assert [e["step"] for e in records if e["event"] == "step"] == [1, 2, 3]
    assert [e["step"] for e in records if e["event"] == "full_eval"] == [2, 3]
    assert len([e for e in records if e["event"] == "full_eval_cached"]) == 1
    state = torch.load(latest, map_location="cpu", weights_only=True, mmap=True)
    assert state["step"] == 3 and state["cooldown"] == dict(start=2, target=3, min_ratio=0.25)
    assert (save / "STREAM_AUDIT.json").is_file()
    exported = load_final_model(save / "hf-export", CPU)
    assert all(torch.equal(p, state["model"][key].to(p.dtype)) for key, p in exported.state_dict().items())
    print("[CPU] Unified runner checkpoint-before-eval, resume, eval cache and BF16 export PASS", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, help="Verified archive oracle used only by this test")
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--k2-source-dir", type=Path, help="Local official K2 custom config and Python sources")
    parser.add_argument("--hf-cache-dir", type=Path)
    parser.add_argument("--skip-hf-data", action="store_true", help="Skip offline Hub data check if cache is absent")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(17)
    archived_contract = json.loads(REFERENCE.read_text())["contract"]
    if not args.skip_hf_data:
        contract = evaluation_contract(load_hf_benchmarks(cache_dir=args.hf_cache_dir, local_files_only=True))
        require_canonical_data(contract)
        assert all(contract[k] == archived_contract[k] for k in archived_contract.keys() - {"versions", "sources"})
        print(f"[CPU] Full canonical V15 counts and data SHA-256 {contract['data_sha256']} PASS", flush=True)
    reference = load_reference(args.reference_dir, archived_contract) if args.reference_dir else None
    check_cooldown()
    print("[CPU] Cosine trust-region endpoints, bounds, validation and legacy default PASS", flush=True)
    tok = tokenizer()
    split = tokenizer(single_labels=False)
    assert len(tok.encode(" yes", add_special_tokens=False)) == 1 < len(split.encode(" yes", add_special_tokens=False))
    with tempfile.TemporaryDirectory(prefix="fjpt-v5-final-cpu-") as directory:
        work = Path(directory)
        omni = check_stream(work, tok, args.source_manifest)
        for name, config in model_configs(len(tok)).items():
            check_mmap(work / name, config)
            scoring_tok = split if name == "gpt2" else tok
            model = AutoModelForCausalLM.from_config(config, dtype=BF16).eval()
            check_scorers(work / name, name, model, scoring_tok, reference)
        k2 = check_host_loading(work, tok, args.k2_source_dir)
        if k2 is not None:
            check_scorers(work / "k2", "K2 custom code", k2, tok, reference)
            cfg = json.loads((ROOT / "config.json").read_text())
            cfg.update(batch=4, fb_dim=4, filter_dim=4, wave_batch=1)
            fjpt = FJPT(k2, cfg, 2, master_mmap_dir=work / "k2" / "masters")
            assert fjpt.update(examples(11, 4), examples(22, 4))["step"] == 1
            print("[CPU] K2 exact-source meta geometry, integer config fix, BF16 scoring and update PASS", flush=True)
        check_projection_and_retry()
        check_runner(work, tok, omni)
    print("FJPT CPU verification PASS")


if __name__ == "__main__":
    main()
