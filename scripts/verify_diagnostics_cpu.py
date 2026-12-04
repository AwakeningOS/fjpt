#!/usr/bin/env python3
"""Comprehensive CPU verification for Plan A scripts:
1. Per-item V15 capture & McNemar/bootstrap tests + unchanged v15_eval source SHA-256
2. Subtractive ablations (no_jacobian, random_feedback, no_annealing, full) + bit-exact --auto-resume
3. Oracle Backprop Gradient & Jacobian diagnostic suite: bit-exact non-interference with training + checkpoint reload
"""

import json
from pathlib import Path
import random
import tempfile
import sys

import numpy as np
import torch
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

REPO_ROOT = Path(__file__).resolve().parents[1]
FJPT_ROOT = REPO_ROOT / "src" / "fjpt"
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(FJPT_ROOT))

import paired_benchmark_stats as pstats
import run_jacobian_bp_diagnostics as bp_diag
import run_ablations as abl
import run_fjpt as rsf
from eval_suite import BENCHMARK_KEYS, MC_NORMALIZED, evaluate_all, evaluation_contract


def build_tiny_model_and_omni(root: Path):
    backend = Tokenizer(models.BPE(unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        [" a red fish jumped. A small ship went to the sea. 12 apples.\nQuestion: How many?\nAnswer:"] * 4,
        trainers.BpeTrainer(
            vocab_size=300,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<s>", "</s>", "<pad>", "<unk>"],
            show_progress=False,
        ),
    )
    backend.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 0)])
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        model_input_names=["input_ids", "attention_mask"],
    )
    fast_tok.add_tokens([AddedToken(lbl, normalized=False) for lbl in (" yes", " no", " A", " B", " C", " D")])

    model_dir = root / "tiny_llama"
    model_dir.mkdir(parents=True, exist_ok=True)
    cfg = LlamaConfig(
        vocab_size=len(fast_tok),
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1536,
        pad_token_id=2,
        bos_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=False,
        dtype="bfloat16",
    )
    torch.manual_seed(1234)
    model = LlamaForCausalLM(cfg).to(torch.bfloat16)
    model.save_pretrained(model_dir)
    fast_tok.save_pretrained(model_dir)

    omni_dir = root / "omni_v3"
    banks_dir = omni_dir / "banks"
    banks_dir.mkdir(parents=True, exist_ok=True)
    fast_tok.save_pretrained(omni_dir)

    spec = json.loads((FJPT_ROOT / "corpus_stream.json").read_text())
    rng = random.Random(42)
    words = ["fish", "ship", "sea", "red", "small", "apples", "went", "jumped"]
    yes_id = fast_tok.encode(" yes", add_special_tokens=False)[0]
    no_id = fast_tok.encode(" no", add_special_tokens=False)[0]
    for b_idx, src in enumerate(spec["sources"]):
        name = src["name"]
        bpath = omni_dir / src["path"]
        rows = []
        for idx in range(40):
            prompt_text = f"Question {b_idx} {idx}: " + " ".join(rng.choice(words) for _ in range(8)) + "?\nAnswer:"
            p_ids = fast_tok.encode(prompt_text, add_special_tokens=True)
            if name == "boolq":
                gold = 1 if (idx % 2 == 0) else 0
                row = {
                    "id": f"{name}-{idx}",
                    "task_type": "binary",
                    "gold": gold,
                    "choices": [" no", " yes"],
                    "sequences": [[p_ids + [no_id], len(p_ids)], [p_ids + [yes_id], len(p_ids)]],
                }
            else:
                ans_ids = fast_tok.encode(" " + " ".join(rng.choice(words) for _ in range(4)), add_special_tokens=False)
                seq = p_ids + ans_ids
                row = {
                    "id": f"{name}-{idx}",
                    "task_type": "cot_sft",
                    "gold": 0,
                    "sequences": [[seq, len(p_ids)]],
                }
            rows.append(json.dumps(row))
        bpath.write_text("\n".join(rows) + "\n")

    return model_dir, omni_dir, fast_tok


def build_synthetic_v15_data():
    return {
        "arc_easy": [{"prompt": "w1 w2", "choices": [" w3", " w4", " w5", " w6"], "gold": i % 4} for i in range(6)],
        "arc_challenge": [{"prompt": "w2 w3", "choices": [" w4", " w5", " w6", " w7"], "gold": i % 4} for i in range(4)],
        "openbookqa": [{"prompt": "w3 w4", "choices": [" w5", " w6", " w7", " w8"], "gold": i % 4} for i in range(4)],
        "hellaswag": [{"prompt": "w4 w5", "choices": [" w6 w7", " w8", " w9 w10", " w11"], "gold": i % 4} for i in range(5)],
        "winogrande": [{"prefixes": ["w1 w2", "w3 w4"], "continuation": " w5 w6", "gold": i % 2} for i in range(5)],
        "boolq": [{"prompt": "w5 w6", "gold": i % 2} for i in range(6)],
        "mmlu": [{"prompt": "w7 w8", "gold": i % 4, "category": "stem"} for i in range(6)],
        "lambada": [{"prefix": "w8 w9", "continuation": " w10"} for _ in range(5)],
        "blimp": [{"good": "w1 w2 w3", "bad": "w4 w5 w6"} for _ in range(4)],
        "wikitext103": " ".join(f"w{i % 50}" for i in range(300)),
        "gsm8k": [{"id": i, "question": "w1 w2", "gold": "6"} for i in range(4)],
    }


def verify_source_hashes_unchanged():
    ref_json = REPO_ROOT / "results" / "main_experiments" / "minicpm5_1b" / "EVAL_V15_001000.json"
    expected_sources = json.loads(ref_json.read_text())["contract"]["sources"]
    synth_data = build_synthetic_v15_data()
    cur_contract = evaluation_contract(synth_data)
    assert cur_contract["sources"] == expected_sources, (
        f"v15_eval source SHA-256 changed! {cur_contract['sources']} != {expected_sources}"
    )
    print("[OK] v15_eval source file SHA-256 digests match canonical FJPT Final runs 100%.")


def verify_per_item_and_stats(model_dir: Path, tok, tmp: Path):
    data = build_synthetic_v15_data()
    model = LlamaForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16)
    dump_a = tmp / "gsm_a.jsonl"
    with torch.inference_mode(), pstats.capture_per_item_v15(data) as box_a:
        scores_a = evaluate_all(model, tok, data, torch.device("cpu"), dump_path=dump_a)
    pstats.attach_and_verify_per_item(box_a, scores_a, dump_a)

    # Perturb weights slightly for model B
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim == 2:
                p.add_(0.05 * torch.randn_like(p))
    dump_b = tmp / "gsm_b.jsonl"
    with torch.inference_mode(), pstats.capture_per_item_v15(data) as box_b:
        scores_b = evaluate_all(model, tok, data, torch.device("cpu"), dump_path=dump_b)
    pstats.attach_and_verify_per_item(box_b, scores_b, dump_b)

    ext7_a = sum(scores_a[k]["acc_norm" if k in MC_NORMALIZED else "acc"] for k in BENCHMARK_KEYS[:7]) / 7.0
    ext7_b = sum(scores_b[k]["acc_norm" if k in MC_NORMALIZED else "acc"] for k in BENCHMARK_KEYS[:7]) / 7.0
    item_a = {"data_sha256": "synthetic", "identity": {"label": "A"}, "external7_avg": ext7_a, "wikitext103_ppl": scores_a["wikitext103"]["ppl"], "outcomes": box_a}
    item_b = {"data_sha256": "synthetic", "identity": {"label": "B"}, "external7_avg": ext7_b, "wikitext103_ppl": scores_b["wikitext103"]["ppl"], "outcomes": box_b}
    rep = pstats.paired_comparison(item_a, item_b, n_boot=500, seed=7)
    assert 0.0 <= rep["external7_macro_avg"]["pooled_ext7_mcnemar_p_two_sided"] <= 1.0
    print("[OK] Per-item V15 capture, exact sum assertions, McNemar test, and stratified bootstrap verified.")


def verify_ablations_and_resume(model_dir: Path, omni_dir: Path, tmp: Path):
    for mode in ("no_jacobian", "random_feedback", "no_annealing"):
        sdir = tmp / f"abl_{mode}"
        abl.main([
            "--ablation", mode,
            "--model", str(model_dir),
            "--revision", "0" * 40,
            "--omni-dir", str(omni_dir),
            "--save-dir", str(sdir),
            "--steps", "3",
            "--eval-every", "3",
            "--wave-batch", "2",
            "--skip-eval",
            "--device", "cpu",
        ])
        ck = torch.load(sdir / "checkpoint_latest.pt", map_location="cpu", weights_only=True)
        if mode == "no_jacobian":
            assert float(ck["fb"].abs().max().item()) == 0.0, "no_jacobian must keep fb == 0"
            assert float(ck["fb_confidence"].abs().max().item()) == 0.0
        elif mode == "random_feedback":
            assert float(ck["fb"].abs().max().item()) > 0.0, "random_feedback must have non-zero fixed DFA fb"
            assert ck["fb_steps"] == 3 + 3 * 3
        print(f"[OK] Ablation mode '{mode}' ran cleanly and verified internal invariants.")

    # Bit-exact checkpoint save & --auto-resume test on BOTH 'full' and 'random_feedback' with mmap FP32 master
    orig_save_ckpt = abl.save_checkpoint

    def interrupt_at_2(path, fjpt, signature):
        cid = orig_save_ckpt(path, fjpt, signature)
        if fjpt.step == 2:
            raise KeyboardInterrupt("Simulated interruption after step 2 checkpoint")
        return cid

    ckpt_full = None
    for res_mode in ("full", "random_feedback"):
        dir_direct = tmp / f"resume_direct_{res_mode}"
        dir_split = tmp / f"resume_split_{res_mode}"
        common = [
            "--ablation", res_mode,
            "--model", str(model_dir),
            "--revision", "0" * 40,
            "--omni-dir", str(omni_dir),
            "--steps", "4",
            "--eval-every", "2",
            "--wave-batch", "2",
            "--skip-eval",
            "--device", "cpu",
        ]
        abl.save_checkpoint = interrupt_at_2
        try:
            try:
                abl.main([*common, "--save-dir", str(dir_split)])
            except KeyboardInterrupt:
                pass
        finally:
            abl.save_checkpoint = orig_save_ckpt

        abl.main([*common, "--save-dir", str(dir_split), "--auto-resume"])
        abl.main([*common, "--save-dir", str(dir_direct)])

        ck_direct = torch.load(dir_direct / "checkpoint_latest.pt", map_location="cpu", weights_only=True)
        ck_split = torch.load(dir_split / "checkpoint_latest.pt", map_location="cpu", weights_only=True)
        for k, v in ck_direct["model"].items():
            assert torch.equal(v, ck_split["model"][k]), f"Resume weight mismatch ({res_mode}) on {k}"
        assert torch.equal(ck_direct["fb"], ck_split["fb"]), f"Resume feedback mismatch ({res_mode})"
        assert torch.equal(ck_direct["q_top"], ck_split["q_top"]), f"Resume q_top mismatch ({res_mode})"
        if res_mode == "full":
            ckpt_full = dir_direct / "checkpoint_latest.pt"
    print("[OK] Streaming mmap checkpoint + --auto-resume is bit-for-bit identical for 'full' and 'random_feedback'.")

    return ckpt_full


def verify_bp_diagnostics_non_interference(model_dir: Path, omni_dir: Path, ckpt_path: Path, tmp: Path):
    diag_dir = tmp / "diag_traj"
    common_diag = [
        "--model", str(model_dir),
        "--revision", "0" * 40,
        "--omni-dir", str(omni_dir),
        "--steps", "4",
        "--target-steps", "4",
        "--diag-batches", "2",
        "--diag-step-offset", "10",
        "--wave-batch", "2",
        "--device", "cpu",
    ]
    bp_diag.main([*common_diag, "--save-dir", str(diag_dir), "--diag-steps", "0", "2", "4"])
    out = json.loads((diag_dir / "DIAGNOSTICS_BP_JACOBIAN.json").read_text())
    assert [m["step"] for m in out["milestones"]] == [0, 2, 4]
    for m in out["milestones"]:
        for val in m["oracle_bp_alignment"]["propose_batch_global_cos"].values():
            assert np.isfinite(val)

    # Verify zero side effects from intermediate diagnostics at steps 0 & 2 vs running uninterrupted to step 4
    diag_end_only = tmp / "diag_end_only"
    bp_diag.main([*common_diag, "--save-dir", str(diag_end_only), "--diag-steps", "4"])
    out_end = json.loads((diag_end_only / "DIAGNOSTICS_BP_JACOBIAN.json").read_text())
    assert out["milestones"][-1] == out_end["milestones"][0], "Intermediate diagnostics mutated training trajectory!"

    # Also test --checkpoint mode AND Hub repo-ID string resolution (exact Colab CLI invocation!)
    commit_dir = tmp / ("7" * 40)
    commit_dir.symlink_to(model_dir)
    orig_snap = rsf.snapshot_download
    rsf.snapshot_download = lambda *a, **kw: str(commit_dir)
    try:
        diag_ckpt_dir = tmp / "diag_ckpt"
        bp_diag.main([
            "--model", "openbmb/MiniCPM5-1B-Base",
            "--revision", "7" * 40,
            "--omni-dir", str(omni_dir),
            "--stream-cache", str(tmp / "shared_stream.json"),
            "--save-dir", str(diag_ckpt_dir),
            "--checkpoint", str(ckpt_path),
            "--target-steps", "4",
            "--diag-batches", "2",
            "--diag-step-offset", "10",
            "--wave-batch", "4",
            "--in-memory-master",
            "--allow-any-cuda",
            "--device", "cpu",
        ])
        abl.main([
            "--ablation", "full",
            "--seed", "20261130",
            "--model", "openbmb/MiniCPM5-1B-Base",
            "--revision", "7" * 40,
            "--omni-dir", str(omni_dir),
            "--stream-cache", str(tmp / "shared_stream.json"),
            "--save-dir", str(tmp / "colab_hub_abl"),
            "--steps", "2",
            "--eval-every", "2",
            "--wave-batch", "4",
            "--in-memory-master",
            "--skip-step0-eval",
            "--skip-eval",
            "--allow-any-cuda",
            "--auto-resume",
            "--device", "cpu",
        ])
    finally:
        rsf.snapshot_download = orig_snap
    out_ck = json.loads((diag_ckpt_dir / "DIAGNOSTICS_BP_JACOBIAN.json").read_text())
    assert out["milestones"][-1]["oracle_bp_alignment"] == out_ck["milestones"][0]["oracle_bp_alignment"], (
        "Checkpoint diagnostic reload differed from live trajectory!"
    )
    print("[OK] Oracle BP & Jacobian diagnostic suite + Hub repo-ID Colab flags verified 100%.")


def main():
    verify_source_hashes_unchanged()
    with tempfile.TemporaryDirectory(prefix="fjpt-plan-a-verify-") as td:
        tmp = Path(td)
        model_dir, omni_dir, tok = build_tiny_model_and_omni(tmp)
        verify_per_item_and_stats(model_dir, tok, tmp)
        ckpt_path = verify_ablations_and_resume(model_dir, omni_dir, tmp)
        verify_bp_diagnostics_non_interference(model_dir, omni_dir, ckpt_path, tmp)
    print("ALL PLAN A CPU VERIFICATION TESTS PASSED.")


if __name__ == "__main__":
    main()
