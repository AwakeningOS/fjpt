# Reproducibility, Execution Contracts, and Public Code Mapping

This document clarifies the relationship between the execution contracts (`RUN_CONTRACT.json`, `STREAM_AUDIT.json`) recorded during GPU experiments and the public repository layout, as well as the scope and limits of standalone third-party reproduction.

---

## 1. Evaluation Harness Cryptographic Identity (`100%` Match)

All 28 canonical `EVAL_V15_*.json` / `EVAL_V15_REF.json` files across `results/main_experiments/` and `results/diagnostics_and_ablations/` were produced by the exact evaluation suite shipped in `src/fjpt/eval_suite/`:

| File | SHA-256 |
| :--- | :--- |
| `src/fjpt/eval_suite/__init__.py` | `9f6652a16046fcb3f0479073bb40f408cb53f94474de7b3a1f1f41a75d9644f9` |
| `src/fjpt/eval_suite/benchmark_data.py` | `27b640a04c5d5ee35f91b0aa8bc9d856c4616038b34f96d965fdf4e0368c34b9` |
| `src/fjpt/eval_suite/scoring.py` | `322c72826b6819075685d518d9d47f27787ac6c8edd3a9f7f80a8d3f6e5b669a` |
| `src/fjpt/eval_suite/blimp_fixed_670.jsonl` | `d9dd45624db1dccde019ca3845a1d4a9aee2b4dd123ce71823e371867d43b567` |

Run `python3 scripts/verify_reproducibility_contract.py` (standard library only) and `python3 scripts/summarize_results.py` to verify all evaluation file digests, item counts, macro-averages, and all 28 GSM8K generation dump SHA-256 digests.

---

## 2. Public Module Naming vs. Recorded `RUN_CONTRACT.json` Digests

During packaging for public release, internal prototype module and class identifiers were renamed to standard machine-learning terminology without altering any mathematical operations, RNG consumption order, tensor shapes, or control flow:

| Filename in `RUN_CONTRACT.json` | Public Path in Repository | Reason for SHA-256 Difference |
| :--- | :--- | :--- |
| `rank_cuda.py` | `src/fjpt/rank_cuda.py` | **Byte-identical** (`154e02afd0...`) |
| `filter.py` | `src/fjpt/proposal_filter.py` | Renamed module & class (`SubspaceProposalFilter`) |
| `forage.py` | `src/fjpt/trust_region.py` | Renamed module, class (`FJPT`), and sibling imports |
| `metabolism.py` | `src/fjpt/hooks.py` | **Byte-identical** (`55c0953aaf...`, file renamed only) |
| `wave.py` | `src/fjpt/jacobian.py` | Renamed module and sibling imports |
| `runtime.py` | `src/fjpt/runtime.py` | Updated sibling import (`from hooks import ...`) |
| `storage.py` | `src/fjpt/storage.py` | Updated diagnostic string messages to `FJPT` |
| `stream.py` | `src/fjpt/stream.py` | Updated default stream filename to `corpus_stream.json` |
| `run_fjpt.py` | `scripts/run_fjpt.py` | Updated module imports and added `--probe-batch` flag alias |

Historical `RUN_CONTRACT.json` digests are preserved unmodified as immutable experimental records rather than overwritten retroactively. Functional behavior, checkpoint bit-identity on resume, `mmap` master parity, and diagnostic/ablation execution are verified end-to-end by the CPU test suites (`src/fjpt/checks/verify.py`, `src/fjpt/checks/verify_final.py`, `scripts/verify_diagnostics_cpu.py`). Compatible minimum package ranges are listed in [`requirements.txt`](../requirements.txt), while exact execution-time package versions (`torch==2.14.1`, `transformers==5.22.1` / `5.23.0`, `numpy==2.4.6`, `datasets==3.6.0`, `xxhash==4.0.1`) are recorded in [`requirements-lock.txt`](../requirements-lock.txt).

---

## 3. Execution Environment Comparison: Seed 1 vs. Follow-Up Ablations

`MiniCPM5-1B-Base` Seed 1 (`results/main_experiments/minicpm5_1b/`) and the follow-up diagnostic/ablation suite (`results/diagnostics_and_ablations/`) were executed in two Google Colab sessions:

| Attribute | `FJPT Full (Seed 1)` | `Seed 2` & Subtractive Ablations (`No Jacobian`, `Fixed Random DFA`, `No Annealing`) |
| :--- | :--- | :--- |
| GPU | NVIDIA A100-SXM4-80GB | NVIDIA A100-SXM4-40GB |
| PyTorch | `2.14.1+cu130` | `2.14.1+cu130` |
| Transformers | `5.22.1` | `5.23.0` |
| Stream Cache Digest (`stream_sha256`) | `213b7a3b41f12d54...` | `5dfcdbfa117d4ad4...` (identical across all 4 follow-up runs) |

Because `Stream` incorporates installed `transformers`/`tokenizers` version strings into its binary cache header digest (`src/fjpt/stream.py`), upgrading `transformers` from `5.22.1` to `5.23.0` changed `stream_sha256` even though all 29 bank counts, token-length histograms, and 50:50 BoolQ balances in `STREAM_AUDIT.json` remained identical. Supporting trajectory comparability prior to the Step 2,001 cosine annealing fork, **`FJPT Full (Seed 1)` and `Subtractive: No Annealing` match to `0.0000` (`max_abs_diff = 0.0`) across all 11 saved benchmark metrics at both Step 1,000 (`51.5960%` 7-task avg, `39.3530%` MMLU, `14.2920` WT103 PPL) and Step 2,000 (`51.8490%` 7-task avg, `41.7750%` MMLU, `14.7815` WT103 PPL)** (verified automatically by `scripts/verify_reproducibility_contract.py`; note that saved evaluation metric identity strongly supports comparability, though intermediate checkpoint weights from those runs were not retained for direct tensor comparison).

---

## 4. Corpus Availability and Decontamination Scope

* **Upstream provenance & 13-gram filter**: [`docs/DATA_PROVENANCE_AND_DECONTAMINATION.md`](DATA_PROVENANCE_AND_DECONTAMINATION.md) and [`results/main_experiments/CORPUS_PROVENANCE.json`](../results/main_experiments/CORPUS_PROVENANCE.json) record the exact Hugging Face dataset identifiers, upstream commit SHAs, row counts, and SHA-256 digests of all 29 post-training banks. [`scripts/decontaminate_13gram.py`](../scripts/decontaminate_13gram.py) provides a standalone implementation and `--self-test` of the NFKC/casefolded exact and 13-word n-gram screening logic.
* **Current reproduction boundary**: To keep the repository lightweight and respect upstream dataset redistribution terms, the pre-tokenized multi-gigabyte 29-bank corpus archive is not bundled inside this Git repository. Furthermore, exact and 13-word surface n-gram decontamination guarantees zero lexical 13-gram collisions against the 33 reference splits, but does not exclude semantically equivalent paraphrases or structurally similar math templates.
