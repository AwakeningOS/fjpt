# Corpus Provenance, Bank Checksums, and 13-Gram Decontamination Audit

This document provides the complete provenance, cryptographic SHA-256 digests, normalization rules, and benchmark decontamination audit for the 29-bank post-training corpus specified by [`src/fjpt/corpus_stream.json`](../src/fjpt/corpus_stream.json) and machine-readably summarized in [`results/main_experiments/CORPUS_PROVENANCE.json`](../results/main_experiments/CORPUS_PROVENANCE.json).

## 1. Two Distinct Disjointness Guarantees

To prevent confusion between evaluation integrity and within-step estimator variance control, FJPT enforces two separate mechanisms:

1. **Offline Benchmark Decontamination (External Evaluation Integrity)**: Before constructing the training banks, every candidate training example is screened against **33 protected evaluation and validation splits** (`141,627` reference records; `875,129` normalized exact-match hashes and `7,144,847` 13-word n-gram hashes) covering all 11 evaluation benchmarks in the unified 11-benchmark evaluation suite (`src/fjpt/eval_suite`) plus auxiliary validation/canary suites. Any candidate matching on decoded prefix, suffix, full text, passage, question, hypothesis, or solution is rejected (`exact_hits_remaining = 0`, `ngram13_hits_remaining = 0` across all `305,351` audited candidate rows).
2. **Online Source-Matched Propose–Verify Split (Within-Step Overfitting Control)**: During optimization, each step draws 12 *propose* examples and 12 *verify* examples with disjoint example IDs from matched banks (`src/fjpt/stream.py`). This split prevents candidate directions constructed from token errors on the propose batch from overfitting batch-specific noise when finite-difference step sizes are judged on the verify batch; it is an optimization regularizer, distinct from offline benchmark decontamination.

## 2. Normalization and 13-Gram Screening Specification

- **Text Normalization**: `Unicode NFKC, casefold, Unicode alphanumeric words with underscores excluded (r"[^\W_]+"), single-space joins`
- **Exact-Match Hash**: `xxHash3 128-bit` (`xxhash.xxh3_128_intdigest`) over `875,129` normalized reference strings
- **N-Gram Contamination Filter**: `13`-word sliding window hashed with `xxHash3 64-bit` (`xxhash.xxh3_64_intdigest`) over `7,144,847` reference n-grams
- **Audited Candidate Fields**: Every saved candidate's decoded prefix, suffix and full text, plus task-specific passage, hypothesis, question, solution, choices of $\ge 4$ normalized words, and composite joined fields (`scripts/decontaminate_13gram.py`).
- **Two-Stage Row Accounting Across All `409,457` Active Bank Rows (`93,273` Loaded Train Rows)**:
  1. **Stage-1 Curated Base Banks (`27` active banks = `300,448` rows)**: Screened at intake and final readback against all 33 reference suites; **`0` exact hits** and **`0` 13-gram hits** across all `300,448` rows.
  2. **Stage-2 Contrastive Expansion Audit (`305,351` audited rows; `2` active banks = `109,009` final rows)**: Screened `math_contrast` (`100,000` rows) and initial `gsm_contrast` (`5,351` rows), alongside two auxiliary banks not used in FJPT (`boolq_verify` `100,000` and `cloze` `100,000`, totaling `305,351` rows; **`0` exact hits** and **`0` 13-gram hits**). `gsm_contrast` was subsequently expanded to `9,009` rows by appending `3,658` prompts drawn from the Stage-1-decontaminated `orca` bank with model-generated negative continuations (`300,448 + 9,009 + 100,000 = 409,457` total rows across the 29 active bank files).
  3. **Stage-3 Stream Loading (`93,273` train + `348` holdout rows on 1B/3.7B; `92,818` + `348` on 4B)**: At training startup (`src/fjpt/stream.py`), `Stream` extracts strictly the gold sequence (`sequences[gold]`, ignoring contrastive negative slots), enforces `len(ids) <= 384`, reserves `12` holdout rows per bank (`348` total), and applies per-bank `take` caps (`900`–`4,000`), ensuring all loaded training examples derive from decontaminated prompts and gold targets.

## 3. All 29 Active Post-Training Banks (`corpus_stream.json`)

| # | Bank | Task Type | Upstream Dataset & Split | Pinned Revision / Input SHA | Bank `.jsonl` SHA-256 (prefix) | Bank Rows | `take` Cap | Pairs (3k steps) | Share |
| ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | `gsm` | `cot_sft` | `openai/gsm8k` | `740312add88f` | `9621464439e99e97…` | 5,351 | 4,000 | 1,241 | 3.45% |
| 2 | `gsm_contrast` | `cot_contrast` | `openai/gsm8k (train split contrastive CoT)` | `740312add88f` | `a0d59f5bfd96eab6…` | 9,009 | 4,000 | 1,241 | 3.45% |
| 3 | `math` | `cot_sft` | `nvidia/OpenMathInstruct-2` | `469216e3f46f` | `20f62358d9e2b93c…` | 13,498 | 4,000 | 1,241 | 3.45% |
| 4 | `math_contrast` | `cot_contrast` | `nvidia/OpenMathInstruct-2 + AI-MO/NuminaMath-CoT + microsoft/orca-math-word-problems-200k` | `469216e3 / 9d8d210c / 29255d17` | `41564e11eb1a77eb…` | 100,000 | 4,000 | 1,241 | 3.45% |
| 5 | `stem_nemotron_cot` | `cot_sft` | `nvidia/Llama-Nemotron-Post-Training-Dataset (science CoT)` | `curated_v2_20261127` | `bd369983065f62f2…` | 8,892 | 4,000 | 1,242 | 3.45% |
| 6 | `orca` | `cot_sft` | `microsoft/orca-math-word-problems-200k` | `29255d1770cc` | `46b0d528d0e19fc8…` | 21,746 | 4,000 | 1,242 | 3.45% |
| 7 | `logic_procedural` | `cot_sft` | `procedural_logic_curated_v2` | `curated_v2_20261127` | `08f67746ea40d5d0…` | 4,451 | 4,000 | 1,242 | 3.45% |
| 8 | `mmlu` | `mc_letter` | `cais/mmlu (auxiliary_train)` | `c30699e8356d` | `09a1efc726536a69…` | 26,342 | 4,000 | 1,241 | 3.45% |
| 9 | `arc` | `mc_cont` | `allenai/ai2_arc (ARC-Easy + ARC-Challenge train)` | `210d026faf99` | `07c28d06cb49d27c…` | 2,006 | 2,000 | 1,242 | 3.45% |
| 10 | `obqa` | `mc_cont` | `allenai/openbookqa (train)` | `388097ea7776` | `902ab85f7ff506ba…` | 1,102 | 1,100 | 1,241 | 3.45% |
| 11 | `qasc` | `mc_cont` | `allenai/qasc (train)` | `a34ba204eb9a` | `cbf895dce2f63f62…` | 909 | 900 | 1,241 | 3.45% |
| 12 | `sciq` | `mc_letter` | `allenai/sciq (train)` | `2c94ad3e1aaf` | `ac3ca87bc57de1ae…` | 5,100 | 3,500 | 1,241 | 3.45% |
| 13 | `stem_medmcqa` | `mc_letter` | `openlifescienceai/medmcqa (train)` | `curated_v2_20261127` | `3411a05e0b372d54…` | 1,695 | 1,700 | 1,241 | 3.45% |
| 14 | `hella` | `mc_cont` | `Rowan/hellaswag (train)` | `dae5e6924986` | `257a9a88ca80617c…` | 6,748 | 4,000 | 1,242 | 3.45% |
| 15 | `wino` | `mc_cont` | `allenai/winogrande (winogrande_xl train)` | `01e74176c635` | `ca0d675534b0eaf8…` | 2,819 | 2,800 | 1,242 | 3.45% |
| 16 | `boolq` | `binary` | `google/boolq (train)` | `35b264d03638` | `83a94974aeba1e70…` | 2,854 | 2,800 | 1,242 | 3.45% |
| 17 | `race` | `mc_letter` | `ehovy/race (all train)` | `2fec9fd81f1d` | `cd778c21d7ded8c0…` | 12,868 | 4,000 | 1,241 | 3.45% |
| 18 | `code_opencode` | `cot_sft` | `nvidia/OpenCodeReasoning (split_0 train)` | `20a1ca19c0d0` | `2b7dc94592bedc23…` | 48,270 | 4,000 | 1,241 | 3.45% |
| 19 | `tools_apigen_json` | `cot_sft` | `argilla/apigen-function-calling (train)` | `170a8a7e0832` | `66fa6105a0c91e81…` | 8,172 | 3,000 | 1,241 | 3.45% |
| 20 | `tools_glaive` | `cot_sft` | `glaiveai/glaive-function-calling-v2 (train)` | `curated_v2_20261127` | `984683b5e0abf7ff…` | 16,823 | 3,000 | 1,241 | 3.45% |
| 21 | `wiki` | `lm_anchor` | `wikimedia/wikipedia (20231101.en)` | `b04c8d1ceb2f` | `556d8d7fda1ace88…` | 55,211 | 4,000 | 1,242 | 3.45% |
| 22 | `route_english` | `lm_anchor` | `HuggingFaceFW/fineweb-edu (sample-10BT)` | `87f09149ef47` | `f5f35f4e0c0f72e2…` | 3,995 | 3,500 | 1,241 | 3.45% |
| 23 | `rewrite` | `chat_sft` | `HuggingFaceTB/smoltalk (smol-rewrite)` | `5feaf2fd3ffc` | `0df9b859822b2912…` | 11,597 | 3,500 | 1,242 | 3.45% |
| 24 | `summarize` | `chat_sft` | `HuggingFaceTB/smoltalk (smol-summarize)` | `5feaf2fd3ffc` | `d3407039eb300d3f…` | 7,975 | 3,500 | 1,242 | 3.45% |
| 25 | `magpie` | `chat_sft` | `HuggingFaceTB/smoltalk (smol-magpie-ultra)` | `5feaf2fd3ffc` | `a2f6a9e15a440fd7…` | 7,695 | 4,000 | 1,241 | 3.45% |
| 26 | `tuluif` | `chat_sft` | `allenai/tulu-3-sft-personas-instruction-following` | `fe0c7d350c9b` | `15ad762eb6fa76fd…` | 6,100 | 3,500 | 1,242 | 3.45% |
| 27 | `ultrachat` | `chat_sft` | `HuggingFaceH4/ultrachat_200k (train_sft)` | `8049631c405a` | `9c878a275a9cbdfa…` | 7,973 | 4,000 | 1,241 | 3.45% |
| 28 | `oasst` | `chat_sft` | `OpenAssistant/oasst1 (train)` | `fdf72ae0827c` | `972487bda0337d6e…` | 1,034 | 900 | 1,241 | 3.45% |
| 29 | `constraints` | `chat_sft` | `HuggingFaceTB/smoltalk (smol-constraints)` | `5feaf2fd3ffc` | `d6faf3dc4ee6f3d2…` | 9,222 | 3,500 | 1,241 | 3.45% |

*Full 64-character SHA-256 digests for every bank and protected benchmark split are recorded in [`results/main_experiments/CORPUS_PROVENANCE.json`](../results/main_experiments/CORPUS_PROVENANCE.json).*

## 4. Protected Benchmark Suites Screened During Decontamination (33 Splits)

| Protected Suite | Reference Rows | Primary File SHA-256 (prefix) |
| --- | ---: | --- |
| `ARC-Challenge_test` | 1,172 | `62f03257e737aed2…` |
| `ARC-Challenge_validation` | 299 | `395a5c88d1580d69…` |
| `ARC-Easy_test` | 2,376 | `4160597d618ae851…` |
| `ARC-Easy_validation` | 570 | `ed890ff1e4cef7a7…` |
| `BLiMP_fixed` | 670 | `d9dd45624db1dccd…` |
| `BLiMP_full` | 67,000 | `01d9c6a6b0df268d… (+more)` |
| `BoolQ_val` | 3,270 | `dbad2984e58eaa21…` |
| `CosmosQA_test` | 6,963 | `70005196dc2588b9…` |
| `CosmosQA_validation` | 2,985 | `a6a94fc1463ca82b…` |
| `EWoK_canaries` | 56 | `545bc1affc1df462…` |
| `EWoK_official_results_items` | 4,397 | `545bc1affc1df462…` |
| `EWoK_protected` | 4,555 | `545bc1affc1df462…` |
| `GSM8K_test` | 1,319 | `752adc99f2313227…` |
| `HellaSwag_val` | 10,042 | `0aa3b88843990f3f…` |
| `IFEval` | 541 | `6a85310ca8ce15ef…` |
| `LAMBADA_OpenAI_test` | 5,153 | `4aa8d02cd17c7191…` |
| `MMLU_dev` | 285 | `2b19bde1ed8ca6b4…` |
| `MMLU_test` | 14,042 | `74a41822ce7d3def…` |
| `MMLU_validation` | 1,531 | `66cdf0b090ccb657…` |
| `MT-Bench` | 80 | `119565adbab82227…` |
| `OpenBookQA_test` | 500 | `bbaca15e985ba386…` |
| `RouteC_grammar_held` | 116 | `2a241706e86d9dd2…` |
| `RouteC_grammar_monitor` | 110 | `8b07a817e8e44290…` |
| `RouteC_held` | 1,340 | `7a0f3d8ae6460fb7…` |
| `RouteC_monitor` | 1,348 | `9542ee6ff6812b82…` |
| `RouteC_natural_held` | 48 | `ae903aedd7992f41…` |
| `RouteC_natural_monitor` | 48 | `fe56920b3816760e…` |
| `SciFact_retrieval_abstracts` | 5,183 | `b8d6c89624cb2ed7…` |
| `SciFact_test` | 300 | `558930d75215c73f…` |
| `SciFact_validation` | 300 | `86f0435d08fdb65d…` |
| `WikiText103_val_joined` | 1 | `204929b7ff9d6184…` |
| `WikiText103_val_lines` | 3,760 | `204929b7ff9d6184…` |
| `WinoGrande_val` | 1,267 | `f9d914d1818c0aba…` |

## 5. Software Environment Record

- **3-Model FJPT Full & Reference Runs (Colab NVIDIA A100-SXM4-80GB / NVIDIA L4)**: Python `3.12`, PyTorch `2.14.1+cu130`, Transformers `5.22.1`, NumPy `2.4.6` (exact per-run contracts saved in `results/main_experiments/{minicpm5_1b,k2_37b,qwen35_4b}/RUN_CONTRACT.json` and `STREAM_AUDIT.json`; locked version list in [`requirements-lock.txt`](../requirements-lock.txt)).
- **Deterministic Execution Settings**: `torch.use_deterministic_algorithms(True)`, `torch.set_float32_matmul_precision('highest')`, `seed = 20261129`, stream seed `20261130`.
