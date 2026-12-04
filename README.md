# FJPT — Forward-Only Post-Training of Large Language Models via Online Jacobian Estimation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24811498.svg)](https://doi.org/10.5281/zenodo.24811498)

**Author**: Yusuke Maeda  
**Paper (alphaXiv)**: [2612.forward-only-post-training-fjpt](https://www.alphaxiv.org/abs/2612.forward-only-post-training-fjpt) · **Permanent DOI (Zenodo)**: [10.5281/zenodo.24811498](https://doi.org/10.5281/zenodo.24811498) · **Hugging Face**: [AwakeningOS/fjpt](https://huggingface.co/AwakeningOS/fjpt) · **GitHub**: [AwakeningOS/fjpt](https://github.com/AwakeningOS/fjpt)

**FJPT（Forward Jacobian Post-Training）** は、事前学習済みの因果言語モデル（Hugging Face `CausalLM`）に対して **自動微分（Forward-mode AD / JVP）も誤差逆伝播（`.backward()`）も一切使わず**、正負対称の有限差分プローブとオンライン有効ヤコビアン代理モデル（effective Jacobian surrogate）推定によって既存の線形層重みを直接更新する事後学習手法・ランタイムです。推論時の追加パラメータ（LoRA アダプタ等）を増やさず、更新後のモデルはそのまま標準の BF16 Hugging Face モデルとして書き出せます。

* [英語論文 PDF（コンパイル済み 18ページ: paper/main.pdf）](paper/main.pdf) ／ [arXiv 形式 LaTeX 原稿（paper/main.tex）](paper/main.tex)
* [日本語論文 PDF（コンパイル済み 13ページ: paper/draft_ja.pdf）](paper/draft_ja.pdf) ／ [図入り Markdown 版（paper/draft_ja.md）](paper/draft_ja.md)
* [英語論文（図入り Markdown 版: paper/paper_en.md）](paper/paper_en.md)
* [データ来歴・29バンク SHA-256・13-gram 除染監査（docs/DATA_PROVENANCE_AND_DECONTAMINATION.md）](docs/DATA_PROVENANCE_AND_DECONTAMINATION.md)
* [再現性・実行環境監査・公開コードSHA対応表（docs/REPRODUCIBILITY_AND_CODE_AUDIT.md）](docs/REPRODUCIBILITY_AND_CODE_AUDIT.md)
* [依存パッケージ一覧（通常利用: requirements.txt）](requirements.txt) ／ [実験実行時の固定バージョン記録（requirements-lock.txt）](requirements-lock.txt)
* [論文図版 PDF / PNG（paper/figures/ — Fig 1〜4）](paper/figures/)
* [3モデル統一実験の評価結果・GSM8K生成ダンプ・来歴・テレメトリ JSON（results/main_experiments/）](results/main_experiments/)
* [1B 逆伝播勾配整合性診断・単一要因引き算アブレーション・第2シード・対応付き統計検定・22GB mmap 計測 JSON（results/diagnostics_and_ablations/）](results/diagnostics_and_ablations/)
* [1B 開発段階アブレーション履歴 JSON（results/1b_dev_series/）](results/1b_dev_series/)

---

## リポジトリ構成

```text
fjpt/
├── src/fjpt/                           # FJPT コア実装（フック・オンライン代理ヤコビアン推定・評価スイート・CPU検証）
│   ├── hooks.py                        # 線形層フックおよび解析的出力ヘッド勾配計算
│   ├── jacobian.py                     # 対称有限差分プローブと FP64 リッジ有効ヤコビアン推定
│   ├── proposal_filter.py              # 部分空間提案フィルタ（SubspaceProposalFilter）
│   ├── trust_region.py                 # 複合信頼領域更新・LOO Wiener 収縮・文脈補正
│   ├── eval_suite/                     # 11ベンチマーク統一評価スイート（自己完結・低VRAMチャンク対応）
│   └── checks/                         # CPU 検証スイート（verify.py / verify_final.py）
├── docs/
│   └── DATA_PROVENANCE_AND_DECONTAMINATION.md # 29バンク上流リビジョン・SHA-256・33データセット13-gram除染仕様
├── results/
│   ├── main_experiments/               # 3モデル統一実験の評価 JSON・GSM8K生成ダンプ・契約・コーパス来歴・テレメトリ集計
│   ├── diagnostics_and_ablations/      # 1B 真の勾配整合性診断・引き算アブレーション・第2シード・McNemar/Bootstrap検定・22GB mmap計測
│   └── 1b_dev_series/                  # MiniCPM5-1B 開発段階アブレーションの評価 JSON
├── scripts/
│   ├── run_fjpt.py                     # RTX 3090 / Colab A100 共通の学習・評価ランナー
│   ├── eval_references.py              # 公式 SFT / RL / Post-trained 参照モデルの統一評価ランナー
│   ├── run_jacobian_bp_diagnostics.py  # 診断用: 真の逆伝播勾配整合性・リッジ条件数・未使用プローブ・交差項検証
│   ├── run_ablations.py                # 単一要因の引き算アブレーション（No Jacobian / Random DFA / No Annealing）
│   ├── paired_benchmark_stats.py       # 設問別正誤キャプチャ・McNemar 厳密検定・層化対応付きブートストラップ
│   ├── verify_diagnostics_cpu.py       # 勾配診断・引き算アブレーション・再開一致の CPU 検証スイート
│   ├── run_ablations_colab.sh          # Google Colab（A100 / L4）向け診断・アブレーション実行ランチャー
│   ├── run_ablations_3090.sh           # RTX 3090（22GB上限）向け診断・アブレーション順次実行ランチャー
│   ├── summarize_results.py            # 結果 JSON・全28本GSM8KダンプSHAの検証と Markdown 比較表の再生成
│   └── plot_paper_figures.py           # 論文図版（Fig 1〜4 PDF/PNG）の再生成スクリプト
├── paper/
│   ├── main.pdf                        # 英語論文（コンパイル済み PDF）
│   ├── main.tex                        # 英語論文（arXiv 形式 LaTeX 原稿）
│   ├── draft_ja.pdf                    # 日本語論文（コンパイル済み PDF）
│   ├── draft_ja.md                     # 日本語論文（図入り Markdown 版）
│   ├── paper_en.md                     # 英語論文（図入り Markdown 版）
│   └── figures/                        # 生成済み図版（fig1〜fig4 の PDF / PNG）
└── LICENSE                             # Apache-2.0
```

---

## 1. 評価ハッシュ・実行契約監査・比較表・論文図版を検証・再生成する

評価器の SHA-256 照合、ストリーム・件数整合性監査、および比較表の再生成は **Python 標準ライブラリだけ** で動作します。除染仕様セルフテストには `xxhash`、図版の再生成には `matplotlib` を使用します。

```bash
python3 scripts/verify_reproducibility_contract.py
python3 scripts/decontaminate_13gram.py --self-test
python3 scripts/summarize_results.py
python3 scripts/plot_paper_figures.py
```

---

## 2. CPU で動作検証テストを回す

`pip install -r requirements.txt` 導入環境において、GPU を使わずに（`accelerate` 不要）、対称摂動計算・層化サンプラー・FP64 リッジ較正・ディスク `mmap` FP32 マスターとのビット一致・チェックポイント再開・真の勾配診断の非破壊性・McNemar/ブートストラップ検定を検証できます。

```bash
CUDA_VISIBLE_DEVICES="" python3 -B src/fjpt/checks/verify.py
CUDA_VISIBLE_DEVICES="" python3 -B src/fjpt/checks/verify_final.py
CUDA_VISIBLE_DEVICES="" python3 -B scripts/verify_diagnostics_cpu.py
```

---

## 3. 真の勾配整合性診断・引き算アブレーション・対応付き統計検定を再現する

A100-40GB 上で完走・検証済みの全出力（診断 `0, 50, 100, 250, 500, 3,000` 歩、引き算アブレーション3種＋第2シード、全14組の McNemar／層化ブートストラップ検定、22GB `mmap` 計測）は `results/diagnostics_and_ablations/` に収録済みです。ゼロから再実行する場合は以下を使用します（`--auto-resume` 対応）。

```bash
# Google Colab（A100 / L4）で高速一括実行 + Google Drive へ単一 tar.gz 書き出し
MODE=full bash scripts/run_ablations_colab.sh

# ローカル RTX 3090（22GB上限）で実行する場合
bash scripts/run_ablations_3090.sh
```

---

## 引用（Citation）

```bibtex
@misc{maeda2026fjpt,
  author       = {Maeda, Yusuke},
  title        = {Forward-Only Post-Training of Large Language Models via Online Jacobian Estimation},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24811498},
  url          = {https://doi.org/10.5281/zenodo.24811498}
}
```

---

## ライセンス

本リポジトリのソースコードは [Apache-2.0](LICENSE) で提供します（論文 PDF は CC BY 4.0）。利用する外部モデルおよびデータセットは、それぞれの元のライセンスに従います。
