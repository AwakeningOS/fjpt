# Forward-Only Post-Training of Large Language Models via Online Jacobian Estimation

**Author**: Yusuke Maeda  
**Method Name**: **FJPT** (*Forward Jacobian Post-Training*)  
**Japanese Paper**: [paper/draft_ja.md](draft_ja.md) | **LaTeX Manuscript**: [paper/main.tex](main.tex) | **Data & Decontamination Audit**: [docs/DATA_PROVENANCE_AND_DECONTAMINATION.md](../docs/DATA_PROVENANCE_AND_DECONTAMINATION.md) | **Reproducibility & Code Audit**: [docs/REPRODUCIBILITY_AND_CODE_AUDIT.md](../docs/REPRODUCIBILITY_AND_CODE_AUDIT.md)

---

## Abstract

Standard post-training of large language models (LLMs) relies on error backpropagation and first-order optimizers, which require storing intermediate activation graphs across all layers and can induce substantial perplexity degradation—often termed the *alignment tax*—on general text distributions. Zeroth-order (ZO) methods eliminate backpropagation by evaluating perturbed forward passes, yet struggle to assign structured credit across hundreds of internal projections in multi-billion-parameter backbones without automatic differentiation. We introduce **Forward Jacobian Post-Training (FJPT)**, a forward-only post-training algorithm that updates internal linear projections of a pretrained causal language model using exclusively standard `inference_mode` forward passes, with zero automatic differentiation, zero backpropagation, and zero adapter parameters at inference. At each step, FJPT partitions 24 source-matched examples into disjoint *propose* and *verify* batches, evaluates three QR-orthogonalized rank-1 antithetic finite-difference probes alongside one layer-trusted rank-$K$ ($K \le 128$) candidate constructed from analytically computed output-head errors and hooked layer inputs, and solves a trace-regularized FP64 Cholesky ridge system online to learn a diagonal-in-time *effective Jacobian surrogate* for each internal projection. Combined with outside-normalization layer trust, leave-one-out Wiener step shrinkage, variance-regularized context correction, a BFloat16-motivated probe-radius floor, cosine trust-region annealing, and bit-identical disk-backed `mmap` FP32 master weights, FJPT operates across diverse sequence-mixing backbones without architecture-specific code. Evaluated on a 13-gram decontaminated 29-source balanced corpus (`~12M` training tokens; `~61M` forward-pass tokens) under a unified 11-benchmark suite, FJPT modestly improves the 7-task external macro-average on `MiniCPM5-1B-Base` across two seeds (`51.52% → 51.89% ± 0.13%` at 3k steps; Seed 2 `+0.46 pt`, $p_{\text{boot}} = 0.039$, item-level pooled McNemar $p = 7.0 \times 10^{-6}$; MMLU `+1.82` to `+2.22 pt`, $p < 10^{-6}$) and on `IFM/K2-Horizon-3.7B` (`+0.30 pt` at 1k / `+0.29 pt` at 3k), while reaching `+0.09 pt` at 2k steps (`-0.06 pt` at 3k) on the hybrid Gated DeltaNet backbone `Qwen3.5-4B-Base` and limiting WikiText-103 perplexity drift to `+3.3%`–`+6.1%` across all three scales. Oracle backpropagation diagnostics and controlled 3,000-step subtractive ablations on 1B show that high-rank credit assignment with online Jacobian surrogates achieves `16.8×` stronger propose-batch gradient cosine than fixed random feedback (Pearson $r = +0.707$, Spearman $\rho = +0.335$ between unsupervised layer trust and true per-layer gradient cosine) and significantly improves MMLU accuracy over rank-1-only exploration (`+1.82`–`+2.69 pt` vs. `+0.49 pt`, $p \le 1.2 \times 10^{-5}$), although this higher gradient alignment has not yet translated into broad downstream superiority over fixed random feedback or rank-1 filtering. Crucially, our diagnostics isolate three concrete bottlenecks bounding capability gains: low single-step cross-layer identifiability (effective spectral rank `≈ 1.95`), near-zero gradient alignment through nonlinear routing/gating pathways (`q/k/gate/up`), and severe loss of gradient alignment and objective predictability when synthesizing the composite update from four separately probed directions.

---

## 1. Introduction

Post-training adapts a pretrained causal language model to downstream reasoning, question answering, and instruction tasks, yet conventional supervised fine-tuning (SFT) and reinforcement learning (RL) carry two structural costs. First, error backpropagation must retain forward activations across every layer to construct the backward computation graph, inflating memory well beyond inference requirements and preventing adaptation on inference-only runtimes. Even when trainable parameters are restricted via LoRA (Hu et al., 2022) or gradient low-rank projection such as GaLore (Zhao et al., 2024), gradients must still propagate backward through the backbone. Second, aggressive first-order updates on specialized post-training distributions frequently degrade general next-token calibration and raw in-context completion—a phenomenon widely studied as the *alignment tax* (Ouyang et al., 2022; Kirk et al., 2024).

Zeroth-order (ZO) optimization removes backpropagation by estimating directional derivatives from function evaluations (Spall, 1992; Nesterov & Spokoiny, 2017). MeZO (Malladi et al., 2023) demonstrated that seeded in-place Gaussian perturbations fine-tune LLMs within inference memory budgets, inspiring recent low-rank and activation-guided ZO methods including LOZO (Chen et al., 2025), SubZero (Yu et al., 2025), AGZO (Lin et al., 2026), and LOZO+ (Fang et al., 2026). While restricting perturbations to low-rank matrices or layer input activation subspaces substantially reduces search variance compared with isotropic Gaussian noise, existing ZO methods still treat the loss as a scalar black box: they discard the rich vector-valued error signal analytically available at the causal LM output head and do not persist learned layer-to-output credit-assignment operators across steps. Conversely, recent feedback-learning methods such as GrAPE (Caillon et al., 2026) calibrate layer-wise feedback matrices using forward-mode Jacobian-vector products (JVPs) supplemented by periodic backpropagation anchor steps, still requiring automatic differentiation and intermittent backward passes.

In standard causal language model inference, the vocabulary head $W_{\text{head}} \in \mathbb{R}^{V \times d}$ maps final hidden states $h_r \in \mathbb{R}^d$ linearly to logits. Thus, the analytical output-head gradient $e_r = \partial \mathcal{L}_r / \partial h_r \in \mathbb{R}^d$ at every response token is computable directly from forward probabilities without backpropagating through any internal block, while forward hooks on internal linear projections $y_m = x_m W_m^\top$ expose token-aligned inputs $x_m$. What remains unknown in a purely forward-only regime is how perturbations at each internal projection $m$ propagate to final hidden states within the active output-error subspace.

We propose **Forward Jacobian Post-Training (FJPT)**, which estimates a persistent, low-rank *effective Jacobian surrogate* $B_m \in \mathbb{R}^{d_{\text{out},m} \times K}$ online from antithetic finite-difference forward passes and uses it to synthesize layer-trusted rank-$K$ updates directly in host weights. To prevent terminology ambiguity, we emphasize that **FJPT uses neither forward-mode automatic differentiation (dual numbers / JVPs) nor error backpropagation**. Every step executes 10 standard `torch.inference_mode()` forward passes on an unmodified Hugging Face `CausalLM` (one propose pass, one baseline verify pass, and four $\pm \alpha_t$ antithetic trial pairs) and exports updated weights as a standard BFloat16 model with zero inference-time adapters.

Iterating from an initial rank-1 prototype on `MiniCPM5-1B-Base` uncovered four failure modes in multi-thousand-step forward-only post-training: (i) *same-batch self-overlap leakage* when rank-$K$ candidates are constructed and judged on the same examples; (ii) *normalization erasure of layer confidence* when unit-RMS normalization is applied after multiplying by layer trust; (iii) *BFloat16 perturbation underflow* when adaptive schedules shrink the probe radius $\alpha_t$ deep into BFloat16 rounding noise; and (iv) *source skew and late-stage constant-trust drift* under unbalanced multi-task banks. Addressing these challenges, our contributions are:

* **Inference-only online credit assignment**: We formulate FJPT around a diagonal-in-time effective Jacobian surrogate estimated online via trace-regularized FP64 Cholesky ridge regression over QR-orthogonalized rank-1 antithetic probes on disjoint verification batches, paired with Oja subspace transport and non-expansive Gershgorin probe-overlap scaling.
* **Conservative, zero-adapter composite update control**: We combine outside-normalization layer trust scaling, leave-one-out Wiener shrinkage, variance-regularized context correction, a BFloat16-motivated probe-radius floor, cosine trust-region annealing, and bit-exact disk-backed `mmap` FP32 master storage.
* **Multi-scale evaluation, oracle gradient diagnostics, and mechanistic bottleneck analysis**: Across `MiniCPM5-1B-Base` (1B Dense), `IFM/K2-Horizon-3.7B` (3.7B Dense), and `Qwen3.5-4B-Base` (4B Hybrid Gated DeltaNet + Attention) on a decontaminated 29-source corpus and unified 11-benchmark suite, we demonstrate architecture-agnostic forward-only adaptation with low perplexity drift (`+3.3%`–`+6.1%`), paired on 1B with oracle backpropagation diagnostics, two-seed evaluation, item-level statistical tests, 22 GB `mmap` profiling, and controlled subtractive ablations delineating both what forward-only credit assignment achieves and the three bottlenecks (cross-layer identifiability, nonlinear pathway blindness, and composite step attenuation) that currently bound capability gains.

---

## 2. Related Work

**Zeroth-Order Fine-Tuning in Structured and Activation Subspaces.** Classical SPSA (Spall, 1992) and Gaussian smoothing (Nesterov & Spokoiny, 2017) suffer variance scaling linearly with ambient parameter dimension, which MeZO (Malladi et al., 2023) mitigated in memory—though not in sample variance—via seeded in-place perturbations. Recent ZO algorithms exploit low-rank and activation structure: LOZO (Chen et al., 2025) restricts perturbations to random low-rank factors with low-memory momentum; SubZero (Yu et al., 2025) applies layer-wise random low-rank subspace perturbations; LOZO+ (Fang et al., 2026) selects low-rank subspaces greedily from scalar loss feedback; and AGZO (Lin et al., 2026) constrains linear-layer ZO perturbations to the subspace spanned by forward input activations. (By contrast, GaLore [Zhao et al., 2024] projects *backpropagated* gradients onto low-rank subspaces and still requires full backward passes.) While AGZO leverages the right-hand input subspace $x_m$ of linear layers, it still relies on scalar loss differences to probe output directions. FJPT jointly exploits layer input activations $x_m$ on the right and analytically computed output-head error vectors $e_r$ mapped through online-learned surrogates $B_m$ on the left, persisting credit-assignment structure across optimization steps.

**Forward Gradients, Feedback Alignment, and Learned Credit Assignment.** Alternatives to backpropagation include Feedback Alignment (Lillicrap et al., 2016), Direct Feedback Alignment (DFA; Nøkland, 2016), forward-gradient activation perturbations with local losses (Ren et al., 2023; Fournier et al., 2023), and the Forward-Forward algorithm (Hinton, 2022). Standard DFA projects output errors through fixed random matrices, which fail to align with true Jacobians in deep pretrained Transformers; Lee & Lee (2026) recently proposed Feedback-Weight Matching to stabilize DFA during fine-tuning. Closer to our approach, Lansdell et al. (2020) proposed learning feedback weights from repeated perturbations, and **GrAPE** (Caillon et al., 2026) scales DFA to modern architectures by calibrating feedback matrices online via rank-1 forward-mode JVPs combined with infrequent backpropagation anchor steps to curb deep-layer drift.

| Method | AutoDiff / JVP | Backprop | Uses Analytical $e_r$ & $x_m$ | Persistent Learned $B_m$ | Pretrained LLM Scale |
| --- | :---: | :---: | :---: | :---: | :---: |
| MeZO (Malladi et al., 2023) | None | None | No (scalar loss only) | No | Up to 66B |
| LOZO (Chen et al., 2025) / LOZO+ (Fang et al., 2026) | None | None | No (low-rank scalar ZO) | No | Up to 13B |
| AGZO (Lin et al., 2026) | None | None | Right input $x_m$ only | No | Up to 13B |
| GrAPE (Caillon et al., 2026) | Forward-mode JVP | Periodic anchor BP | Yes | Yes (cosine loss) | Vision / LM pretrain |
| **FJPT (Ours)** | **None** | **None** | **Yes ($e_r$, $x_m$, ridge $B_m$)** | **Yes (FP64 ridge)** | **1B–4B Dense & DeltaNet** |

**Alignment Tax and Conservative Post-Training.** Backpropagation SFT and RLHF substantially improve instruction following and multi-step math (Ouyang et al., 2022), yet often induce marked perplexity inflation and forgetting on raw completion benchmarks (Kirk et al., 2024). FJPT targets conservative post-training: by explicitly regularizing context NLL and anchor forward KL divergence within an annealed trust region, it refines base-model capabilities while keeping general text perplexity close to the pretrained checkpoint.

---

## 3. Method: Forward Jacobian Post-Training (FJPT)

### 3.1 Architecture Hooks and Analytical Output-Head Gradients

Let $f_\theta$ be a pretrained causal language model in BFloat16 inference mode (`eval()`, `requires_grad=False`). We freeze embeddings, normalization layers, and the output head $W_{\text{head}} \in \mathbb{R}^{V \times d}$, and attach forward hooks to all $M$ unique internal 2D linear projections $\{W_m \in \mathbb{R}^{d_{\text{out},m} \times d_{\text{in},m}}\}_{m=1}^M$ (`nn.Linear` and `Conv1D`, excluding weights tied to $W_{\text{head}}$). Each matrix stores a fixed RMS scale

$$
s_m = \max\!\left(\frac{\|W_m^{(0)}\|_F}{\sqrt{d_{\text{out},m}\, d_{\text{in},m}}},\; 10^{-8}\right)
$$

and an IEEE-754 single-precision (FP32) master copy $W_m^{\text{master}}$ so small accepted updates accumulate at FP32 precision before casting back to BFloat16 host weights.

Each example $(u_1, \dots, u_L)$ has a prompt-continuation cut $1 \le c < L$ separating *context* targets $\{1,\dots,c-1\}$ from *response* targets $\{c,\dots,L-1\}$. Intercepting final hidden states $H \in \mathbb{R}^{B \times L \times d}$ before $W_{\text{head}}$, FJPT evaluates log-probabilities and output-head gradients in chunks of $C_{\text{lm}} = 128$ tokens. For response token $r$ with hidden state $h_r \in \mathbb{R}^d$ (row-vector convention), target $y_r$, logits $z_r = h_r W_{\text{head}}^\top$ (or $c_{\text{cap}}\tanh(z_r/c_{\text{cap}})$ under logit softcapping), and probabilities $p_r = \operatorname{softmax}(z_r)$, the analytically computed output-head gradient is

$$
e_r = \frac{\partial \mathcal{L}_r}{\partial h_r} = \big((p_r - \mathbf{1}_{y_r}) \odot \psi_r\big) W_{\text{head}} \in \mathbb{R}^d,
$$

where $\psi_r = \mathbf{1}$ (or $1 - (z_r / c_{\text{cap}})^2$ if softcapped). In implementation, $(p_r - \mathbf{1}_{y_r})$ is projected through $W_{\text{head}}$ in host BFloat16 precision and accumulated into FP32, requiring zero backward passes through internal blocks.

### 3.2 Offline Decontamination vs. Online Source-Matched Propose–Verify Split

We distinguish two separate disjointness mechanisms:
1. **Offline benchmark decontamination** removes any training candidate with exact or 13-word overlap against 33 evaluation/validation splits prior to training (Section 4).
2. **Online propose–verify splitting** prevents within-step finite-difference overfitting: at step $t$, our deterministic sampler cycles 1:1 round-robin across all $S = 29$ banks to draw $2B = 24$ examples ($B = 12$ pairs), placing one example per pair in $\mathcal{B}_{\text{prop}}$ and one disjoint example from the same bank in $\mathcal{B}_{\text{ver}}$ ($\mathcal{B}_{\text{prop}} \cap \mathcal{B}_{\text{ver}} = \emptyset$), with BoolQ pairs balanced strictly 1 `Yes` / 1 `No`. Phase 1 (**Propose**) runs 1 forward pass on $\mathcal{B}_{\text{prop}}$ to construct candidate directions; Phase 2 (**Verify**) runs 1 baseline pass plus $4 \times 2$ antithetic passes on $\mathcal{B}_{\text{ver}}$ to update Jacobian surrogates and compute trust-region step multipliers.

### 3.3 Orthogonalized Probes, Layer-Trusted Rank-$K$ Candidate, and Rank-1 Fallback

FJPT maintains an orthonormal basis $Q_{\text{top}} \in \mathbb{R}^{d \times K}$ ($K = \min(d, 128)$) for the dominant output-error subspace, effective Jacobian surrogate tables $B_m \in \mathbb{R}^{d_{\text{out},m} \times K}$ (initialized to zero), layer confidences $\tau_m \in \mathbb{R}$, and channel confidences $\nu \in \mathbb{R}^K$. On $\mathcal{B}_{\text{prop}}$, response errors are scaled by per-example baseline response NLL and correlated with deduplicated layer inputs $x_{m,r}$:

$$
z_r^{\text{rel}} = \frac{e_r}{\max(\mathrm{NLL}_{\text{resp}}(b(r)),\, 0.5)}\, Q_{\text{top}} \in \mathbb{R}^K, \qquad C_m = \sum_{r \in \mathcal{R}_{\text{prop}}} \frac{1}{B\, |\mathcal{R}_{b(r)}|} (z_r^{\text{rel}})^\top x_{m,r} \in \mathbb{R}^{K \times d_{\text{in},m}}.
$$

A lightweight **Subspace Proposal Filter** ($D_f = 16$ over concatenated activation summaries) computes parameter-group difficulty contrasts and curvature-normalized step gates $\propto \sqrt{(u + \epsilon_u)/(s + \epsilon_s)}$ from historical utility and KL curvature. FJPT then constructs $W = 4$ directions per matrix $m$:

* **Directions $w \in \{1, 2, 3\}$ (QR-Orthogonalized Rank-1 Identification Probes)**: Row/column probe vectors $(a_{w,m}, b_{w,m})$ blend difficulty contrast, prior accepted response memory, orthogonal exploration noise, and (for rows) the surrogate descent vector weighted by clamped confidence $\beta_m = \operatorname{clip}(\tau_m, 0, 0.85)$. Column vectors $\{b_{w,m}\}_{m \in \mathcal{G}}$ across sibling matrices sharing an input tensor $\mathcal{G}$ (`q/k/v`, `gate/up`) are QR-orthogonalized per probe, and row vectors $\{a_{1,m}, a_{2,m}, a_{3,m}\}$ within each matrix are QR-orthogonalized across the three probes while preserving RMS norm.
* **Direction $w = 4$ (Layer-Trusted Rank-$K$ Candidate with Rank-1 Fallback)**: Let $\mathcal{A} = \{k : v_k > 10^{-4}\}$ be the active subspace channels where $v_k = \operatorname{clip}(\nu_k, 0, 1)$. When $t > 1$, $\mathcal{A} \neq \emptyset$, and at least one matrix has $\beta_m > 0$ (active rank-$K$ regime, $\mathcal{E}_K = 1$), matrix $m$ forms

$$
\tilde{U}_m = -g_{4,\text{row},m} \odot \big(B_{m,:,\mathcal{A}} \operatorname{diag}(v_{\mathcal{A}})\big), \qquad \tilde{V}_m = g_{4,\text{col},m} \odot C_{m,\mathcal{A},:},
$$

normalizes $\tilde{U}_m \tilde{V}_m$ to unit entrywise RMS $(\bar{U}_m, \bar{V}_m)$ via $|\mathcal{A}| \times |\mathcal{A}|$ Gram matrices, zeroes $(a_{4,m}, b_{4,m})$, and applies relative layer trust *outside* normalization:

$$
\gamma_m = \mathbb{I}[\beta_m > 0] \cdot \min\!\left(2.0,\; \frac{\beta_m}{\max\!\big(0.25,\, \operatorname{rms}(\{\beta_j : \beta_j > 0\})\big)}\right), \qquad (\hat{U}_m, \hat{V}_m) = \big(\sqrt{\gamma_m}\bar{U}_m,\, \sqrt{\gamma_m}\bar{V}_m\big).
$$

At step $t = 1$ (when $B_m = 0$) or whenever no active trusted channel/layer exists ($\mathcal{E}_K = 0$), direction $w=4$ automatically falls back to a fourth rank-1 Subspace Proposal Filter candidate $(a_{4,m}, b_{4,m})$ with $\hat{U}_m = 0, \hat{V}_m = 0$.

During verification trial $(w, \sigma)$ ($\sigma \in \{+1, -1\}$), forward hooks perturb outputs dynamically:

$$
y_m^{(w,\sigma)}(x) = x W_m^\top + \sigma s_m \alpha_t \Big[(x b_{w,m}^\top) a_{w,m} + \mathbb{I}[w=4 \wedge \mathcal{E}_K = 1]\, (x \hat{V}_m^\top) \hat{U}_m^\top\Big].
$$

### 3.4 Effective Jacobian Surrogate and Regularized Cross-Layer Ridge Unmixing

In a causal sequence model with attention or recurrent Gated DeltaNet mixing, perturbing layer $m$'s output by $\delta y_{m,s}$ at token position $s$ affects final hidden states $h_r$ at all subsequent positions $r \ge s$. Under row-vector convention, the exact first-order expansion projected onto $Q_{\text{top}}$ is

$$
\delta h_r Q_{\text{top}} = \sum_{m=1}^M \sum_{s \le r} \delta y_{m,s}\, J_{m,s \to r}\, Q_{\text{top}} + \mathcal{O}(\|\delta y\|^2), \qquad J_{m,s \to r} = \frac{\partial h_r}{\partial y_{m,s}} \in \mathbb{R}^{d_{\text{out},m} \times d}.
$$

Explicitly parameterizing $J_{m,s \to r}$ across all token pairs $(s, r)$ and input contexts is intractable. FJPT therefore approximates this expansion with a position-shared, **diagonal-in-time effective Jacobian surrogate** $J_{m,s \to r} Q_{\text{top}} \approx \delta_{s,r} B_m$, treating off-diagonal cross-token propagation ($s < r$) and context-dependent Jacobian variation as unmodeled residual terms $\varepsilon_{w,r}$:

$$
Y_{w,r} = \frac{h_{w,+,r} - h_{w,-,r}}{2\alpha_t}\, Q_{\text{top}} = \sum_{m=1}^M \tilde{P}_{w,r,m}\, (\hat{a}_{w,m} B_m) + \varepsilon_{w,r},
$$

where $w \in \{1,2,3\}$, $\hat{a}_{w,m} = a_{w,m} / \|a_{w,m}\|_2$, and $\tilde{P}_{w,r,m} = \|a_{w,m}\|_2\, s_m (b_{w,m} x_{m,r}^\top)$ forms the verification design matrix $\tilde{P}_w \in \mathbb{R}^{N_{\text{ver}} \times M}$. Thus $B_m$ is not an exact input-invariant partial derivative, but an online linear surrogate capturing the expected same-token sensitivity of $h_r Q_{\text{top}}$ to $y_{m,r}$ under the training distribution.

Because all $M$ projections are perturbed simultaneously, estimating $\tilde{D}_{w,m} = \hat{a}_{w,m} B_m$ from $Y_w$ requires solving a coupled linear inverse problem with potentially ill-conditioned Gram matrix $G_w = \tilde{P}_w^\top \tilde{P}_w$. FJPT stabilizes this system in FP64 via Cholesky factorization with trace-scaled ridge regularization:

$$
\big(G_w + \lambda_w I_M\big) \begin{bmatrix} \hat{D}_{w,\text{obs}} & \Delta \hat{D}_w \end{bmatrix} = \tilde{P}_w^\top \begin{bmatrix} Y_w & Y_w - \tilde{P}_w \tilde{D}_w \end{bmatrix}, \qquad \lambda_w = \max\!\left(\frac{\operatorname{tr}(G_w)}{N_{\text{ver}}},\; 10^{-8}\right).
$$

This yields a biased shrinkage estimator: even if $Y_w = \tilde{P}_w D_w^*$ held noiselessly, $\hat{D}_{w,\text{obs}} = (G_w + \lambda_w I_M)^{-1} G_w D_w^* \neq D_w^*$ along weakly excited singular directions of $\tilde{P}_w$. FP64 arithmetic prevents catastrophic cancellation during Gram assembly and triangular solves, while ridge shrinkage conservatively damps poorly identifiable cross-layer modes rather than guaranteeing exact unmixing.

Each matrix updates $B_m$ using Gershgorin row-sum scaling $\omega_{w,m} = \max\!\big(1,\, \sum_{w'=1}^3 |\hat{a}_{w,m} \hat{a}_{w',m}^\top|\big)$:

$$
B_m \leftarrow B_m + \sum_{w=1}^3 \frac{\hat{a}_{w,m}^\top}{\omega_{w,m}}\, \Delta \hat{D}_{w,m},
$$

which provides unit gain when probes are mutually orthogonal and is non-expansive (spectral norm $\le 1$) under probe collinearity. Layer confidence $\tau_m$ updates via EMA ($\eta_{\text{fb}} = 1/\min(t, 16)$) toward the projection-weighted cosine similarity between $\tilde{D}_{w,m}$ and $\hat{D}_{w,\text{obs},m}$; channel confidence $\nu_k$ tracks column-wise cosine alignment between $\tilde{P}\tilde{D}$ and $Y$. We monitor active subspace dispersion via the participation ratio $R_{\text{eff}} = (\sum_{k=1}^K v_k)^2 / \sum_{k=1}^K v_k^2$ alongside absolute channel alignment, since $R_{\text{eff}}$ is scale-invariant and measures channel spread rather than magnitude. Finally, $Q_{\text{top}}$ takes a Riemannian Oja step on unit-normalized verification errors, and $(B_m, \tau_m, \nu)$ are transported by $O = Q_{\text{top}}^\top Q_{\text{top}}^{\text{new}}$ with movement decay $\exp(-\|\alpha_t \mathbf{c}_t\|_1)$.

### 3.5 Composite Trust-Region Update, Variance-Regularized Context Correction, and Storage

Each trial $(w, \sigma)$ on $\mathcal{B}_{\text{ver}}$ is scored per example $b \in \{1,\dots,B\}$ by relative NLL improvement minus anchor forward KL divergence ($w_{\text{ctx}} = 0.25$, $w_{\text{kl}} = 0.35$):

$$
g_{w,\sigma,b} = \Delta \mathrm{NLL}_{\text{resp},b}^{\text{rel}} + w_{\text{ctx}} \Delta \mathrm{NLL}_{\text{ctx},b}^{\text{rel}} - w_{\text{kl}} D_{\mathrm{KL}}\!\big(p_{0,b} \,\|\, p_{w,\sigma,b}\big), \qquad \Delta \mathrm{NLL}_b^{\text{rel}} = \frac{\mathrm{NLL}_{0,b} - \mathrm{NLL}_{w,\sigma,b}}{\max(\mathrm{NLL}_{0,b},\, 0.5)}.
$$

From odd slopes $\delta_{w,b} = (g_{w,+,b} - g_{w,-,b})/2$ (mean $\bar{g}_w$) and diagonal curvature estimates $\bar{\kappa}_w$, leave-one-out (LOO) cross-validation across the $B=12$ examples yields Wiener shrinkage $\eta_{\text{opt}} \in [0, 1]$ and raw multipliers $c_w^{\text{raw}} = \eta_{\text{opt}} \frac{\bar{g}_w^2}{\bar{g}_w^2 + \mathrm{SE}^2(\delta_w)} L(t) \tanh\!\big(\frac{\bar{g}_w}{L(t)\bar{\kappa}_w}\big)$.

**Variance-Regularized Context Correction.** Let $\bar{\mathbf{s}}_{\text{ctx}} \in \mathbb{R}^4$ be the batch-mean context NLL slope across the 4 directions and $\sigma_{\text{ctx}}^2 = \frac{1}{B}\sum_{w=1}^4 \operatorname{Var}_b(\delta_{\text{ctx},w})$ its estimation variance. Rather than a hard orthogonal projection, FJPT applies soft variance-regularized attenuation whenever $\mathbf{c}^{\text{raw}\top}\bar{\mathbf{s}}_{\text{ctx}} < 0$:

$$
\tilde{\mathbf{c}} = \mathbf{c}^{\text{raw}} - \frac{\min(\mathbf{c}^{\text{raw}\top}\bar{\mathbf{s}}_{\text{ctx}},\, 0)}{\|\bar{\mathbf{s}}_{\text{ctx}}\|_2^2 + \sigma_{\text{ctx}}^2}\, \bar{\mathbf{s}}_{\text{ctx}}, \qquad \tilde{\mathbf{c}}^\top \bar{\mathbf{s}}_{\text{ctx}} = (\mathbf{c}^{\text{raw}\top}\bar{\mathbf{s}}_{\text{ctx}}) \frac{\sigma_{\text{ctx}}^2}{\|\bar{\mathbf{s}}_{\text{ctx}}\|_2^2 + \sigma_{\text{ctx}}^2},
$$

followed by global $\ell_1$ trust-region scaling $\mathbf{c}_t = \tilde{\mathbf{c}} / \max(1, \|\tilde{\mathbf{c}}\|_1 / L(t))$. Importantly, FJPT installs the composite update $\Delta W_m = s_m \alpha_t \sum_{w=1}^4 c_{t,w} D_{w,m}$ directly from these individual-direction estimates without an 11th forward pass; unmeasured off-diagonal curvature terms $\frac{\alpha_t^2}{2}\sum_{i \neq j} c_{t,i} c_{t,j} D_i^\top H D_j$ are bounded implicitly by the $\ell_1$ trust-region cap $L(t)$ and KL curvature floor.

**Heuristic BFloat16 Probe Floor, Cosine Annealing, and `mmap` Masters.** The probe radius updates with an empirical BFloat16-motivated floor $\alpha_{\min} = \mathrm{eps}(\text{BF16})/8 = 2^{-10} \approx 9.77 \times 10^{-4}$ chosen to discourage widespread perturbation underflow in BFloat16 forward hooks, while accepted updates $\alpha_t c_{t,w}$ accumulate at FP32 master precision. Over steps $t \in [2{,}000, 3{,}000]$, $L(t)$ cosine-anneals from $2.0$ to $0.5$. Mapping each $W_m^{\text{master}}$ to local disk (`mmap` + `MADV_DONTNEED`) with a single single-matrix GPU FP32 staging buffer ($\le 0.25$ GB) yields bit-identical updates to in-memory masters on CPU verification tests.

---

## 4. Experimental Setup

**Decontaminated 29-Source Corpus and Forward Compute Accounting.** All FJPT Full runs execute $T = 3{,}000$ steps (`36,000` propose–verify pairs; `12.0–12.5M` unique training tokens) from a 29-bank multi-task corpus (`max_length = 384`; `409,457` total bank rows comprising `27` Stage-1 curated base banks [`300,448` rows] and `2` Stage-2 contrastive banks [`109,009` rows]; extracting strictly the gold sequence per row under length and `take` caps loads `93,273` train rows on 1B/3.7B, `92,818` on 4B, and `348` holdout rows, at `1,241–1,242` pairs per bank with BoolQ 50:50 balanced). Prior to bank construction, Stage-1 (`300,448` rows) and Stage-2 (`305,351` audited expansion rows, followed by appending `3,658` prompts from Stage-1-decontaminated `orca` to `gsm_contrast`) were screened via NFKC/casefolded alphanumeric `xxHash3` exact (128-bit) and 13-word n-gram (64-bit) matching against 33 benchmark splits (`141,627` reference items; `7,144,847` 13-grams), confirming zero exact or lexical 13-gram overlaps—though surface n-gram filtering does not exclude semantic paraphrases ([CORPUS_PROVENANCE.json](../results/main_experiments/CORPUS_PROVENANCE.json), [DATA_PROVENANCE_AND_DECONTAMINATION.md](../docs/DATA_PROVENANCE_AND_DECONTAMINATION.md), [decontaminate_13gram.py](../scripts/decontaminate_13gram.py)). Because each step performs 10 forward passes across the 24 examples, total forward-pass token volume over 3,000 steps is approximately $5\times$ the unique dataset tokens (`~60–63M` forward tokens).

| Model (Pinned Commit) | Architecture | Total / Eligible Params | Active Rank-$K$ Mats (@3k) | Train / Fwd Tokens | Step Time | Wall Time | A100 Peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `MiniCPM5-1B-Base` (`777abd79`) | Dense Transformer | 1.08B / 0.68B (62.9%) | 122 / 168 | 12.20M / ~61M | 1.67 s | 1.39 h | 8.75 GB |
| `IFM/K2-Horizon-3.7B` (`e81574d7`) | Dense Transformer | 5.06B / 3.77B (74.6%) | 172 / 252 | 12.04M / ~60M | 4.01 s | 3.34 h | 33.57 GB |
| `Qwen/Qwen3.5-4B-Base` (`daa9c16f`) | Hybrid Gated DeltaNet | 4.21B / 3.57B (84.9%) | 144 / 248 | 12.52M / ~63M | 6.25 s | 5.21 h | 36.66 GB |

**11-Benchmark Evaluation Protocol and Execution Audit.** All 1B/3.7B/4B Base models, official references, FJPT Full checkpoints, and controlled 1B subtractive ablations are scored by the identical unified 11-benchmark BFloat16 evaluation harness (`data_sha256: 873833dfd5bdfbb50e56b79477cfc7370ee7d567b663e0f14d9784828b83438a`) with full 38,692-item correctness vectors and SHA-256-verified GSM8K generation dumps; earlier 1B development prototypes (`results/1b_dev_series/`) share the identical benchmark counts and `data_sha256` from the preceding harness revision (where 1B Base scored `51.30%` vs. `51.52%` under the unified evaluation harness). Paired statistical significance on 1B is evaluated via exact two-sided McNemar tests and 10,000-resample task-stratified paired bootstrap 95% confidence intervals; note that these tests measure item-level differences between fixed checkpoints (reported as unadjusted two-sided $p$-values for exploratory pairwise comparisons) rather than multi-seed training-process variance. Official Instruct/SFT/RL checkpoints were trained with different datasets, compute budgets, and chat-oriented objectives, and are evaluated here under uniform unformatted raw completion without chat templates. For 1B ablations ([REPRODUCIBILITY_AND_CODE_AUDIT.md](../docs/REPRODUCIBILITY_AND_CODE_AUDIT.md)), Seed 1 ran on A100-80GB (`transformers 5.22.1`, stream cache header SHA prefix `213b7a3b`), whereas Seed 2 and the three subtractive ablations ran together on A100-40GB (`transformers 5.23.0`, shared stream cache SHA `5dfcdbfa`); all `STREAM_AUDIT.json` bank counts and 50:50 BoolQ splits match identically, and *No Annealing* matches Seed 1 to four decimal places (`0.0000` difference across all 11 benchmarks) at both Step 1,000 (`51.60%`) and Step 2,000 (`51.85%`) prior to the Step 2,001 annealing fork.

---

## 5. Results and Analysis

![Figure 1: Pareto Frontier of Task Performance vs Language Modeling Drift](figures/fig1_pareto_alignment_tax.png)

### 5.1 Development Series and Two-Seed Performance on `MiniCPM5-1B-Base`

| Model / Checkpoint | 7-Task Avg | ARC-Easy* | ARC-Chal* | OBQA* | HellaSwag* | WinoG | BoolQ | MMLU | LAMBADA | BLiMP | WT103 PPL ↓ | GSM8K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base (`777abd79`, Step 0) | 51.52% | 66.46% | 36.86% | 33.60% | 56.86% | 58.80% | 68.90% | 39.15% | 55.33% | 80.00% | 14.02 | 30.50% |
| Official Instruct (`ac83f813`) | 52.19% | 63.21% | 38.14% | 33.40% | 48.77% | 56.20% | 72.45% | 53.17% | 36.95% | 76.87% | 24.08 | 43.00% |
| Dev†: Rank-1 ZO @ 1,000 | 51.64% | 67.47% | 38.22% | 34.80% | 56.92% | 57.30% | 70.09% | 36.70% | 58.82% | 80.15% | 14.57 | 31.00% |
| Dev†: Rank-1 ZO @ 11,000 | 50.39% | 66.75% | 37.12% | 33.40% | 55.18% | 57.62% | 67.16% | 35.54% | 52.43% | 79.40% | 16.22 | 20.50% |
| Dev†: + Unsplit Rank-$K$ @ 1,000 | 52.29% | 65.99% | 37.71% | 35.60% | 56.37% | 59.27% | 70.21% | 40.88% | 53.48% | 79.55% | 14.63 | 31.50% |
| Dev†: + Unsplit Rank-$K$ @ 3,000 | 50.94% | 62.20% | 37.20% | 34.80% | 55.12% | 59.51% | 67.68% | 40.04% | 48.61% | 80.60% | 17.70 | 25.50% |
| Dev†: + Split PV & Layer Trust @ 2,000 | 51.46% | 66.54% | 38.82% | 35.20% | 56.43% | 58.72% | 62.54% | 41.99% | 54.71% | 80.15% | 15.34 | 29.00% |
| Dev†: + Split PV & Layer Trust @ 4,000 | 51.01% | 66.25% | 38.57% | 35.00% | 56.46% | 58.80% | 62.32% | 39.67% | 53.37% | 80.15% | 15.84 | 27.50% |
| **FJPT Full (Seed 1) @ 1,000** | 51.60% | 67.47% | 37.46% | 34.40% | 56.71% | 58.17% | 67.62% | 39.35% | 55.68% | 79.55% | 14.29 | 30.00% |
| **FJPT Full (Seed 1) @ 2,000** | 51.85% | 67.00% | 38.05% | 34.20% | 56.45% | 58.48% | 66.97% | **41.77%** | 55.37% | 78.95% | 14.78 | 31.00% |
| **FJPT Full (Seed 1) @ 3,000** | 51.79% | **68.35%** | **38.31%** | 34.00% | 56.20% | **58.64%** | 66.05% | 40.97% | **56.06%** | **79.85%** | 14.88 | 27.00% |
| **FJPT Full (Seed 2) @ 1,000** | 50.81% | 67.30% | 37.80% | 34.20% | 56.60% | 58.17% | 68.20% | 33.39% | 56.01% | 79.10% | **14.17** | **33.50%** |
| **FJPT Full (Seed 2) @ 2,000** | 51.23% | 67.64% | 38.14% | 33.20% | 56.40% | 58.17% | 67.92% | 37.11% | 55.83% | 79.25% | 14.47 | 27.00% |
| **FJPT Full (Seed 2) @ 3,000** | **51.98%** | 67.38% | **38.31%** | 33.40% | 56.02% | 58.56% | **68.81%** | 41.37% | 55.44% | 79.55% | 14.72 | 24.50% |

*†Preceding harness revision (`results/1b_dev_series/`, where Base scored `51.30%`); all Base, Official Instruct, FJPT Full, and subtractive rows are scored under unified 11-benchmark suite.*

* **Two-seed FJPT Full performance**: Across two random seeds (`20261129` and `20261130`), **FJPT Full** reaches **`51.79%`** (`+0.27 pt` vs. canonical Base, 95% CI `[-0.21, +0.76]`, $p_{\text{boot}} = 0.272$; pooled 7-task McNemar `+1,951/-1,792`, $p = 0.0098$) and **`51.98%`** (`+0.46 pt` vs. Base, 95% CI `[+0.03, +0.89]`, $p_{\text{boot}} = 0.039$; pooled McNemar `+1,775/-1,516`, $p = 7.0 \times 10^{-6}$) at Step 3,000, yielding a two-seed mean of **`51.89% ± 0.13%`** (`+0.37 pt` over Base; inter-seed $\Delta = 0.19\text{ pt}$, $p_{\text{boot}} = 0.441$) and **`MMLU 41.17% ± 0.28%`** (`+1.82 pt` on Seed 1 and `+2.22 pt` on Seed 2, both $p < 10^{-6}$), while holding WikiText-103 PPL drift to **`+5.0%`–`+6.1%`** (`14.02 → 14.72–14.88`, vs. `+71.7%` to `24.08` for Official Instruct). Seed 1 incurs a BoolQ yes-bias dip (`66.05%`, `-2.84 pt`, $p = 1.6 \times 10^{-4}$; absent in Seed 2 at `68.81%`, `-0.09 pt`), and both seeds dip on 200-item 4-shot GSM8K at 3k (`27.00%` and `24.50%` vs. `30.50%` Base), dissected causally in Section 5.4.

### 5.2 Multi-Scale and Hybrid-Architecture Evaluation (3.7B and 4B)

#### Table 2A: `IFM/K2-Horizon-3.7B` (Dense Transformer, 3.7B active / 5.06B total)

| Model / Checkpoint | 7-Task Avg | ARC-Easy* | ARC-Chal* | OBQA* | HellaSwag* | WinoG | BoolQ | MMLU | LAMBADA | BLiMP | WT103 PPL ↓ | GSM8K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base (`e81574d7`, Step 0) | 66.16% | 78.16% | 53.24% | 40.00% | 73.57% | 69.06% | 83.12% | 65.98% | 66.60% | 79.40% | 9.23 | 75.50% |
| Official SFT (`ea391f03`) | 64.22% | 73.99% | 48.80% | 39.60% | 70.74% | 66.61% | 85.29% | 64.48% | 62.45% | 80.90% | 11.50 | 87.50% |
| Official RL (`364e884e`) | 64.51% | 74.07% | 49.83% | 40.40% | 71.80% | 65.59% | 85.54% | 64.34% | 57.60% | 81.79% | 11.87 | 88.50% |
| **FJPT Full @ 1,000** | **66.47%** | 79.67% | 54.35% | 39.40% | 73.55% | 68.67% | 83.70% | 65.92% | 62.27% | 79.25% | 9.40 | 72.50% |
| **FJPT Full @ 2,000** | 66.20% | 79.46% | **54.44%** | **40.00%** | 73.23% | 67.72% | 83.52% | 65.04% | 62.41% | **79.55%** | 9.61 | 69.50% |
| **FJPT Full @ 3,000** | **66.46%** | **79.76%** | **54.44%** | 39.40% | 72.90% | 68.98% | **83.88%** | 65.83% | 63.65% | **79.55%** | **9.58** | **75.50%** |

#### Table 2B: `Qwen/Qwen3.5-4B-Base` (Hybrid Gated DeltaNet + Full Attention, 4.21B total)

| Model / Checkpoint | 7-Task Avg | ARC-Easy* | ARC-Chal* | OBQA* | HellaSwag* | WinoG | BoolQ | MMLU | LAMBADA | BLiMP | WT103 PPL ↓ | GSM8K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base (`daa9c16f`, Step 0) | 68.61% | 77.95% | 55.29% | 42.40% | 75.33% | 70.32% | 84.77% | 74.19% | 68.04% | 82.84% | 7.90 | 84.00% |
| Official Post-Trained (`851bf6e8`) | 68.03% | 76.94% | 54.52% | 41.20% | 73.23% | 70.09% | 85.93% | 74.33% | 64.72% | 81.94% | 9.49 | 82.00% |
| **FJPT Full @ 1,000** | 68.53% | 77.27% | 55.21% | **43.00%** | 74.78% | 70.64% | 86.27% | 72.55% | 66.08% | **83.28%** | 8.15 | **86.00%** |
| **FJPT Full @ 2,000** | **68.70%** | 77.78% | **55.63%** | 41.80% | 74.65% | **70.72%** | **86.58%** | 73.76% | 64.33% | 82.69% | **8.15** | **84.50%** |
| **FJPT Full @ 3,000** | 68.55% | 77.90% | 55.29% | 42.60% | 74.58% | 70.56% | 85.41% | 73.48% | 65.52% | 83.13% | 8.16 | 83.50% |

* **Dense 3.7B (`K2-Horizon-3.7B`)**: FJPT Full lifts the 7-task average to `66.47%` (`+0.30 pt` @1k) and `66.46%` (`+0.29 pt` @3k), with `+3.8%` PPL drift (`9.23 → 9.58`). Official SFT and RL substantially expand GSM8K (`87.50%` / `88.50%`), demonstrating capability gains beyond FJPT's conservative regime, while incurring `-1.94 pt` / `-1.65 pt` raw 7-task drops below Base and `+24.6%`–`+28.6%` PPL inflation.
* **Hybrid Gated DeltaNet 4B (`Qwen3.5-4B-Base`)**: FJPT reaches `68.70%` (`+0.09 pt` vs. Base) at 2k steps and `68.55%` (`-0.06 pt` vs. Base) at 3k steps with `+3.3%` PPL drift (`7.90 → 8.16`, vs. `+20.1%` for Official Post-Trained). Under raw completion, FJPT exceeds Official `Qwen3.5-4B` on 10 of 11 metrics at steps 1k and 3k, and on 9 of 11 metrics at step 2k.

![Figure 2: 1B Ablation Trajectories and Multi-Scale Trust-Region Annealing](figures/fig2_ablation_and_annealing.png)

### 5.3 Internal Surrogate Telemetry and Selective Layer Identification

![Figure 3: Online Jacobian Confidence and Effective Subspace Rank Dynamics](figures/fig3_internal_jacobian_dynamics.png)

* **Selective high-confidence layers amid low global probe cosine**: Across all 3,000 steps, peak layer confidence $\max_m \beta_m$ reaches `0.46` (1B; `0.43` on 50-step grid, `0.30` final), `0.35` (3.7B; `0.30` grid, `0.23` final), and `0.68` (4B; `0.64` grid, `0.61` final), whereas layer-mean confidence (`0.023`, `0.010`, `0.019`) and whole-model hidden-state prediction cosine $\cos(\hat{Y}, Y)$ (`0.101`, `0.022`, `0.035` mean) remain small due to nonlinear routing/gating layers (`q/k/gate/up`) and simultaneous ~200-layer probe superposition. Outside-normalization trust $\gamma_m$ focuses rank-$K$ updates onto the `68%–73%` of matrices with positive alignment (`122/168`, `172/252`, `144/248` at step 3,000).
* **Subspace participation ratio vs. channel magnitude**: $R_{\text{eff}}$ reaches `118.0`, `67.9`, and `107.1` at step 3,000 (`128`, `102`, and `126` open channels), indicating broad channel dispersion (though $R_{\text{eff}}$ is scale-invariant and must be interpreted alongside channel alignment magnitude).

### 5.4 Oracle Backpropagation Alignment, Composite Update Fidelity, and Subtractive Ablations

![Figure 4: Oracle Backpropagation Alignment and Subtractive Ablations](figures/fig4_causal_diagnostics_and_ablations.png)

To examine both what online Jacobian estimation learns and why overall capability gains remain bounded, we run (i) side-by-side **oracle backpropagation and 11th-pass composite update diagnostics** at Steps `0, 50, 100, 250, 500`, and `3,000` over 12 disjoint propose–verify pairs (`679.5M` internal parameters across `168` hooked matrices: `72` linear readout projections `v_proj/o_proj/down_proj` vs. `96` nonlinear routing/gating projections `q_proj/k_proj/gate_proj/up_proj`), and (ii) controlled 3,000-step **subtractive ablations** sharing the same seed (`20261129`).

#### Table 3A: Oracle Backpropagation Gradient Alignment, Ridge Identifiability & Held-Out Generalization (`MiniCPM5-1B-Base`)

| Step | $Q_{\text{top}}$ Energy Capture | Trusted Rank-$K$ BP Cos | Raw Jac BP Cos | Inside-RMS BP Cos | Random DFA BP Cos | Readout (72) Raw BP Cos | Nonlinear (96) Raw BP Cos | Trust vs. BP $r$ / $\rho$ | Gram Cond (Raw → Ridge) | Eff. Spec. Rank | Held-Out Probe Hid. Cos / Slope $r$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 8.48% | +0.00000 | +0.00000 | +0.00000 | -0.00038 | +0.00000 | +0.00000 | +0.000 / +0.000 | 6.72e+06 → 620.8 | 1.92 | +0.0000 / +0.000 |
| 50 | 9.67% | +0.00180 | +0.00222 | +0.00067 | -0.00049 | +0.00236 | +0.00073 | +0.239 / +0.126 | 5.41e+06 → 623.2 | 1.86 | +0.0130 / -0.030 |
| 100 | 11.45% | +0.00305 | +0.00277 | +0.00126 | -0.00059 | +0.00256 | +0.00099 | +0.390 / +0.180 | 4.67e+06 → 624.1 | 1.86 | +0.0158 / -0.093 |
| 250 | 17.52% | +0.00442 | +0.00301 | +0.00121 | -0.00040 | +0.00247 | +0.00041 | +0.527 / +0.290 | 4.43e+06 → 621.0 | 1.90 | +0.0064 / -0.190 |
| 500 | 23.19% | +0.00636 | +0.00406 | +0.00199 | +0.00012 | +0.00387 | +0.00032 | +0.564 / +0.331 | 4.04e+06 → 627.4 | 1.86 | +0.0111 / -0.027 |
| 3,000 | **40.85%** | **+0.00963** | +0.00566 | +0.00362 | +0.00057 | **+0.01280** | +0.00065 | **+0.707** / **+0.335** | 4.54e+06 → 615.2 | **1.95** | +0.0254 / -0.052 |

#### Table 3B: Step-3,000 Candidate vs. Realized Composite BP Cosine & 11th-Pass Composite Objective Verification

| Direction (@ Step 3,000) | Propose $\mathcal{B}_{\text{prop}}$ BP Cos | Verify $\mathcal{B}_{\text{ver}}$ BP Cos | Milestone Step | Pred. Quad. Gain | Actual 11th-Pass Gain | Quad. Model Residual $\Delta_{\text{model}}$ | Improved Batches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Isotropic Random | +0.000007 | -0.000014 | 0 | +0.000130 | -0.000033 | -0.000163 | 0.0% |
| Fixed Random DFA Rank-$K$ | +0.000572 | -0.000906 | 50 | +0.000246 | -0.000755 | -0.001001 | 8.3% |
| FJPT Raw Jacobian | +0.005664 | +0.000474 | 100 | +0.000281 | +0.000668 | +0.000387 | 16.7% |
| **FJPT Trusted Rank-$K$ ($w=4$)** | **+0.009633** | **+0.001189** | 250 | +0.000306 | -0.000831 | -0.001137 | 0.0% |
| **Realized Composite Step** | **+0.000021** | **+0.000039** | 500 | +0.000700 | -0.000553 | -0.001253 | 0.0% |
| *(Composite / Dir. 4 ratio)* | *(1 / 459)* | *(1 / 30)* | 3,000 | +0.000033 | +0.000103 | +0.000070 | 8.3% |

* **Monotonic candidate alignment `16.8×` above Random DFA**: Oja subspace tracking raises $K=128$ output-error energy capture from `8.48%` to **`40.85%`** by Step 3,000, while whole-model Frobenius cosine between FJPT's layer-trusted rank-$K$ candidate ($w=4$) and exact $-\nabla_W\mathcal{L}_{\text{rel}}$ reaches **`+0.00963`** (`≈ 251×` the theoretical RMS cosine $1/\sqrt{6.79\times 10^8} \approx 3.84 \times 10^{-5}$ of an isotropic random direction, and **`16.8×`** Fixed Random DFA's `+0.00057`; held-out verify-batch cosine `+0.00119` vs. `-0.00091` for Random DFA). Normalizing each matrix to unit RMS without outside $\gamma_m$ (*Inside-RMS*) cuts alignment by `2.66×` to `+0.00362`, though absolute cosine (`0.00963`) still leaves wide headroom.
* **Readout vs. nonlinear dichotomy and spectral concentration**: The 72 linear readout projections reach `+0.01280` raw BP cosine (`+0.01130` trusted), whereas the 96 nonlinear routing/gating projections stay near `+0.00065` (`+0.00023` trusted). Forward-only confidence $\beta_m$ correlates with true per-layer BP cosine at **Pearson $r = +0.707$** and moderate **Spearman $\rho = +0.335$**, separating readout from nonlinear groups (`0.0469` vs. `0.0078` mean trust) without achieving fine-grained individual layer ranking. Furthermore, while FP64 ridge regression lowers Gram condition numbers to `615–627`, single-step spectral energy concentrates in an **effective spectral rank of `1.86–1.95`** across `168` matrices, and generalization to arbitrary unseen rank-1 perturbations remains limited (`+0.0254` hidden cosine, `-0.0520` loss-slope correlation at Step 3,000).
* **Gradient alignment loss and quadratic-model discrepancy in composite updates**: Table 3B highlights two distinct phenomena during step synthesis. First, whereas Direction 4 alone achieves `+0.009633` BP cosine on $\mathcal{B}_{\text{prop}}$ (`+0.001189` on $\mathcal{B}_{\text{ver}}$), the synthesized composite direction—whose cosine is determined by the four candidate directions and their LOO-Wiener/context-corrected multipliers $c_{t,w}$—shrinks to **`+0.000021`** (`~1/459`) on $\mathcal{B}_{\text{prop}}$ and **`+0.000039`** (`~1/30`) on $\mathcal{B}_{\text{ver}}$. Second, evaluating an 11th forward pass on the composite step reveals a substantial residual $\Delta_{\text{model}} = G_{\text{actual}} - G_{\text{pred}}$ between the separable quadratic prediction and actual realized FJPT objective gain (negative at 4 of 6 milestones; positive on `0%–16.7%` of batches). Unmeasured cross-direction Hessian terms $\sum_{i \neq j} c_{t,i} c_{t,j} D_i^\top H D_j$, higher-order nonlinearities, finite-difference and curvature estimation errors, and BFloat16 rounding can all contribute to $\Delta_{\text{model}}$.

#### Table 3C: Controlled 3,000-Step Subtractive Ablations & Paired Item-Level Statistical Tests (`MiniCPM5-1B-Base`)

| Variant (@ Step 3,000 unless noted) | 7-Task Avg | Δ Base [95% CI] | $p_{\text{boot}}$ | MMLU (Δ Base) | MMLU vs. No-Jac | BoolQ | GSM8K | WT103 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base (`777abd79`, Step 0) | 51.52% | — | — | 39.15% (—) | -0.49 pt ($p=0.18$) | 68.90% | 30.50% | 14.02 |
| Subtractive: **No Jacobian** ($B_m \equiv 0$, Rank-1) | **52.47%** | `+0.95` `[+0.53, +1.38]` | `<1e-4` | 39.64% (`+0.49`) | — | **70.70%** | **35.00%** | **14.21** |
| Subtractive: **Fixed Random DFA** @ 2,000 | 52.73% | `+1.22` `[+0.77, +1.67]` | `<1e-4` | 41.65% (`+2.50`) | `+2.01 pt` ($p<10^{-6}$) | 70.70% | 29.00% | 14.40 |
| Subtractive: **Fixed Random DFA** @ 3,000 | 52.34% | `+0.82` `[+0.35, +1.30]` | `0.0010` | 40.58% (`+1.43`) | `+0.94 pt` ($p=0.007$) | 69.57% | 25.50% | 14.52 |
| Subtractive: **No Annealing** ($L \equiv 2.0$) | 52.15% | `+0.63` `[+0.17, +1.10]` | `0.0070` | **41.84%** (**`+2.69`**) | **`+2.20 pt`** ($p<10^{-6}$) | 67.34% | 26.00% | 15.00 |
| **FJPT Full** (Seed 1, `20261129`) | 51.79% | `+0.27` `[-0.21, +0.76]` | `0.272` | 40.97% (`+1.82`) | `+1.33 pt` ($p=1.2\times 10^{-5}$) | 66.05% | 27.00% | 14.88 |
| **FJPT Full** (Seed 2, `20261130`) | 51.98% | `+0.46` `[+0.03, +0.89]` | `0.039` | 41.37% (`+2.22`) | `+1.73 pt` ($p<10^{-6}$) | 68.81% | 24.50% | 14.72 |

* **High-rank credit assignment vs. rank-1 exploration and fixed random feedback on MMLU**: Disabling $B_m$ (*No Jacobian*, which also switches Direction 4 from rank-128 to rank-1 and halts Oja subspace tracking) leaves MMLU nearly unchanged at `39.64%` (`+0.49 pt` over Base, `+69` net items, $p=0.176$). High-rank credit-assignment variants significantly improve MMLU accuracy over *No Jacobian* (`+1.33 pt` on Seed 1, $p = 1.2 \times 10^{-5}$; `+1.73 pt` on Seed 2, $p < 10^{-6}$; `+2.20 pt` for *No Annealing* at `41.84%`, $p < 10^{-6}$; note that MMLU accuracy gains do not separate new factual storage from improved readout of pretrained representations). However, *Fixed Random DFA* also reaches **`41.65%`** MMLU at Step 2,000—exceeding both annealed FJPT Full seeds at Step 3,000—before easing to `40.58%` at Step 3,000 (where Seed 1's `+0.39 pt` lead is non-significant at $p = 0.273$, while Seed 2 leads by `+0.79 pt` at $p = 0.013$ and *No Annealing* by `+1.26 pt` at $p = 2.1 \times 10^{-4}$). Thus higher gradient alignment has not yet translated into broad downstream superiority.
* **Rank-1 propose–verify filtering vs. high-rank calibration trade-offs**: *No Jacobian* achieves the highest Step-3,000 unweighted 7-task macro-average (**`52.47%`**, `+0.95 pt`, $p_{\text{boot}} < 10^{-4}$), minimal PPL drift (`14.21`, `+1.3%`), and `35.00%` GSM8K (`+4.50 pt`; `36.00%` at 2k), beating FJPT Full Seed 1 on the unweighted 7-task macro-average by `+0.68 pt` ($p_{\text{boot}} = 0.0076$; pooled 32,669-item wins `+1,820` vs. `+1,832`, $p_{\text{McNemar}} = 0.856$), while *Fixed Random DFA* peaks at `52.73%` at 2k (`52.34%` at 3k). A plausible mechanistic hypothesis consistent with Table 3A is that applying high-rank updates concentrated in linear readout projections while upstream routing/gating projections remain poorly aligned perturbs binary and 4-shot calibration (BoolQ and GSM8K) and inflates PPL (`14.72–15.00`); direct pathway-selective intervention experiments are needed to verify this causally.
* **Cosine annealing and 22 GB `mmap` profile**: *No Annealing* outperforms annealed Seed 1 at Step 3,000 on both 7-task average (`52.15%` vs. `51.79%`, `+0.36 pt`, $p_{\text{boot}} = 0.028$, McNemar $p = 2.4 \times 10^{-4}$) and MMLU (`41.84%`, `+0.87 pt`, $p = 0.0039$). Under `--vram-cap-gb 22 --master-mmap-dir --probe-batch 2`, 1B peak reserved VRAM drops from `8.65–8.75 GB` to **`4.89 GB`** (`2.72 GB` disk `mmap`, peak host RSS `2.85 GB` [`+0.81 GB`], `3.22 s/step`).

---

## 6. Limitations and Future Directions

1. **Composite step synthesis and quadratic-model residual**: Although Direction 4 achieves `16.8×` stronger gradient cosine than Random DFA, synthesizing the step from four separately probed directions markedly attenuates composite gradient alignment, and realized 11th-pass objective change diverges from the separable quadratic prediction ($\Delta_{\text{model}}$ in Table 3B, potentially reflecting unmeasured interaction curvature $D_i^\top H D_j$, higher-order terms, finite-difference/curvature noise, and BFloat16 rounding). Directly verifying or line-searching the synthesized composite candidate with an additional forward pass is an immediate priority.
2. **Cross-layer identifiability (`eff. rank ≈ 1.95`) and nonlinear pathway credit assignment**: Simultaneous multi-layer probing concentrates single-step spectral energy into roughly two effective dimensions with weak unseen-probe generalization, and diagonal-in-time surrogates achieve near-zero alignment through Softmax attention and SwiGLU gates (`q/k/gate/up`). Propagating local analytical block pullbacks inside each block while estimating fewer inter-block operators online could sharpen both identifiability and nonlinear credit assignment.
3. **External optimizer baselines, base-anchored KL, and corpus/seed scope**: Matched-corpus comparisons on 1B–4B against external ZO methods (MeZO, LOZO/LOZO+, AGZO) and KL-regularized LoRA remain necessary to establish relative efficiency (`10` forward passes/step `≈ 5×` unique tokens). Anchor KL also references the current checkpoint $p_{0,b}$ rather than the frozen base $p_{\text{base}}$, permitting cumulative drift. Evaluating larger seed counts and releasing self-contained corpus rebuild pipelines beyond surface 13-gram screening ([REPRODUCIBILITY_AND_CODE_AUDIT.md](../docs/REPRODUCIBILITY_AND_CODE_AUDIT.md)) will further strengthen reproducibility.

---

## 7. Conclusion

We presented **FJPT (Forward Jacobian Post-Training)**, a forward-only post-training framework for causal language models that learns low-rank effective Jacobian surrogates online from orthogonalized antithetic finite-difference probes and trace-regularized FP64 ridge regression, without automatic differentiation, backpropagation, or inference-time adapters. Across 1B Dense, 3.7B Dense, and 4B Hybrid Gated DeltaNet models on a decontaminated 29-source corpus, FJPT keeps general language modeling perplexity within `3.3%`–`6.1%` of pretrained bases while producing modest multi-task gains on 1B (two-seed mean `+0.37 pt`; Seed 2 `+0.46 pt`, $p_{\text{boot}} = 0.039$) and 3.7B (`+0.30 pt`). Oracle backpropagation and 11th-pass diagnostics show that high-rank credit assignment with online Jacobian surrogates acquires `16.8×` stronger gradient alignment than fixed random feedback, self-calibrates coarse layer trust ($r = +0.707$), and improves MMLU accuracy over rank-1 exploration (`+1.82`–`+2.69 pt` vs. `+0.49 pt`), while transparently isolating the three bottlenecks—cross-layer spectral concentration, nonlinear routing/gating blindness, and composite step attenuation—that currently constrain downstream capability gains.

Perhaps the most compelling open question for the further development of FJPT is whether more accurate online Jacobian estimation can enable sustained improvements in model capabilities. Improved Jacobian estimates could facilitate more precise credit assignment and coordinated parameter updates. These updates, in turn, alter the internal structure of the model, prompting FJPT to re-estimate the evolving Jacobians. If this adaptive cycle can operate stably, models may be able to continually acquire new capabilities over 10,000, 100,000, or even more training steps, entirely without backpropagation.

This possibility remains unexplored in the present study. By releasing our implementation and experimental results, we invite the research community to develop more accurate online Jacobian estimation mechanisms, improve credit assignment through nonlinear computational pathways, and investigate sustained capability acquisition over extended training horizons.

---

## References

* Caillon, P., Fagnou, E., Delattre, B., & Allauzen, A. (2026). Scaling direct feedback learning with Jacobian alignment guarantees (GrAPE). *ICLR 2026*.
* Chen, Y., Zhang, Y., Cao, L., Yuan, K., & Wen, Z. (2025). Enhancing zeroth-order fine-tuning for language models with low-rank structures (LOZO). *ICLR 2025*.
* Fang, J., Jin, C., Man, T., Chang, Y., & Gu, B. (2026). LOZO+: Provably efficient zeroth-order fine-tuning via greedy low-rank subspace selection. *ICML 2026*.
* Fournier, L., Rivaud, S., Belilovsky, E., Eickenberg, M., & Oyallon, E. (2023). Can forward gradient match backpropagation? *ICML 2023*.
* Hinton, G. (2022). The Forward-Forward algorithm: Some preliminary investigations. *arXiv:2212.13345*.
* Hu, E. J., et al. (2022). LoRA: Low-rank adaptation of large language models. *ICLR 2022*.
* Kirk, R., et al. (2024). Understanding the effects of RLHF on LLM generalisation and diversity. *ICLR 2024*.
* Lansdell, B. J., Prakash, P. R., & Kording, K. P. (2020). Learning to solve the credit assignment problem. *ICLR 2020*.
* Lee, Y., & Lee, S. (2026). Enabling fine-tuning of direct feedback alignment via feedback-weight matching. *ICLR 2026*.
* Lillicrap, T. P., et al. (2016). Random synaptic feedback weights support error backpropagation for deep learning. *Nature Communications*, 7, 13276.
* Lin, W., Jiang, Y., Song, Q., Xiang, Q., & Xu, H. (2026). AGZO: Activation-guided zeroth-order optimization for LLM fine-tuning. *ICML 2026*.
* Malladi, S., et al. (2023). Fine-tuning language models with just forward passes (MeZO). *NeurIPS 2023*.
* Nesterov, Y., & Spokoiny, V. (2017). Random gradient-free minimization of convex functions. *Foundations of Computational Mathematics*, 17(2), 527–566.
* Nøkland, A. (2016). Direct feedback alignment provides learning in deep neural networks. *NeurIPS 2016*.
* Ouyang, L., et al. (2022). Training language models to follow instructions with human feedback. *NeurIPS 2022*.
* Ren, M., Kornblith, S., Liao, R., & Hinton, G. (2023). Scaling forward gradient with local losses. *ICLR 2023*.
* Spall, J. C. (1992). Multivariate stochastic approximation using a simultaneous perturbation gradient approximation. *IEEE TAC*, 37(3), 332–341.
* Yang, S., Kautz, J., & Hatamizadeh, A. (2025). Gated Delta networks: Improving Mamba2 with delta rule. *ICLR 2025*.
* Yu, Z., Zhou, P., Wang, S., Li, J., Tian, M., & Huang, H. (2025). Zeroth-order fine-tuning of LLMs in random subspaces (SubZero). *ICCV 2025*.
* Zhao, J., et al. (2024). GaLore: Memory-efficient LLM training by gradient low-rank projection. *ICML 2024*.
