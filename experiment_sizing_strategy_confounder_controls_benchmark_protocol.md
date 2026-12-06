# Experiment Sizing Strategy, Confounder Controls & Benchmark Protocol

**Purpose:** Define exact model sizing rules, confounder mitigations, compute budgets, and evaluation scorecards so an autonomous coding/R&D agent can execute fair, reproducible comparisons both **across** architectural families (`B`, `A`, `P`, `M`) and **within** each family (loop counts $r \in \{2, 3, 4\}$, sticky block depths $B \in \{2, 4, 8\}$, and intra-expert sharing ratios $\alpha \in \{0.50, 0.75\}$).

---

## 1. Primary Sizing Anchor & The Two Confounders

The primary experimental anchor is **Total Unique Non-Embedding Parameters ($P_{\text{unique, non-emb}}$)**. Anchoring on unique stored weights directly measures what matters for local VRAM capacity and factual recall per stored byte, while excluding vocabulary embeddings that would otherwise dominate parameter counts at proxy scales ($16\text{k} \times 512 = 8.39\text{M}$ parameters).

However, looped, partially shared, and sparse MoE architectures decouple three budgets that scale together in vanilla dense Transformers:
1. **Unique Non-Embedding Parameters ($P_{\text{unique, non-emb}}$)** $\to$ VRAM footprint and raw memorization ceiling.
2. **Active Non-Embedding Parameters ($P_{\text{active, non-emb}}$)** $\to$ per-token FLOPs and training wall-clock time.
3. **Batch-1 Decode VRAM Bytes Read** $\to$ real single-stream inference latency.

Using $P_{\text{unique, non-emb}}$ naively without guardrails creates **two confounders** that the agent must actively control:

### Confounder A: The Iso-Unique Training-FLOP Trap
If the agent fixes $P_{\text{unique, non-emb}}$ and trains a $1\times$ vanilla model (`B0`) and a $3\times$ looped model (`A1-3x`) on the same $500\text{M}$ tokens, the $3\times$ looped model consumes $\approx 2.33\times$ more training FLOPs. Comparing them only at fixed token count conflates architectural merit with extra training compute.

* **Mandatory Fix (Dual-Axis WSD Checkpointing — Zero Wasted Runs):**
  Train every variant with a **Warmup-Stable-Decay (WSD)** learning rate schedule on the exact same pre-tokenized dataset order, and evaluate every run at **two matched checkpoints**:
  1. **Iso-FLOP Checkpoint:** Trigger a short validation evaluation (and optional cooldown branch) when cumulative training compute $C = 6 P_{\text{active, total}} D$ hits the shared reference budget $C_{\text{ref}}$ (equal RX 6600 wall-clock hours across all runs).
  2. **Iso-Token Checkpoint:** Evaluate at the fixed token budget $D_{\text{target}}$ (e.g., $500\text{M}$ tokens) to measure maximum quality extracted from a fixed stored-weight budget and dataset.

### Confounder B: Dense vs. Sparse MoE Active-FLOP Mismatch
At an identical $P_{\text{unique, non-emb}}$ anchor, a dense $3\times$-looped model activates all stored weights multiple times ($P_{\text{active}}$ is high), whereas an iso-unique sparse MoE (`M2`, `M3a`, `M3b`) activates only its top-$k$ experts per pass ($P_{\text{active}}$ is much lower).

* **Mandatory Fix (Bracketed Controls):**
  * Evaluate all variants (`B0`, `A1`, `A2`, `A3`, `P1`, `P2`, `M2`, `M3a`, `M3b`) at the **exact same $P_{\text{unique, non-emb}}$ anchor** so VRAM capacity and factual recall per unique weight are directly comparable.
  * Include **`B1` (Iso-Active Dense Ceiling)** at matched $L_{\text{eff}}$ and active FLOPs as the dense upper bound.
  * Include **`M0` (Standard Per-Layer MoE)** matched to `M2`'s active FLOPs (and optionally an iso-active `M2` variant in Phase 2) so sticky MoE is benchmarked against both dense models and standard MoE.

---

## 2. Four Hard Rules for Autonomous Agent Execution

Encode these four constraints directly into the agent's task specification:

1. **Lock Width & Match Non-Embedding Unique Params Within $\pm 2\%$:**
   Never let the agent change `d_model`, `head_dim`, GQA ratio, tokenizer, or boundary layers to hit a parameter target. Lock `d_model = 512`, `n_heads = 8`, `n_kv_heads = 2`, `vocab_size = 16384` (tied), and 2 unshared boundary layers (1 prelude + 1 coda) across the entire Stage 2 suite. Hit the $P_{\text{unique, non-emb}}$ anchor strictly by solving for physical core layers, LoRA rank $r$, shared/private FFN split, or MoE expert width $d_{\text{exp}}$. Include all per-pass gates, LoRAs, and routers inside the unique core budget.
2. **Never Rank by a Single Leaderboard — Generate 3 Mandatory Pareto Plots:**
   Every evaluation report must plot Validation Loss (BPB) and Factual Recall against three separate x-axes:
   * (a) **Unique Non-Embedding Parameters ($P_{\text{unique, non-emb}}$)**
   * (b) **Cumulative Training FLOPs ($C = 6 P_{\text{active, total}} D$)**
   * (c) **Deploy-Scale Batch-1 Decode Weight+KV Bytes/Token** (computed analytically and verified at Stage 0 $d_{\text{deploy}} \in \{1024, 1536\}$)
3. **Require Both Iso-FLOP and Iso-Token Metrics:**
   Every Stage 2 run must log validation loss, synthetic biography recall, and natural/multi-hop QA at both the shared Iso-FLOP mark and the final Iso-Token mark.
4. **Two-Phase Sweep Capping (Protect Local RX 6600 Time):**
   * **Phase 2A (Cross-Family Screening):** Run one representative configuration per family at $L_{\text{core, eff}} = 12$ (`B0`, `B1`, `A1-3x`, `A2-3x`, `P1-S3`, `P2-a50`, `M2-B4`, `M3a-B4-a50`, `M3b-B4`).
   * **Phase 2B (Within-Family Depth & Sharing Sweeps):** Sweep loop factors ($r \in \{2, 3, 4\}$), sticky block depths ($B \in \{2, 4, 8\}$), and intra-expert sharing ratios ($\alpha \in \{0.50, 0.75\}$) **only** inside the top 2-3 Pareto-winning families from Phase 2A.

---

## 3. Stage 2 Reference Sizing Table & Closed-Form Parameter Solver

### Locked Geometry Constants (`d_model = 512`)
* `d_model = 512`, `n_heads = 8` (`head_dim = 64`), `n_kv_heads = 2` (4:1 GQA), `d_ff = 1408` ($2.75 d_{\text{model}}$, multiple of 128).
* **Single Dense Attention Module:** $W_Q (512^2) + W_K (512 \times 128) + W_V (512 \times 128) + W_O (512^2) = 655,360$ params ($\approx 0.655\text{M}$).
* **Single Dense SwiGLU FFN Module:** $3 \times 512 \times 1408 = 2,162,688$ params ($\approx 2.163\text{M}$).
* **Single Full Dense Layer ($P_{\text{layer}}$):** $2,818,048$ params ($\approx 2.818\text{M}$).
* **Unshared Boundaries (1 Prelude + 1 Coda):** $2 \times 2.818\text{M} = 5.636\text{M}$.
* **Target Unique Core Budget ($P_{\text{core, target}}$):** $4 \times 2.818\text{M} = \mathbf{11.272\text{M}}$.
* **Locked Non-Embedding Unique Anchor ($P_{\text{unique, non-emb}}$):** $5.636\text{M} + 11.272\text{M} = \mathbf{16.91\text{M}}$ ($\pm 2\%$ tolerance: $16.57\text{M}$ to $17.25\text{M}$).
* **Tied 16,384 Vocabulary Embeddings:** $8.389\text{M}$ (giving $\mathbf{25.30\text{M}}$ total unique parameters).

### Closed-Form Solver Rules for the Agent

Given `core_budget = 11,272,192` parameters (excluding negligible RMSNorm weights):

* **Track A (`A1`, `A2`, `A3`):** Instantiate $m = 4$ physical core layers ($11.27\text{M}$). Sweep $r \in \{2, 3, 4\}$ with `diff_mode = "gates"` (adds $< 0.02\text{M}$). If using `diff_mode = "lora"`, reduce physical layers to $m = 3$ and solve LoRA rank $r$ across $12$ passes so total core hits $11.27\text{M} \pm 2\%$.
* **Track P (`P1` — Pinned Trunk + Streamed LoRA, $S = 3$ bands, 12 effective core layers):**
  3 shared trunks use $3 \times 2.818\text{M} = 8.454\text{M}$, leaving $2.818\text{M}$ for 12 per-layer LoRAs (or $\approx 235\text{k}$ params/layer). Applying LoRA to $Q, K, V, \text{up}, \text{gate}, \text{down}$ (keeping $W_O$ shared or budgeted separately), solve:
  $$r = \left\lfloor \frac{\text{budget}_{\text{lora, per-layer}}}{2 d_{\text{model}} + 2(d_{\text{model}} + d_{\text{kv}}) + 3(d_{\text{model}} + d_{\text{ff}})} \right\rfloor \approx \left\lfloor \frac{235,000}{8,064} \right\rfloor \approx 28 \;\text{(use } r = 24 \text{ or } 32\text{)}$$
* **Track P (`P2` — Parallel Shared + Private FFN, $S = 3$ bands, 12 effective core layers):**
  With 3 block-shared attention modules ($1.966\text{M}$), remaining FFN budget is $9.306\text{M}$. For shared fraction $\alpha \in \{0.50, 0.75\}$, solve active FFN width $d_{\text{ff, act}}$:
  $$3 d_{\text{model}}\, d_{\text{ff, act}} \big(S\alpha + L_{\text{core, eff}}(1 - \alpha)\big) = 9,306,000$$
  * At $\alpha = 0.50$: $d_{\text{ff, act}} = 9,306,000 / (1536 \times 7.5) \approx 808$ (round to $d_{\text{shared}} = 416$, $d_{\text{priv}} = 384$; or keep full $d_{\text{ff}} = 1408$ with $\alpha = 0.75$ and $S = 1$ trunk: $3 \times 512 \times 1408 \times (0.75 + 12 \times 0.25) = 8.11\text{M}$!).
* **Track M (`M2` — Pure Sticky MoE, $N_B = L_{\text{core, eff}} / B$ blocks, `attn_mode = "block_shared"`):**
  Subtract $N_B$ shared attention modules ($N_B \times 0.655\text{M}$) from `core_budget` to get `expert_budget`. Given $E$ experts per block (default $E = 8$, top-$k = 2$), solve expert intermediate width $d_{\text{exp}}$ (rounded to nearest multiple of 32):
  $$d_{\text{exp}} = \text{round}_{32}\!\left(\frac{\text{expert\_budget}}{N_B \cdot E \cdot 3 d_{\text{model}}}\right)$$
  * *Check for `M2-B4` ($N_B = 3, E = 8$):* `expert_budget` $= 9.306\text{M} \implies d_{\text{exp}} = 256$ ($3 \times 8 \times 3 \times 512 \times 256 = 9.437\text{M}$; total unique non-emb $= \mathbf{17.04\text{M}}$, within $+0.8\%$).
* **Track M (`M3a` — Partially-Shared Sticky MoE, Parallel Intra-Expert Split):**
  Given $N_B$ blocks of depth $B$, $E$ experts per block, and intra-expert sharing ratio $\alpha \in \{0.50, 0.75\}$, solve active expert width $d_{\text{exp}} = d_{\text{shared}} + d_{\text{priv}}$:
  $$d_{\text{exp}} = \text{round}_{32}\!\left(\frac{\text{expert\_budget}}{N_B \cdot E \cdot 3 d_{\text{model}} \cdot \big(\alpha + B(1 - \alpha)\big)}\right)$$
  Set $d_{\text{shared}} = \text{round}_{32}(\alpha \, d_{\text{exp}})$ and $d_{\text{priv}} = \text{round}_{32}((1 - \alpha)\, d_{\text{exp}})$.
  * *Check for `M3a-B4-a50` ($N_B = 3, B = 4, \alpha = 0.50, E = 6$, top-$2$):* $\alpha + B(1 - \alpha) = 2.5$. Using $d_{\text{shared}} = 64, d_{\text{priv}} = 64$ ($d_{\text{exp}} = 128$), unique expert params $= 3 \times 6 \times 3 \times 512 \times (64 + 4 \times 64) = 8.847\text{M}$; adding $3$ shared attention blocks ($1.966\text{M}$) + boundaries ($5.636\text{M}$) gives $\mathbf{16.45\text{M}}$ (or $d_{\text{shared}} = 80, d_{\text{priv}} = 64$ for $\mathbf{16.89\text{M}}$ exact match!).
  * *Check for `M3a-B4-a75` ($N_B = 3, B = 4, \alpha = 0.75, E = 8$, top-$2$):* $\alpha + B(1 - \alpha) = 1.75$. Using $d_{\text{shared}} = 112, d_{\text{priv}} = 32$ ($d_{\text{exp}} = 144$), unique expert params $= 3 \times 8 \times 3 \times 512 \times (112 + 4 \times 32) = 8.847\text{M}$ (or $d_{\text{shared}} = 128, d_{\text{priv}} = 32 \implies 9.437\text{M}$, total $\mathbf{17.04\text{M}}$).
* **Track M (`M3b` — Partially-Shared Sticky MoE, Expert-Local Pass LoRA):**
  Allocate $\approx 85\%$ of `expert_budget` to pinned expert bases ($d_{\text{exp}} = 224$ for $N_B=3, E=8$) and $\approx 15\%$ to per-(expert, pass) LoRA adapters ($r = 8$ or $12$ on `up`, `gate`, `down`).

### Summary Sizing Comparison Table (Phase 2A Bracket at `d_model = 512`)

| Variant | $L_{\text{eff}}$ | Unique Non-Emb (M) | Active Non-Emb (M) | Active Total w/ Emb (M) | Iso-Token Budget (M tok) | Iso-FLOP Budget (M tok, anchored to `A1-3x` @ 500M) | Deploy-Scale Weight Read Ratio (vs. `B1`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **B0** (Iso-Unique Vanilla) | 6 | **16.91** | 16.91 | 25.30 | 500 | 945 | $0.43\times$ |
| **A1-3x** (Local Loop $3\times$) | 14 | **16.91** | 39.45 | 47.84 | 500 | 500 | $0.43\times$ (L2 hit) |
| **A2-3x** (Block Loop $3\times$) | 14 | **16.91** | 39.45 | 47.84 | 500 | 500 | $1.00\times$ (block $>$ L2) |
| **A3-2x2** (Hybrid Nested) | 18 | **16.91** | 50.72 | 59.11 | 500 | 405 | $0.57\times$ (inner L2 hit) |
| **P1-S3** (Pinned + LoRA) | 14 | **16.91** | 39.45 | 47.84 | 500 | 500 | $0.43\times$ (trunks pinned) |
| **P2-a75** (Shared/Priv FFN) | 14 | **16.91** | 39.45 | 47.84 | 500 | 500 | $0.50\times$ |
| **M2-B4** (Pure Sticky MoE) | 14 | **17.04** | 22.94 | 31.33 | 500 | 763 | $0.25\times$ (sticky L2 hit) |
| **M3a-B4-a75** (Partial Sticky MoE) | 14 | **17.04** | 18.77 | 27.16 | 500 | 881 | $0.26\times$ (75% pinned) |
| **M3b-B4-r8** (Sticky MoE + Exp LoRA) | 14 | **16.95** | 22.05 | 30.44 | 500 | 786 | $0.26\times$ (base pinned) |
| **B1** (Iso-Active Ceiling) | 14 | 39.45 | **39.45** | 47.84 | 500 | 500 | $1.00\times$ |
| **M0** (Standard MoE Control) | 14 | 51.20 | **22.94** | 31.33 | 500 | 763 | $0.58\times$ (re-fetches every L) |

---

## 4. Staged Execution Pipeline & Hardware Decoupling

Because training is **compute-bound** while single-stream decoding is **memory-bandwidth-bound**, strictly decouple hardware timing tests from representation quality tests:

| Stage | Objective | Model Width & Data | Pass Gate to Advance |
| --- | --- | --- | --- |
| **Stage 0: Untrained Cache & Decode Benchmark** | Measure real batch-1 `tok/s` and verify RX 6600 32 MB Infinity Cache hit vs. eviction cliff | Random weights at $d_{\text{model}} \in \{512, 1024, 1536, 2048\}$; contexts $T \in \{512, 4096\}$; both `separate` and `shared_melt` KV modes | Confirm `A1`, `P1`, `M2`, `M3a`, `M3b` beat depth-matched `B1` (and `M2`/`M3` beat `M0`) in batch-1 `tok/s` at $d \ge 1024$ |
| **Stage 1: Stability & Gradient Smoke Test** | Verify no NaNs, norm drift, or MoE router collapse | $d_{\text{model}} = 384$, $\approx 10\text{M}$ unique params, $50\text{M}$ tokens of `TinyStories` ($\approx 20$-$40\text{ min}$/run) | Smooth loss convergence, stable QK-Norm, balanced MoE routing entropy |
| **Stage 2: Core Quality & Factual Recall Ablation** | Full Phase 2A cross-family comparison + Phase 2B within-family sweeps | Locked `d_model = 512`, $16.9\text{M}$ unique non-emb anchor on `FineWeb-Edu (sample-10BT)` ($\approx 3$-$7\text{ hrs}$ overnight/run) | Clear Pareto dominance over `B0` (and competitive quality/byte vs. `B1` and `M0`) |
| **Stage 3: Cloud Scale-Up** | Verify winning architectures hold at realistic depth and width | $150\text{M}$-$350\text{M}$ active params, $3\text{B}$-$7\text{B}$ tokens (limited cloud credits) | Advance **only** top 1-2 Stage 2 Pareto winners alongside `B0` and `B1` controls |

---

## 5. Locked Training Hyperparameters & RX 6600 ROCm Setup

* **ROCm Environment (Linux):** Export `HSA_OVERRIDE_GFX_VERSION=10.3.0` for `gfx1032` PyTorch ROCm support.
* **Precision & Attention:** **FP16 mixed precision** with `torch.amp.GradScaler` (avoid BF16 fallback on RDNA 2); use native `torch.nn.functional.scaled_dot_product_attention`.
* **Dataset Pipeline:** Pre-tokenize the first $\approx 1.2\text{B}$ tokens of `FineWeb-Edu (sample-10BT)` once using the 16k BPE tokenizer into memory-mapped `uint16` binary shards (`train_*.bin`, `val.bin`). Lock identical PRNG seed and batch sampling order across all runs.
* **Optimizer & Batching:** `AdamW` ($\beta_1 = 0.9$, $\beta_2 = 0.95$, $\epsilon = 10^{-8}$, weight decay $0.1$ on 2D weights only, grad clip $1.0$). Micro-batch size $8$-$16$ at context length $512$ with gradient accumulation to **$65,536$ or $131,072$ tokens/step**.
* **WSD Learning Rate Schedule:**
  * Linear warmup over first $2\%$ of steps to peak LR (tune once on `B0`/`B1`, typically $6 \times 10^{-4}$ to $1 \times 10^{-3}$).
  * Constant plateau across the middle phase; save checkpoint at the **Iso-FLOP** mark and run a short $10\%$ linear decay cooldown branch from that checkpoint to record clean Iso-FLOP validation metrics without halting the main run.
  * Linear decay to $0$ over the final $15\%$ of the **Iso-Token** budget.

---

## 6. Evaluation Scorecard, Internal Diagnostics & Results Log

### 4-Axis Evaluation Protocol
1. **Hardware Efficiency (Stage 0 at $d \in \{1024, 1536\}$):** Measured batch-1 `tok/s` at $T = 512$ and $T = 4096$, analytical VRAM bytes read per token (weights + KV), and active working-set size vs. 32 MB L2.
2. **Core Language Modeling (Stage 2):** Held-out `FineWeb-Edu` validation loss (nats/token and bits-per-byte) at both **Iso-FLOP** and **Iso-Token** checkpoints.
3. **Factual Recall & Reasoning Split (Testing the Unique-Parameter Hypothesis):**
   * *Incompressible Synthetic Recall:* Mix a small controlled set of synthetic random-attribute biographies (e.g., 5k-20k fictional profiles with random birthdates, cities, employers) into training or a controlled fine-tune probe; measure **exact-match recall converted to bits per unique non-embedding parameter** (tests the $\approx 2$ bits/param ceiling).
   * *Real-World & Paraphrased / Multi-Hop Recall:* Evaluate natural QA, paraphrased retrieval of synthetic facts, and 2-hop composition queries to test whether cross-layer de-duplication and iterative depth beat `B0` per unique parameter.
4. **Internal Health Diagnostics (Log Every 500 Steps):**
   * **Shared vs. Private Branch Norm Ratio:** $\Vert y_{\text{priv}, \ell} \Vert / \Vert y_{\text{shared}, \ell} \Vert$ for `P1`, `P2`, `M3a`, and `M3b` (checks if layers use the shared trunk or route around it).
   * **Cross-Layer Shared Gradient Cosine Similarity:** Cosine similarity of gradients flowing into the same shared weight matrix from early vs. late passes (detects gradient conflict).
   * **MoE Block Routing Entropy & Expert Load Balance:** Ensures no expert collapse across $B \in \{2, 4, 8\}$ blocks.

### Experiment Results Log Template

| Run ID | Config Code | Unique Non-Emb (M) | Active Non-Emb (M) | Stage 0 `tok/s` ($d=1024, T=512$) | Stage 0 `tok/s` ($d=1024, T=4096$) | Val Loss (Iso-FLOP) | Val Loss (Iso-Token) | Synth Bio (bits/param) | Paraphrase / 2-Hop QA | Mean Grad Cos / Branch Ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `run_001` | `B0` | 16.91 | 16.91 |  |  |  |  |  |  |  |
| `run_002` | `B1` | 39.45 | 39.45 |  |  |  |  |  |  |  |
| `run_003` | `A1-3x` | 16.91 | 39.45 |  |  |  |  |  |  |  |
| `run_004` | `A2-3x` | 16.91 | 39.45 |  |  |  |  |  |  |  |
| `run_005` | `A3-2x2` | 16.91 | 50.72 |  |  |  |  |  |  |  |
| `run_006` | `P1-S3` | 16.91 | 39.45 |  |  |  |  |  |  |  |
| `run_007` | `P2-a75` | 16.91 | 39.45 |  |  |  |  |  |  |  |
| `run_008` | `M0` | 51.20 | 22.94 |  |  |  |  |  |  |  |
| `run_009` | `M2-B4` | 17.04 | 22.94 |  |  |  |  |  |  |  |
| `run_010` | `M3a-B4-a50` | 16.89 | 17.92 |  |  |  |  |  |  |  |
| `run_011` | `M3a-B4-a75` | 17.04 | 18.77 |  |  |  |  |  |  |  |
| `run_012` | `M3b-B4-r8` | 16.95 | 22.05 |  |  |  |  |  |  |  |