# Looped, Partially Shared & Sticky MoE Architecture Specification

**Core Objective:** Maximize model quality (language modeling, multi-hop reasoning, and real-world factual recall per unique stored parameter) per **VRAM byte read during batch-1 autoregressive decoding**, exploiting on-chip L2/SRAM cache residency to convert memory-wait cycles into useful compute.

**Reference Local Hardware Target:** AMD Radeon RX 6600 (`gfx1032`, 8 GB GDDR6, 224 GB/s VRAM bandwidth, **32 MB Infinity Cache**, 17.86 TFLOPs peak FP16).

---

## 1. Shared Backbone Invariants (Mandatory Across All Variants)

To isolate architectural sharing effects from implementation noise, every variant must share the same base primitives:

* **Boundary Layers Unshared:** Keep **Prelude (first 1 layer)** and **Coda (last 1 layer)** fully unshared and unlooped across all models to prevent token-embedding and logit-unembedding subspace conflict (can be scaled to 2 prelude + 2 coda at Stage 3 cloud scale).
* **Normalization & Position Encoding:** Pre-norm **RMSNorm**, **RoPE**, and mandatory **QK-Norm** (essential for preventing attention-logit explosion when weights repeat across depths).
* **Attention & FFN Primitives:** Grouped-Query Attention (**4:1 GQA**) and **SwiGLU** feed-forward blocks.
* **Embeddings:** Tied input/output embeddings over a compact **16k BPE vocabulary**.
* **Output Projection Sensitivity:** Whenever partial sharing is used in attention (`P1`, `P2`, or attention-shared `M2`/`M3`), keep $W_O$ unshared when budget permits, as cross-layer sharing studies show $W_O$ has the highest reconstruction error.

---

## 2. Master Architecture Matrix

| ID | Track & Variant | Execution & Sharing Pattern | Loop / Sharing Sweep | Unique Weight Footprint | Batch-1 Weight VRAM Reads (Ideal L2 Hit) | Primary Hypothesis & Trade-Off |
| --- | --- | --- | --- | --- | --- | --- |
| **B0** | **Baseline: Iso-Unique Vanilla** | Unshared dense stack, shallow depth | $R = 1$ (control) | $1\times$ (anchor) | $1\times$ | Lower-bound control; every candidate must beat `B0` at matched unique weights |
| **B1** | **Baseline: Iso-Active Vanilla** | Unshared dense stack, full effective depth $L_{\text{eff}}$ | $R = 1$ (control) | $2\times$ to $4\times$ | $2\times$ to $4\times$ | Upper-bound quality ceiling at matched per-token compute |
| **A1** | **Track A: Local Layer Loop (`Sequence`)** | $L_1^{\times r_1} \to L_2^{\times r_1} \to \dots \to L_m^{\times r_1}$ | $r_1 \in \{2, 3, 4\}$ | $1 / r_1$ of `B1` core | Zero extra reads if 1 layer $\le$ L2 | Best L2 locality; risks depth saturation without per-pass gates or LoRA |
| **A2** | **Track A: Block Loop (`BRT` / `Middle-Cycle`)** | $(B_1)^{\times r_2} \to \dots \to (B_S)^{\times r_2}$, block size $k$ | $r_2 \in \{2, 3, 4\}$, $k \in \{3, 4, 6\}$ | $1 / r_2$ of `B1` core | Reloads block each pass if $k$ layers $>$ L2 | Stronger multi-layer refinement; pays full VRAM reload when block exceeds L2 |
| **A3** | **Track A: Hybrid Nested Loop** | $\big(L_1^{\times r_1} \to \dots \to L_k^{\times r_1}\big)^{\times r_2}$ | $(r_1, r_2) \in \{(2,2), (2,3), (3,2)\}$ | $1 / (r_1 r_2)$ of `B1` core | Inner passes hit L2; outer reloads $r_2\times$ | Combines L2-free local compute with outer macro-reasoning |
| **P1** | **Track P: Pinned Trunk + Streamed LoRA** | $y_\ell = W_{\text{shared}}^{(s)} x + B_\ell(A_\ell x)$ across $S$ bands | Bands $S \in \{1, 2, 3\}$; rank $r \in \{8, 16, 32\}$ | $S$ trunks + per-layer LoRAs | Trunk pinned in L2; stream only $A_\ell, B_\ell$ | Largest dense bandwidth reduction; linear deltas may limit unique factual storage |
| **P2** | **Track P: Parallel Shared + Private FFN** | $\text{FFN}_{\text{shared}}^{(s)}(x) + \text{FFN}_{\text{priv},\ell}(x)$ | Shared ratio $\alpha \in \{0.50, 0.75\}$ | $S\alpha + (1 - \alpha) L$ core FFN | Scales as $(1 - \alpha)\times$ ($2\times$ to $4\times$ cut) | Preserves non-linear private factual neurons per layer |
| **M0** | **Track M: Standard MoE (Control)** | Independent top-$k$ routed experts per layer | $E \in \{8, 16\}$, $k \in \{1, 2\}$ | High ($L \cdot E$) | Fetches $k$ new experts every layer | Strong speed/quality baseline; large total VRAM capacity |
| **M1** | **Track M: Shared-Pool MoE (`Meta-Expert`)** | Shared expert pool across block; re-routed every layer | Pool per $B \in \{2, 4, 8\}$ layers | $1 / B$ of `M0` experts | Mostly cache misses across layers | Cuts stored VRAM footprint; loses L2 locality due to per-layer re-routing |
| **M2** | **Track M: Pure Depth-Block Sticky MoE** | Route top-$k$ experts **once** per $B$-layer block; reuse 100% shared expert weights across all $B$ passes | $B \in \{2, 4, 8\}$; $k \in \{1, 2\}$; optional layer gates/LoRA | $1 / B$ of `M0` experts | Amortized $B\times$ if $k \cdot \text{size}(E) \le$ L2 | Tiny active experts fit L2 easily; maximum depth-axis amortization |
| **M3a** | **Track M: Partially-Shared Sticky MoE (Parallel Expert Split)** | Route top-$k$ experts once per $B$-layer block; each selected expert splits width into $\alpha$ pinned shared neurons + $(1 - \alpha)$ pass-specific private neurons | $B \in \{2, 4, 8\}$; $\alpha \in \{0.50, 0.75\}$; $k \in \{1, 2\}$ | Shared part $1/B$, private part per pass | Shared $\alpha$ pinned in L2; stream $(1 - \alpha)$ private slice per pass | Gives each routed expert distinct non-linear computation per pass while keeping $\alpha$ cache-resident |
| **M3b** | **Track M: Partially-Shared Sticky MoE (Expert-Local Pass LoRA)** | Route top-$k$ experts once per $B$-layer block; each selected expert has a pinned base + expert-specific, pass-specific LoRA delta | $B \in \{2, 4, 8\}$; expert LoRA $r \in \{8, 16\}$; $k \in \{1, 2\}$ | Base $1/B$ + per-(expert, pass) LoRAs | Expert base pinned in L2; stream tiny pass delta per pass | Higher bandwidth reduction than `M3a` while letting each expert specialize across passes |

---

## 3. Mathematical Formulations & Execution Semantics

### Track A — Looped Dense Layers (`A1`, `A2`, `A3`)
Given physical core layers $\{f_1, \dots, f_m\}$ and optional per-pass modulation parameters $\phi_{i, t}$ (scalar/channel residual gates or rank-$r$ LoRA deltas):

* **Local Loop (`A1`):** Each layer $i$ executes $r_1$ consecutive passes before advancing to layer $i+1$:
  $$h^{(i, t)} = f_i\!\left(h^{(i, t-1)};\, \theta_i,\, \phi_{i, t}\right), \quad t = 1, \dots, r_1$$
* **Block Loop (`A2`):** A contiguous block of $k$ layers executes sequentially and repeats $r_2$ times:
  $$h^{(b, t)} = \left(f_{b, k} \circ \dots \circ f_{b, 1}\right)\!\left(h^{(b, t-1)};\, \phi_{b, t}\right), \quad t = 1, \dots, r_2$$
* **Hybrid Nested (`A3`):** Inner local repetition of $r_1$ passes nested inside an outer block loop of $r_2$ passes, yielding $k \cdot r_1 \cdot r_2$ effective core layers from $k$ physical layers.

### Track P — Partial Cross-Layer Dense Sharing (`P1`, `P2`)
Divide the core depth into $S \in \{1, 2, 3\}$ contiguous depth bands (banded sharing prevents early syntax layers and late readout layers from fighting over a single shared matrix):

* **Additive Low-Rank Delta (`P1`):**
  $$y_\ell = \underbrace{W_{\text{shared}}^{(s)} x}_{\text{L2-pinned GEMV}} + \underbrace{B_\ell \left(A_\ell x\right)}_{\text{streamed low-rank GEMVs}}$$
  *Inference Execution Rule:* Never materialize $W_{\text{shared}}^{(s)} + B_\ell A_\ell$ in memory. Execute the shared trunk and low-rank branch separately and sum the output vectors.
* **Parallel Shared + Private FFN (`P2`):** Split intermediate SwiGLU width into $d_{\text{ff}} = d_{\text{shared}} + d_{\text{priv}}$ with sharing fraction $\alpha = d_{\text{shared}} / d_{\text{ff}}$:
  $$\text{FFN}_\ell(x) = \underbrace{\text{FFN}_{\text{shared}}^{(s)}(x)}_{\text{L2-pinned across band } s} + \underbrace{\text{FFN}_{\text{priv},\ell}(x)}_{\text{streamed per layer}}$$

### Track M — Depth-Block Sticky MoE & Intra-Expert Partial Sharing (`M2`, `M3a`, `M3b`)
Divide the core into $N_B = L_{\text{core, eff}} / B$ blocks of depth $B \in \{2, 4, 8\}$ passes. At the entrance of block $b$, a single router selects top-$k$ experts and normalized weights once for the entire block:

$$\mathcal{I}_b,\, g_b = \text{TopK}\!\left(\text{Softmax}\!\left(W_{\text{route}}^{(b)} h_{\text{in}}^{(b)}\right),\, k\right)$$

The critical distinction across `M2`, `M3a`, and `M3b` is **how each selected expert $e \in \mathcal{I}_b$ behaves across passes $t = 1, \dots, B$ inside block $b$**:

* **`M2` (100% Shared Sticky Expert across $B$ Passes):**
  The exact same expert parameters $\Theta_e$ execute on every pass $t \in \{1, \dots, B\}$ inside block $b$. Depth differentiation is handled outside the expert weights via per-pass RMSNorm, residual gates $\gamma_{b,t}$, or shared layer-level LoRA:
  $$\text{MoE}_{b, t}(x) = \gamma_{b, t} \sum_{e \in \mathcal{I}_b} g_{b, e}\, E_e(x)$$
* **`M3a` (Partially-Shared Sticky Expert — Parallel Neuron Split per Pass):**
  Each selected expert $e$ is a $B$-pass structured expert whose active intermediate width $d_{\text{exp}} = d_{\text{shared}} + d_{\text{priv}}$ is split by ratio $\alpha = d_{\text{shared}} / d_{\text{exp}}$ (e.g., $\alpha = 0.50$ means 50% shared across all $B$ passes and 50% unique to pass $t$):
  $$E_{e, t}(x) = \underbrace{E_{e, \text{shared}}(x)}_{\text{pinned in L2 for } t=1\dots B} + \underbrace{E_{e, \text{priv}}^{(t)}(x)}_{\text{streamed on pass } t}$$
  *Parameter Count of One `M3a` Expert across $B$ Passes:*
  $$P_{\text{exp, unique}} = 3 d_{\text{model}} \left(d_{\text{shared}} + B \cdot d_{\text{priv}}\right) = 3 d_{\text{model}}\, d_{\text{exp}} \big(\alpha + B(1 - \alpha)\big)$$
  *VRAM Traffic per Active Expert across $B$ Passes (Ideal L2 Hit):*
  $$\text{Bytes}_{\text{exp, block}} = \text{Bytes}\!\left(E_{e, \text{shared}}\right) + B \cdot \text{Bytes}\!\left(E_{e, \text{priv}}\right)$$
* **`M3b` (Partially-Shared Sticky Expert — Pinned Base + Per-Pass Expert LoRA):**
  Each selected expert $e$ keeps its full SwiGLU matrices $W_{e, \text{shared}}$ pinned across all $B$ passes, while applying an expert-specific, pass-specific low-rank delta $(A_{e, t}, B_{e, t})$ to its projections on pass $t$:
  $$W_{e, t}^{\text{eff}} x = \underbrace{W_{e, \text{shared}} x}_{\text{pinned in L2}} + \underbrace{B_{e, t} \left(A_{e, t} x\right)}_{\text{streamed on pass } t}$$
* **Optional Cross-Expert Shared Backbone (Orthogonal Add-On):** Any of `M2`, `M3a`, or `M3b` can optionally include 1 always-on dense shared expert $E_{\text{always}}(x)$ pinned across the block alongside the top-$k$ sticky routed experts. Keep this disabled in initial ablations (`n_shared_always = 0`) unless explicitly swept.

---

## 4. Standardized Loop & Block-Depth Sweep Schedules

For clean cross-family comparison, anchor the main comparison bracket at **$L_{\text{core, eff}} = 12$** (plus 1 prelude + 1 coda = **$14$ total effective layers**), while adding dedicated $B=8$ schedules (e.g., $L_{\text{core, eff}} = 16$, total $18$ layers) to test deep sticky blocks:

| Config Code | Family | $L_{\text{core, eff}}$ | Physical Core Structure | Pattern Notation | Ideal Core Weight Fetches (Deploy Scale) |
| --- | --- | --- | --- | --- | --- |
| `L-2x` | `A1` | 12 | 6 unique layers | $(L_1^2, L_2^2, L_3^2, L_4^2, L_5^2, L_6^2)$ | 6 layers (1 layer $\le$ L2) |
| `L-3x` | `A1` | 12 | 4 unique layers | $(L_1^3, L_2^3, L_3^3, L_4^3)$ | 4 layers (1 layer $\le$ L2) |
| `L-4x` | `A1` | 12 | 3 unique layers | $(L_1^4, L_2^4, L_3^4)$ | 3 layers (1 layer $\le$ L2) |
| `B-2x-6L` | `A2` | 12 | 6 unique layers | $(L_1 \dots L_6)^2$ | 12 layers (block $>$ L2) |
| `B-3x-4L` | `A2` | 12 | 4 unique layers | $(L_1 \dots L_4)^3$ | 12 layers (block $>$ L2) |
| `B-2x-3Lx2` | `A2` | 12 | 6 unique layers (2 bands) | $(L_1 L_2 L_3)^2 \to (L_4 L_5 L_6)^2$ | 12 layers (6 if 3 layers $\le$ L2) |
| `H-2x2` | `A3` | 12 | 3 unique layers | $(L_1^2 \to L_2^2 \to L_3^2)^2$ | 6 layers (inner L2 hit, outer $2\times$) |
| `H-3x2` | `A3` | 18 | 3 unique layers | $(L_1^3 \to L_2^3 \to L_3^3)^2$ | 6 layers (inner L2 hit, outer $2\times$) |
| `P1-S3-r16` | `P1` | 12 | 3 trunks + 12 LoRAs | 3 bands $\times$ 4 layers/band | 3 trunks + 12 tiny LoRAs |
| `P2-a50` | `P2` | 12 | 3 shared trunks + 12 private slices | $\alpha = 0.50$ FFN split | 3 shared trunks + 12 half-FFNs |
| `M2-B2` | `M2` | 12 | 6 blocks of $B=2$ passes | Route every 2 layers | 6 expert fetches ($2\times$ amortized) |
| `M2-B4` | `M2` | 12 | 3 blocks of $B=4$ passes | Route every 4 layers | 3 expert fetches ($4\times$ amortized) |
| `M2-B8` | `M2` | 16 | 2 blocks of $B=8$ passes | Route every 8 layers | 2 expert fetches ($8\times$ amortized) |
| `M3a-B4-a50` | `M3a` | 12 | 3 blocks of $B=4$, 50% intra-expert shared | Route every 4L; 50% pinned + 50% pass-private | 3 shared expert fetches + 12 private slices |
| `M3a-B4-a75` | `M3a` | 12 | 3 blocks of $B=4$, 75% intra-expert shared | Route every 4L; 75% pinned + 25% pass-private | 3 shared expert fetches + 12 quarter slices |
| `M3a-B8-a50` | `M3a` | 16 | 2 blocks of $B=8$, 50% intra-expert shared | Route every 8L; 50% pinned + 50% pass-private | 2 shared expert fetches + 16 private slices |
| `M3b-B4-r16` | `M3b` | 12 | 3 blocks of $B=4$, expert-local pass LoRA | Route every 4L; pinned expert + pass LoRA | 3 expert fetches + 12 tiny expert LoRAs |

---

## 5. Orthogonal Design Knobs (Must Be Explicitly Set in Every Run Config)

1. **Per-Pass Differentiation Mechanism (Track A and `M2`):**
   * `diff_mode = "none"`: Pure parameter tying (baseline sanity check only; expect norm/representation saturation past 2-3 passes).
   * `diff_mode = "gates"` (**Recommended Default**): Learnable per-pass scalar or channel-wise residual gates (UpLoop / FiLM style) on both Attention and FFN branches; negligible VRAM bandwidth.
   * `diff_mode = "lora"`: Per-pass LoRA ($r \in \{8, 16\}$) on $Q, K, V, \text{up}, \text{gate}, \text{down}$.
2. **Attention Sharing inside MoE Blocks (`M2`, `M3a`, `M3b`):**
   * `attn_mode = "block_shared"` (**Default for Stage 2 Iso-Unique**): One attention module per $B$-layer block with per-pass RMSNorm + residual gates (keeps attention from consuming the expert parameter budget at small proxy scales).
   * `attn_mode = "per_layer"`: Unique attention weights at every layer (recommended for Stage 3 scale-up where FFN experts dominate total parameter count).
3. **KV-Cache Policy:**
   * `kv_mode = "separate"` (**Stage 2 Quality Default**): Independent KV cache per effective depth step ($\mathcal{O}(L_{\text{eff}} \cdot T)$ bytes).
   * `kv_mode = "shared_melt"`: One gated/updated KV cache per physical layer across inner loops ($\mathcal{O}(L_{\text{phys}} \cdot T)$ bytes). Mandatory to evaluate in Stage 0 and long-context ($T \ge 2048$) benchmarks so KV reads do not mask weight-bandwidth speedups.
4. **MoE Load Balancing (`M0`, `M1`, `M2`, `M3a`, `M3b`):**
   * Because a block-level router governs $B \in \{2, 4, 8\}$ layers simultaneously, expert collapse inside a block damages $B\times$ as much depth. Use **auxiliary-loss-free dynamic router bias updates** (preferred) or standard Switch auxiliary load-balancing loss ($\lambda_{\text{aux}} = 0.01$) and log per-block routing entropy every 500 steps.

---

## 6. Hardware Cache-Residency Constraints (Reference Sizing)

For a standard 4:1 GQA + SwiGLU dense layer ($P_{\text{layer}} \approx 10.75 d_{\text{model}}^2$ with $d_{\text{ff}} = 2.75 d_{\text{model}}$):

| Width ($d_{\text{model}}$) | 1 Dense Layer Params | 1 Dense Layer FP16 | 1 Dense Layer INT4 | Fit in RX 6600 32 MB Infinity Cache |
| --- | --- | --- | --- | --- |
| `512` (Stage 2 Quality Proxy) | $2.82\text{M}$ | $5.64\text{ MB}$ | $1.41\text{ MB}$ | Entire 4-layer block ($22.5\text{ MB}$) fits; **do not use for cache-eviction timing** |
| `1024` (Stage 0 Cache Cliff) | $11.27\text{M}$ | $22.54\text{ MB}$ | $5.64\text{ MB}$ | 1 layer fits in FP16; 4-layer block ($90.2\text{ MB}$) **evicts L2** |
| `1536` (Stage 0 Overflow / MoE Zone) | $25.36\text{M}$ | $50.72\text{ MB}$ | $12.68\text{ MB}$ | 1 dense layer overflows in FP16; **fine-grained MoE experts ($\approx 4$-$8\text{ MB}$) still fit L2** |
| `2048` (INT4 / MoE Deploy Scale) | $45.09\text{M}$ | $90.18\text{ MB}$ | $22.54\text{ MB}$ | Requires INT4 or sticky MoE experts to remain L2-resident |

**Cache-Thrashing Warning:** Under default GPU LRU cache policies, streaming KV caches and per-pass private weights (`P1`, `P2`, `M3a`, `M3b`) can evict pinned shared weights from L2. Stage 0 micro-benchmarks must verify actual hardware throughput on untrained weights before committing training compute.