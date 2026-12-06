# Task: Phase 1 — Shared Infrastructure for Looped & Weight-Shared Transformer Experiments

Read `architectures_spec.md` and `experiment_sizing_and_protocol.md` completely before writing any code.

Your job in **Phase 1** is strictly to build, document, and test the **shared engineering infrastructure** so that every architecture variant (`B`, `A`, `P`, and `M` tracks) can be implemented cleanly in Phase 2 under identical training, accounting, and benchmarking conditions.

**Strict Scope Rule:**

* **DO implement** all shared core modules, parameter/FLOP accounting, data pipelines, WSD training loop, diagnostic hooks, Stage 0 decode micro-benchmark harness, and automated tests.
* **DO implement ONLY `B0` (Vanilla Dense)** as the single reference model in Phase 1 to verify the entire pipeline end-to-end.
* **DO NOT implement** the looped, partially shared, or MoE variants (`A1`-`A3`, `P1`-`P2`, `M0`-`M3`) yet. Stop once Phase 1 passes all acceptance tests.

---

## 1. Engineering Constraints & Environment

* **Hardware Target:** Single AMD Radeon RX 6600 (8 GB GDDR6, 32 MB Infinity Cache, ROCm on Linux with `HSA_OVERRIDE_GFX_VERSION=10.3.0`), plus future portability to cloud NVIDIA GPUs.
* **Precision:** Default to `fp16` + `torch.amp.GradScaler` on ROCm/RDNA 2, with a clean config flag for `bf16` (no scaler) and `fp32` (for unit tests).
* **Minimal Dependencies:** Pure PyTorch ($\ge 2.2$), `numpy`, `pyyaml`, `tqdm`, and a lightweight tokenizer library (`tokenizers` or `tiktoken`). Do **not** use Hugging Face `Trainer`, `accelerate`, `lightning`, `DeepSpeed`, or `Megatron`.
* **Clean Modularity:** Organize the repository cleanly:

```text
configs/
  base.yaml                 # Locked global defaults (d_model=512, 16k vocab, etc.)
  b0_vanilla.yaml           # Phase 1 reference model config
src/
  core/
    config.py               # Typed YAML-backed dataclasses for model/train/eval
    layers.py               # RMSNorm, RoPE, QK-Norm, GQA Attention, SwiGLU, LoRALinear
    kv_cache.py             # Separate-KV and Shared-KV (MELT-style gated) cache interfaces
    base_model.py           # Abstract BaseTransformer + ModelRegistry
    accounting.py           # Exact unique/active params, FLOPs, and VRAM byte accounting
    diagnostics.py          # Branch norm ratio, shared-weight grad cosine sim, router entropy
  models/
    vanilla.py              # B0 reference implementation only
  data/
    prepare_shards.py       # Pre-tokenize FineWeb-Edu / TinyStories to uint16 .bin shards
    dataset.py              # Zero-copy np.memmap deterministic dataloader with exact resume
    synth_bio.py            # Synthetic biography factual recall dataset + QA probe generator
  train.py                  # Single-GPU WSD training loop with Iso-FLOP & Iso-Token support
  bench/
    decode_bench.py         # Stage 0 batch-1 decode latency & cache-cliff micro-benchmark
  eval/
    evaluate.py             # Val loss / BPB / PPL + synthetic biography recall evaluator
tests/
  test_accounting.py
  test_kv_cache.py
  test_dataset_and_wsd.py
  test_smoke_b0.py
```

---

## 2. Detailed Component Specifications

### A. Core Primitives (`src/core/layers.py` & `src/core/kv_cache.py`)

1. **Standardized Primitives:**
   * `RMSNorm` (FP32 variance accumulation for numerical stability).
   * `RoPE` (precomputed cosine/sine cache supporting dynamic sequence lengths and single-token offset indexing).
   * `GQAAttention` with **mandatory QK-Norm** (RMSNorm applied to $Q$ and $K$ per head before attention), `F.scaled_dot_product_attention`, and configurable `n_heads` / `n_kv_heads`. Expose clean hooks/interfaces so Phase 2 variants can override projections ($Q, K, V, O$) with shared trunks, LoRAs, or pass-specific gates without rewriting attention logic.
   * `SwiGLU` FFN with explicit `hidden_dim` (default `1408` at `d_model=512`).
   * `LoRALinear` / `SharedWithLoRALinear`: computes `F.linear(x, W_shared) + B(A(x))` **without merging** $W_{\text{shared}} + B A$ so shared trunk weights remain distinct for L2 cache locality during inference.
   * `PassGate` (UpLoop / FiLM-style per-pass scalar or channel-wise residual gate initialized cleanly so step 0 stays stable).

2. **Unified KV-Cache (`kv_cache.py`):**
   * Support two explicit modes selectable via config:
     * `separate`: allocates one KV slot per *effective* layer application ($\mathcal{O}(L_{\text{eff}} \cdot T)$).
     * `shared_melt`: allocates one KV slot per *physical* layer ($\mathcal{O}(L_{\text{phys}} \cdot T)$) with a learnable per-pass update gate so inner loop iterations refine the same KV slot in place.
   * Pre-allocate static tensors `(batch, n_kv_heads, max_seq_len, head_dim)` indexed by `pos` to eliminate allocation jitter during batch-1 decode benchmarking.

### B. Model Interface & Registry (`src/core/base_model.py`)

* Define a `ModelRegistry` decorator (`@register_model("b0_vanilla")`) so `train.py`, `decode_bench.py`, and `evaluate.py` stay completely variant-agnostic.
* Every model must implement:
  * `forward(input_ids, targets=None, return_diagnostics=False) -> ModelOutput` (containing `logits`, `loss`, `aux_loss`, `diagnostics`).
  * `forward_step(token_id, pos, kv_cache) -> logits` for batch-1 incremental decoding.
  * `iter_execution_trace()` (or lightweight forward hook metadata) declaring every physical layer/expert call made during a single-token forward pass so `accounting.py` can compute exact active FLOPs and decode bytes without fragile manual formulas.
* Enforce tied input/output embeddings by default and unshared Prelude/Coda boundary layer config support.

### C. Exact Accounting & Guardrails (`src/core/accounting.py`)

Must compute and print a structured JSON summary for any instantiated model:

* `unique_non_emb_params`: exact count deduplicated by `tensor.data_ptr()`, excluding embedding/unembedding tables.
* `unique_total_params`: deduplicated total including embeddings.
* `active_non_emb_params`: total non-embedding weights executed per token across all loop passes and active top-$k$ experts (must count repeated uses of the same physical tensor once per execution pass).
* `active_flops_per_token`: exact forward+backward training FLOP estimate ($6 P_{\text{active}} + \text{attention terms}$) and single-token decode FLOPs.
* `theoretical_decode_weight_bytes`: estimated VRAM weight bytes transferred per token at batch 1 under both `no_cache_reuse` and `ideal_l2_pinning` (parameterized by target L2 cache size in MB, default `32 MB`).
* Include a hard assertion utility `assert_unique_param_budget(model, target_non_emb, tol=0.02)` to enforce the $\pm 2\%$ Iso-Unique bracket rule from `experiment_sizing_and_protocol.md`.

### D. Zero-Overhead Diagnostic Hooks (`src/core/diagnostics.py`)

Implement opt-in diagnostics that run **only** on designated logging steps (e.g., every 500 steps) so normal training throughput is unaffected:

1. **Branch Output Norm Ratio:** Helper hook/accumulator computing $\Vert y_{\text{private},\ell} \Vert_2 / (\Vert y_{\text{shared},\ell} \Vert_2 + \epsilon)$ per effective layer.
2. **Shared-Weight Gradient Cosine Similarity:** Because PyTorch autograd accumulates gradients from multiple passes into a single `.grad` buffer, implement a diagnostic pass helper (enabled only on log steps) that captures per-pass parameter gradients (e.g., via temporary per-pass detached hooks or `torch.autograd.grad` on a small diagnostic micro-batch) and computes pairwise cosine similarity between early/middle/late layers sharing the same trunk.
3. **MoE Routing Stats (interface ready for Track M):** Helper taking block router logits/indices and logging normalized routing entropy, expert utilization histogram, and max-to-mean load ratio.

### E. Data Pipeline & Synthetic Recall Benchmark (`src/data/`)

1. **`prepare_shards.py`:**
   * Supports training or loading a compact **16k BPE tokenizer** (saved locally to `data/tokenizer_16k.json`), plus streaming and pre-tokenizing `TinyStories` (Stage 1) and `FineWeb-Edu` (`sample-10BT`, Stage 2) into flat `uint16` binary shards (`train_000.bin`, ..., `val.bin`) with metadata JSON.
   * Include a `--dry-run-synthetic` flag that generates small random token shards locally in under 2 seconds for offline CI/smoke tests.
2. **`dataset.py`:**
   * Memory-mapped (`np.memmap`) sampler with deterministic permutation/offset state so resuming from a checkpoint or switching model architectures consumes the **exact same token sequence** in the exact same order.
3. **`synth_bio.py`:**
   * Generates a controllable synthetic biography dataset (configurable $N$ fictional entities with uniformly random attributes: birthdate, birth city, university, major, employer) split into training prose statements and held-out exact-match QA evaluation probes.
   * Computes exact **bits of factual entropy memorized per unique non-embedding parameter** from probe accuracy so Phase 2 can directly test the $\approx 2$ bits/param ceiling vs. real-world recall.

### F. Training Engine (`src/train.py`)

* **Optimizer:** AdamW ($\beta_1 = 0.9$, $\beta_2 = 0.95$, weight decay $0.1$), automatically excluding 1D tensors (norms, biases, scalar gates) and router parameters from weight decay.
* **WSD (Warmup-Stable-Decay) Scheduler:**
  * Linear warmup $\to$ flat stable plateau $\to$ linear cooldown to `min_lr`.
  * **Plateau & Cooldown Branching:** Support saving a clean checkpoint at any stable-plateau step and launching a short `--cooldown-from <ckpt> --cooldown-tokens <N>` run that decays LR linearly to zero and runs full evaluation without mutating the original plateau checkpoint.
* **Dual Iso-FLOP & Iso-Token Triggers:**
  * Track both `cumulative_tokens` and `cumulative_active_flops`.
  * Automatically trigger evaluation + checkpointing when hitting configured `iso_flop_target` and `iso_token_target` milestones.
* **Logging:** Write structured metrics to `runs/<exp_name>/metrics.jsonl` (`step`, `tokens`, `active_flops`, `train_loss`, `val_loss`, `val_bpb`, `val_ppl`, `tok_per_sec`, `peak_vram_mb`, `lr`, `diagnostics`) and save the full resolved config + `accounting.json` at run startup.

### G. Stage 0 Inference & Cache Micro-Benchmark (`src/bench/decode_bench.py`)

* Instantiates any registered model with random weights (no training needed) at configurable `d_model` (`512`, `1024`, `1536`), `seq_len` (`512`, `2048`, `4096`), `dtype` (`fp16` / `bf16`), and `kv_policy` (`separate` / `shared_melt`).
* Prefills a dummy prompt to `context_len`, runs warmup steps, then times $N$ sequential `forward_step` batch-1 decode tokens using synchronized GPU events (`torch.cuda.Event` — works on ROCm too, with CPU fallback).
* Outputs a clean table + JSON report showing: `ms/tok`, `tok/s`, `peak_vram_mb`, single-layer FP16 size vs. `32 MB` L2 threshold, and implied effective bandwidth (`GB/s`).

---

## 3. Acceptance Criteria (Must Pass Before Stopping)

Write and run `pytest` covering all of the following before reporting completion:

1. **`test_accounting.py`:** Instantiate a dummy module that calls one `Linear` layer 3 times and confirm `unique_non_emb_params` counts it once while `active_non_emb_params` counts it 3 times; verify `assert_unique_param_budget` passes/fails properly.
2. **`test_kv_cache.py`:** Verify that `B0` full-sequence `forward()` logits and token-by-token `forward_step()` logits (with `separate` KV cache) match within $\text{atol} = 10^{-4}$ in FP32. Also verify `shared_melt` KV cache updates shapes/gates cleanly without NaNs or shape errors.
3. **`test_dataset_and_wsd.py`:** Verify deterministic batch reproduction across two independent dataloader instances and after checkpoint save/resume; verify WSD LR curve values across warmup, plateau, and branched cooldown.
4. **`test_smoke_b0.py`:**
   * Run a 25-step training + validation + checkpoint + cooldown-branch smoke test of `B0` on synthetic shards (`d_model=128` for fast CPU/GPU test, plus one memory check at `d_model=512` if GPU is available) confirming finite loss, decreasing training loss, valid `metrics.jsonl`, and valid `accounting.json`.
   * Run `decode_bench.py` on `B0` for 16 decode steps confirming valid latency and memory output.

When all tests pass, stop and provide:

1. The directory tree created.
2. Exact commands to run the tests, shard preparation, `B0` smoke training, and Stage 0 decode benchmark.
3. A short summary of any design assumptions made so we can review them before starting Phase 2 (implementing Tracks `A`, `P`, and `M`).