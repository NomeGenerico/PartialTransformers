# Stage 1.5 Diagnostic Audit, Fix Verification & Stage 2 Dataset Build

## 1. Code & Checkpoint Audit Findings (Stage 1)

1. **Stacked-Tensor Init Check (`M0–M3b`):**
   - `StackedSwiGLUExperts` did **not** suffer 3D/4D Kaiming mis-scaling: across all 5 MoE variants (`M0`, `M1`, `M2`, `M3a`, `M3b`), `w_gate` and `w_up` initialized at `std ≈ 0.0200` and `w_down` at `std ≈ 0.00378` (`0.02 / sqrt(2 * 14)`), matching `b0_vanilla` and `b1_iso_active`.
   - **Root Cause #1 — Missing `resid_std` Init Scaling on Core `attn.o_proj.weight` (`M0`, `M1`, `M2`):**
     - `_MoEBaseTransformer._init_base_weights()` in `src/models/moe.py` only rescaled `prelude` and `coda` `attn.o_proj.weight` to `resid_std = 0.00378`, leaving core `attn.o_proj.weight` at `std = 0.0200` (**5.29× too large**, ~28× excess variance).
     - `M3a` and `M3b` escaped this bug because `_init_m3_weights()` explicitly rescaled `blk.shared_attn.o_proj.weight` to `0.00378`, which explains why `M3a` (`2.0068`) and `M3b` (`2.0277`) beat `M0` (`2.1566`), `M1` (`2.4600`), and `M2` (`2.3251`) by `0.15–0.45` nats in Stage 1.
     - A latent parallel bug in `P1PinnedLoRATransformer._init_weights()` (`src/models/partial_shared.py`) when `share_o_proj=False` was also fixed.

2. **Router & Diagnostic Audit (`M0–M3b`):**
   - **Root Cause #2 — `compute_router_stats` Ignored `expert_bias`:** `src/core/diagnostics.py` computed `topk` on raw unbiased logits instead of `logits + expert_bias`, inflating reported `max_to_mean_load` (e.g., `m1` logged `3.328` unbiased vs. `1.373` actual biased on a 4×512 validation batch; `m2` logged `1.945` vs. `1.170` actual biased).
   - **Root Cause #3 — Per-Micro-Batch `expert_bias` Update:** `TopKRouter.forward()` mutated `expert_bias` on every micro-batch (`16×` per optimizer step with `grad_accum=16`) without zero-centering. Patched to accumulate token counts `_accum_counts` across micro-batches and apply a single zero-centered update via `update_router_biases(model)` once per optimizer step in `src/train.py`.
   - **HIP Parity Preserved:** Forward routing (`biased = logits + expert_bias`, `topk(biased)`, `softmax(gather(logits, topk_idx))`) matches `src/kernels/decode_runner.cpp` identically.

3. **Track A `pass_gate` & `P1`/`M3b` LoRA Audit:**
   - `PassGate` in `src/models/looped.py` was initialized at `1.0` (not `0.1`), and Stage 1 step-230 gates remained near `~0.996` (`0.959–1.029`). Because `a1_local_3x` runs `r1=3` passes per physical layer, `gate_init=1.0` adds `3×` residual variance at step 0; testing `gate_init=1/r1=0.3333` reduced `a1_local_3x` `val_loss` from `1.9887` to `1.9318`.
   - `p1_pinned_lora` (`branch_ratio=0.1139`, LoRA B `std=0.00659, norm=0.8132`) and `m3b_partial_sticky_lora` (`branch_ratio=0.0428`, LoRA B `std=0.00745, norm=1.0249`) show normal zero-init LoRA wakeup over 230 steps.

---

## 2. Stage 1.5 Mini-Ablations (230 Steps, 15.07M Tokens, TinyStories, Seed 42)

| Run | Stage 1 `val_loss` | Stage 1.5 `val_loss` | Δ `val_loss` | Stage 1.5 `train_loss` | 10-Batch Val `m2m` (mean / max) |
| --- | --- | --- | --- | --- | --- |
| `b0_vanilla` (ref) | 1.9630 | — | — | — | — |
| `b1_iso_active` (ref) | 1.9283 | — | — | — | — |
| `m0_standard_moe_fixed` (`router_bias_lr=0.01`) | 2.1566 | **1.9386** | **-0.2180** | 2.2360 | 1.165 / 1.421 |
| `m1_shared_pool_moe_fixed` (`router_bias_lr=0.01`) | 2.4600 | **2.0156** | **-0.4444** | 2.3138 | 1.159 / 1.292 |
| `m2_sticky_moe_b4_fixed` (`router_bias_lr=0.01`) | 2.3251 | **2.0179** | **-0.3072** | 2.3136 | 1.076 / 1.086 |
| `a1_local_3x_gate033` (`gate_init=0.3333`) | 1.9887 | **1.9318** | **-0.0569** | 2.2307 | — |

### Config Updates Applied
- Set `router_bias_lr: 0.01` in `configs/m0_standard_moe.yaml`, `configs/m1_shared_pool_moe.yaml`, `configs/m2_sticky_moe_b4.yaml`, `configs/m3a_partial_sticky_parallel.yaml`, and `configs/m3b_partial_sticky_lora.yaml`.
- Set `gate_init: 0.3333` in `configs/a1_local_3x.yaml`.

---

## 3. Stage 2 Datasets Built

1. **`data/fineweb_edu_16k/`** (`HuggingFaceFW/fineweb-edu`, `sample-10BT`, `streaming=True`):
   - `train_000.bin` – `train_012.bin` (13 shards, `50,000,000` tokens each = `650,000,000` train tokens)
   - `val.bin` (`2,000,000` val tokens)
   - `bytes_per_token`: `4.283266`, `vocab_size`: `16384`
2. **`data/synth_bio_20k_16k/`** (`SynthBioGenerator(num_entities=20000, seed=1234)`):
   - `train_prose.jsonl` (`20,000` lines), `qa_probes.json` (`100,000` probes)
   - `train_000.bin` (`920,804` tokens), `val.bin` (`49,112` tokens)
   - `bytes_per_token`: `3.268268`, `vocab_size`: `16384`
