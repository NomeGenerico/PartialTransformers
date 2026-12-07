# Stage 2 Evaluation Report (9/12 Models Complete)

Evaluated locally on **AMD Radeon RX 6600** (`fp16`) using all `244` validation batches (`1,998,848` tokens, `seq_len=512`, `bytes_per_token=4.283266`) of `data/fineweb_edu_16k/val.bin`, plus 20-batch (`163,840`-token) multi-batch routing/branch/gate diagnostics and **NVIDIA CUDA Graph** decode sweeps (`d=1024`, `d=2048`, `seq_len=512`, `fp16`).

---

## 1. Stage 2A FineWeb-Edu — Full 2M-Token Validation (`9/12` Completed)

| Model | Unique / Active | Iso-Token (250.1M) `val_loss` / `bpb` / `ppl` | Iso-FLOP Tokens | Iso-FLOP `val_loss` / `bpb` / `ppl` | 20-Batch Diagnostics |
| --- | --- | --- | ---: | --- | --- |
| `b0_vanilla` (6L ref) | `16.92M / 16.92M` | `3.6653` / `1.2345` / `39.07` | `424.9M` | **`3.5540`** / **`1.1971`** / `34.95` | — |
| `b1_iso_active` (14L ctrl) | `39.47M / 39.47M` | **`3.5193`** / **`1.1854`** / `33.76` | `250.1M` | `3.5193` / `1.1854` / `33.76` | — |
| `m0_standard_moe` (ctrl) | `51.31M / 22.99M` | `3.5218` / `1.1862` / `33.84` | `345.0M` | **`3.4457`** / **`1.1606`** / `31.36` | `m2m=1.034 (max 1.076)`, `bias=0.367` |
| `a1_local_3x` (14L) | `16.93M / 39.48M` | `3.6442` / `1.2274` / `38.25` | `250.0M` | `3.6442` / `1.2274` / `38.25` | `pg=0.285 [0.115, 0.513]` |
| `a2_block_3x` (14L) | `16.93M / 39.48M` | **`3.6096`** / **`1.2158`** / `36.95` | `250.0M` | `3.6096` / `1.2158` / `36.95` | `pg=0.322 [0.092, 0.630]` |
| `a3_hybrid_2x2` (18L) | `16.93M / 48.50M` | `3.6167` / `1.2182` / `37.21` | `207.4M` | `3.6647` / `1.2343` / `39.04` | `pg=0.227 [0.069, 0.453]` |
| `p1_pinned_lora` (14L) | `17.16M / 41.73M` | `3.6392` / `1.2258` / `38.06` | `238.0M` | `3.6512` / `1.2298` / `38.52` | `branch_ratio=0.520` |
| `m2_sticky_moe_b4` (14L) | `17.08M / 22.98M` | `3.6600` / `1.2328` / `38.86` | `345.0M` | `3.5878` / `1.2084` / `36.15` | `m2m=1.025 (max 1.033)`, `pg=0.941` |
| **`m3a_partial_sticky_parallel`** | `17.08M / 19.44M` | `3.6585` / `1.2323` / `38.80` | `375.7M` | **`3.5686`** / **`1.2020`** / `35.47` | `m2m=1.023 (max 1.030)`, `br=1.620`, `pg=0.941` |

### Key Observations
- **MoE Load Balance:** Across 163,840 validation tokens, all three MoE models achieved near-ideal routing balance (`mean_m2m = 1.023–1.034`, `max_m2m = 1.030–1.076`, expert utilization in `[0.120, 0.135]`).
- **Iso-Token vs. Iso-FLOP among ~17M Unique-Param Models:**
  - At **250M Iso-Token**, `a2_block_3x` (`3.6096`) leads all ~17M models (`-0.0346` nats over `a1_local_3x`, `-0.0557` nats over `b0_vanilla`).
  - At **Iso-FLOP (`8.99e16` FLOPs)**, **`m3a_partial_sticky_parallel` (`3.5686`)** is #1 among all 14L+ shared-weight models, beating `a2_block_3x` (`3.6096`) by **`-0.0410` nats**, `a1_local_3x` (`3.6442`) by **`-0.0756` nats**, and `m2_sticky_moe_b4` (`3.5878`) by **`-0.0192` nats**.

---

## 2. NVIDIA CUDA Graph Decode Sweep (`seq_len=512`, `fp16`)

| Model | `d=1024` (`1L=21.5 MB`) | `d=2048` (`1L=86.0 MB > L2`) | Stage 2A Iso-FLOP `val_loss` |
| --- | ---: | ---: | ---: |
| `b0_vanilla` (6L) | `775.9 tok/s` | `316.6 tok/s` | `3.5540` |
| `b1_iso_active` (14L) | `355.6 tok/s` | `142.6 tok/s` | `3.5193` *(39.5M)* |
| `a1_local_3x` (14L) | `428.0 tok/s` (`+20.4%`) | `142.5 tok/s` (`+0.0%`) | `3.6442` *(16.9M)* |
| `a2_block_3x` (14L) | `352.6 tok/s` (`-0.8%`) | `142.5 tok/s` (`+0.0%`) | `3.6096` *(16.9M)* |
| `m0_standard_moe` (14L) | `365.3 tok/s` | `155.8 tok/s` | `3.4457` *(51.3M)* |
| `m1_shared_pool_moe` (14L) | `370.0 tok/s` | `141.3 tok/s` (`-0.9%`) | *(Wave 2 pending)* |
| `m2_sticky_moe_b4` (14L) | **`458.6 tok/s`** (`+29.0%`) | `210.9 tok/s` (`+47.9%`) | `3.5878` *(17.1M)* |
| **`m3a_partial_sticky_parallel`** | `425.6 tok/s` (`+19.7%`) | **`213.6 tok/s`** (**`+49.8%`**) | **`3.5686`** *(17.1M)* |

---

## 3. Stage 2B SynthBio 20k (`b0_vanilla`, 100-Entity / 500-Probe Eval)
- Checkpoint `stage2b_synth_bio/b0_vanilla/train/final.pt` (`step=422`, `27.66M` tokens, `unique_non_emb=16,915,712`):
  - **Direct QA (`500` probes):** `exact_match_acc = 0.0260`, `bits_per_param = 0.000003`
  - **Paraphrased QA (`500` probes):** `exact_match_acc = 0.0120`, `bits_per_param = 0.000001`

---

## 4. Remaining Wave 2 Status
- `p2_parallel_ffn`: plateau step `1,490` (`97.65M` tokens, `train_loss = 3.9952`)
- `m1_shared_pool_moe`, `m3b_partial_sticky_lora`: not started yet in remote `runs/`.
