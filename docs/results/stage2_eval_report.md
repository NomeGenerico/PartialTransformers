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

## 3. Stage 2B SynthBio 20k Factual Recall (`12/12` Complete, `19,000` Entities / `95,000` Completion Probes)

| Model | Unique Params | `final_train_loss` | `final_val_loss` | `exact_match_acc` | `adj_bits` | `adj_bits_per_param` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`m3a_partial_sticky_parallel`** | `17.08M` | `0.0062` | `1.5138` | **`0.1187`** | **`32,887.8`** | **`0.001926`** |
| `a2_block_3x` | `16.93M` | `0.0057` | `1.4610` | `0.1019` | `26,367.9` | `0.001558` |
| `a3_hybrid_2x2` | `16.93M` | `0.0057` | `1.5042` | `0.0952` | `23,861.8` | `0.001409` |
| `b0_vanilla` | `16.92M` | `0.0083` | `1.3839` | `0.0954` | `23,651.4` | `0.001398` |
| `m3b_partial_sticky_lora` | `16.97M` | `0.0068` | `1.4466` | `0.0952` | `23,248.1` | `0.001370` |
| `m2_sticky_moe_b4` | `17.08M` | `0.0064` | `1.6599` | `0.0946` | `22,938.4` | `0.001343` |
| `m1_shared_pool_moe` | `17.12M` | `0.0059` | `1.4418` | `0.0899` | `21,271.2` | `0.001243` |
| `a1_local_3x` | `16.93M` | `0.0059` | `1.4127` | `0.0868` | `20,407.1` | `0.001206` |
| `p2_parallel_ffn` | `16.94M` | `0.0074` | `1.4804` | `0.0756` | `15,436.9` | `0.000911` |
| `p1_pinned_lora` | `17.16M` | `0.0066` | `1.4592` | `0.0761` | `15,612.4` | `0.000910` |
| `m0_standard_moe` (ctrl) | `51.31M` | `0.0053` | `1.5578` | `0.1196` | `33,422.7` | `0.000651` |
| `b1_iso_active` (ctrl) | `39.47M` | `0.0055` | `1.4779` | `0.0823` | `18,333.2` | `0.000464` |

- **Convergence audit:** All 12 models converged cleanly on training prose (`final_train_loss` in `0.0053–0.0083`). `b1_iso_active` (`0.0055` train loss, `1.4779` val loss) did **not** under-converge—it overfit the training prose with lower factual generalization (`0.0823` acc) than `b0_vanilla` (`0.0954`) and `m3a_partial_sticky_parallel` (`0.1187`).
- **`m3a_partial_sticky_parallel`** matches the `51.31M`-parameter `m0_standard_moe` control in total memorized bits (`32.9k` vs. `33.4k` chance-adjusted bits) with **`3×` fewer unique parameters**, achieving **`2.96×` higher `adj_bits_per_param`** than `m0` and **`+37.8%`** higher `adj_bits_per_param` than `b0_vanilla`.

---

## 4. Remaining Stage 2A Wave 2 Status
- `p2_parallel_ffn`: plateau step `1,490` (`97.65M` tokens, `train_loss = 3.9952`, `latest.pt` saved on Drive)
- `m1_shared_pool_moe`, `m3b_partial_sticky_lora`: not yet run in `stage2a_fineweb`.
