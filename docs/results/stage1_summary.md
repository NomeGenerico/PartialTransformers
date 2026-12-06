# Stage 1 TinyStories Stability & Diagnostics Summary

## 1. Throughput, VRAM & Stage 2 Time Projections

| config | mb | ga | train_tok/s | peak_vram_mb | scaler_skips | iso_token_500M_hrs | iso_flop_tokens_M | iso_flop_hrs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `b0_vanilla` | 8 | 16 | 23945.9 | 2552.7 | 0 | 5.80 | 849.7 | 9.86 |
| `b1_iso_active` | 8 | 16 | 11668.3 | 4599.2 | 0 | 11.90 | 500.1 | 11.91 |
| `a1_local_3x` | 8 | 16 | 11502.6 | 4289.6 | 0 | 12.07 | 500.0 | 12.07 |
| `a2_block_3x` | 8 | 16 | 11436.6 | 4294.8 | 0 | 12.14 | 500.0 | 12.14 |
| `a3_hybrid_2x2` | 8 | 16 | 9197.1 | 5154.1 | 0 | 15.10 | 414.7 | 12.52 |
| `p1_pinned_lora` | 8 | 16 | 10199.6 | 4460.8 | 0 | 13.62 | 475.9 | 12.96 |
| `p2_parallel_ffn` | 8 | 16 | 11091.5 | 4283.3 | 0 | 12.52 | 510.1 | 12.77 |
| `m0_standard_moe` | 8 | 16 | 10576.7 | 4940.9 | 0 | 13.13 | 689.8 | 18.12 |
| `m1_shared_pool_moe` | 8 | 16 | 10548.7 | 4569.3 | 0 | 13.17 | 689.4 | 18.15 |
| `m2_sticky_moe_b4` | 8 | 16 | 10660.3 | 4541.9 | 0 | 13.03 | 690.0 | 17.98 |
| `m3a_partial_sticky_parallel` | 8 | 16 | 10374.9 | 4620.1 | 0 | 13.39 | 751.2 | 20.11 |
| `m3b_partial_sticky_lora` | 8 | 16 | 9580.9 | 4687.4 | 0 | 14.50 | 712.2 | 20.65 |

## 2. TinyStories Quality & Health (Step 230)

| config | unique_M | active_M | val_loss | val_bpb | val_ppl | grad_cos (mean/min) | branch_ratio | router_max_mean | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `b0_vanilla` | 16.92 | 16.92 | 1.9630 | 0.7604 | 7.12 | - | - | - | ok |
| `b1_iso_active` | 39.47 | 39.47 | 1.9283 | 0.7470 | 6.88 | - | - | - | ok |
| `a1_local_3x` | 16.93 | 39.48 | 1.9887 | 0.7704 | 7.31 | 0.817 / 0.564 | - | - | ok |
| `a2_block_3x` | 16.93 | 39.48 | 1.9676 | 0.7622 | 7.15 | 0.518 / 0.334 | - | - | ok |
| `a3_hybrid_2x2` | 16.93 | 50.76 | 2.0102 | 0.7787 | 7.46 | 0.516 / 0.342 | - | - | ok |
| `p1_pinned_lora` | 17.16 | 42.52 | 2.0170 | 0.7814 | 7.52 | 0.652 / 0.471 | 0.114 | - | ok |
| `p2_parallel_ffn` | 16.94 | 38.30 | 1.9898 | 0.7708 | 7.31 | 0.234 / 0.229 | 1.421 | - | ok |
| `m0_standard_moe` | 51.31 | 22.99 | 2.1566 | 0.8354 | 8.64 | - | - | 2.094 | ok |
| `m1_shared_pool_moe` | 17.12 | 23.02 | 2.4600 | 0.9530 | 11.71 | 0.763 / 0.607 | - | 3.328 | ok |
| `m2_sticky_moe_b4` | 17.08 | 22.98 | 2.3251 | 0.9007 | 10.23 | 0.654 / 0.354 | - | 1.945 | ok |
| `m3a_partial_sticky_parallel` | 17.08 | 19.44 | 2.0068 | 0.7774 | 7.44 | 0.727 / 0.641 | 0.818 | 1.422 | ok |
| `m3b_partial_sticky_lora` | 16.97 | 21.62 | 2.0277 | 0.7855 | 7.60 | 0.708 / 0.638 | 0.043 | 1.227 | ok |

## 3. Diagnostic Flags Before Stage 2

- **m0_standard_moe**: `max_to_mean_load = 2.094 > 1.35` (router bias update rate may need tuning)
- **m1_shared_pool_moe**: `max_to_mean_load = 3.328 > 1.35` (router bias update rate may need tuning)
- **m2_sticky_moe_b4**: `max_to_mean_load = 1.945 > 1.35` (router bias update rate may need tuning)
- **m3a_partial_sticky_parallel**: `max_to_mean_load = 1.422 > 1.35` (router bias update rate may need tuning)
