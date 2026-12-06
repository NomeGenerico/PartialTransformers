#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

void launch_emb_lookup_fp16(
    const void* emb_weight,
    const int64_t* token_id,
    void* out,
    int d_model,
    hipStream_t stream);

void launch_fused_rmsnorm_fp16(
    const void* x,
    const void* weight,
    void* out,
    int n_rows,
    int dim,
    float eps,
    hipStream_t stream);

void launch_fused_gated_residual_add_fp16(
    const void* h,
    const void* y,
    const void* scale,
    const void* shift,
    void* out,
    int dim,
    int gate_mode,
    hipStream_t stream);

void launch_gemv_fp16(
    const void* x,
    const void* W,
    void* y,
    int d_out,
    int d_in,
    hipStream_t stream);

void launch_fused_swiglu_gemv_fp16(
    const void* x,
    const void* w_gate,
    const void* w_up,
    void* out,
    int d_ff,
    int d_model,
    hipStream_t stream);

void launch_fused_shared_lora_gemv_fp16(
    const void* x,
    const void* w_shared,
    const void* lora_A,
    const void* lora_B,
    void* out,
    void* h_scratch,
    int d_out,
    int d_in,
    int rank,
    float scale,
    bool nontemporal_lora,
    hipStream_t stream);

void launch_fused_shared_lora_swiglu_gemv_fp16(
    const void* x,
    const void* w_gate,
    const void* gate_A,
    const void* gate_B,
    const void* w_up,
    const void* up_A,
    const void* up_B,
    void* out,
    void* h_scratch,
    int d_ff,
    int d_model,
    int rank,
    float scale,
    bool nontemporal_lora,
    hipStream_t stream);

void launch_zero_gather_moe_swiglu_fp16(
    const void* x,
    const void* w_gate,
    const void* w_up,
    const void* w_down,
    const int64_t* topk_idx,
    const void* topk_weights,
    void* y,
    void* h_buf,
    int d_model,
    int d_exp,
    int top_k,
    bool nontemporal,
    bool accumulate,
    hipStream_t stream);

void launch_zero_gather_moe_lora_swiglu_fp16(
    const void* x,
    const void* w_gate,
    const void* w_up,
    const void* w_down,
    const void* gate_A,
    const void* gate_B,
    const void* up_A,
    const void* up_B,
    const void* down_A,
    const void* down_B,
    const int64_t* topk_idx,
    const void* topk_weights,
    void* y,
    void* h_buf,
    void* lora_buf,
    int d_model,
    int d_exp,
    int rank,
    int top_k,
    bool nontemporal_lora,
    hipStream_t stream);

void launch_fused_rope_kv_update_fp16(
    void* q,
    void* k,
    const void* v,
    const float* cos_row,
    const float* sin_row,
    void* k_cache,
    void* v_cache,
    const float* gate_k,
    const float* gate_v,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int pos,
    int max_seq_len,
    int slot_idx,
    int pass_idx,
    bool is_shared_melt,
    hipStream_t stream);

void launch_gqa_decode_attn_fp16(
    const void* q,
    const void* k_cache,
    const void* v_cache,
    void* out,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int kv_len,
    int max_seq_len,
    int slot_idx,
    float attn_scale,
    hipStream_t stream);
