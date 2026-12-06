#include "decode_hip.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kWaveSize = 32;  // RDNA 2 (gfx1030/gfx1032) Wave32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    // Use warpSize dynamically so reductions never assume 64-lane CDNA wavefronts.
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        val += __shfl_down(val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem, int num_warps) {
    const int lane = threadIdx.x & (warpSize - 1);
    const int wid = threadIdx.x / warpSize;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        out = (lane < num_warps) ? smem[lane] : 0.0f;
        out = warp_reduce_sum(out);
    }
    return out;
}

typedef uint32_t vec4u __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float4 load_f4(const __half* ptr, bool nontemporal) {
    if (nontemporal) {
        vec4u raw = __builtin_nontemporal_load(reinterpret_cast<const vec4u*>(ptr));
        float4 out;
        __builtin_memcpy(&out, &raw, sizeof(float4));
        return out;
    }
    return *reinterpret_cast<const float4*>(ptr);
}

__device__ __forceinline__ __half load_h1(const __half* ptr, bool nontemporal) {
    if (nontemporal) {
        uint16_t raw = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(ptr));
        return *reinterpret_cast<const __half*>(&raw);
    }
    return *ptr;
}

__device__ __forceinline__ float dot8_f32(float4 w4, float4 x4) {
    const __half2* wh = reinterpret_cast<const __half2*>(&w4);
    const __half2* xh = reinterpret_cast<const __half2*>(&x4);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 wf = __half22float2(wh[i]);
        const float2 xf = __half22float2(xh[i]);
        acc = fmaf(wf.x, xf.x, acc);
        acc = fmaf(wf.y, xf.y, acc);
    }
    return acc;
}

__device__ __forceinline__ bool is_aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15) == 0;
}

template <bool NONTEMPORAL>
__device__ __forceinline__ float dot_row_fp16(
    const __half* __restrict__ w_row,
    const __half* __restrict__ x,
    int d_in,
    int lane,
    int stride) {
    float acc = 0.0f;
    if (((d_in & 7) == 0) && is_aligned16(w_row) && is_aligned16(x)) {
        const int n_vec = d_in >> 3;
        const float4* __restrict__ x4_ptr = reinterpret_cast<const float4*>(x);
        for (int i = lane; i < n_vec; i += stride) {
            float4 w4 = load_f4(w_row + (i << 3), NONTEMPORAL);
            float4 x4 = x4_ptr[i];
            acc += dot8_f32(w4, x4);
        }
    } else {
        for (int i = lane; i < d_in; i += stride) {
            float wv = __half2float(load_h1(w_row + i, NONTEMPORAL));
            float xv = __half2float(x[i]);
            acc = fmaf(wv, xv, acc);
        }
    }
    return acc;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// ============================================================================
// 0. Embedding Lookup
// ============================================================================

__global__ void emb_lookup_fp16_kernel(
    const __half* __restrict__ emb_weight,
    const int64_t* __restrict__ token_id,
    __half* __restrict__ out,
    int d_model) {
    const int64_t tok = token_id[0];
    const __half* __restrict__ row = emb_weight + tok * static_cast<int64_t>(d_model);
    if (((d_model & 7) == 0) && is_aligned16(row) && is_aligned16(out)) {
        const int n_vec = d_model >> 3;
        const float4* __restrict__ src = reinterpret_cast<const float4*>(row);
        float4* __restrict__ dst = reinterpret_cast<float4*>(out);
        for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
            dst[i] = src[i];
        }
    } else {
        for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
            out[i] = row[i];
        }
    }
}

// ============================================================================
// 1a. Fused RMSNorm (single-warp for dim<=256, multi-warp block for dim>256)
// ============================================================================

__global__ void rmsnorm_fp16_warp_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ weight,
    __half* __restrict__ out,
    int dim,
    float eps) {
    const int row = blockIdx.x;
    const __half* __restrict__ x_row = x + static_cast<int64_t>(row) * dim;
    __half* __restrict__ o_row = out + static_cast<int64_t>(row) * dim;
    const int lane = threadIdx.x;

    float sum_sq = 0.0f;
    if (((dim & 7) == 0) && is_aligned16(x_row)) {
        const int n_vec = dim >> 3;
        const float4* __restrict__ x4_ptr = reinterpret_cast<const float4*>(x_row);
        for (int i = lane; i < n_vec; i += warpSize) {
            float4 v4 = x4_ptr[i];
            const __half2* vh = reinterpret_cast<const __half2*>(&v4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 vf = __half22float2(vh[j]);
                sum_sq = fmaf(vf.x, vf.x, sum_sq);
                sum_sq = fmaf(vf.y, vf.y, sum_sq);
            }
        }
        sum_sq = warp_reduce_sum(sum_sq);
        const float inv_rms = __shfl(rsqrtf(sum_sq / static_cast<float>(dim) + eps), 0);
        if (is_aligned16(weight) && is_aligned16(o_row)) {
            const float4* __restrict__ w4_ptr = reinterpret_cast<const float4*>(weight);
            float4* __restrict__ o4_ptr = reinterpret_cast<float4*>(o_row);
            for (int i = lane; i < n_vec; i += warpSize) {
                float4 v4 = x4_ptr[i];
                float4 w4 = w4_ptr[i];
                float4 res4;
                const __half2* vh = reinterpret_cast<const __half2*>(&v4);
                const __half2* wh = reinterpret_cast<const __half2*>(&w4);
                __half2* oh = reinterpret_cast<__half2*>(&res4);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 vf = __half22float2(vh[j]);
                    float2 wf = __half22float2(wh[j]);
                    float2 of = make_float2(
                        __half2float(__float2half(vf.x * inv_rms)) * wf.x,
                        __half2float(__float2half(vf.y * inv_rms)) * wf.y);
                    oh[j] = __float22half2_rn(of);
                }
                o4_ptr[i] = res4;
            }
            return;
        }
    } else {
        for (int i = lane; i < dim; i += warpSize) {
            float v = __half2float(x_row[i]);
            sum_sq = fmaf(v, v, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
    }

    const float inv_rms = __shfl(rsqrtf(sum_sq / static_cast<float>(dim) + eps), 0);
    for (int i = lane; i < dim; i += warpSize) {
        float n = __half2float(__float2half(__half2float(x_row[i]) * inv_rms));
        o_row[i] = __float2half(n * __half2float(weight[i]));
    }
}

__global__ void rmsnorm_fp16_block_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ weight,
    __half* __restrict__ out,
    int dim,
    float eps) {
    __shared__ float smem[32];
    __shared__ float s_inv_rms;

    const int row = blockIdx.x;
    const __half* __restrict__ x_row = x + static_cast<int64_t>(row) * dim;
    __half* __restrict__ o_row = out + static_cast<int64_t>(row) * dim;
    const int tid = threadIdx.x;
    const int num_warps = blockDim.x / warpSize;

    float sum_sq = 0.0f;
    const bool vec_ok = ((dim & 7) == 0) && is_aligned16(x_row) && is_aligned16(weight) && is_aligned16(o_row);

    if (vec_ok) {
        const int n_vec = dim >> 3;
        const float4* __restrict__ x4_ptr = reinterpret_cast<const float4*>(x_row);
        for (int i = tid; i < n_vec; i += blockDim.x) {
            float4 v4 = x4_ptr[i];
            const __half2* vh = reinterpret_cast<const __half2*>(&v4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 vf = __half22float2(vh[j]);
                sum_sq = fmaf(vf.x, vf.x, sum_sq);
                sum_sq = fmaf(vf.y, vf.y, sum_sq);
            }
        }
        float total = block_reduce_sum(sum_sq, smem, num_warps);
        if (tid == 0) {
            s_inv_rms = rsqrtf(total / static_cast<float>(dim) + eps);
        }
        __syncthreads();
        const float inv_rms = s_inv_rms;

        const float4* __restrict__ w4_ptr = reinterpret_cast<const float4*>(weight);
        float4* __restrict__ o4_ptr = reinterpret_cast<float4*>(o_row);
        for (int i = tid; i < n_vec; i += blockDim.x) {
            float4 v4 = x4_ptr[i];
            float4 w4 = w4_ptr[i];
            float4 res4;
            const __half2* vh = reinterpret_cast<const __half2*>(&v4);
            const __half2* wh = reinterpret_cast<const __half2*>(&w4);
            __half2* oh = reinterpret_cast<__half2*>(&res4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 vf = __half22float2(vh[j]);
                float2 wf = __half22float2(wh[j]);
                float2 of = make_float2(
                    __half2float(__float2half(vf.x * inv_rms)) * wf.x,
                    __half2float(__float2half(vf.y * inv_rms)) * wf.y);
                oh[j] = __float22half2_rn(of);
            }
            o4_ptr[i] = res4;
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            float v = __half2float(x_row[i]);
            sum_sq = fmaf(v, v, sum_sq);
        }
        float total = block_reduce_sum(sum_sq, smem, num_warps);
        if (tid == 0) {
            s_inv_rms = rsqrtf(total / static_cast<float>(dim) + eps);
        }
        __syncthreads();
        const float inv_rms = s_inv_rms;

        for (int i = tid; i < dim; i += blockDim.x) {
            float n = __half2float(__float2half(__half2float(x_row[i]) * inv_rms));
            o_row[i] = __float2half(n * __half2float(weight[i]));
        }
    }
}

// ============================================================================
// 1b. Fused Gated Residual Add: out = h + gate(y)
//     gate_mode: 0=none, 1=scalar, 2=channel, 3=film
// ============================================================================

__global__ void gated_residual_add_fp16_kernel(
    const __half* __restrict__ h,
    const __half* __restrict__ y,
    const __half* __restrict__ scale,
    const __half* __restrict__ shift,
    __half* __restrict__ out,
    int dim,
    int gate_mode) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const float scalar_s = (gate_mode == 1 && scale != nullptr) ? __half2float(scale[0]) : 1.0f;

    const bool vec_ok = ((dim & 7) == 0) && is_aligned16(h) && is_aligned16(y) && is_aligned16(out) &&
                        (gate_mode < 2 || is_aligned16(scale)) &&
                        (gate_mode < 3 || is_aligned16(shift));

    if (vec_ok) {
        const int n_vec = dim >> 3;
        const float4* __restrict__ h4_ptr = reinterpret_cast<const float4*>(h);
        const float4* __restrict__ y4_ptr = reinterpret_cast<const float4*>(y);
        const float4* __restrict__ s4_ptr = reinterpret_cast<const float4*>(scale);
        const float4* __restrict__ b4_ptr = reinterpret_cast<const float4*>(shift);
        float4* __restrict__ o4_ptr = reinterpret_cast<float4*>(out);

        for (int i = tid; i < n_vec; i += stride) {
            float4 h4 = h4_ptr[i];
            float4 y4 = y4_ptr[i];
            float4 s4 = (gate_mode >= 2) ? s4_ptr[i] : float4{};
            float4 b4 = (gate_mode == 3) ? b4_ptr[i] : float4{};
            float4 res4;
            const __half2* hh = reinterpret_cast<const __half2*>(&h4);
            const __half2* yh = reinterpret_cast<const __half2*>(&y4);
            const __half2* sh = reinterpret_cast<const __half2*>(&s4);
            const __half2* bh = reinterpret_cast<const __half2*>(&b4);
            __half2* oh = reinterpret_cast<__half2*>(&res4);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __half22float2(hh[j]);
                float2 yf = __half22float2(yh[j]);
                float2 out_f;
                if (gate_mode == 0) {
                    out_f = make_float2(hf.x + yf.x, hf.y + yf.y);
                } else if (gate_mode == 1) {
                    out_f = make_float2(fmaf(scalar_s, yf.x, hf.x), fmaf(scalar_s, yf.y, hf.y));
                } else if (gate_mode == 2) {
                    float2 sf = __half22float2(sh[j]);
                    out_f = make_float2(fmaf(sf.x, yf.x, hf.x), fmaf(sf.y, yf.y, hf.y));
                } else {
                    float2 sf = __half22float2(sh[j]);
                    float2 bf = __half22float2(bh[j]);
                    out_f = make_float2(hf.x + fmaf(sf.x, yf.x, bf.x), hf.y + fmaf(sf.y, yf.y, bf.y));
                }
                oh[j] = __float22half2_rn(out_f);
            }
            o4_ptr[i] = res4;
        }
    } else {
        for (int i = tid; i < dim; i += stride) {
            float hv = __half2float(h[i]);
            float yv = __half2float(y[i]);
            float res;
            if (gate_mode == 0) {
                res = hv + yv;
            } else if (gate_mode == 1) {
                res = fmaf(scalar_s, yv, hv);
            } else if (gate_mode == 2) {
                res = fmaf(__half2float(scale[i]), yv, hv);
            } else {
                res = hv + fmaf(__half2float(scale[i]), yv, __half2float(shift[i]));
            }
            out[i] = __float2half(res);
        }
    }
}

// ============================================================================
// 2a. Vectorized Batch-1 FP16 GEMV (Wave32)
// ============================================================================

// 2 rows per Wave32 warp, 4 warps per block (8 rows/block) when d_out is even & >= 512
__global__ void gemv_fp16_2row_warp_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ W,
    __half* __restrict__ y,
    int d_out,
    int d_in) {
    const int warp_id = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int warps_per_block = blockDim.x / warpSize;
    const int row0 = (blockIdx.x * warps_per_block + warp_id) * 2;
    if (row0 >= d_out) return;

    const __half* __restrict__ w0 = W + static_cast<int64_t>(row0) * d_in;
    const bool has_row1 = (row0 + 1) < d_out;
    const __half* __restrict__ w1 = has_row1 ? (w0 + d_in) : nullptr;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (((d_in & 7) == 0) && is_aligned16(w0) && is_aligned16(x) && (!has_row1 || is_aligned16(w1))) {
        const int n_vec = d_in >> 3;
        const float4* __restrict__ x4_ptr = reinterpret_cast<const float4*>(x);
        const float4* __restrict__ w0_ptr = reinterpret_cast<const float4*>(w0);
        const float4* __restrict__ w1_ptr = reinterpret_cast<const float4*>(w1);
        for (int i = lane; i < n_vec; i += warpSize) {
            float4 x4 = x4_ptr[i];
            float4 a4 = w0_ptr[i];
            acc0 += dot8_f32(a4, x4);
            if (has_row1) {
                float4 b4 = w1_ptr[i];
                acc1 += dot8_f32(b4, x4);
            }
        }
    } else {
        for (int i = lane; i < d_in; i += warpSize) {
            float xv = __half2float(x[i]);
            acc0 = fmaf(__half2float(w0[i]), xv, acc0);
            if (has_row1) {
                acc1 = fmaf(__half2float(w1[i]), xv, acc1);
            }
        }
    }

    acc0 = warp_reduce_sum(acc0);
    if (has_row1) {
        acc1 = warp_reduce_sum(acc1);
    }
    if (lane == 0) {
        y[row0] = __float2half(acc0);
        if (has_row1) {
            y[row0 + 1] = __float2half(acc1);
        }
    }
}

// Multi-warp per row (1 block = 4 warps = 128 threads per row) for small d_out (<512)
__global__ void gemv_fp16_block_row_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ W,
    __half* __restrict__ y,
    int d_out,
    int d_in) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    if (row >= d_out) return;

    const int tid = threadIdx.x;
    const int num_warps = blockDim.x / warpSize;
    const __half* __restrict__ w_row = W + static_cast<int64_t>(row) * d_in;

    float acc = dot_row_fp16<false>(w_row, x, d_in, tid, blockDim.x);
    float total = block_reduce_sum(acc, smem, num_warps);
    if (tid == 0) {
        y[row] = __float2half(total);
    }
}

// ============================================================================
// 2b. Fused SwiGLU GEMV: out = silu(w_gate @ x) * (w_up @ x)
// ============================================================================

__global__ void fused_swiglu_gemv_fp16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w_gate,
    const __half* __restrict__ w_up,
    __half* __restrict__ out,
    int d_ff,
    int d_model) {
    const int warp_id = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int warps_per_block = blockDim.x / warpSize;
    const int row = blockIdx.x * warps_per_block + warp_id;
    if (row >= d_ff) return;

    const __half* __restrict__ wg_row = w_gate + static_cast<int64_t>(row) * d_model;
    const __half* __restrict__ wu_row = w_up + static_cast<int64_t>(row) * d_model;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if (((d_model & 7) == 0) && is_aligned16(wg_row) && is_aligned16(wu_row) && is_aligned16(x)) {
        const int n_vec = d_model >> 3;
        const float4* __restrict__ x4_ptr = reinterpret_cast<const float4*>(x);
        const float4* __restrict__ wg4_ptr = reinterpret_cast<const float4*>(wg_row);
        const float4* __restrict__ wu4_ptr = reinterpret_cast<const float4*>(wu_row);
        for (int i = lane; i < n_vec; i += warpSize) {
            float4 x4 = x4_ptr[i];
            float4 g4 = wg4_ptr[i];
            float4 u4 = wu4_ptr[i];
            acc_g += dot8_f32(g4, x4);
            acc_u += dot8_f32(u4, x4);
        }
    } else {
        for (int i = lane; i < d_model; i += warpSize) {
            float xv = __half2float(x[i]);
            acc_g = fmaf(__half2float(wg_row[i]), xv, acc_g);
            acc_u = fmaf(__half2float(wu_row[i]), xv, acc_u);
        }
    }

    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        out[row] = __float2half(silu_f32(acc_g) * acc_u);
    }
}

__global__ void fused_swiglu_gemv_fp16_block_row_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w_gate,
    const __half* __restrict__ w_up,
    __half* __restrict__ out,
    int d_ff,
    int d_model) {
    __shared__ float smem_g[32];
    __shared__ float smem_u[32];
    const int row = blockIdx.x;
    if (row >= d_ff) return;

    const int tid = threadIdx.x;
    const int num_warps = blockDim.x / warpSize;
    const __half* __restrict__ wg_row = w_gate + static_cast<int64_t>(row) * d_model;
    const __half* __restrict__ wu_row = w_up + static_cast<int64_t>(row) * d_model;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (((d_model & 7) == 0) && is_aligned16(wg_row) && is_aligned16(wu_row) && is_aligned16(x)) {
        const int n_vec = d_model >> 3;
        const float4* __restrict__ x4_ptr = reinterpret_cast<const float4*>(x);
        const float4* __restrict__ wg4_ptr = reinterpret_cast<const float4*>(wg_row);
        const float4* __restrict__ wu4_ptr = reinterpret_cast<const float4*>(wu_row);
        for (int i = tid; i < n_vec; i += blockDim.x) {
            float4 x4 = x4_ptr[i];
            acc_g += dot8_f32(wg4_ptr[i], x4);
            acc_u += dot8_f32(wu4_ptr[i], x4);
        }
    } else {
        for (int i = tid; i < d_model; i += blockDim.x) {
            float xv = __half2float(x[i]);
            acc_g = fmaf(__half2float(wg_row[i]), xv, acc_g);
            acc_u = fmaf(__half2float(wu_row[i]), xv, acc_u);
        }
    }

    float tot_g = block_reduce_sum(acc_g, smem_g, num_warps);
    float tot_u = block_reduce_sum(acc_u, smem_u, num_warps);
    if (tid == 0) {
        out[row] = __float2half(silu_f32(tot_g) * tot_u);
    }
}

// ============================================================================
// 3. Fused Shared + LoRA GEMV & SwiGLU (for P1)
// ============================================================================

template <bool NONTEMPORAL_LORA>
__global__ void lora_a_gemv_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ lora_A,
    __half* __restrict__ h_scratch,
    int rank,
    int d_in) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    if (row >= rank) return;

    const int tid = threadIdx.x;
    const int num_warps = blockDim.x / warpSize;
    const __half* __restrict__ a_row = lora_A + static_cast<int64_t>(row) * d_in;
    float acc = dot_row_fp16<NONTEMPORAL_LORA>(a_row, x, d_in, tid, blockDim.x);
    float total = block_reduce_sum(acc, smem, num_warps);
    if (tid == 0) {
        h_scratch[row] = __float2half(total);
    }
}

template <bool NONTEMPORAL_LORA>
__global__ void fused_shared_lora_b_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w_shared,
    const __half* __restrict__ lora_B,
    const __half* __restrict__ h_scratch,
    __half* __restrict__ out,
    int d_out,
    int d_in,
    int rank,
    float scale) {
    const int warp_id = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int warps_per_block = blockDim.x / warpSize;
    const int row = blockIdx.x * warps_per_block + warp_id;
    if (row >= d_out) return;

    const __half* __restrict__ ws_row = w_shared + static_cast<int64_t>(row) * d_in;
    const __half* __restrict__ lb_row = lora_B + static_cast<int64_t>(row) * rank;

    float acc_s = dot_row_fp16<false>(ws_row, x, d_in, lane, warpSize);
    float acc_l = dot_row_fp16<NONTEMPORAL_LORA>(lb_row, h_scratch, rank, lane, warpSize);

    acc_s = warp_reduce_sum(acc_s);
    acc_l = warp_reduce_sum(acc_l);
    if (lane == 0) {
        out[row] = __float2half(fmaf(scale, acc_l, acc_s));
    }
}

template <bool NONTEMPORAL_LORA>
__global__ void lora_a_pair_gemv_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ gate_A,
    const __half* __restrict__ up_A,
    __half* __restrict__ h_scratch,
    int rank,
    int d_in) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    const int which = blockIdx.y;  // 0 = gate_A, 1 = up_A
    if (row >= rank) return;

    const int tid = threadIdx.x;
    const int num_warps = blockDim.x / warpSize;
    const __half* __restrict__ a_mat = (which == 0) ? gate_A : up_A;
    const __half* __restrict__ a_row = a_mat + static_cast<int64_t>(row) * d_in;
    float acc = dot_row_fp16<NONTEMPORAL_LORA>(a_row, x, d_in, tid, blockDim.x);
    float total = block_reduce_sum(acc, smem, num_warps);
    if (tid == 0) {
        h_scratch[which * rank + row] = __float2half(total);
    }
}

template <bool NONTEMPORAL_LORA>
__global__ void fused_shared_lora_swiglu_b_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w_gate,
    const __half* __restrict__ gate_B,
    const __half* __restrict__ w_up,
    const __half* __restrict__ up_B,
    const __half* __restrict__ h_scratch,
    __half* __restrict__ out,
    int d_ff,
    int d_model,
    int rank,
    float scale) {
    const int warp_id = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int warps_per_block = blockDim.x / warpSize;
    const int row = blockIdx.x * warps_per_block + warp_id;
    if (row >= d_ff) return;

    const __half* __restrict__ wg_row = w_gate + static_cast<int64_t>(row) * d_model;
    const __half* __restrict__ wu_row = w_up + static_cast<int64_t>(row) * d_model;
    const __half* __restrict__ gb_row = gate_B + static_cast<int64_t>(row) * rank;
    const __half* __restrict__ ub_row = up_B + static_cast<int64_t>(row) * rank;
    const __half* __restrict__ h_g = h_scratch;
    const __half* __restrict__ h_u = h_scratch + rank;

    float acc_wg = 0.0f;
    float acc_wu = 0.0f;
    if (((d_model & 7) == 0) && is_aligned16(wg_row) && is_aligned16(wu_row) && is_aligned16(x)) {
        const int n_vec = d_model >> 3;
        const float4* __restrict__ x4_ptr = reinterpret_cast<const float4*>(x);
        const float4* __restrict__ wg4_ptr = reinterpret_cast<const float4*>(wg_row);
        const float4* __restrict__ wu4_ptr = reinterpret_cast<const float4*>(wu_row);
        for (int i = lane; i < n_vec; i += warpSize) {
            float4 x4 = x4_ptr[i];
            acc_wg += dot8_f32(wg4_ptr[i], x4);
            acc_wu += dot8_f32(wu4_ptr[i], x4);
        }
    } else {
        for (int i = lane; i < d_model; i += warpSize) {
            float xv = __half2float(x[i]);
            acc_wg = fmaf(__half2float(wg_row[i]), xv, acc_wg);
            acc_wu = fmaf(__half2float(wu_row[i]), xv, acc_wu);
        }
    }

    float acc_lg = dot_row_fp16<NONTEMPORAL_LORA>(gb_row, h_g, rank, lane, warpSize);
    float acc_lu = dot_row_fp16<NONTEMPORAL_LORA>(ub_row, h_u, rank, lane, warpSize);

    acc_wg = warp_reduce_sum(acc_wg);
    acc_wu = warp_reduce_sum(acc_wu);
    acc_lg = warp_reduce_sum(acc_lg);
    acc_lu = warp_reduce_sum(acc_lu);

    if (lane == 0) {
        float g = fmaf(scale, acc_lg, acc_wg);
        float u = fmaf(scale, acc_lu, acc_wu);
        out[row] = __float2half(silu_f32(g) * u);
    }
}

// ============================================================================
// 4. Zero-Gather MoE SwiGLU Kernels (M0, M1, M2, M3a, M3b)
// ============================================================================

template <bool NONTEMPORAL>
__global__ void zero_gather_moe_gate_up_swiglu_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w_gate,
    const __half* __restrict__ w_up,
    const int64_t* __restrict__ topk_idx,
    __half* __restrict__ h_buf,
    int d_model,
    int d_exp) {
    const int warp_id = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int warps_per_block = blockDim.x / warpSize;
    const int row = blockIdx.x * warps_per_block + warp_id;
    const int k = blockIdx.y;
    if (row >= d_exp) return;

    const int64_t e = topk_idx[k];
    const int64_t row_off = (e * static_cast<int64_t>(d_exp) + row) * static_cast<int64_t>(d_model);
    const __half* __restrict__ wg_row = w_gate + row_off;
    const __half* __restrict__ wu_row = w_up + row_off;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (((d_model & 7) == 0) && is_aligned16(wg_row) && is_aligned16(wu_row) && is_aligned16(x)) {
        const int n_vec = d_model >> 3;
        const float4* __restrict__ x4_ptr = reinterpret_cast<const float4*>(x);
        for (int i = lane; i < n_vec; i += warpSize) {
            float4 x4 = x4_ptr[i];
            float4 g4 = load_f4(wg_row + (i << 3), NONTEMPORAL);
            float4 u4 = load_f4(wu_row + (i << 3), NONTEMPORAL);
            acc_g += dot8_f32(g4, x4);
            acc_u += dot8_f32(u4, x4);
        }
    } else {
        for (int i = lane; i < d_model; i += warpSize) {
            float xv = __half2float(x[i]);
            acc_g = fmaf(__half2float(load_h1(wg_row + i, NONTEMPORAL)), xv, acc_g);
            acc_u = fmaf(__half2float(load_h1(wu_row + i, NONTEMPORAL)), xv, acc_u);
        }
    }

    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        h_buf[k * d_exp + row] = __float2half(silu_f32(acc_g) * acc_u);
    }
}

template <bool NONTEMPORAL, bool ACCUMULATE>
__global__ void zero_gather_moe_down_reduce_kernel(
    const __half* __restrict__ w_down,
    const __half* __restrict__ h_buf,
    const int64_t* __restrict__ topk_idx,
    const __half* __restrict__ topk_weights,
    __half* __restrict__ y,
    int d_model,
    int d_exp,
    int top_k) {
    const int warp_id = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int warps_per_block = blockDim.x / warpSize;
    const int row = blockIdx.x * warps_per_block + warp_id;
    if (row >= d_model) return;

    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int64_t e = topk_idx[k];
        const float wk = __half2float(topk_weights[k]);
        const __half* __restrict__ wd_row = w_down + (e * static_cast<int64_t>(d_model) + row) * static_cast<int64_t>(d_exp);
        const __half* __restrict__ hk = h_buf + k * d_exp;
        float acc = dot_row_fp16<NONTEMPORAL>(wd_row, hk, d_exp, lane, warpSize);
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            total = fmaf(wk, acc, total);
        }
    }
    if (lane == 0) {
        if (ACCUMULATE) {
            total += __half2float(y[row]);
        }
        y[row] = __float2half(total);
    }
}

// M3b: zero-gather LoRA A pass for gate_A & up_A: lora_buf[0..top_k-1, r] = gate_A[e]@x, [top_k..2*top_k-1, r] = up_A[e]@x
template <bool NONTEMPORAL_LORA>
__global__ void zero_gather_moe_lora_gate_up_a_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ gate_A,
    const __half* __restrict__ up_A,
    const int64_t* __restrict__ topk_idx,
    __half* __restrict__ lora_buf,
    int d_model,
    int rank,
    int top_k) {
    __shared__ float smem[32];
    const int r = blockIdx.x;
    const int ky = blockIdx.y;  // 0..top_k-1 -> gate_A, top_k..2*top_k-1 -> up_A
    if (r >= rank) return;

    const int which = ky / top_k;
    const int k = ky - which * top_k;
    const int64_t e = topk_idx[k];
    const __half* __restrict__ a_mat = (which == 0) ? gate_A : up_A;
    const __half* __restrict__ a_row = a_mat + (e * static_cast<int64_t>(rank) + r) * static_cast<int64_t>(d_model);

    const int tid = threadIdx.x;
    const int num_warps = blockDim.x / warpSize;
    float acc = dot_row_fp16<NONTEMPORAL_LORA>(a_row, x, d_model, tid, blockDim.x);
    float total = block_reduce_sum(acc, smem, num_warps);
    if (tid == 0) {
        lora_buf[(which * top_k + k) * rank + r] = __float2half(total);
    }
}

template <bool NONTEMPORAL_LORA>
__global__ void zero_gather_moe_gate_up_lora_swiglu_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w_gate,
    const __half* __restrict__ w_up,
    const __half* __restrict__ gate_B,
    const __half* __restrict__ up_B,
    const __half* __restrict__ lora_buf,
    const int64_t* __restrict__ topk_idx,
    __half* __restrict__ h_buf,
    int d_model,
    int d_exp,
    int rank,
    int top_k) {
    const int warp_id = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int warps_per_block = blockDim.x / warpSize;
    const int row = blockIdx.x * warps_per_block + warp_id;
    const int k = blockIdx.y;
    if (row >= d_exp) return;

    const int64_t e = topk_idx[k];
    const int64_t base_off = (e * static_cast<int64_t>(d_exp) + row) * static_cast<int64_t>(d_model);
    const int64_t lora_off = (e * static_cast<int64_t>(d_exp) + row) * static_cast<int64_t>(rank);

    const __half* __restrict__ wg_row = w_gate + base_off;
    const __half* __restrict__ wu_row = w_up + base_off;
    const __half* __restrict__ gb_row = gate_B + lora_off;
    const __half* __restrict__ ub_row = up_B + lora_off;
    const __half* __restrict__ hg = lora_buf + k * rank;
    const __half* __restrict__ hu = lora_buf + (top_k + k) * rank;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (((d_model & 7) == 0) && is_aligned16(wg_row) && is_aligned16(wu_row) && is_aligned16(x)) {
        const int n_vec = d_model >> 3;
        const float4* __restrict__ x4_ptr = reinterpret_cast<const float4*>(x);
        const float4* __restrict__ wg4_ptr = reinterpret_cast<const float4*>(wg_row);
        const float4* __restrict__ wu4_ptr = reinterpret_cast<const float4*>(wu_row);
        for (int i = lane; i < n_vec; i += warpSize) {
            float4 x4 = x4_ptr[i];
            acc_g += dot8_f32(wg4_ptr[i], x4);
            acc_u += dot8_f32(wu4_ptr[i], x4);
        }
    } else {
        for (int i = lane; i < d_model; i += warpSize) {
            float xv = __half2float(x[i]);
            acc_g = fmaf(__half2float(wg_row[i]), xv, acc_g);
            acc_u = fmaf(__half2float(wu_row[i]), xv, acc_u);
        }
    }

    acc_g += dot_row_fp16<NONTEMPORAL_LORA>(gb_row, hg, rank, lane, warpSize);
    acc_u += dot_row_fp16<NONTEMPORAL_LORA>(ub_row, hu, rank, lane, warpSize);

    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        h_buf[k * d_exp + row] = __float2half(silu_f32(acc_g) * acc_u);
    }
}

template <bool NONTEMPORAL_LORA>
__global__ void zero_gather_moe_down_lora_a_kernel(
    const __half* __restrict__ h_buf,
    const __half* __restrict__ down_A,
    const int64_t* __restrict__ topk_idx,
    __half* __restrict__ lora_buf,
    int d_exp,
    int rank) {
    __shared__ float smem[32];
    const int r = blockIdx.x;
    const int k = blockIdx.y;
    if (r >= rank) return;

    const int64_t e = topk_idx[k];
    const __half* __restrict__ da_row = down_A + (e * static_cast<int64_t>(rank) + r) * static_cast<int64_t>(d_exp);
    const __half* __restrict__ hk = h_buf + k * d_exp;

    const int tid = threadIdx.x;
    const int num_warps = blockDim.x / warpSize;
    float acc = dot_row_fp16<NONTEMPORAL_LORA>(da_row, hk, d_exp, tid, blockDim.x);
    float total = block_reduce_sum(acc, smem, num_warps);
    if (tid == 0) {
        lora_buf[k * rank + r] = __float2half(total);
    }
}

template <bool NONTEMPORAL_LORA>
__global__ void zero_gather_moe_down_lora_reduce_kernel(
    const __half* __restrict__ w_down,
    const __half* __restrict__ down_B,
    const __half* __restrict__ h_buf,
    const __half* __restrict__ lora_buf,
    const int64_t* __restrict__ topk_idx,
    const __half* __restrict__ topk_weights,
    __half* __restrict__ y,
    int d_model,
    int d_exp,
    int rank,
    int top_k) {
    const int warp_id = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int warps_per_block = blockDim.x / warpSize;
    const int row = blockIdx.x * warps_per_block + warp_id;
    if (row >= d_model) return;

    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int64_t e = topk_idx[k];
        const float wk = __half2float(topk_weights[k]);
        const __half* __restrict__ wd_row = w_down + (e * static_cast<int64_t>(d_model) + row) * static_cast<int64_t>(d_exp);
        const __half* __restrict__ db_row = down_B + (e * static_cast<int64_t>(d_model) + row) * static_cast<int64_t>(rank);
        const __half* __restrict__ hk = h_buf + k * d_exp;
        const __half* __restrict__ hd = lora_buf + k * rank;

        float acc = dot_row_fp16<false>(wd_row, hk, d_exp, lane, warpSize);
        acc += dot_row_fp16<NONTEMPORAL_LORA>(db_row, hd, rank, lane, warpSize);
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            total = fmaf(wk, acc, total);
        }
    }
    if (lane == 0) {
        y[row] = __float2half(total);
    }
}

// ============================================================================
// 5. Fused RoPE + KV Cache Update + Single-Query GQA Flash-Decode Attention
// ============================================================================

__global__ void fused_rope_kv_update_fp16_kernel(
    __half* __restrict__ q,
    __half* __restrict__ k,
    const __half* __restrict__ v,
    const float* __restrict__ cos_row,
    const float* __restrict__ sin_row,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const float* __restrict__ gate_k,
    const float* __restrict__ gate_v,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int pos,
    int max_seq_len,
    int slot_idx,
    int pass_idx,
    bool is_shared_melt) {
    const int half_d = head_dim >> 1;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int q_pairs = n_heads * half_d;
    const int kv_pairs = n_kv_heads * half_d;

    // Apply RoPE to Q
    for (int idx = tid; idx < q_pairs; idx += gridDim.x * blockDim.x) {
        const int h = idx / half_d;
        const int j = idx - h * half_d;
        const int base = h * head_dim;
        const float x1 = __half2float(q[base + j]);
        const float x2 = __half2float(q[base + j + half_d]);
        const float c1 = cos_row[j];
        const float s1 = sin_row[j];
        const float c2 = cos_row[j + half_d];
        const float s2 = sin_row[j + half_d];
        q[base + j] = __float2half(x1 * c1 - x2 * s1);
        q[base + j + half_d] = __float2half(x2 * c2 + x1 * s2);
    }

    // Apply RoPE to K and update KV cache for K and V
    const int64_t slot_stride = static_cast<int64_t>(n_kv_heads) * max_seq_len * head_dim;
    const int64_t head_stride = static_cast<int64_t>(max_seq_len) * head_dim;
    const int64_t pos_off = static_cast<int64_t>(pos) * head_dim;

    for (int idx = tid; idx < kv_pairs; idx += gridDim.x * blockDim.x) {
        const int h = idx / half_d;
        const int j = idx - h * half_d;
        const int base = h * head_dim;

        const float k1 = __half2float(k[base + j]);
        const float k2 = __half2float(k[base + j + half_d]);
        const float c1 = cos_row[j];
        const float s1 = sin_row[j];
        const float c2 = cos_row[j + half_d];
        const float s2 = sin_row[j + half_d];
        const __half rk1 = __float2half(k1 * c1 - k2 * s1);
        const __half rk2 = __float2half(k2 * c2 + k1 * s2);

        const int64_t cache_base = static_cast<int64_t>(slot_idx) * slot_stride +
                                   static_cast<int64_t>(h) * head_stride + pos_off;

        if (!is_shared_melt || pass_idx == 0) {
            k_cache[cache_base + j] = rk1;
            k_cache[cache_base + j + half_d] = rk2;
            v_cache[cache_base + j] = v[base + j];
            v_cache[cache_base + j + half_d] = v[base + j + half_d];
        } else {
            const float gk = (gate_k != nullptr) ? gate_k[h] : 0.5f;
            const float gv = (gate_v != nullptr) ? gate_v[h] : 0.5f;
            const float kp1 = __half2float(k_cache[cache_base + j]);
            const float kp2 = __half2float(k_cache[cache_base + j + half_d]);
            const float vp1 = __half2float(v_cache[cache_base + j]);
            const float vp2 = __half2float(v_cache[cache_base + j + half_d]);
            k_cache[cache_base + j] = __float2half((1.0f - gk) * kp1 + gk * __half2float(rk1));
            k_cache[cache_base + j + half_d] = __float2half((1.0f - gk) * kp2 + gk * __half2float(rk2));
            v_cache[cache_base + j] = __float2half((1.0f - gv) * vp1 + gv * __half2float(v[base + j]));
            v_cache[cache_base + j + half_d] = __float2half((1.0f - gv) * vp2 + gv * __half2float(v[base + j + half_d]));
        }
    }
}

// Compact Wave32 single-query GQA flash-decode attention kernel (supports head_dim <= 128)
__global__ void gqa_decode_attn_fp16_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    __half* __restrict__ out,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int kv_len,
    int max_seq_len,
    int slot_idx,
    float attn_scale) {
    constexpr int kMaxWarps = 8;
    constexpr int kMaxDimsPerLane = 4;  // up to head_dim = 128 on Wave32

    __shared__ float smem_m[kMaxWarps];
    __shared__ float smem_l[kMaxWarps];
    __shared__ float smem_o[kMaxWarps * 128];

    const int head_idx = blockIdx.x;
    if (head_idx >= n_heads) return;

    const int n_rep = n_heads / n_kv_heads;
    const int kv_head = head_idx / n_rep;
    const int warp_id = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int num_warps = blockDim.x / warpSize;

    const __half* __restrict__ q_head = q + static_cast<int64_t>(head_idx) * head_dim;
    const int64_t kv_base = (static_cast<int64_t>(slot_idx) * n_kv_heads + kv_head) *
                            static_cast<int64_t>(max_seq_len) * head_dim;
    const __half* __restrict__ k_ptr = k_cache + kv_base;
    const __half* __restrict__ v_ptr = v_cache + kv_base;

    float q_reg[kMaxDimsPerLane];
    float o_reg[kMaxDimsPerLane];
    const int d_per_lane = (head_dim + warpSize - 1) / warpSize;

    #pragma unroll
    for (int i = 0; i < kMaxDimsPerLane; ++i) {
        const int d = lane + i * warpSize;
        q_reg[i] = (d < head_dim) ? __half2float(q_head[d]) : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;

    for (int t = warp_id; t < kv_len; t += num_warps) {
        const __half* __restrict__ kt = k_ptr + static_cast<int64_t>(t) * head_dim;
        const __half* __restrict__ vt = v_ptr + static_cast<int64_t>(t) * head_dim;

        float qk = 0.0f;
        #pragma unroll
        for (int i = 0; i < kMaxDimsPerLane; ++i) {
            const int d = lane + i * warpSize;
            if (d < head_dim) {
                qk = fmaf(q_reg[i], __half2float(kt[d]), qk);
            }
        }
        qk = warp_reduce_sum(qk) * attn_scale;
        qk = __shfl(qk, 0);

        const float m_new = fmaxf(m_w, qk);
        const float alpha = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - m_new);
        const float beta = expf(qk - m_new);
        l_w = l_w * alpha + beta;

        #pragma unroll
        for (int i = 0; i < kMaxDimsPerLane; ++i) {
            const int d = lane + i * warpSize;
            if (d < head_dim) {
                o_reg[i] = fmaf(beta, __half2float(vt[d]), o_reg[i] * alpha);
            }
        }
        m_w = m_new;
    }

    if (lane == 0) {
        smem_m[warp_id] = m_w;
        smem_l[warp_id] = l_w;
    }
    for (int i = 0; i < d_per_lane; ++i) {
        const int d = lane + i * warpSize;
        if (d < head_dim) {
            smem_o[warp_id * head_dim + d] = o_reg[i];
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        float m_global = -FLT_MAX;
        for (int w = 0; w < num_warps; ++w) {
            m_global = fmaxf(m_global, smem_m[w]);
        }
        float l_global = 0.0f;
        float acc[kMaxDimsPerLane] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int w = 0; w < num_warps; ++w) {
            if (smem_l[w] > 0.0f) {
                const float scale_w = expf(smem_m[w] - m_global);
                l_global += smem_l[w] * scale_w;
                for (int i = 0; i < d_per_lane; ++i) {
                    const int d = lane + i * warpSize;
                    if (d < head_dim) {
                        acc[i] = fmaf(scale_w, smem_o[w * head_dim + d], acc[i]);
                    }
                }
            }
        }
        const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
        __half* __restrict__ o_head = out + static_cast<int64_t>(head_idx) * head_dim;
        for (int i = 0; i < d_per_lane; ++i) {
            const int d = lane + i * warpSize;
            if (d < head_dim) {
                o_head[d] = __float2half(acc[i] * inv_l);
            }
        }
    }
}

}  // namespace

// ============================================================================
// C++ Launch Wrappers
// ============================================================================

void launch_emb_lookup_fp16(
    const void* emb_weight,
    const int64_t* token_id,
    void* out,
    int d_model,
    hipStream_t stream) {
    hipLaunchKernelGGL(
        emb_lookup_fp16_kernel,
        dim3(1),
        dim3(256),
        0,
        stream,
        reinterpret_cast<const __half*>(emb_weight),
        token_id,
        reinterpret_cast<__half*>(out),
        d_model);
}

void launch_fused_rmsnorm_fp16(
    const void* x,
    const void* weight,
    void* out,
    int n_rows,
    int dim,
    float eps,
    hipStream_t stream) {
    if (dim <= 256) {
        hipLaunchKernelGGL(
            rmsnorm_fp16_warp_kernel,
            dim3(n_rows),
            dim3(kWaveSize),
            0,
            stream,
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(weight),
            reinterpret_cast<__half*>(out),
            dim,
            eps);
    } else {
        hipLaunchKernelGGL(
            rmsnorm_fp16_block_kernel,
            dim3(n_rows),
            dim3(256),
            0,
            stream,
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(weight),
            reinterpret_cast<__half*>(out),
            dim,
            eps);
    }
}

void launch_fused_gated_residual_add_fp16(
    const void* h,
    const void* y,
    const void* scale,
    const void* shift,
    void* out,
    int dim,
    int gate_mode,
    hipStream_t stream) {
    const int n_vec = (dim + 7) / 8;
    const int threads = 256;
    const int blocks = (n_vec + threads - 1) / threads;
    hipLaunchKernelGGL(
        gated_residual_add_fp16_kernel,
        dim3(blocks > 0 ? blocks : 1),
        dim3(threads),
        0,
        stream,
        reinterpret_cast<const __half*>(h),
        reinterpret_cast<const __half*>(y),
        reinterpret_cast<const __half*>(scale),
        reinterpret_cast<const __half*>(shift),
        reinterpret_cast<__half*>(out),
        dim,
        gate_mode);
}

void launch_gemv_fp16(
    const void* x,
    const void* W,
    void* y,
    int d_out,
    int d_in,
    hipStream_t stream) {
    if (d_out < 512) {
        hipLaunchKernelGGL(
            gemv_fp16_block_row_kernel,
            dim3(d_out),
            dim3(128),
            0,
            stream,
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(W),
            reinterpret_cast<__half*>(y),
            d_out,
            d_in);
    } else {
        // 4 warps/block * 2 rows/warp = 8 rows/block
        const int blocks = (d_out + 7) / 8;
        hipLaunchKernelGGL(
            gemv_fp16_2row_warp_kernel,
            dim3(blocks),
            dim3(4 * kWaveSize),
            0,
            stream,
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(W),
            reinterpret_cast<__half*>(y),
            d_out,
            d_in);
    }
}

void launch_fused_swiglu_gemv_fp16(
    const void* x,
    const void* w_gate,
    const void* w_up,
    void* out,
    int d_ff,
    int d_model,
    hipStream_t stream) {
    if (d_ff < 256) {
        hipLaunchKernelGGL(
            fused_swiglu_gemv_fp16_block_row_kernel,
            dim3(d_ff),
            dim3(128),
            0,
            stream,
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(w_gate),
            reinterpret_cast<const __half*>(w_up),
            reinterpret_cast<__half*>(out),
            d_ff,
            d_model);
    } else {
        const int blocks = (d_ff + 3) / 4;
        hipLaunchKernelGGL(
            fused_swiglu_gemv_fp16_kernel,
            dim3(blocks),
            dim3(4 * kWaveSize),
            0,
            stream,
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(w_gate),
            reinterpret_cast<const __half*>(w_up),
            reinterpret_cast<__half*>(out),
            d_ff,
            d_model);
    }
}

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
    hipStream_t stream) {
    if (nontemporal_lora) {
        hipLaunchKernelGGL(
            lora_a_gemv_kernel<true>,
            dim3(rank),
            dim3(128),
            0,
            stream,
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(lora_A),
            reinterpret_cast<__half*>(h_scratch),
            rank,
            d_in);
        const int blocks = (d_out + 3) / 4;
        hipLaunchKernelGGL(
            fused_shared_lora_b_kernel<true>,
            dim3(blocks),
            dim3(4 * kWaveSize),
            0,
            stream,
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(w_shared),
            reinterpret_cast<const __half*>(lora_B),
            reinterpret_cast<const __half*>(h_scratch),
            reinterpret_cast<__half*>(out),
            d_out,
            d_in,
            rank,
            scale);
    } else {
        hipLaunchKernelGGL(
            lora_a_gemv_kernel<false>,
            dim3(rank),
            dim3(128),
            0,
            stream,
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(lora_A),
            reinterpret_cast<__half*>(h_scratch),
            rank,
            d_in);
        const int blocks = (d_out + 3) / 4;
        hipLaunchKernelGGL(
            fused_shared_lora_b_kernel<false>,
            dim3(blocks),
            dim3(4 * kWaveSize),
            0,
            stream,
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(w_shared),
            reinterpret_cast<const __half*>(lora_B),
            reinterpret_cast<const __half*>(h_scratch),
            reinterpret_cast<__half*>(out),
            d_out,
            d_in,
            rank,
            scale);
    }
}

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
    hipStream_t stream) {
    if (nontemporal_lora) {
        hipLaunchKernelGGL(
            lora_a_pair_gemv_kernel<true>,
            dim3(rank, 2),
            dim3(128),
            0,
            stream,
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(gate_A),
            reinterpret_cast<const __half*>(up_A),
            reinterpret_cast<__half*>(h_scratch),
            rank,
            d_model);
        const int blocks = (d_ff + 3) / 4;
        hipLaunchKernelGGL(
            fused_shared_lora_swiglu_b_kernel<true>,
            dim3(blocks),
            dim3(4 * kWaveSize),
            0,
            stream,
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(w_gate),
            reinterpret_cast<const __half*>(gate_B),
            reinterpret_cast<const __half*>(w_up),
            reinterpret_cast<const __half*>(up_B),
            reinterpret_cast<const __half*>(h_scratch),
            reinterpret_cast<__half*>(out),
            d_ff,
            d_model,
            rank,
            scale);
    } else {
        hipLaunchKernelGGL(
            lora_a_pair_gemv_kernel<false>,
            dim3(rank, 2),
            dim3(128),
            0,
            stream,
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(gate_A),
            reinterpret_cast<const __half*>(up_A),
            reinterpret_cast<__half*>(h_scratch),
            rank,
            d_model);
        const int blocks = (d_ff + 3) / 4;
        hipLaunchKernelGGL(
            fused_shared_lora_swiglu_b_kernel<false>,
            dim3(blocks),
            dim3(4 * kWaveSize),
            0,
            stream,
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(w_gate),
            reinterpret_cast<const __half*>(gate_B),
            reinterpret_cast<const __half*>(w_up),
            reinterpret_cast<const __half*>(up_B),
            reinterpret_cast<const __half*>(h_scratch),
            reinterpret_cast<__half*>(out),
            d_ff,
            d_model,
            rank,
            scale);
    }
}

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
    hipStream_t stream) {
    const int blocks_exp = (d_exp + 3) / 4;
    const int blocks_model = (d_model + 3) / 4;

    if (nontemporal) {
        hipLaunchKernelGGL(
            zero_gather_moe_gate_up_swiglu_kernel<true>,
            dim3(blocks_exp, top_k),
            dim3(4 * kWaveSize),
            0,
            stream,
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(w_gate),
            reinterpret_cast<const __half*>(w_up),
            topk_idx,
            reinterpret_cast<__half*>(h_buf),
            d_model,
            d_exp);
        if (accumulate) {
            hipLaunchKernelGGL(
                (zero_gather_moe_down_reduce_kernel<true, true>),
                dim3(blocks_model),
                dim3(4 * kWaveSize),
                0,
                stream,
                reinterpret_cast<const __half*>(w_down),
                reinterpret_cast<const __half*>(h_buf),
                topk_idx,
                reinterpret_cast<const __half*>(topk_weights),
                reinterpret_cast<__half*>(y),
                d_model,
                d_exp,
                top_k);
        } else {
            hipLaunchKernelGGL(
                (zero_gather_moe_down_reduce_kernel<true, false>),
                dim3(blocks_model),
                dim3(4 * kWaveSize),
                0,
                stream,
                reinterpret_cast<const __half*>(w_down),
                reinterpret_cast<const __half*>(h_buf),
                topk_idx,
                reinterpret_cast<const __half*>(topk_weights),
                reinterpret_cast<__half*>(y),
                d_model,
                d_exp,
                top_k);
        }
    } else {
        hipLaunchKernelGGL(
            zero_gather_moe_gate_up_swiglu_kernel<false>,
            dim3(blocks_exp, top_k),
            dim3(4 * kWaveSize),
            0,
            stream,
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(w_gate),
            reinterpret_cast<const __half*>(w_up),
            topk_idx,
            reinterpret_cast<__half*>(h_buf),
            d_model,
            d_exp);
        if (accumulate) {
            hipLaunchKernelGGL(
                (zero_gather_moe_down_reduce_kernel<false, true>),
                dim3(blocks_model),
                dim3(4 * kWaveSize),
                0,
                stream,
                reinterpret_cast<const __half*>(w_down),
                reinterpret_cast<const __half*>(h_buf),
                topk_idx,
                reinterpret_cast<const __half*>(topk_weights),
                reinterpret_cast<__half*>(y),
                d_model,
                d_exp,
                top_k);
        } else {
            hipLaunchKernelGGL(
                (zero_gather_moe_down_reduce_kernel<false, false>),
                dim3(blocks_model),
                dim3(4 * kWaveSize),
                0,
                stream,
                reinterpret_cast<const __half*>(w_down),
                reinterpret_cast<const __half*>(h_buf),
                topk_idx,
                reinterpret_cast<const __half*>(topk_weights),
                reinterpret_cast<__half*>(y),
                d_model,
                d_exp,
                top_k);
        }
    }
}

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
    hipStream_t stream) {
    const int blocks_exp = (d_exp + 3) / 4;
    const int blocks_model = (d_model + 3) / 4;

    if (nontemporal_lora) {
        hipLaunchKernelGGL(
            zero_gather_moe_lora_gate_up_a_kernel<true>,
            dim3(rank, top_k * 2),
            dim3(128),
            0,
            stream,
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(gate_A),
            reinterpret_cast<const __half*>(up_A),
            topk_idx,
            reinterpret_cast<__half*>(lora_buf),
            d_model,
            rank,
            top_k);
        hipLaunchKernelGGL(
            zero_gather_moe_gate_up_lora_swiglu_kernel<true>,
            dim3(blocks_exp, top_k),
            dim3(4 * kWaveSize),
            0,
            stream,
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(w_gate),
            reinterpret_cast<const __half*>(w_up),
            reinterpret_cast<const __half*>(gate_B),
            reinterpret_cast<const __half*>(up_B),
            reinterpret_cast<const __half*>(lora_buf),
            topk_idx,
            reinterpret_cast<__half*>(h_buf),
            d_model,
            d_exp,
            rank,
            top_k);
        hipLaunchKernelGGL(
            zero_gather_moe_down_lora_a_kernel<true>,
            dim3(rank, top_k),
            dim3(128),
            0,
            stream,
            reinterpret_cast<const __half*>(h_buf),
            reinterpret_cast<const __half*>(down_A),
            topk_idx,
            reinterpret_cast<__half*>(lora_buf),
            d_exp,
            rank);
        hipLaunchKernelGGL(
            zero_gather_moe_down_lora_reduce_kernel<true>,
            dim3(blocks_model),
            dim3(4 * kWaveSize),
            0,
            stream,
            reinterpret_cast<const __half*>(w_down),
            reinterpret_cast<const __half*>(down_B),
            reinterpret_cast<const __half*>(h_buf),
            reinterpret_cast<const __half*>(lora_buf),
            topk_idx,
            reinterpret_cast<const __half*>(topk_weights),
            reinterpret_cast<__half*>(y),
            d_model,
            d_exp,
            rank,
            top_k);
    } else {
        hipLaunchKernelGGL(
            zero_gather_moe_lora_gate_up_a_kernel<false>,
            dim3(rank, top_k * 2),
            dim3(128),
            0,
            stream,
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(gate_A),
            reinterpret_cast<const __half*>(up_A),
            topk_idx,
            reinterpret_cast<__half*>(lora_buf),
            d_model,
            rank,
            top_k);
        hipLaunchKernelGGL(
            zero_gather_moe_gate_up_lora_swiglu_kernel<false>,
            dim3(blocks_exp, top_k),
            dim3(4 * kWaveSize),
            0,
            stream,
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(w_gate),
            reinterpret_cast<const __half*>(w_up),
            reinterpret_cast<const __half*>(gate_B),
            reinterpret_cast<const __half*>(up_B),
            reinterpret_cast<const __half*>(lora_buf),
            topk_idx,
            reinterpret_cast<__half*>(h_buf),
            d_model,
            d_exp,
            rank,
            top_k);
        hipLaunchKernelGGL(
            zero_gather_moe_down_lora_a_kernel<false>,
            dim3(rank, top_k),
            dim3(128),
            0,
            stream,
            reinterpret_cast<const __half*>(h_buf),
            reinterpret_cast<const __half*>(down_A),
            topk_idx,
            reinterpret_cast<__half*>(lora_buf),
            d_exp,
            rank);
        hipLaunchKernelGGL(
            zero_gather_moe_down_lora_reduce_kernel<false>,
            dim3(blocks_model),
            dim3(4 * kWaveSize),
            0,
            stream,
            reinterpret_cast<const __half*>(w_down),
            reinterpret_cast<const __half*>(down_B),
            reinterpret_cast<const __half*>(h_buf),
            reinterpret_cast<const __half*>(lora_buf),
            topk_idx,
            reinterpret_cast<const __half*>(topk_weights),
            reinterpret_cast<__half*>(y),
            d_model,
            d_exp,
            rank,
            top_k);
    }
}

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
    hipStream_t stream) {
    const int q_pairs = n_heads * (head_dim / 2);
    const int threads = 256;
    const int blocks = (q_pairs + threads - 1) / threads;
    hipLaunchKernelGGL(
        fused_rope_kv_update_fp16_kernel,
        dim3(blocks > 0 ? blocks : 1),
        dim3(threads),
        0,
        stream,
        reinterpret_cast<__half*>(q),
        reinterpret_cast<__half*>(k),
        reinterpret_cast<const __half*>(v),
        cos_row,
        sin_row,
        reinterpret_cast<__half*>(k_cache),
        reinterpret_cast<__half*>(v_cache),
        gate_k,
        gate_v,
        n_heads,
        n_kv_heads,
        head_dim,
        pos,
        max_seq_len,
        slot_idx,
        pass_idx,
        is_shared_melt);
}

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
    hipStream_t stream) {
    const int num_warps = (kv_len >= 128) ? 8 : ((kv_len >= 32) ? 4 : 2);
    hipLaunchKernelGGL(
        gqa_decode_attn_fp16_kernel,
        dim3(n_heads),
        dim3(num_warps * kWaveSize),
        0,
        stream,
        reinterpret_cast<const __half*>(q),
        reinterpret_cast<const __half*>(k_cache),
        reinterpret_cast<const __half*>(v_cache),
        reinterpret_cast<__half*>(out),
        n_heads,
        n_kv_heads,
        head_dim,
        kv_len,
        max_seq_len,
        slot_idx,
        attn_scale);
}
