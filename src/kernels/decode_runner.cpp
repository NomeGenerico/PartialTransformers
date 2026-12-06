#include "decode_hip.h"

#include <ATen/ATen.h>
#include <c10/hip/HIPStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

inline void check_fp16_cuda(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be on CUDA/HIP device");
    TORCH_CHECK(t.dtype() == torch::kHalf, name, " must be float16");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

struct LinearOp {
    torch::Tensor weight;    // [d_out, d_in]
    torch::Tensor weight_t;  // [d_in, d_out] view
    const void* w_ptr = nullptr;
    int d_out = 0;
    int d_in = 0;

    bool has_lora = false;
    torch::Tensor lora_A;    // [rank, d_in]
    torch::Tensor lora_B;    // [d_out, rank]
    const void* a_ptr = nullptr;
    const void* b_ptr = nullptr;
    int rank = 0;
    float lora_scale = 1.0f;

    static LinearOp from_dict(const py::dict& d) {
        LinearOp op;
        op.weight = d["weight"].cast<torch::Tensor>().contiguous();
        check_fp16_cuda(op.weight, "LinearOp.weight");
        TORCH_CHECK(op.weight.dim() == 2, "LinearOp.weight must be 2D");
        op.weight_t = op.weight.t();
        op.w_ptr = op.weight.data_ptr();
        op.d_out = static_cast<int>(op.weight.size(0));
        op.d_in = static_cast<int>(op.weight.size(1));

        if (d.contains("lora_A") && !d["lora_A"].is_none()) {
            op.has_lora = true;
            op.lora_A = d["lora_A"].cast<torch::Tensor>().contiguous();
            op.lora_B = d["lora_B"].cast<torch::Tensor>().contiguous();
            check_fp16_cuda(op.lora_A, "LinearOp.lora_A");
            check_fp16_cuda(op.lora_B, "LinearOp.lora_B");
            op.a_ptr = op.lora_A.data_ptr();
            op.b_ptr = op.lora_B.data_ptr();
            op.rank = static_cast<int>(op.lora_A.size(0));
            op.lora_scale = d["lora_scale"].cast<float>();
        }
        return op;
    }
};

struct PassGateOp {
    int mode = 0;  // 0=none, 1=scalar, 2=channel, 3=film
    torch::Tensor scale;
    torch::Tensor shift;
    const void* scale_ptr = nullptr;
    const void* shift_ptr = nullptr;

    static PassGateOp from_fields(int m, const py::object& s_obj, const py::object& b_obj) {
        PassGateOp g;
        g.mode = m;
        if (m >= 1 && !s_obj.is_none()) {
            g.scale = s_obj.cast<torch::Tensor>().contiguous();
            check_fp16_cuda(g.scale, "PassGate.scale");
            g.scale_ptr = g.scale.data_ptr();
        }
        if (m == 3 && !b_obj.is_none()) {
            g.shift = b_obj.cast<torch::Tensor>().contiguous();
            check_fp16_cuda(g.shift, "PassGate.shift");
            g.shift_ptr = g.shift.data_ptr();
        }
        return g;
    }
};

struct RouterOp {
    bool enabled = false;
    torch::Tensor weight;    // [n_experts, d_model]
    torch::Tensor weight_t;  // [d_model, n_experts]
    torch::Tensor bias;      // [n_experts] fp16
    int n_experts = 0;
    int top_k = 0;

    static RouterOp from_fields(bool en, const py::object& w_obj, const py::object& b_obj, int tk) {
        RouterOp r;
        r.enabled = en;
        if (en) {
            r.weight = w_obj.cast<torch::Tensor>().contiguous();
            r.bias = b_obj.cast<torch::Tensor>().contiguous();
            check_fp16_cuda(r.weight, "Router.weight");
            check_fp16_cuda(r.bias, "Router.bias");
            r.weight_t = r.weight.t();
            r.n_experts = static_cast<int>(r.weight.size(0));
            r.top_k = tk;
        }
        return r;
    }
};

struct MoePool {
    torch::Tensor w_gate;
    torch::Tensor w_up;
    torch::Tensor w_down;
    const void* wg_ptr = nullptr;
    const void* wu_ptr = nullptr;
    const void* wd_ptr = nullptr;
    int d_exp = 0;

    static MoePool from_dict(const py::dict& d) {
        MoePool p;
        p.w_gate = d["w_gate"].cast<torch::Tensor>().contiguous();
        p.w_up = d["w_up"].cast<torch::Tensor>().contiguous();
        p.w_down = d["w_down"].cast<torch::Tensor>().contiguous();
        check_fp16_cuda(p.w_gate, "MoePool.w_gate");
        check_fp16_cuda(p.w_up, "MoePool.w_up");
        check_fp16_cuda(p.w_down, "MoePool.w_down");
        p.wg_ptr = p.w_gate.data_ptr();
        p.wu_ptr = p.w_up.data_ptr();
        p.wd_ptr = p.w_down.data_ptr();
        p.d_exp = static_cast<int>(p.w_gate.size(1));
        return p;
    }
};

struct MoeLoraPool {
    torch::Tensor gate_A, gate_B;
    torch::Tensor up_A, up_B;
    torch::Tensor down_A, down_B;
    const void* ga_ptr = nullptr;
    const void* gb_ptr = nullptr;
    const void* ua_ptr = nullptr;
    const void* ub_ptr = nullptr;
    const void* da_ptr = nullptr;
    const void* db_ptr = nullptr;
    int rank = 0;

    static MoeLoraPool from_dict(const py::dict& d) {
        MoeLoraPool p;
        p.gate_A = d["gate_A"].cast<torch::Tensor>().contiguous();
        p.gate_B = d["gate_B"].cast<torch::Tensor>().contiguous();
        p.up_A = d["up_A"].cast<torch::Tensor>().contiguous();
        p.up_B = d["up_B"].cast<torch::Tensor>().contiguous();
        p.down_A = d["down_A"].cast<torch::Tensor>().contiguous();
        p.down_B = d["down_B"].cast<torch::Tensor>().contiguous();
        check_fp16_cuda(p.gate_A, "MoeLora.gate_A");
        check_fp16_cuda(p.gate_B, "MoeLora.gate_B");
        check_fp16_cuda(p.up_A, "MoeLora.up_A");
        check_fp16_cuda(p.up_B, "MoeLora.up_B");
        check_fp16_cuda(p.down_A, "MoeLora.down_A");
        check_fp16_cuda(p.down_B, "MoeLora.down_B");
        p.ga_ptr = p.gate_A.data_ptr();
        p.gb_ptr = p.gate_B.data_ptr();
        p.ua_ptr = p.up_A.data_ptr();
        p.ub_ptr = p.up_B.data_ptr();
        p.da_ptr = p.down_A.data_ptr();
        p.db_ptr = p.down_B.data_ptr();
        p.rank = static_cast<int>(p.gate_A.size(1));
        return p;
    }
};

struct LayerStep {
    RouterOp entry_router;

    torch::Tensor attn_norm_w;
    const void* attn_norm_ptr = nullptr;
    LinearOp q_proj, k_proj, v_proj, o_proj;
    torch::Tensor q_norm_w, k_norm_w;
    const void* q_norm_ptr = nullptr;
    const void* k_norm_ptr = nullptr;
    int kv_slot_idx = 0;
    int pass_idx = 0;
    torch::Tensor gate_k, gate_v;
    const float* gate_k_ptr = nullptr;
    const float* gate_v_ptr = nullptr;
    PassGateOp attn_gate;

    torch::Tensor ffn_norm_w;
    const void* ffn_norm_ptr = nullptr;
    int ffn_type = 0;  // 0=dense_swiglu, 1=parallel_swiglu, 2=moe

    // ffn_type == 0 or 1
    LinearOp gate_proj, up_proj, down_proj;
    LinearOp priv_gate_proj, priv_up_proj, priv_down_proj;

    // ffn_type == 2
    RouterOp ffn_router;
    int moe_type = 0;  // 0=single, 1=parallel (M3a), 2=lora (M3b)
    int moe_top_k = 0;
    MoePool moe_main;
    MoePool moe_priv;
    MoeLoraPool moe_lora;

    PassGateOp ffn_gate;
};

}  // namespace

// ============================================================================
// Standalone PyBind Kernel Wrappers (for bench & unit tests)
// ============================================================================

torch::Tensor py_fused_rmsnorm_fp16(torch::Tensor x, torch::Tensor weight, double eps) {
    check_fp16_cuda(x, "x");
    check_fp16_cuda(weight, "weight");
    int dim = static_cast<int>(x.size(-1));
    int n_rows = static_cast<int>(x.numel() / dim);
    auto out = torch::empty_like(x);
    launch_fused_rmsnorm_fp16(
        x.data_ptr(), weight.data_ptr(), out.data_ptr(),
        n_rows, dim, static_cast<float>(eps),
        c10::hip::getCurrentHIPStream().stream());
    return out;
}

torch::Tensor py_fused_gated_residual_add_fp16(
    torch::Tensor h,
    torch::Tensor y,
    c10::optional<torch::Tensor> scale,
    c10::optional<torch::Tensor> shift,
    int gate_mode) {
    check_fp16_cuda(h, "h");
    check_fp16_cuda(y, "y");
    const void* s_ptr = nullptr;
    const void* b_ptr = nullptr;
    if (scale.has_value()) {
        check_fp16_cuda(*scale, "scale");
        s_ptr = scale->data_ptr();
    }
    if (shift.has_value()) {
        check_fp16_cuda(*shift, "shift");
        b_ptr = shift->data_ptr();
    }
    auto out = torch::empty_like(h);
    launch_fused_gated_residual_add_fp16(
        h.data_ptr(), y.data_ptr(), s_ptr, b_ptr, out.data_ptr(),
        static_cast<int>(h.numel()), gate_mode,
        c10::hip::getCurrentHIPStream().stream());
    return out;
}

torch::Tensor py_gemv_fp16(torch::Tensor x, torch::Tensor W) {
    check_fp16_cuda(x, "x");
    check_fp16_cuda(W, "W");
    TORCH_CHECK(W.dim() == 2, "W must be 2D");
    int d_out = static_cast<int>(W.size(0));
    int d_in = static_cast<int>(W.size(1));
    TORCH_CHECK(x.numel() == d_in, "x.numel() must match W.size(1)");
    auto out_shape = x.sizes().vec();
    out_shape.back() = d_out;
    auto out = torch::empty(out_shape, x.options());
    launch_gemv_fp16(
        x.data_ptr(), W.data_ptr(), out.data_ptr(), d_out, d_in,
        c10::hip::getCurrentHIPStream().stream());
    return out;
}

torch::Tensor py_fused_swiglu_gemv_fp16(torch::Tensor x, torch::Tensor w_gate, torch::Tensor w_up) {
    check_fp16_cuda(x, "x");
    check_fp16_cuda(w_gate, "w_gate");
    check_fp16_cuda(w_up, "w_up");
    int d_ff = static_cast<int>(w_gate.size(0));
    int d_model = static_cast<int>(w_gate.size(1));
    auto out_shape = x.sizes().vec();
    out_shape.back() = d_ff;
    auto out = torch::empty(out_shape, x.options());
    launch_fused_swiglu_gemv_fp16(
        x.data_ptr(), w_gate.data_ptr(), w_up.data_ptr(), out.data_ptr(),
        d_ff, d_model, c10::hip::getCurrentHIPStream().stream());
    return out;
}

torch::Tensor py_fused_shared_lora_gemv_fp16(
    torch::Tensor x,
    torch::Tensor w_shared,
    torch::Tensor lora_A,
    torch::Tensor lora_B,
    double scale,
    bool nontemporal_lora) {
    check_fp16_cuda(x, "x");
    check_fp16_cuda(w_shared, "w_shared");
    check_fp16_cuda(lora_A, "lora_A");
    check_fp16_cuda(lora_B, "lora_B");
    int d_out = static_cast<int>(w_shared.size(0));
    int d_in = static_cast<int>(w_shared.size(1));
    int rank = static_cast<int>(lora_A.size(0));
    auto out_shape = x.sizes().vec();
    out_shape.back() = d_out;
    auto out = torch::empty(out_shape, x.options());
    auto h_scratch = torch::empty({rank}, x.options());
    launch_fused_shared_lora_gemv_fp16(
        x.data_ptr(), w_shared.data_ptr(), lora_A.data_ptr(), lora_B.data_ptr(),
        out.data_ptr(), h_scratch.data_ptr(),
        d_out, d_in, rank, static_cast<float>(scale), nontemporal_lora,
        c10::hip::getCurrentHIPStream().stream());
    return out;
}

torch::Tensor py_zero_gather_moe_swiglu_fp16(
    torch::Tensor x,
    torch::Tensor w_gate,
    torch::Tensor w_up,
    torch::Tensor w_down,
    torch::Tensor topk_idx,
    torch::Tensor topk_weights,
    bool nontemporal) {
    check_fp16_cuda(x, "x");
    check_fp16_cuda(w_gate, "w_gate");
    check_fp16_cuda(w_up, "w_up");
    check_fp16_cuda(w_down, "w_down");
    check_fp16_cuda(topk_weights, "topk_weights");
    TORCH_CHECK(topk_idx.is_cuda() && topk_idx.dtype() == torch::kLong, "topk_idx must be int64 on CUDA");
    int d_exp = static_cast<int>(w_gate.size(1));
    int d_model = static_cast<int>(w_gate.size(2));
    int top_k = static_cast<int>(topk_idx.numel());
    auto y = torch::empty_like(x);
    auto h_buf = torch::empty({top_k, d_exp}, x.options());
    launch_zero_gather_moe_swiglu_fp16(
        x.data_ptr(), w_gate.data_ptr(), w_up.data_ptr(), w_down.data_ptr(),
        topk_idx.data_ptr<int64_t>(), topk_weights.data_ptr(),
        y.data_ptr(), h_buf.data_ptr(),
        d_model, d_exp, top_k, nontemporal, false,
        c10::hip::getCurrentHIPStream().stream());
    return y;
}

torch::Tensor py_zero_gather_moe_lora_swiglu_fp16(
    torch::Tensor x,
    torch::Tensor w_gate,
    torch::Tensor w_up,
    torch::Tensor w_down,
    torch::Tensor gate_A,
    torch::Tensor gate_B,
    torch::Tensor up_A,
    torch::Tensor up_B,
    torch::Tensor down_A,
    torch::Tensor down_B,
    torch::Tensor topk_idx,
    torch::Tensor topk_weights,
    bool nontemporal_lora) {
    check_fp16_cuda(x, "x");
    check_fp16_cuda(w_gate, "w_gate");
    check_fp16_cuda(w_up, "w_up");
    check_fp16_cuda(w_down, "w_down");
    check_fp16_cuda(gate_A, "gate_A");
    check_fp16_cuda(gate_B, "gate_B");
    check_fp16_cuda(up_A, "up_A");
    check_fp16_cuda(up_B, "up_B");
    check_fp16_cuda(down_A, "down_A");
    check_fp16_cuda(down_B, "down_B");
    check_fp16_cuda(topk_weights, "topk_weights");
    int d_exp = static_cast<int>(w_gate.size(1));
    int d_model = static_cast<int>(w_gate.size(2));
    int rank = static_cast<int>(gate_A.size(1));
    int top_k = static_cast<int>(topk_idx.numel());
    auto y = torch::empty_like(x);
    auto h_buf = torch::empty({top_k, d_exp}, x.options());
    auto lora_buf = torch::empty({2 * top_k, rank}, x.options());
    launch_zero_gather_moe_lora_swiglu_fp16(
        x.data_ptr(), w_gate.data_ptr(), w_up.data_ptr(), w_down.data_ptr(),
        gate_A.data_ptr(), gate_B.data_ptr(), up_A.data_ptr(), up_B.data_ptr(),
        down_A.data_ptr(), down_B.data_ptr(),
        topk_idx.data_ptr<int64_t>(), topk_weights.data_ptr(),
        y.data_ptr(), h_buf.data_ptr(), lora_buf.data_ptr(),
        d_model, d_exp, rank, top_k, nontemporal_lora,
        c10::hip::getCurrentHIPStream().stream());
    return y;
}

torch::Tensor py_gqa_decode_attn_fp16(
    torch::Tensor q,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    int slot_idx,
    int kv_len) {
    check_fp16_cuda(q, "q");
    check_fp16_cuda(k_cache, "k_cache");
    check_fp16_cuda(v_cache, "v_cache");
    int n_heads = static_cast<int>(q.size(0));
    int head_dim = static_cast<int>(q.size(1));
    int n_kv_heads = static_cast<int>(k_cache.size(2));
    int max_seq_len = static_cast<int>(k_cache.size(3));
    auto out = torch::empty_like(q);
    float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    launch_gqa_decode_attn_fp16(
        q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), out.data_ptr(),
        n_heads, n_kv_heads, head_dim, kv_len, max_seq_len, slot_idx, scale,
        c10::hip::getCurrentHIPStream().stream());
    return out;
}

torch::Tensor py_aten_sdpa_gqa_bench(
    torch::Tensor q_4d,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    int slot_idx,
    int kv_len) {
    auto k_slice = k_cache.select(0, slot_idx).narrow(2, 0, kv_len);
    auto v_slice = v_cache.select(0, slot_idx).narrow(2, 0, kv_len);
    return at::scaled_dot_product_attention(
        q_4d, k_slice, v_slice, ::std::nullopt, 0.0, false, ::std::nullopt, true);
}

// ============================================================================
// DecodeRunner: Python-free C++ L_eff-layer batch-1 decode driver
// ============================================================================

class DecodeRunner {
public:
    DecodeRunner(
        torch::Tensor tok_emb_weight,
        torch::Tensor final_norm_weight,
        torch::Tensor lm_head_weight,
        torch::Tensor k_cache,
        torch::Tensor v_cache,
        torch::Tensor cos_cached,
        torch::Tensor sin_cached,
        int d_model,
        int n_heads,
        int n_kv_heads,
        int head_dim,
        int max_seq_len,
        double norm_eps,
        bool qk_norm,
        bool is_shared_melt,
        bool use_aten_linear,
        bool use_custom_attn,
        bool nontemporal_lora,
        const py::list& layer_specs)
        : tok_emb_weight_(tok_emb_weight.contiguous()),
          final_norm_weight_(final_norm_weight.contiguous()),
          lm_head_weight_(lm_head_weight.contiguous()),
          lm_head_weight_t_(lm_head_weight_.t()),
          k_cache_(k_cache.contiguous()),
          v_cache_(v_cache.contiguous()),
          cos_cached_(cos_cached.contiguous()),
          sin_cached_(sin_cached.contiguous()),
          d_model_(d_model),
          n_heads_(n_heads),
          n_kv_heads_(n_kv_heads),
          head_dim_(head_dim),
          max_seq_len_(max_seq_len),
          norm_eps_(static_cast<float>(norm_eps)),
          qk_norm_(qk_norm),
          is_shared_melt_(is_shared_melt),
          use_aten_linear_(use_aten_linear),
          use_custom_attn_(use_custom_attn),
          nontemporal_lora_(nontemporal_lora) {
        check_fp16_cuda(tok_emb_weight_, "tok_emb_weight");
        check_fp16_cuda(final_norm_weight_, "final_norm_weight");
        check_fp16_cuda(lm_head_weight_, "lm_head_weight");
        check_fp16_cuda(k_cache_, "k_cache");
        check_fp16_cuda(v_cache_, "v_cache");
        TORCH_CHECK(cos_cached_.is_cuda() && cos_cached_.dtype() == torch::kFloat32, "cos_cached must be fp32 on CUDA");
        TORCH_CHECK(sin_cached_.is_cuda() && sin_cached_.dtype() == torch::kFloat32, "sin_cached must be fp32 on CUDA");

        vocab_size_ = static_cast<int>(lm_head_weight_.size(0));
        attn_scale_ = 1.0f / std::sqrt(static_cast<float>(head_dim_));

        int max_ffn_dim = d_model_;
        int max_lora_rank = 16;
        int max_experts = 1;
        int max_top_k = 1;
        int max_d_exp = 16;

        layers_.reserve(py::len(layer_specs));
        for (const auto& item : layer_specs) {
            py::dict ld = item.cast<py::dict>();
            LayerStep step;

            step.entry_router = RouterOp::from_fields(
                ld["has_entry_router"].cast<bool>(),
                ld["entry_router_w"],
                ld["entry_router_bias"],
                ld["entry_top_k"].cast<int>());
            if (step.entry_router.enabled) {
                max_experts = std::max(max_experts, step.entry_router.n_experts);
                max_top_k = std::max(max_top_k, step.entry_router.top_k);
            }

            step.attn_norm_w = ld["attn_norm_w"].cast<torch::Tensor>().contiguous();
            check_fp16_cuda(step.attn_norm_w, "attn_norm_w");
            step.attn_norm_ptr = step.attn_norm_w.data_ptr();

            step.q_proj = LinearOp::from_dict(ld["q_proj"].cast<py::dict>());
            step.k_proj = LinearOp::from_dict(ld["k_proj"].cast<py::dict>());
            step.v_proj = LinearOp::from_dict(ld["v_proj"].cast<py::dict>());
            step.o_proj = LinearOp::from_dict(ld["o_proj"].cast<py::dict>());
            for (const auto* lop : {&step.q_proj, &step.k_proj, &step.v_proj, &step.o_proj}) {
                if (lop->has_lora) max_lora_rank = std::max(max_lora_rank, lop->rank);
            }

            if (qk_norm_) {
                step.q_norm_w = ld["q_norm_w"].cast<torch::Tensor>().contiguous();
                step.k_norm_w = ld["k_norm_w"].cast<torch::Tensor>().contiguous();
                check_fp16_cuda(step.q_norm_w, "q_norm_w");
                check_fp16_cuda(step.k_norm_w, "k_norm_w");
                step.q_norm_ptr = step.q_norm_w.data_ptr();
                step.k_norm_ptr = step.k_norm_w.data_ptr();
            }

            step.kv_slot_idx = ld["kv_slot_idx"].cast<int>();
            step.pass_idx = ld["pass_idx"].cast<int>();
            if (ld.contains("gate_k") && !ld["gate_k"].is_none()) {
                step.gate_k = ld["gate_k"].cast<torch::Tensor>().contiguous();
                step.gate_v = ld["gate_v"].cast<torch::Tensor>().contiguous();
                step.gate_k_ptr = step.gate_k.data_ptr<float>();
                step.gate_v_ptr = step.gate_v.data_ptr<float>();
            }
            step.attn_gate = PassGateOp::from_fields(
                ld["attn_gate_mode"].cast<int>(),
                ld["attn_gate_scale"],
                ld["attn_gate_shift"]);

            step.ffn_norm_w = ld["ffn_norm_w"].cast<torch::Tensor>().contiguous();
            check_fp16_cuda(step.ffn_norm_w, "ffn_norm_w");
            step.ffn_norm_ptr = step.ffn_norm_w.data_ptr();

            step.ffn_type = ld["ffn_type"].cast<int>();
            if (step.ffn_type == 0) {
                step.gate_proj = LinearOp::from_dict(ld["gate_proj"].cast<py::dict>());
                step.up_proj = LinearOp::from_dict(ld["up_proj"].cast<py::dict>());
                step.down_proj = LinearOp::from_dict(ld["down_proj"].cast<py::dict>());
                max_ffn_dim = std::max(max_ffn_dim, step.gate_proj.d_out);
                for (const auto* lop : {&step.gate_proj, &step.up_proj, &step.down_proj}) {
                    if (lop->has_lora) max_lora_rank = std::max(max_lora_rank, lop->rank);
                }
            } else if (step.ffn_type == 1) {
                step.gate_proj = LinearOp::from_dict(ld["shared_gate"].cast<py::dict>());
                step.up_proj = LinearOp::from_dict(ld["shared_up"].cast<py::dict>());
                step.down_proj = LinearOp::from_dict(ld["shared_down"].cast<py::dict>());
                step.priv_gate_proj = LinearOp::from_dict(ld["priv_gate"].cast<py::dict>());
                step.priv_up_proj = LinearOp::from_dict(ld["priv_up"].cast<py::dict>());
                step.priv_down_proj = LinearOp::from_dict(ld["priv_down"].cast<py::dict>());
                max_ffn_dim = std::max({max_ffn_dim, step.gate_proj.d_out, step.priv_gate_proj.d_out});
            } else {
                step.ffn_router = RouterOp::from_fields(
                    ld["has_ffn_router"].cast<bool>(),
                    ld["ffn_router_w"],
                    ld["ffn_router_bias"],
                    ld["moe_top_k"].cast<int>());
                step.moe_type = ld["moe_type"].cast<int>();
                step.moe_top_k = ld["moe_top_k"].cast<int>();
                step.moe_main = MoePool::from_dict(ld["moe_main"].cast<py::dict>());
                max_top_k = std::max(max_top_k, step.moe_top_k);
                max_d_exp = std::max(max_d_exp, step.moe_main.d_exp);
                if (step.ffn_router.enabled) {
                    max_experts = std::max(max_experts, step.ffn_router.n_experts);
                }
                if (step.moe_type == 1) {
                    step.moe_priv = MoePool::from_dict(ld["moe_priv"].cast<py::dict>());
                    max_d_exp = std::max(max_d_exp, step.moe_priv.d_exp);
                } else if (step.moe_type == 2) {
                    step.moe_lora = MoeLoraPool::from_dict(ld["moe_lora"].cast<py::dict>());
                    max_lora_rank = std::max(max_lora_rank, step.moe_lora.rank);
                }
            }

            step.ffn_gate = PassGateOp::from_fields(
                ld["ffn_gate_mode"].cast<int>(),
                ld["ffn_gate_scale"],
                ld["ffn_gate_shift"]);

            layers_.push_back(std::move(step));
        }

        // Pre-allocate small scratch buffers on device
        auto opts_fp16 = tok_emb_weight_.options();
        auto opts_fp32 = cos_cached_.options();
        auto opts_i64 = torch::TensorOptions().device(tok_emb_weight_.device()).dtype(torch::kLong);

        h_ = torch::empty({1, d_model_}, opts_fp16);
        h_norm_ = torch::empty({1, d_model_}, opts_fp16);
        q_ = torch::empty({n_heads_, head_dim_}, opts_fp16);
        k_ = torch::empty({n_kv_heads_, head_dim_}, opts_fp16);
        v_ = torch::empty({n_kv_heads_, head_dim_}, opts_fp16);
        attn_out_ = torch::empty({n_heads_, head_dim_}, opts_fp16);
        y_proj_ = torch::empty({1, d_model_}, opts_fp16);
        y_priv_ = torch::empty({1, d_model_}, opts_fp16);
        ffn_mid_ = torch::empty({1, max_ffn_dim}, opts_fp16);
        lora_h_ = torch::empty({2 * max_top_k * max_lora_rank + 2 * max_lora_rank}, opts_fp16);
        moe_h_ = torch::empty({max_top_k, max_d_exp}, opts_fp16);

        router_logits_ = torch::empty({1, max_experts}, opts_fp16);
        router_biased_ = torch::empty({max_experts}, opts_fp16);
        topk_idx_ = torch::empty({max_top_k}, opts_i64);
        topk_w_ = torch::empty({max_top_k}, opts_fp16);
        logits_out_ = torch::empty({1, 1, vocab_size_}, opts_fp16);

        // Flat views for pre-allocated buffers
        q_2d_ = q_.view({1, n_heads_ * head_dim_});
        k_2d_ = k_.view({1, n_kv_heads_ * head_dim_});
        v_2d_ = v_.view({1, n_kv_heads_ * head_dim_});
        attn_out_2d_ = attn_out_.view({1, n_heads_ * head_dim_});
        q_4d_ = q_.view({1, n_heads_, 1, head_dim_});
        logits_2d_ = logits_out_.view({1, vocab_size_});
    }

    torch::Tensor forward_step(const torch::Tensor& token_id, int pos) {
        hipStream_t stream = c10::hip::getCurrentHIPStream().stream();

        // 0. Token embedding lookup (zero host sync)
        launch_emb_lookup_fp16(
            tok_emb_weight_.data_ptr(),
            token_id.data_ptr<int64_t>(),
            h_.data_ptr(),
            d_model_,
            stream);

        const float* cos_row = cos_cached_.data_ptr<float>() + static_cast<int64_t>(pos) * head_dim_;
        const float* sin_row = sin_cached_.data_ptr<float>() + static_cast<int64_t>(pos) * head_dim_;
        const int kv_len = pos + 1;

        for (const auto& layer : layers_) {
            // 1. Attention RMSNorm
            launch_fused_rmsnorm_fp16(
                h_.data_ptr(), layer.attn_norm_ptr, h_norm_.data_ptr(),
                1, d_model_, norm_eps_, stream);

            // Optional block-entry router (M2, M3) uses pass 0 attn_norm(h)
            if (layer.entry_router.enabled) {
                run_router(layer.entry_router, h_norm_);
            }

            // 2. Q, K, V projections
            run_linear(layer.q_proj, h_norm_, q_2d_, false, stream);
            run_linear(layer.k_proj, h_norm_, k_2d_, false, stream);
            run_linear(layer.v_proj, h_norm_, v_2d_, false, stream);

            // 3. Optional per-head QK-Norm
            if (qk_norm_) {
                launch_fused_rmsnorm_fp16(
                    q_.data_ptr(), layer.q_norm_ptr, q_.data_ptr(),
                    n_heads_, head_dim_, norm_eps_, stream);
                launch_fused_rmsnorm_fp16(
                    k_.data_ptr(), layer.k_norm_ptr, k_.data_ptr(),
                    n_kv_heads_, head_dim_, norm_eps_, stream);
            }

            // 4. Fused RoPE + KV Cache Update
            launch_fused_rope_kv_update_fp16(
                q_.data_ptr(), k_.data_ptr(), v_.data_ptr(),
                cos_row, sin_row,
                k_cache_.data_ptr(), v_cache_.data_ptr(),
                layer.gate_k_ptr, layer.gate_v_ptr,
                n_heads_, n_kv_heads_, head_dim_,
                pos, max_seq_len_, layer.kv_slot_idx, layer.pass_idx,
                is_shared_melt_, stream);

            // 5. Single-Query GQA Attention
            if (use_custom_attn_) {
                launch_gqa_decode_attn_fp16(
                    q_.data_ptr(), k_cache_.data_ptr(), v_cache_.data_ptr(), attn_out_.data_ptr(),
                    n_heads_, n_kv_heads_, head_dim_, kv_len, max_seq_len_,
                    layer.kv_slot_idx, attn_scale_, stream);
            } else {
                auto k_slice = k_cache_.select(0, layer.kv_slot_idx).narrow(2, 0, kv_len);
                auto v_slice = v_cache_.select(0, layer.kv_slot_idx).narrow(2, 0, kv_len);
                auto sdpa_out = at::scaled_dot_product_attention(
                    q_4d_, k_slice, v_slice, ::std::nullopt, 0.0, false, ::std::nullopt, true);
                attn_out_2d_.copy_(sdpa_out.view({1, n_heads_ * head_dim_}));
            }

            // 6. O projection + Gated Residual Add
            run_linear(layer.o_proj, attn_out_2d_, y_proj_, false, stream);
            launch_fused_gated_residual_add_fp16(
                h_.data_ptr(), y_proj_.data_ptr(),
                layer.attn_gate.scale_ptr, layer.attn_gate.shift_ptr,
                h_.data_ptr(), d_model_, layer.attn_gate.mode, stream);

            // 7. FFN / MoE RMSNorm
            launch_fused_rmsnorm_fp16(
                h_.data_ptr(), layer.ffn_norm_ptr, h_norm_.data_ptr(),
                1, d_model_, norm_eps_, stream);

            // 8. FFN / MoE Sub-block
            if (layer.ffn_type == 0) {
                run_swiglu(layer.gate_proj, layer.up_proj, layer.down_proj, h_norm_, y_proj_, stream);
            } else if (layer.ffn_type == 1) {
                // P2 parallel shared + private SwiGLU
                run_swiglu(layer.gate_proj, layer.up_proj, layer.down_proj, h_norm_, y_proj_, stream);
                run_swiglu(layer.priv_gate_proj, layer.priv_up_proj, layer.priv_down_proj, h_norm_, y_priv_, stream);
                launch_fused_gated_residual_add_fp16(
                    y_proj_.data_ptr(), y_priv_.data_ptr(), nullptr, nullptr,
                    y_proj_.data_ptr(), d_model_, 0, stream);
            } else {
                if (layer.ffn_router.enabled) {
                    run_router(layer.ffn_router, h_norm_);
                }
                if (layer.moe_type == 0) {
                    launch_zero_gather_moe_swiglu_fp16(
                        h_norm_.data_ptr(),
                        layer.moe_main.wg_ptr, layer.moe_main.wu_ptr, layer.moe_main.wd_ptr,
                        topk_idx_.data_ptr<int64_t>(), topk_w_.data_ptr(),
                        y_proj_.data_ptr(), moe_h_.data_ptr(),
                        d_model_, layer.moe_main.d_exp, layer.moe_top_k,
                        false, false, stream);
                } else if (layer.moe_type == 1) {
                    launch_zero_gather_moe_swiglu_fp16(
                        h_norm_.data_ptr(),
                        layer.moe_main.wg_ptr, layer.moe_main.wu_ptr, layer.moe_main.wd_ptr,
                        topk_idx_.data_ptr<int64_t>(), topk_w_.data_ptr(),
                        y_proj_.data_ptr(), moe_h_.data_ptr(),
                        d_model_, layer.moe_main.d_exp, layer.moe_top_k,
                        false, false, stream);
                    launch_zero_gather_moe_swiglu_fp16(
                        h_norm_.data_ptr(),
                        layer.moe_priv.wg_ptr, layer.moe_priv.wu_ptr, layer.moe_priv.wd_ptr,
                        topk_idx_.data_ptr<int64_t>(), topk_w_.data_ptr(),
                        y_proj_.data_ptr(), moe_h_.data_ptr(),
                        d_model_, layer.moe_priv.d_exp, layer.moe_top_k,
                        nontemporal_lora_, true, stream);
                } else {
                    launch_zero_gather_moe_lora_swiglu_fp16(
                        h_norm_.data_ptr(),
                        layer.moe_main.wg_ptr, layer.moe_main.wu_ptr, layer.moe_main.wd_ptr,
                        layer.moe_lora.ga_ptr, layer.moe_lora.gb_ptr,
                        layer.moe_lora.ua_ptr, layer.moe_lora.ub_ptr,
                        layer.moe_lora.da_ptr, layer.moe_lora.db_ptr,
                        topk_idx_.data_ptr<int64_t>(), topk_w_.data_ptr(),
                        y_proj_.data_ptr(), moe_h_.data_ptr(), lora_h_.data_ptr(),
                        d_model_, layer.moe_main.d_exp, layer.moe_lora.rank, layer.moe_top_k,
                        nontemporal_lora_, stream);
                }
            }

            // 9. FFN Gated Residual Add
            launch_fused_gated_residual_add_fp16(
                h_.data_ptr(), y_proj_.data_ptr(),
                layer.ffn_gate.scale_ptr, layer.ffn_gate.shift_ptr,
                h_.data_ptr(), d_model_, layer.ffn_gate.mode, stream);
        }

        // 10. Final Norm + LM Head
        launch_fused_rmsnorm_fp16(
            h_.data_ptr(), final_norm_weight_.data_ptr(), h_norm_.data_ptr(),
            1, d_model_, norm_eps_, stream);
        if (use_aten_linear_) {
            at::mm_out(logits_2d_, h_norm_, lm_head_weight_t_);
        } else {
            launch_gemv_fp16(
                h_norm_.data_ptr(), lm_head_weight_.data_ptr(), logits_2d_.data_ptr(),
                vocab_size_, d_model_, stream);
        }
        return logits_out_;
    }

    torch::Tensor last_topk_idx() const {
        return topk_idx_.clone();
    }

private:
    void run_linear(
        const LinearOp& op,
        const torch::Tensor& x_2d,
        torch::Tensor& out_2d,
        bool /*is_ffn_down*/,
        hipStream_t stream) {
        if (op.has_lora) {
            launch_fused_shared_lora_gemv_fp16(
                x_2d.data_ptr(), op.w_ptr, op.a_ptr, op.b_ptr,
                out_2d.data_ptr(), lora_h_.data_ptr(),
                op.d_out, op.d_in, op.rank, op.lora_scale,
                nontemporal_lora_, stream);
        } else if (use_aten_linear_) {
            auto out_slice = out_2d.narrow(1, 0, op.d_out);
            at::mm_out(out_slice, x_2d, op.weight_t);
        } else {
            launch_gemv_fp16(x_2d.data_ptr(), op.w_ptr, out_2d.data_ptr(), op.d_out, op.d_in, stream);
        }
    }

    void run_swiglu(
        const LinearOp& gate,
        const LinearOp& up,
        const LinearOp& down,
        const torch::Tensor& x_2d,
        torch::Tensor& out_2d,
        hipStream_t stream) {
        int d_ff = gate.d_out;
        auto mid_slice = ffn_mid_.narrow(1, 0, d_ff);
        if (gate.has_lora && up.has_lora) {
            launch_fused_shared_lora_swiglu_gemv_fp16(
                x_2d.data_ptr(),
                gate.w_ptr, gate.a_ptr, gate.b_ptr,
                up.w_ptr, up.a_ptr, up.b_ptr,
                mid_slice.data_ptr(), lora_h_.data_ptr(),
                d_ff, gate.d_in, gate.rank, gate.lora_scale,
                nontemporal_lora_, stream);
        } else {
            launch_fused_swiglu_gemv_fp16(
                x_2d.data_ptr(), gate.w_ptr, up.w_ptr,
                mid_slice.data_ptr(), d_ff, gate.d_in, stream);
        }

        if (down.has_lora) {
            launch_fused_shared_lora_gemv_fp16(
                mid_slice.data_ptr(), down.w_ptr, down.a_ptr, down.b_ptr,
                out_2d.data_ptr(), lora_h_.data_ptr(),
                down.d_out, down.d_in, down.rank, down.lora_scale,
                nontemporal_lora_, stream);
        } else if (use_aten_linear_) {
            at::mm_out(out_2d, mid_slice, down.weight_t);
        } else {
            launch_gemv_fp16(mid_slice.data_ptr(), down.w_ptr, out_2d.data_ptr(), down.d_out, down.d_in, stream);
        }
    }

    void run_router(const RouterOp& r, const torch::Tensor& x_2d) {
        auto r_logits_2d = router_logits_.narrow(1, 0, r.n_experts);
        at::mm_out(r_logits_2d, x_2d, r.weight_t);
        auto r_logits_1d = r_logits_2d.squeeze(0);
        auto r_biased = router_biased_.narrow(0, 0, r.n_experts);
        at::add_out(r_biased, r_logits_1d, r.bias);
        auto topk_res = at::topk(r_biased, r.top_k, -1);
        auto idx = std::get<1>(topk_res);
        topk_idx_.narrow(0, 0, r.top_k).copy_(idx);
        auto gathered = at::gather(r_logits_1d, -1, idx);
        auto w = at::softmax(gathered.to(torch::kFloat32), -1).to(torch::kHalf);
        topk_w_.narrow(0, 0, r.top_k).copy_(w);
    }

    torch::Tensor tok_emb_weight_;
    torch::Tensor final_norm_weight_;
    torch::Tensor lm_head_weight_;
    torch::Tensor lm_head_weight_t_;
    torch::Tensor k_cache_;
    torch::Tensor v_cache_;
    torch::Tensor cos_cached_;
    torch::Tensor sin_cached_;

    int d_model_;
    int n_heads_;
    int n_kv_heads_;
    int head_dim_;
    int max_seq_len_;
    int vocab_size_;
    float norm_eps_;
    float attn_scale_;
    bool qk_norm_;
    bool is_shared_melt_;
    bool use_aten_linear_;
    bool use_custom_attn_;
    bool nontemporal_lora_;

    std::vector<LayerStep> layers_;

    torch::Tensor h_, h_norm_, q_, k_, v_, attn_out_, y_proj_, y_priv_, ffn_mid_, lora_h_, moe_h_;
    torch::Tensor router_logits_, router_biased_, topk_idx_, topk_w_, logits_out_;
    torch::Tensor q_2d_, k_2d_, v_2d_, attn_out_2d_, q_4d_, logits_2d_;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_rmsnorm_fp16", &py_fused_rmsnorm_fp16);
    m.def("fused_gated_residual_add_fp16", &py_fused_gated_residual_add_fp16);
    m.def("gemv_fp16", &py_gemv_fp16);
    m.def("fused_swiglu_gemv_fp16", &py_fused_swiglu_gemv_fp16);
    m.def("fused_shared_lora_gemv_fp16", &py_fused_shared_lora_gemv_fp16);
    m.def("zero_gather_moe_swiglu_fp16", &py_zero_gather_moe_swiglu_fp16);
    m.def("zero_gather_moe_lora_swiglu_fp16", &py_zero_gather_moe_lora_swiglu_fp16);
    m.def("gqa_decode_attn_fp16", &py_gqa_decode_attn_fp16);
    m.def("aten_sdpa_gqa_bench", &py_aten_sdpa_gqa_bench);

    py::class_<DecodeRunner>(m, "DecodeRunner")
        .def(py::init<
             torch::Tensor,
             torch::Tensor,
             torch::Tensor,
             torch::Tensor,
             torch::Tensor,
             torch::Tensor,
             torch::Tensor,
             int,
             int,
             int,
             int,
             int,
             double,
             bool,
             bool,
             bool,
             bool,
             bool,
             const py::list&>())
        .def("forward_step", &DecodeRunner::forward_step)
        .def("last_topk_idx", &DecodeRunner::last_topk_idx);
}
