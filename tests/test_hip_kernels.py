import time
import unittest

import torch
import torch.nn.functional as F

import src.models  # noqa: F401
from src.bench.decode_bench import scale_model_config_for_width
from src.bench.run_stage0_matrix import DEFAULT_MATRIX_CONFIGS
from src.core.accounting import compute_model_accounting
from src.core.base_model import ModelRegistry
from src.core.config import load_config
from src.kernels import build_decode_runner, is_hip_available, load_hip_kernels


@unittest.skipUnless(is_hip_available(), "ROCm/HIP GPU not available")
class TestHipKernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ext = load_hip_kernels()
        if cls.ext is None:
            raise unittest.SkipTest("HIP extension failed to compile/load")
        cls.device = torch.device("cuda")

    def test_fused_rmsnorm_fp16_parity(self) -> None:
        torch.manual_seed(0)
        for n_rows, dim in [(1, 1024), (1, 2048), (16, 64), (4, 128)]:
            with self.subTest(n_rows=n_rows, dim=dim):
                x = torch.randn((n_rows, dim), device=self.device, dtype=torch.float16)
                w = torch.randn((dim,), device=self.device, dtype=torch.float16)
                eps = 1e-6

                x32 = x.float()
                inv_rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
                ref = (x32 * inv_rms) * w.float()
                out = self.ext.fused_rmsnorm_fp16(x, w, eps)
                self.assertEqual(out.dtype, torch.float16)
                torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=1e-2)

    def test_fused_gated_residual_add_fp16_parity(self) -> None:
        torch.manual_seed(1)
        dim = 1024
        h = torch.randn((1, dim), device=self.device, dtype=torch.float16)
        y = torch.randn((1, dim), device=self.device, dtype=torch.float16)
        s_scalar = torch.tensor(0.75, device=self.device, dtype=torch.float16)
        s_chan = torch.randn((dim,), device=self.device, dtype=torch.float16)
        b_chan = torch.randn((dim,), device=self.device, dtype=torch.float16)

        # mode 0: none
        out0 = self.ext.fused_gated_residual_add_fp16(h, y, None, None, 0)
        torch.testing.assert_close(out0.float(), h.float() + y.float(), atol=2e-2, rtol=1e-2)

        # mode 1: scalar
        out1 = self.ext.fused_gated_residual_add_fp16(h, y, s_scalar, None, 1)
        torch.testing.assert_close(out1.float(), h.float() + s_scalar.float() * y.float(), atol=2e-2, rtol=1e-2)

        # mode 2: channel
        out2 = self.ext.fused_gated_residual_add_fp16(h, y, s_chan, None, 2)
        torch.testing.assert_close(out2.float(), h.float() + s_chan.float() * y.float(), atol=2e-2, rtol=1e-2)

        # mode 3: film
        out3 = self.ext.fused_gated_residual_add_fp16(h, y, s_chan, b_chan, 3)
        torch.testing.assert_close(out3.float(), h.float() + s_chan.float() * y.float() + b_chan.float(), atol=2e-2, rtol=1e-2)

    def test_gemv_and_swiglu_fp16_parity(self) -> None:
        torch.manual_seed(2)
        for d_out, d_in in [(1024, 1024), (256, 1024), (2816, 1024), (1024, 2816), (64, 28)]:
            with self.subTest(d_out=d_out, d_in=d_in):
                x = torch.randn((1, 1, d_in), device=self.device, dtype=torch.float16) * 0.2
                w = torch.randn((d_out, d_in), device=self.device, dtype=torch.float16) * 0.2
                ref = F.linear(x.float(), w.float())
                out = self.ext.gemv_fp16(x, w)
                torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=1e-2)

        x = torch.randn((1, 1, 1024), device=self.device, dtype=torch.float16) * 0.2
        wg = torch.randn((2816, 1024), device=self.device, dtype=torch.float16) * 0.2
        wu = torch.randn((2816, 1024), device=self.device, dtype=torch.float16) * 0.2
        ref_sw = F.silu(F.linear(x.float(), wg.float())) * F.linear(x.float(), wu.float())
        out_sw = self.ext.fused_swiglu_gemv_fp16(x, wg, wu)
        torch.testing.assert_close(out_sw.float(), ref_sw, atol=2e-2, rtol=1e-2)

    def test_fused_shared_lora_gemv_fp16_parity(self) -> None:
        torch.manual_seed(3)
        for d_out, d_in, rank in [(1024, 1024, 56), (1536, 1536, 28)]:
            for nt in (False, True):
                with self.subTest(d_out=d_out, d_in=d_in, rank=rank, nontemporal=nt):
                    x = torch.randn((1, 1, d_in), device=self.device, dtype=torch.float16) * 0.2
                    ws = torch.randn((d_out, d_in), device=self.device, dtype=torch.float16) * 0.2
                    a = torch.randn((rank, d_in), device=self.device, dtype=torch.float16) * 0.2
                    b = torch.randn((d_out, rank), device=self.device, dtype=torch.float16) * 0.2
                    scale = 1.0
                    ref = F.linear(x.float(), ws.float()) + scale * F.linear(F.linear(x.float(), a.float()), b.float())
                    out = self.ext.fused_shared_lora_gemv_fp16(x, ws, a, b, scale, nt)
                    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=1e-2)

    def test_zero_gather_moe_and_lora_fp16_parity(self) -> None:
        torch.manual_seed(4)
        n_exp, d_model, d_exp, top_k, rank = 8, 512, 256, 2, 8
        x = torch.randn((1, 1, d_model), device=self.device, dtype=torch.float16) * 0.2
        wg = torch.randn((n_exp, d_exp, d_model), device=self.device, dtype=torch.float16) * 0.2
        wu = torch.randn((n_exp, d_exp, d_model), device=self.device, dtype=torch.float16) * 0.2
        wd = torch.randn((n_exp, d_model, d_exp), device=self.device, dtype=torch.float16) * 0.2
        topk_idx = torch.tensor([2, 5], device=self.device, dtype=torch.long)
        topk_w = torch.tensor([0.6, 0.4], device=self.device, dtype=torch.float16)

        ref = torch.zeros((1, 1, d_model), device=self.device, dtype=torch.float32)
        for k_i in range(top_k):
            e = int(topk_idx[k_i].item())
            h = F.silu(F.linear(x.float(), wg[e].float())) * F.linear(x.float(), wu[e].float())
            ref += topk_w[k_i].float() * F.linear(h, wd[e].float())

        for nt in (False, True):
            out = self.ext.zero_gather_moe_swiglu_fp16(x, wg, wu, wd, topk_idx, topk_w, nt)
            torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=1e-2)

        # M3b LoRA MoE
        gA = torch.randn((n_exp, rank, d_model), device=self.device, dtype=torch.float16) * 0.2
        gB = torch.randn((n_exp, d_exp, rank), device=self.device, dtype=torch.float16) * 0.2
        uA = torch.randn((n_exp, rank, d_model), device=self.device, dtype=torch.float16) * 0.2
        uB = torch.randn((n_exp, d_exp, rank), device=self.device, dtype=torch.float16) * 0.2
        dA = torch.randn((n_exp, rank, d_exp), device=self.device, dtype=torch.float16) * 0.2
        dB = torch.randn((n_exp, d_model, rank), device=self.device, dtype=torch.float16) * 0.2

        ref_lora = torch.zeros((1, 1, d_model), device=self.device, dtype=torch.float32)
        for k_i in range(top_k):
            e = int(topk_idx[k_i].item())
            g = F.linear(x.float(), wg[e].float()) + F.linear(F.linear(x.float(), gA[e].float()), gB[e].float())
            u = F.linear(x.float(), wu[e].float()) + F.linear(F.linear(x.float(), uA[e].float()), uB[e].float())
            h = F.silu(g) * u
            d_out = F.linear(h, wd[e].float()) + F.linear(F.linear(h, dA[e].float()), dB[e].float())
            ref_lora += topk_w[k_i].float() * d_out

        for nt in (False, True):
            out_lora = self.ext.zero_gather_moe_lora_swiglu_fp16(
                x, wg, wu, wd, gA, gB, uA, uB, dA, dB, topk_idx, topk_w, nt
            )
            torch.testing.assert_close(out_lora.float(), ref_lora, atol=2e-2, rtol=1e-2)

    def test_gqa_decode_attn_fp16_parity(self) -> None:
        torch.manual_seed(5)
        n_heads, n_kv_heads, head_dim, kv_len = 16, 4, 64, 512
        q = torch.randn((n_heads, head_dim), device=self.device, dtype=torch.float16) * 0.5
        kc = torch.randn((2, 1, n_kv_heads, kv_len, head_dim), device=self.device, dtype=torch.float16) * 0.5
        vc = torch.randn((2, 1, n_kv_heads, kv_len, head_dim), device=self.device, dtype=torch.float16) * 0.5

        out = self.ext.gqa_decode_attn_fp16(q, kc, vc, 1, kv_len)
        k_ref = kc[1, 0].float().repeat_interleave(n_heads // n_kv_heads, dim=0)
        v_ref = vc[1, 0].float().repeat_interleave(n_heads // n_kv_heads, dim=0)
        ref = F.scaled_dot_product_attention(
            q.float().view(1, n_heads, 1, head_dim),
            k_ref.unsqueeze(0),
            v_ref.unsqueeze(0),
            is_causal=False,
        ).view(n_heads, head_dim)
        torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=1e-2)

    def test_cpp_runner_parity_all_12_models(self) -> None:
        torch.manual_seed(7)
        for d_model in (128, 512):
            for cfg_path in DEFAULT_MATRIX_CONFIGS:
                with self.subTest(d_model=d_model, config=cfg_path):
                    exp_cfg = load_config(cfg_path)
                    m_cfg = scale_model_config_for_width(exp_cfg.model, d_model=d_model, max_seq_len=64)
                    model = ModelRegistry.build(m_cfg).to(device=self.device, dtype=torch.float16).eval()

                    # Populate non-zero LoRA B & non-unit PassGate weights so LoRA/gate paths are non-trivial
                    with torch.no_grad():
                        for name, p in model.named_parameters():
                            if "lora_B" in name or "_B" in name:
                                p.normal_(0.0, 0.02)
                            elif "scale" in name and p.numel() <= d_model:
                                p.uniform_(0.5, 1.5)

                    kv_ref = model.create_kv_cache(batch_size=1, max_seq_len=64, device=self.device, dtype=torch.float16)
                    kv_cpp = model.create_kv_cache(batch_size=1, max_seq_len=64, device=self.device, dtype=torch.float16)
                    runner = build_decode_runner(model, kv_cpp, use_aten_linear=False, use_custom_attn=True)

                    tokens = torch.randint(0, m_cfg.vocab_size, (1, 4), device=self.device, dtype=torch.long)
                    with torch.no_grad():
                        for pos in range(4):
                            tok = tokens[:, pos : pos + 1]
                            ref_logits = model.forward_step(tok, pos=pos, kv_cache=kv_ref)
                            cpp_logits = runner.forward_step(tok, pos)
                            max_diff = (ref_logits - cpp_logits).abs().max().item()
                            self.assertLess(max_diff, 5e-2, msg=f"{cfg_path} d={d_model} pos={pos} diff={max_diff}")

                        if m_cfg.arch.startswith("m"):
                            # Verify exact top_k expert indices on last block/layer router
                            captured_idx = []
                            def _hook(_mod, _inp, out):
                                captured_idx.append(out[0].detach().view(-1))
                            if m_cfg.arch == "m0_standard_moe":
                                hdl = model.core_layers[-1].router.register_forward_hook(_hook)
                            elif m_cfg.arch == "m1_shared_pool_moe":
                                hdl = model.blocks[-1].routers[-1].register_forward_hook(_hook)
                            else:
                                hdl = model.blocks[-1].router.register_forward_hook(_hook)
                            try:
                                _ = model.forward_step(tokens[:, 3:4], pos=4, kv_cache=kv_ref)
                            finally:
                                hdl.remove()
                            _ = runner.forward_step(tokens[:, 3:4], 4)
                            cpp_idx = runner.last_topk_idx()[: m_cfg.top_k]
                            self.assertTrue(
                                torch.equal(captured_idx[0], cpp_idx),
                                msg=f"{cfg_path} d={d_model} topk mismatch: ref={captured_idx[0].tolist()} cpp={cpp_idx.tolist()}",
                            )

    def test_cpp_runner_shared_melt_parity(self) -> None:
        torch.manual_seed(9)
        for cfg_path in ("configs/a1_local_3x.yaml", "configs/m2_sticky_moe_b4.yaml"):
            with self.subTest(config=cfg_path):
                exp_cfg = load_config(cfg_path)
                m_cfg = scale_model_config_for_width(exp_cfg.model, d_model=256, max_seq_len=32, kv_mode="shared_melt")
                model = ModelRegistry.build(m_cfg).to(device=self.device, dtype=torch.float16).eval()
                kv_ref = model.create_kv_cache(batch_size=1, max_seq_len=32, device=self.device, dtype=torch.float16)
                kv_cpp = model.create_kv_cache(batch_size=1, max_seq_len=32, device=self.device, dtype=torch.float16)
                runner = build_decode_runner(model, kv_cpp, use_aten_linear=False, use_custom_attn=True)
                tokens = torch.randint(0, m_cfg.vocab_size, (1, 4), device=self.device, dtype=torch.long)
                with torch.no_grad():
                    for pos in range(4):
                        tok = tokens[:, pos : pos + 1]
                        ref_logits = model.forward_step(tok, pos=pos, kv_cache=kv_ref)
                        cpp_logits = runner.forward_step(tok, pos)
                        max_diff = (ref_logits - cpp_logits).abs().max().item()
                        self.assertLess(max_diff, 5e-2)

    def test_cpp_runner_speedup_over_eager_b1_d1024(self) -> None:
        exp_cfg = load_config("configs/b1_iso_active.yaml")
        m_cfg = scale_model_config_for_width(exp_cfg.model, d_model=1024, max_seq_len=560)
        model = ModelRegistry.build(m_cfg).to(device=self.device, dtype=torch.float16).eval()
        acc = compute_model_accounting(model, seq_len=512, dtype_bytes=2)
        pinned_mb = acc["theoretical_decode_weight_bytes"]["ideal_pinned_weight_bytes"] / (1024.0 * 1024.0)

        kv_eager = model.create_kv_cache(batch_size=1, max_seq_len=560, device=self.device, dtype=torch.float16)
        kv_cpp = model.create_kv_cache(batch_size=1, max_seq_len=560, device=self.device, dtype=torch.float16)
        kv_eager.k_cache[:, :, :, :511, :].normal_(0.0, 0.02)
        kv_eager.v_cache[:, :, :, :511, :].normal_(0.0, 0.02)
        kv_cpp.k_cache.copy_(kv_eager.k_cache)
        kv_cpp.v_cache.copy_(kv_eager.v_cache)

        runner = build_decode_runner(model, kv_cpp, use_aten_linear=False, use_custom_attn=True)
        tok = torch.zeros((1, 1), device=self.device, dtype=torch.long)

        with torch.no_grad():
            for _ in range(10):
                model.forward_step(tok, pos=511, kv_cache=kv_eager)
                runner.forward_step(tok, 511)
            torch.cuda.synchronize()

            s1, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s1.record()
            for _ in range(32):
                model.forward_step(tok, pos=511, kv_cache=kv_eager)
            e1.record()
            torch.cuda.synchronize()
            eager_ms = float(s1.elapsed_time(e1)) / 32.0

            s2, e2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s2.record()
            for _ in range(32):
                runner.forward_step(tok, 511)
            e2.record()
            torch.cuda.synchronize()
            cpp_ms = float(s2.elapsed_time(e2)) / 32.0

        eff_bw_gbs = (pinned_mb * 1.048576) / max(1e-9, cpp_ms)
        self.assertLess(cpp_ms, eager_ms * 0.6, msg=f"Expected strong speedup: cpp={cpp_ms:.2f}ms vs eager={eager_ms:.2f}ms")
        self.assertGreater(eff_bw_gbs, 25.0, msg=f"Expected eff_bw > 25 GB/s, got {eff_bw_gbs:.2f}")

    def test_bandwidth_gate_gemv_vs_rocblas(self) -> None:
        from src.bench.bench_micro_kernels import run_micro_kernel_bench

        rep = run_micro_kernel_bench(warmup=10, iters=60)
        self.assertTrue(
            rep["summary"]["gemv_gate_80pct_passed"],
            msg=f"GEMV failed >=80% rocBLAS gate: {rep['summary']}",
        )


if __name__ == "__main__":
    unittest.main()
