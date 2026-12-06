import unittest

import torch

import src.models  # noqa: F401
from src.bench.decode_bench import scale_model_config_for_width
from src.core.accounting import assert_unique_param_budget, compute_model_accounting, count_unique_params
from src.core.base_model import ModelRegistry
from src.core.config import ModelConfig, load_config


ISO_UNIQUE_CONFIGS = [
    "configs/b0_vanilla.yaml",
    "configs/a1_local_3x.yaml",
    "configs/a2_block_3x.yaml",
    "configs/a3_hybrid_2x2.yaml",
    "configs/p1_pinned_lora.yaml",
    "configs/p2_parallel_ffn.yaml",
    "configs/m1_shared_pool_moe.yaml",
    "configs/m2_sticky_moe_b4.yaml",
    "configs/m3a_partial_sticky_parallel.yaml",
    "configs/m3b_partial_sticky_lora.yaml",
]


class TestModelsBudgetAndParity(unittest.TestCase):
    def test_all_iso_unique_configs_within_budget(self) -> None:
        for path in ISO_UNIQUE_CONFIGS:
            with self.subTest(config=path):
                cfg = load_config(path)
                model = ModelRegistry.build(cfg.model)
                assert_unique_param_budget(
                    model, target_non_emb=cfg.train.target_non_emb, tol=cfg.train.param_budget_tol
                )
                acc = compute_model_accounting(model, seq_len=cfg.data.seq_len)
                self.assertGreater(acc["active_non_emb_params"], 0)

    def test_b1_iso_active_control(self) -> None:
        cfg = load_config("configs/b1_iso_active.yaml")
        model = ModelRegistry.build(cfg.model)
        acc = compute_model_accounting(model, seq_len=cfg.data.seq_len)
        self.assertEqual(acc["num_effective_layers"], 14)
        self.assertGreater(acc["unique_non_emb_params"], 35_000_000)

    def test_m0_iso_active_control(self) -> None:
        m0_cfg = load_config("configs/m0_standard_moe.yaml")
        m2_cfg = load_config("configs/m2_sticky_moe_b4.yaml")
        m0 = ModelRegistry.build(m0_cfg.model)
        m2 = ModelRegistry.build(m2_cfg.model)
        m0_acc = compute_model_accounting(m0, seq_len=m0_cfg.data.seq_len)
        m2_acc = compute_model_accounting(m2, seq_len=m2_cfg.data.seq_len)
        self.assertGreater(m0_acc["unique_non_emb_params"], 45_000_000)
        # M0 active params match M2 within ~10% (M0 has per-layer attn; M2 has block-shared attn)
        self.assertGreater(m0_acc["active_non_emb_params"], m2_acc["active_non_emb_params"])
        self.assertEqual(m0_cfg.model.d_exp, m2_cfg.model.d_exp)
        self.assertEqual(m0_cfg.model.n_experts, m2_cfg.model.n_experts)
        self.assertEqual(m0_cfg.model.top_k, m2_cfg.model.top_k)

    def test_m2_beats_m1_decode_bytes_at_512_and_1024(self) -> None:
        m1_base = load_config("configs/m1_shared_pool_moe.yaml").model
        m2_base = load_config("configs/m2_sticky_moe_b4.yaml").model
        for d_model in (512, 1024):
            with self.subTest(d_model=d_model):
                m1 = ModelRegistry.build(scale_model_config_for_width(m1_base, d_model=d_model))
                m2 = ModelRegistry.build(scale_model_config_for_width(m2_base, d_model=d_model))
                m1_wb = compute_model_accounting(m1, seq_len=512, dtype_bytes=2, l2_cache_mb=32.0)[
                    "theoretical_decode_weight_bytes"
                ]
                m2_wb = compute_model_accounting(m2, seq_len=512, dtype_bytes=2, l2_cache_mb=32.0)[
                    "theoretical_decode_weight_bytes"
                ]
                self.assertLess(m2_wb["lru_decode_weight_bytes"], m1_wb["lru_decode_weight_bytes"])
                self.assertLess(m2_wb["ideal_pinned_weight_bytes"], m1_wb["ideal_pinned_weight_bytes"])

    def test_b0_single_layer_l2_cliff_1024_and_1536_and_lora_scaling(self) -> None:
        b0_base = load_config("configs/b0_vanilla.yaml").model
        cfg_1024 = scale_model_config_for_width(b0_base, d_model=1024)
        self.assertEqual(cfg_1024.head_dim, 64)
        self.assertEqual(cfg_1024.n_heads, 16)
        self.assertEqual(cfg_1024.n_kv_heads, 4)
        acc_1024 = compute_model_accounting(ModelRegistry.build(cfg_1024), seq_len=512, dtype_bytes=2, l2_cache_mb=32.0)
        self.assertGreaterEqual(acc_1024["single_layer_fp16_mb"], 20.5)
        self.assertLessEqual(acc_1024["single_layer_fp16_mb"], 22.5)
        self.assertTrue(acc_1024["fits_l2_single_layer"])

        cfg_1536 = scale_model_config_for_width(b0_base, d_model=1536)
        self.assertEqual(cfg_1536.head_dim, 64)
        self.assertEqual(cfg_1536.n_heads, 24)
        self.assertEqual(cfg_1536.n_kv_heads, 6)
        acc_1536 = compute_model_accounting(ModelRegistry.build(cfg_1536), seq_len=512, dtype_bytes=2, l2_cache_mb=32.0)
        self.assertGreaterEqual(acc_1536["single_layer_fp16_mb"], 47.0)
        self.assertLessEqual(acc_1536["single_layer_fp16_mb"], 49.5)
        self.assertFalse(acc_1536["fits_l2_single_layer"])

        p1_base = load_config("configs/p1_pinned_lora.yaml").model
        self.assertEqual(scale_model_config_for_width(p1_base, d_model=1024).lora_rank, 56)
        self.assertEqual(scale_model_config_for_width(p1_base, d_model=1536).lora_rank, 84)

    def test_forward_vs_forward_step_parity_all_variants(self) -> None:
        small_configs = [
            ModelConfig(arch="b0_vanilla", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_core_layers=2, max_seq_len=32),
            ModelConfig(arch="a1_local_loop", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_core_layers=2, r1=3, diff_mode="gates", max_seq_len=32),
            ModelConfig(arch="a2_block_loop", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_core_layers=2, r2=3, diff_mode="gates", max_seq_len=32),
            ModelConfig(arch="a3_hybrid_nested", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_core_layers=2, r1=2, r2=2, diff_mode="gates", max_seq_len=32),
            ModelConfig(arch="p1_pinned_lora", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_bands=2, n_effective_core_layers=4, lora_rank=8, max_seq_len=32),
            ModelConfig(arch="p2_parallel_ffn", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_bands=2, n_effective_core_layers=4, attn_mode="block_shared", d_ff_shared=64, d_ff_priv=64, max_seq_len=32),
            ModelConfig(arch="m0_standard_moe", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_core_layers=2, n_experts=4, top_k=2, d_exp=32, max_seq_len=32),
            ModelConfig(arch="m1_shared_pool_moe", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2, attn_mode="block_shared", n_experts=4, top_k=2, d_exp=32, max_seq_len=32),
            ModelConfig(arch="m2_sticky_moe", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2, attn_mode="block_shared", n_experts=4, top_k=2, d_exp=32, max_seq_len=32),
            ModelConfig(arch="m3_partial_sticky_moe", m3_mode="parallel", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2, attn_mode="block_shared", n_experts=4, top_k=2, d_exp_shared=16, d_exp_priv=16, max_seq_len=32),
            ModelConfig(arch="m3_partial_sticky_moe", m3_mode="lora", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2, attn_mode="block_shared", n_experts=4, top_k=2, d_exp=32, expert_lora_rank=4, max_seq_len=32),
        ]

        torch.manual_seed(0)
        tokens = torch.randint(0, 128, (2, 10), dtype=torch.long)

        for m_cfg in small_configs:
            label = f"{m_cfg.arch}_{m_cfg.m3_mode}" if m_cfg.arch == "m3_partial_sticky_moe" else m_cfg.arch
            with self.subTest(model=label):
                model = ModelRegistry.build(m_cfg).eval()
                with torch.no_grad():
                    full_logits = model(tokens).logits
                    kv_cache = model.create_kv_cache(batch_size=2, max_seq_len=32, dtype=torch.float32)
                    steps = [
                        model.forward_step(tokens[:, pos : pos + 1], pos=pos, kv_cache=kv_cache)
                        for pos in range(tokens.shape[1])
                    ]
                    step_logits = torch.cat(steps, dim=1)
                max_diff = (full_logits - step_logits).abs().max().item()
                self.assertLess(max_diff, 1e-4, msg=f"{label} max logit diff {max_diff} >= 1e-4")

    def test_shared_melt_kv_cache_on_looped_and_sticky(self) -> None:
        torch.manual_seed(1)
        tokens = torch.randint(0, 128, (1, 8), dtype=torch.long)
        for arch, extra in [
            ("a1_local_loop", {"n_core_layers": 2, "r1": 3}),
            ("a2_block_loop", {"n_core_layers": 2, "r2": 3}),
            ("a3_hybrid_nested", {"n_core_layers": 2, "r1": 2, "r2": 2}),
            ("m2_sticky_moe", {"n_effective_core_layers": 4, "block_depth": 2, "n_experts": 4, "top_k": 2, "d_exp": 32}),
        ]:
            with self.subTest(arch=arch):
                cfg = ModelConfig(
                    arch=arch, vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128,
                    max_seq_len=32, kv_mode="shared_melt", diff_mode="gates", **extra
                )
                model = ModelRegistry.build(cfg).eval()
                kv_cache = model.create_kv_cache(batch_size=1, max_seq_len=32, dtype=torch.float32)
                self.assertEqual(kv_cache.n_slots, model.num_physical_layers())
                with torch.no_grad():
                    for pos in range(tokens.shape[1]):
                        logits = model.forward_step(tokens[:, pos : pos + 1], pos=pos, kv_cache=kv_cache)
                        self.assertFalse(torch.isnan(logits).any().item())

    def test_data_ptr_integrity_after_dtype_and_state_dict(self) -> None:
        configs = [
            ModelConfig(arch="p1_pinned_lora", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_bands=2, n_effective_core_layers=4, lora_rank=4),
            ModelConfig(arch="p2_parallel_ffn", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_bands=2, n_effective_core_layers=4, attn_mode="block_shared", d_ff_shared=64, d_ff_priv=64),
            ModelConfig(arch="m2_sticky_moe", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2, n_experts=4, top_k=2, d_exp=32),
            ModelConfig(arch="m3_partial_sticky_moe", m3_mode="parallel", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2, n_experts=4, top_k=2, d_exp_shared=16, d_exp_priv=16),
            ModelConfig(arch="m3_partial_sticky_moe", m3_mode="lora", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2, n_experts=4, top_k=2, d_exp=32, expert_lora_rank=4),
        ]
        for cfg in configs:
            model = ModelRegistry.build(cfg)
            before_unique = count_unique_params(model)["unique_non_emb_params"]
            model.to(dtype=torch.float64)
            model.to(dtype=torch.float32)
            sd = {k: v.clone() for k, v in model.state_dict().items()}
            model.load_state_dict(sd)
            after_unique = count_unique_params(model)["unique_non_emb_params"]
            self.assertEqual(before_unique, after_unique)

            if cfg.arch == "p1_pinned_lora":
                self.assertEqual(
                    model.core_layers[0].ffn.gate_proj.shared_weight.data_ptr(),
                    model.trunks[0].w_gate.data_ptr(),
                )
            if cfg.arch == "m3_partial_sticky_moe" and cfg.m3_mode == "lora":
                blk = model.blocks[0]
                self.assertEqual(blk.base_pool.w_gate.shape[0], cfg.n_experts)
                self.assertEqual(len(blk.lora_pools), cfg.block_depth)


if __name__ == "__main__":
    unittest.main()
