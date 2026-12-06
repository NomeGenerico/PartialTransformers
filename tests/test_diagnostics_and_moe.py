import math
import unittest

import torch

import src.models  # noqa: F401
from src.core.base_model import ModelRegistry
from src.core.config import ModelConfig
from src.core.diagnostics import compute_router_stats, compute_shared_grad_cosine_sim
from src.models.moe import update_router_biases


class TestDiagnosticsAndMoE(unittest.TestCase):
    def test_diagnostics_branch_norm_and_router_stats(self) -> None:
        torch.manual_seed(42)
        inp = torch.randint(0, 128, (2, 8), dtype=torch.long)

        # Branch norm ratio on P1, P2, M3a, M3b
        for cfg in [
            ModelConfig(arch="p1_pinned_lora", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_bands=2, n_effective_core_layers=4, lora_rank=4),
            ModelConfig(arch="p2_parallel_ffn", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_bands=2, n_effective_core_layers=4, attn_mode="block_shared", d_ff_shared=64, d_ff_priv=64),
            ModelConfig(arch="m3_partial_sticky_moe", m3_mode="parallel", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2, n_experts=4, top_k=2, d_exp_shared=16, d_exp_priv=16),
            ModelConfig(arch="m3_partial_sticky_moe", m3_mode="lora", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2, n_experts=4, top_k=2, d_exp=32, expert_lora_rank=4),
        ]:
            model = ModelRegistry.build(cfg).eval()
            with torch.no_grad():
                out = model(inp, return_diagnostics=True)
            self.assertIn("branch_norm_ratio", out.diagnostics)
            self.assertIsNotNone(out.diagnostics["branch_norm_ratio"]["mean_ratio"])

        # Router stats on M0, M1, M2, M3a, M3b
        for cfg in [
            ModelConfig(arch="m0_standard_moe", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_core_layers=2, n_experts=4, top_k=2, d_exp=32),
            ModelConfig(arch="m1_shared_pool_moe", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2, n_experts=4, top_k=2, d_exp=32),
            ModelConfig(arch="m2_sticky_moe", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2, n_experts=4, top_k=2, d_exp=32),
            ModelConfig(arch="m3_partial_sticky_moe", m3_mode="parallel", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2, n_experts=4, top_k=2, d_exp_shared=16, d_exp_priv=16),
            ModelConfig(arch="m3_partial_sticky_moe", m3_mode="lora", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2, n_experts=4, top_k=2, d_exp=32, expert_lora_rank=4),
        ]:
            model = ModelRegistry.build(cfg).eval()
            with torch.no_grad():
                out = model(inp, return_diagnostics=True)
            self.assertIn("router_stats", out.diagnostics)
            self.assertGreater(len(out.diagnostics["router_stats"]), 0)

    def test_shared_grad_cosine_sim_on_phase2_variants(self) -> None:
        torch.manual_seed(3)
        inp = torch.randint(0, 128, (2, 8), dtype=torch.long)
        tgt = torch.randint(0, 128, (2, 8), dtype=torch.long)

        for cfg in [
            ModelConfig(arch="a1_local_loop", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_core_layers=2, r1=3, diff_mode="gates"),
            ModelConfig(arch="p1_pinned_lora", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_bands=2, n_effective_core_layers=4, lora_rank=4),
            ModelConfig(arch="m2_sticky_moe", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2, n_experts=4, top_k=2, d_exp=32),
            ModelConfig(arch="m3_partial_sticky_moe", m3_mode="lora", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2, n_experts=4, top_k=2, d_exp=32, expert_lora_rank=4),
        ]:
            model = ModelRegistry.build(cfg)
            res = compute_shared_grad_cosine_sim(model, inp, tgt)
            self.assertGreaterEqual(res["shared_weight_count"], 1, msg=f"No shared weights detected for {cfg.arch}")
            self.assertIsNotNone(res["mean_cosine_sim"])
            self.assertTrue(math.isfinite(res["mean_cosine_sim"]))

    def test_moe_aux_free_bias_and_switch_aux_loss(self) -> None:
        torch.manual_seed(5)
        inp = torch.randint(0, 128, (2, 16), dtype=torch.long)
        tgt = torch.randint(0, 128, (2, 16), dtype=torch.long)

        # 1. Aux-loss-free dynamic bias accumulates across micro-batches and updates once per step
        cfg_free = ModelConfig(
            arch="m2_sticky_moe", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128,
            n_effective_core_layers=4, block_depth=2, n_experts=4, top_k=2, d_exp=32,
            use_aux_free_balancing=True, router_bias_lr=1e-2,
        )
        m_free = ModelRegistry.build(cfg_free).train()
        bias_before = m_free.blocks[0].router.expert_bias.clone()
        out_free = m_free(inp, targets=tgt)
        self.assertIsNone(out_free.aux_loss)
        self.assertTrue(torch.equal(bias_before, m_free.blocks[0].router.expert_bias))
        self.assertTrue(m_free.blocks[0].router._has_accum_counts)
        _ = m_free(inp, targets=tgt)
        self.assertEqual(int(m_free.blocks[0].router._accum_counts.sum().item()), 2 * 2 * 16 * 2)
        updated = update_router_biases(m_free)
        self.assertEqual(updated, 2)
        self.assertFalse(torch.equal(bias_before, m_free.blocks[0].router.expert_bias))
        self.assertLess(abs(m_free.blocks[0].router.expert_bias.mean().item()), 1e-6)
        self.assertFalse(m_free.blocks[0].router._has_accum_counts)
        self.assertEqual(m_free.blocks[0].router._accum_counts.sum().item(), 0.0)

        # 2. Switch auxiliary load-balancing loss
        cfg_switch = ModelConfig(
            arch="m2_sticky_moe", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128,
            n_effective_core_layers=4, block_depth=2, n_experts=4, top_k=2, d_exp=32,
            use_aux_free_balancing=False, aux_loss_coef=0.01,
        )
        m_switch = ModelRegistry.build(cfg_switch).train()
        out_switch = m_switch(inp, targets=tgt)
        self.assertIsNotNone(out_switch.aux_loss)
        self.assertGreater(out_switch.aux_loss.item(), 0.0)
        self.assertTrue(torch.isfinite(out_switch.aux_loss).item())

    def test_moe_resid_init_scaling(self) -> None:
        torch.manual_seed(7)
        for cfg in [
            ModelConfig(arch="m0_standard_moe", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_core_layers=4, n_experts=4, top_k=2, d_exp=32),
            ModelConfig(arch="m1_shared_pool_moe", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2, attn_mode="block_shared", n_experts=4, top_k=2, d_exp=32),
            ModelConfig(arch="m2_sticky_moe", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2, attn_mode="block_shared", n_experts=4, top_k=2, d_exp=32),
            ModelConfig(arch="m3_partial_sticky_moe", m3_mode="parallel", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2, attn_mode="block_shared", n_experts=4, top_k=2, d_exp_shared=16, d_exp_priv=16),
            ModelConfig(arch="m3_partial_sticky_moe", m3_mode="lora", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2, attn_mode="block_shared", n_experts=4, top_k=2, d_exp=32, expert_lora_rank=4),
        ]:
            m = ModelRegistry.build(cfg)
            expected_resid = cfg.init_std / math.sqrt(2.0 * m.num_effective_layers())
            for name, mod in m.named_modules():
                if hasattr(mod, "o_proj") and hasattr(mod.o_proj, "weight"):
                    std = mod.o_proj.weight.std().item()
                    self.assertLess(abs(std - expected_resid), 0.0025, msg=f"{cfg.arch} {name} o_proj std={std} expected={expected_resid}")

    def test_router_stats_uses_expert_bias(self) -> None:
        logits = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 8, dtype=torch.float32)
        bias = torch.tensor([-5.0, 2.0, 0.0, 0.0], dtype=torch.float32)
        stats_unbiased = compute_router_stats(logits, top_k=1)
        stats_biased = compute_router_stats(logits, top_k=1, expert_bias=bias)
        self.assertEqual(stats_unbiased["expert_utilization"], [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(stats_biased["expert_utilization"], [0.0, 1.0, 0.0, 0.0])
        self.assertAlmostEqual(stats_biased["unbiased_max_to_mean_load_ratio"], 4.0)


if __name__ == "__main__":
    unittest.main()
