import math
import unittest

import torch

import src.models  # noqa: F401
from src.bench.decode_bench import run_decode_benchmark
from src.bench.run_stage0_matrix import DEFAULT_MATRIX_CONFIGS, run_stage0_matrix
from src.core.base_model import ModelRegistry
from src.core.config import ModelConfig, TrainConfig
from src.train import build_optimizer


class TestSmokePhase2(unittest.TestCase):
    def test_5_step_training_smoke_across_families(self) -> None:
        torch.manual_seed(11)
        inp = torch.randint(0, 128, (2, 16), dtype=torch.long)
        tgt = torch.randint(0, 128, (2, 16), dtype=torch.long)
        t_cfg = TrainConfig(lr=1e-3, weight_decay=0.1)

        configs = [
            ModelConfig(arch="a1_local_loop", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_core_layers=2, r1=3, diff_mode="gates"),
            ModelConfig(arch="p1_pinned_lora", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_bands=2, n_effective_core_layers=4, lora_rank=4),
            ModelConfig(arch="p2_parallel_ffn", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_bands=2, n_effective_core_layers=4, attn_mode="block_shared", d_ff_shared=64, d_ff_priv=64),
            ModelConfig(arch="m0_standard_moe", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_core_layers=2, n_experts=4, top_k=2, d_exp=32),
            ModelConfig(arch="m2_sticky_moe", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2, n_experts=4, top_k=2, d_exp=32),
            ModelConfig(arch="m3_partial_sticky_moe", m3_mode="parallel", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2, n_experts=4, top_k=2, d_exp_shared=16, d_exp_priv=16),
            ModelConfig(arch="m3_partial_sticky_moe", m3_mode="lora", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2, n_experts=4, top_k=2, d_exp=32, expert_lora_rank=4),
        ]

        for m_cfg in configs:
            label = f"{m_cfg.arch}_{m_cfg.m3_mode}" if m_cfg.arch == "m3_partial_sticky_moe" else m_cfg.arch
            with self.subTest(model=label):
                model = ModelRegistry.build(m_cfg).train()
                opt = build_optimizer(model, t_cfg)
                losses = []
                for _ in range(5):
                    opt.zero_grad(set_to_none=True)
                    out = model(inp, targets=tgt)
                    loss = out.loss + (out.aux_loss if out.aux_loss is not None else 0.0)
                    loss.backward()
                    opt.step()
                    losses.append(float(loss.item()))
                self.assertTrue(all(math.isfinite(x) for x in losses))
                self.assertLess(losses[-1], losses[0])

    def test_stage0_matrix_smoke(self) -> None:
        rows = run_stage0_matrix(
            config_paths=DEFAULT_MATRIX_CONFIGS,
            d_model=128,
            seq_len=32,
            decode_steps=4,
            warmup_steps=1,
            dtype_str="fp32",
            kv_mode="separate",
        )
        self.assertEqual(len(rows), 12)
        for row in rows:
            self.assertGreater(row["unique_M"], 0.0)
            self.assertGreater(row["active_M"], 0.0)
            self.assertGreater(row["tok_per_sec"], 0.0)

    def test_synthetic_fast_prefill_and_cudagraph_smoke(self) -> None:
        has_gpu = torch.cuda.is_available()
        rows = run_stage0_matrix(
            config_paths=["configs/b0_vanilla.yaml", "configs/m2_sticky_moe_b4.yaml"],
            d_model=128,
            seq_len=32,
            decode_steps=8,
            warmup_steps=4,
            dtype_str="fp16" if has_gpu else "fp32",
            kv_mode="separate",
            prefill_mode="synthetic_fast",
            use_cudagraph=True,
        )
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertGreater(row["tok_per_sec"], 0.0)
            self.assertGreater(row["eff_bw_gbs"], 0.0)
            self.assertIn(row["graphed"], (True, False))


if __name__ == "__main__":
    unittest.main()
