import unittest

import torch
import torch.nn as nn

from src.core.accounting import (
    assert_unique_param_budget,
    compute_model_accounting,
    count_unique_params,
)
from src.core.base_model import ExecutionStep, ModelRegistry
from src.core.config import load_config
from src.core.layers import SharedWithLoRALinear
import src.models  # noqa: F401


class DummyThreePassModule(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for _ in range(3):
            x = self.proj(x)
        return x


class TestAccounting(unittest.TestCase):
    def test_dummy_reused_linear_counts(self) -> None:
        mod = DummyThreePassModule(dim=16)
        sample = torch.randn(1, 4, 16)
        summary = compute_model_accounting(mod, seq_len=4, dtype_bytes=2, sample_input=sample)
        self.assertEqual(summary["unique_non_emb_params"], 256)
        self.assertEqual(summary["active_non_emb_params"], 768)
        self.assertEqual(summary["theoretical_decode_weight_bytes"]["no_cache_reuse"], 768 * 2)
        self.assertEqual(summary["theoretical_decode_weight_bytes"]["lru_decode_weight_bytes"], 256 * 2)
        self.assertEqual(summary["theoretical_decode_weight_bytes"]["ideal_pinned_weight_bytes"], 256 * 2)
        self.assertEqual(summary["theoretical_decode_weight_bytes"]["ideal_l2_pinning"], 256 * 2)

    def test_b0_accounting_and_budget_guardrail(self) -> None:
        cfg = load_config("configs/b0_vanilla.yaml")
        self.assertEqual(cfg.train.target_non_emb, 16_915_712)
        model = ModelRegistry.build(cfg.model)
        summary = compute_model_accounting(model, seq_len=cfg.data.seq_len)

        self.assertEqual(summary["unique_non_emb_params"], 16_915_712)
        self.assertEqual(summary["unique_non_emb_params"], summary["active_non_emb_params"])
        self.assertEqual(summary["num_physical_layers"], 6)
        self.assertEqual(summary["num_effective_layers"], 6)
        self.assertGreater(summary["train_flops_per_token"], 0)
        self.assertGreater(summary["decode_flops_per_token"], 0)

        # Passes exact canonical target
        assert_unique_param_budget(model, target_non_emb=cfg.train.target_non_emb, tol=0.02)

        # Fails when target is far away
        with self.assertRaises(AssertionError):
            assert_unique_param_budget(model, target_non_emb=10_000_000, tol=0.02)

    def test_lru_vs_ideal_pinned_and_moe_active_fraction(self) -> None:
        # 1. Interleaved 24 MB shared trunk (3 passes) + 3 distinct 12 MB streaming private tensors under 32 MB L2.
        # Under LRU, each 12 MB private tensor + 24 MB trunk > 32 MB, evicting the trunk every pass.
        # Under ideal_pinned_weight_bytes, the reused trunk stays pinned (24 MB once) and private tensors stream (36 MB).
        mb = 1024 * 1024
        elems_24mb_fp16 = (24 * mb) // 2
        elems_12mb_fp16 = (12 * mb) // 2

        class PinnedVsStreamModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.trunk = nn.Parameter(torch.empty(1, elems_24mb_fp16))
                self.priv = nn.ParameterList([nn.Parameter(torch.empty(1, elems_12mb_fp16)) for _ in range(3)])

            def iter_execution_trace(self):
                # Wrap parameters in lightweight modules exposing parameters()
                class ParamHolder(nn.Module):
                    def __init__(self, p: nn.Parameter) -> None:
                        super().__init__()
                        self.w = p

                trunk_holder = ParamHolder(self.trunk)
                steps = []
                for i in range(3):
                    steps.append(ExecutionStep(name=f"trunk_pass_{i}", module=trunk_holder, pass_idx=i))
                    steps.append(ExecutionStep(name=f"priv_pass_{i}", module=ParamHolder(self.priv[i]), pass_idx=i))
                return steps

        m_pin = PinnedVsStreamModel()
        acc_pin = compute_model_accounting(m_pin, seq_len=128, dtype_bytes=2, l2_cache_mb=32.0)
        wb = acc_pin["theoretical_decode_weight_bytes"]
        self.assertEqual(wb["no_cache_reuse"], (3 * 24 + 3 * 12) * mb)
        self.assertEqual(wb["ideal_pinned_weight_bytes"], (24 + 3 * 12) * mb)
        self.assertGreater(wb["lru_decode_weight_bytes"], wb["ideal_pinned_weight_bytes"])

        # 2. MoE pool of 64 MB with active_fraction=0.25 (16 MB active working set <= 32 MB L2) over 4 sticky passes.
        elems_64mb_fp16 = (64 * mb) // 2

        class StickyMoEModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.pool = nn.Parameter(torch.empty(1, elems_64mb_fp16))

            def iter_execution_trace(self):
                class ParamHolder(nn.Module):
                    def __init__(self, p: nn.Parameter) -> None:
                        super().__init__()
                        self.w = p

                pool_holder = ParamHolder(self.pool)
                return [
                    ExecutionStep(name=f"moe_pass_{i}", module=pool_holder, pass_idx=i, active_fraction=0.25)
                    for i in range(4)
                ]

        m_moe = StickyMoEModel()
        acc_moe = compute_model_accounting(m_moe, seq_len=128, dtype_bytes=2, l2_cache_mb=32.0)
        wb_moe = acc_moe["theoretical_decode_weight_bytes"]
        self.assertEqual(wb_moe["lru_decode_weight_bytes"], 16 * mb)
        self.assertEqual(wb_moe["ideal_pinned_weight_bytes"], 16 * mb)

    def test_shared_with_lora_device_and_checkpoint_safety(self) -> None:
        class SharedLoRAModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.trunk = nn.Parameter(torch.randn(16, 16))
                self.wrap1 = SharedWithLoRALinear(self.trunk, rank=4, layer_name="w1")
                self.wrap2 = SharedWithLoRALinear(self.trunk, rank=4, layer_name="w2")

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.wrap2(self.wrap1(x))

        model = SharedLoRAModel()
        self.assertEqual(model.wrap1.shared_weight.data_ptr(), model.trunk.data_ptr())
        self.assertEqual(model.wrap2.shared_weight.data_ptr(), model.trunk.data_ptr())
        self.assertEqual(count_unique_params(model)["unique_non_emb_params"], 16 * 16 + 2 * (4 * 16 + 16 * 4))

        # Move / cast via model.to()
        model.to(device="cpu", dtype=torch.float64)
        self.assertEqual(model.wrap1.shared_weight.data_ptr(), model.trunk.data_ptr())
        self.assertEqual(model.wrap2.shared_weight.data_ptr(), model.trunk.data_ptr())
        model.to(device="cpu", dtype=torch.float32)
        self.assertEqual(model.wrap1.shared_weight.data_ptr(), model.trunk.data_ptr())

        if torch.cuda.is_available():
            model.to(device="cuda")
            self.assertEqual(model.wrap1.shared_weight.data_ptr(), model.trunk.data_ptr())
            self.assertEqual(model.wrap2.shared_weight.data_ptr(), model.trunk.data_ptr())
            model.to(device="cpu")

        # Save state_dict, mutate weights, and load_state_dict()
        sd = {k: v.clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            model.trunk.zero_()
            model.wrap1.lora_A.zero_()
        model.load_state_dict(sd)
        self.assertEqual(model.wrap1.shared_weight.data_ptr(), model.trunk.data_ptr())
        self.assertEqual(model.wrap2.shared_weight.data_ptr(), model.trunk.data_ptr())
        self.assertTrue(torch.equal(model.wrap1.shared_weight, sd["trunk"]))


if __name__ == "__main__":
    unittest.main()
