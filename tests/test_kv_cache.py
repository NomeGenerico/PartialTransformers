import unittest

import torch

from src.core.base_model import ModelRegistry
from src.core.config import ModelConfig
from src.core.kv_cache import KVCache, MELTGate
import src.models  # noqa: F401


class TestKVCache(unittest.TestCase):
    def test_b0_forward_vs_forward_step_fp32(self) -> None:
        torch.manual_seed(0)
        cfg = ModelConfig(
            arch="b0_vanilla",
            vocab_size=256,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            n_prelude_layers=1,
            n_core_layers=2,
            n_coda_layers=1,
            max_seq_len=32,
            kv_mode="separate",
        )
        model = ModelRegistry.build(cfg).eval()
        tokens = torch.randint(0, cfg.vocab_size, (2, 12), dtype=torch.long)

        with torch.no_grad():
            full_logits = model(tokens).logits

            kv_cache = model.create_kv_cache(batch_size=2, max_seq_len=32, dtype=torch.float32)
            step_logits = []
            for pos in range(tokens.shape[1]):
                out = model.forward_step(tokens[:, pos : pos + 1], pos=pos, kv_cache=kv_cache)
                step_logits.append(out)
            step_logits_cat = torch.cat(step_logits, dim=1)

        max_diff = (full_logits - step_logits_cat).abs().max().item()
        self.assertLess(max_diff, 1e-4, msg=f"Max logit diff {max_diff} exceeded 1e-4")

    def test_shared_melt_kv_cache_multipass(self) -> None:
        cache = KVCache(
            n_slots=2,
            batch_size=1,
            n_kv_heads=2,
            max_seq_len=16,
            head_dim=8,
            mode="shared_melt",
            dtype=torch.float32,
        )
        melt_gate = MELTGate(n_passes=3, n_kv_heads=2)

        k0 = torch.randn(1, 2, 4, 8)
        v0 = torch.randn(1, 2, 4, 8)
        k_out0, v_out0 = cache.update(slot_idx=0, k=k0, v=v0, pos_offset=0, pass_idx=0)
        self.assertEqual(k_out0.shape, (1, 2, 4, 8))
        self.assertTrue(torch.allclose(k_out0, k0))

        for p in (1, 2):
            gk, gv = melt_gate.get_gates(p)
            kp = torch.randn(1, 2, 4, 8)
            vp = torch.randn(1, 2, 4, 8)
            k_out, v_out = cache.update(
                slot_idx=0, k=kp, v=vp, pos_offset=0, pass_idx=p, gate_k=gk, gate_v=gv
            )
            self.assertEqual(k_out.shape, (1, 2, 4, 8))
            self.assertEqual(v_out.shape, (1, 2, 4, 8))
            self.assertFalse(torch.isnan(k_out).any().item())
            self.assertFalse(torch.isnan(v_out).any().item())


if __name__ == "__main__":
    unittest.main()
