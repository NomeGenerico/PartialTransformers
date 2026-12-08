import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

import src.models  # noqa: F401
from src.bench.run_stage25_close_gap import compute_stage25_plan
from src.core.accounting import compute_model_accounting
from src.core.base_model import ModelRegistry
from src.core.config import ModelConfig, load_config
from src.core.kv_cache import KVCache
from src.data.prepare_shards import generate_synthetic_shards
from src.kernels import build_decode_runner, is_hip_available
from src.train import train


class TestStage25Readiness(unittest.TestCase):
    def test_m3a_iso_vram_e36_accounting_and_forward_step_parity(self) -> None:
        m0_acc = compute_model_accounting(ModelRegistry.build(load_config("configs/m0_standard_moe.yaml").model), seq_len=512)
        m3a_e8_acc = compute_model_accounting(ModelRegistry.build(load_config("configs/m3a_partial_sticky_parallel.yaml").model), seq_len=512)
        e36_cfg = load_config("configs/m3a_iso_vram_e36.yaml")
        self.assertFalse(e36_cfg.train.enforce_param_budget)
        e36_model = ModelRegistry.build(e36_cfg.model).eval()
        e36_acc = compute_model_accounting(e36_model, seq_len=512)

        self.assertLessEqual(e36_acc["unique_non_emb_params"], m0_acc["unique_non_emb_params"])
        self.assertGreater(e36_acc["unique_non_emb_params"], 49_000_000)
        self.assertLess(abs(e36_acc["active_non_emb_params"] - m3a_e8_acc["active_non_emb_params"]), 100_000)

        # FP32 forward vs forward_step parity
        small_cfg = ModelConfig(
            arch="m3_partial_sticky_moe", m3_mode="parallel", vocab_size=128, d_model=64,
            n_heads=4, n_kv_heads=2, d_ff=128, n_effective_core_layers=4, block_depth=2,
            attn_mode="block_shared", n_experts=36, top_k=2, d_exp_shared=16, d_exp_priv=8, max_seq_len=32,
        )
        torch.manual_seed(0)
        sm = ModelRegistry.build(small_cfg).eval()
        tokens = torch.randint(0, 128, (1, 8), dtype=torch.long)
        with torch.no_grad():
            full_logits = sm(tokens).logits
            kv = sm.create_kv_cache(batch_size=1, max_seq_len=32, device=torch.device("cpu"), dtype=torch.float32)
            step_logits = torch.cat([sm.forward_step(tokens[:, t:t+1], pos=t, kv_cache=kv) for t in range(8)], dim=1)
        torch.testing.assert_close(full_logits, step_logits, atol=1e-4, rtol=1e-4)

    @unittest.skipUnless(is_hip_available(), "ROCm/HIP GPU not available")
    def test_m3a_iso_vram_e36_hip_runner_parity(self) -> None:
        device = torch.device("cuda")
        for d_model in (128, 512):
            with self.subTest(d_model=d_model):
                cfg = ModelConfig(
                    arch="m3_partial_sticky_moe", m3_mode="parallel", vocab_size=256, d_model=d_model,
                    n_heads=max(4, d_model // 64), n_kv_heads=2, d_ff=d_model * 2,
                    n_effective_core_layers=4, block_depth=4, attn_mode="block_shared",
                    n_experts=36, top_k=2, d_exp=64, d_exp_shared=32, d_exp_priv=16, max_seq_len=32,
                )
                torch.manual_seed(42)
                model = ModelRegistry.build(cfg).to(device=device, dtype=torch.float16).eval()
                kv_ref = KVCache(n_slots=model.num_effective_layers(), batch_size=1, n_kv_heads=cfg.n_kv_heads,
                                 max_seq_len=32, head_dim=cfg.head_dim, mode="separate", device=device, dtype=torch.float16)
                kv_hip = KVCache(n_slots=model.num_effective_layers(), batch_size=1, n_kv_heads=cfg.n_kv_heads,
                                 max_seq_len=32, head_dim=cfg.head_dim, mode="separate", device=device, dtype=torch.float16)
                runner = build_decode_runner(model, kv_hip)
                self.assertIsNotNone(runner)
                with torch.no_grad():
                    for pos in range(4):
                        tok = torch.tensor([[10 + pos]], device=device, dtype=torch.long)
                        ref = model.forward_step(tok, pos=pos, kv_cache=kv_ref)
                        got = runner.forward_step(tok, pos)
                        torch.testing.assert_close(got.float(), ref.float(), atol=5e-2, rtol=5e-2)

    def test_init_from_plateau_zero_token_overlap_and_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            shard_dir = tmp / "shards"
            runs_dir = tmp / "runs"
            generate_synthetic_shards(output_dir=shard_dir, vocab_size=256, num_train_shards=1,
                                      tokens_per_train_shard=16384, val_tokens=2048, seed=42)
            base_ov = [
                f"data.data_dir={shard_dir}", "data.seq_len=64", "model.vocab_size=256",
                "model.d_model=64", "model.n_heads=4", "model.n_kv_heads=2", "model.d_ff=128",
                "model.max_seq_len=64", f"train.output_dir={runs_dir}", "train.precision=fp32",
                "train.micro_batch_size=2", "train.grad_accum_steps=1", "train.eval_interval=4",
                "train.eval_batches=1", "train.log_interval=1", "train.diag_interval=0",
                "train.ckpt_interval=2", "train.save_final_ckpt_only=true", "train.enforce_param_budget=false",
            ]
            # Initial 3-step plateau (384 tokens)
            cfg1 = load_config("configs/b0_vanilla.yaml", overrides=base_ov + ["train.exp_name=p1", "train.max_tokens=384"])
            d1 = train(cfg1, device=torch.device("cpu"))
            ckpt3 = torch.load(d1 / "final.pt", map_location="cpu", weights_only=False)
            self.assertEqual(int(ckpt3["step"]), 3)
            cursor_after_3 = int(ckpt3["loader_state_dict"]["cursor"])

            # Extended 6-step plateau initialized from d1/final.pt -> advances from step 3 to 6 with zero overlap
            cfg2 = load_config("configs/b0_vanilla.yaml", overrides=base_ov + ["train.exp_name=p2", "train.max_tokens=768"])
            d2 = train(cfg2, device=torch.device("cpu"), init_from_plateau=d1 / "final.pt")
            ckpt6 = torch.load(d2 / "final.pt", map_location="cpu", weights_only=False)
            self.assertEqual(int(ckpt6["step"]), 6)
            self.assertEqual(int(ckpt6["loader_state_dict"]["cursor"]), cursor_after_3 * 2)
            lines = [json.loads(l) for l in (d2 / "metrics.jsonl").read_text().splitlines() if l.strip()]
            self.assertEqual([r["step"] for r in lines], [4, 5, 6])

        plan = compute_stage25_plan()
        self.assertAlmostEqual(plan["ext650"]["m3a_partial_sticky_parallel"]["iso_flop_tokens"] / 1e6, 574.7, places=0)
        self.assertAlmostEqual(plan["iso_vram"]["m3a_iso_vram_e36"]["iso_flop_tokens"] / 1e6, 375.0, places=0)

        res = subprocess.run(
            [sys.executable, "-m", "src.bench.run_stage25_close_gap", "--mode", "all", "--out-root", "/tmp/s25_dry", "--dry-run"],
            capture_output=True, text=True, check=True,
        )
        parsed = json.loads(res.stdout)
        self.assertIn("ext650", parsed)
        self.assertIn("iso_vram", parsed)


if __name__ == "__main__":
    unittest.main()
