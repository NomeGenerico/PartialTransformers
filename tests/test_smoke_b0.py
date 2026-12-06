import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from src.bench.decode_bench import run_decode_benchmark
from src.core.base_model import ModelRegistry
from src.core.config import load_config
from src.core.diagnostics import (
    BranchNormTracker,
    compute_router_stats,
    compute_shared_grad_cosine_sim,
)
from src.core.layers import SharedWithLoRALinear
from src.data.prepare_shards import generate_synthetic_shards
from src.data.synth_bio import SynthBioGenerator, compute_memorized_bits_per_param
from src.train import train


class TestSmokeB0(unittest.TestCase):
    def test_25_step_train_and_cooldown_branch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            shard_dir = tmp / "shards"
            runs_dir = tmp / "runs"
            generate_synthetic_shards(
                output_dir=shard_dir,
                vocab_size=512,
                num_train_shards=2,
                tokens_per_train_shard=32768,
                val_tokens=4096,
                seed=42,
            )

            # 25 steps * (batch 4 * grad_accum 1 * seq_len 64 = 256 tokens/step) = 6400 tokens
            cfg = load_config(
                "configs/b0_vanilla.yaml",
                overrides=[
                    f"data.data_dir={shard_dir}",
                    "data.seq_len=64",
                    "model.vocab_size=512",
                    "model.d_model=128",
                    "model.n_heads=4",
                    "model.n_kv_heads=2",
                    "model.d_ff=256",
                    "model.max_seq_len=64",
                    f"train.output_dir={runs_dir}",
                    "train.exp_name=b0_smoke",
                    "train.precision=fp32",
                    "train.micro_batch_size=4",
                    "train.grad_accum_steps=1",
                    "train.max_tokens=6400",
                    "train.eval_interval=25",
                    "train.eval_batches=2",
                    "train.log_interval=1",
                    "train.diag_interval=25",
                    "train.ckpt_interval=25",
                    "train.enforce_param_budget=false",
                ],
            )
            run_dir = train(cfg)

            acc_path = run_dir / "accounting.json"
            metrics_path = run_dir / "metrics.jsonl"
            ckpt_path = run_dir / "ckpt_step_25.pt"
            self.assertTrue(acc_path.exists())
            self.assertTrue(metrics_path.exists())
            self.assertTrue(ckpt_path.exists())

            acc = json.loads(acc_path.read_text(encoding="utf-8"))
            self.assertIn("unique_non_emb_params", acc)
            self.assertIn("active_non_emb_params", acc)

            lines = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(lines), 25)
            losses = [r["train_loss"] for r in lines]
            self.assertTrue(all(math.isfinite(x) for x in losses))
            self.assertLess(losses[-1], losses[0])
            self.assertIsNotNone(lines[-1]["val_loss"])

            # Verify branched cooldown does not mutate original plateau checkpoint
            ckpt_bytes_before = ckpt_path.read_bytes()
            cd_dir = train(cfg, cooldown_from=ckpt_path, cooldown_tokens=1024)
            self.assertTrue((cd_dir / "metrics.jsonl").exists())
            self.assertEqual(ckpt_bytes_before, ckpt_path.read_bytes())

    def test_decode_bench_16_steps(self) -> None:
        report = run_decode_benchmark(
            arch="b0_vanilla",
            d_model=128,
            seq_len=32,
            decode_steps=16,
            warmup_steps=2,
            dtype_str="fp32",
            kv_mode="separate",
        )
        self.assertGreater(report["tok_per_sec"], 0.0)
        self.assertGreater(report["ms_per_tok"], 0.0)
        self.assertGreater(report["single_layer_fp16_mb"], 0.0)

    def test_gpu_d512_memory_if_available(self) -> None:
        if not torch.cuda.is_available():
            return
        report = run_decode_benchmark(
            arch="b0_vanilla",
            d_model=512,
            seq_len=128,
            decode_steps=8,
            warmup_steps=2,
            dtype_str="fp16",
            kv_mode="separate",
        )
        self.assertGreater(report["peak_vram_mb"], 0.0)

    def test_diagnostics_and_synth_bio_sanity(self) -> None:
        # BranchNormTracker + SharedWithLoRALinear
        tracker = BranchNormTracker()
        tracker.enabled = True
        base_w = nn.Parameter(torch.randn(16, 16))
        layer = SharedWithLoRALinear(base_w, rank=4, layer_name="test_l0", branch_tracker=tracker.record)
        nn.init.normal_(layer.lora_B, std=0.1)
        _ = layer(torch.randn(2, 4, 16))
        summary = tracker.summary()
        self.assertIsNotNone(summary["mean_ratio"])
        self.assertGreater(summary["mean_ratio"], 0.0)

        # Shared-weight grad cosine similarity
        class SharedNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(32, 16)
                self.shared_lin = nn.Linear(16, 16, bias=False)
                self.head = nn.Linear(16, 32, bias=False)

            def forward(self, x, targets=None):
                h = self.emb(x)
                h = self.shared_lin(h)
                h = self.shared_lin(h)
                logits = self.head(h)
                loss = nn.functional.cross_entropy(logits.reshape(-1, 32), targets.reshape(-1))
                return logits, loss

        net = SharedNet()
        inp = torch.randint(0, 32, (2, 8))
        tgt = torch.randint(0, 32, (2, 8))
        cos_res = compute_shared_grad_cosine_sim(net, inp, tgt)
        self.assertGreaterEqual(cos_res["shared_weight_count"], 1)
        self.assertIsNotNone(cos_res["mean_cosine_sim"])

        # Router stats
        r_stats = compute_router_stats(torch.randn(16, 8), top_k=2)
        self.assertGreater(r_stats["normalized_entropy"], 0.0)
        self.assertLessEqual(r_stats["normalized_entropy"], 1.0001)

        # Synth bio
        gen = SynthBioGenerator(num_entities=10, seed=123)
        prose = gen.generate_training_prose()
        probes = gen.generate_qa_probes()
        self.assertEqual(len(prose), 10)
        self.assertEqual(len(probes), 50)
        bpp = compute_memorized_bits_per_param(
            [{"correct": True, "pool_size": p.pool_size} for p in probes],
            unique_non_emb_params=1000,
        )
        self.assertGreater(bpp["bits_per_param"], 0.0)

    def test_shared_grad_cosine_sim_two_lora_wrappers_scaled_backward(self) -> None:
        class TwoWrapperP1Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(32, 16)
                self.trunk = nn.Parameter(torch.randn(16, 16) * 0.1)
                self.wrap1 = SharedWithLoRALinear(self.trunk, rank=4, layer_name="w1")
                self.wrap2 = SharedWithLoRALinear(self.trunk, rank=4, layer_name="w2")
                self.head = nn.Linear(16, 32, bias=False)

            def forward(self, x: torch.Tensor, targets: torch.Tensor = None):
                h = self.emb(x)
                h = self.wrap1(h)
                h = self.wrap2(h)
                logits = self.head(h)
                loss = nn.functional.cross_entropy(logits.reshape(-1, 32), targets.reshape(-1))
                return logits, loss

        torch.manual_seed(7)
        net = TwoWrapperP1Net()
        inp = torch.randint(0, 32, (2, 8))
        tgt = torch.randint(0, 32, (2, 8))

        res_unscaled = compute_shared_grad_cosine_sim(net, inp, tgt, grad_scale=1.0)
        res_scaled = compute_shared_grad_cosine_sim(net, inp, tgt, grad_scale=65536.0)

        self.assertEqual(res_unscaled["shared_weight_count"], 1)
        self.assertEqual(res_scaled["shared_weight_count"], 1)
        first_key = next(iter(res_unscaled["per_weight"]))
        self.assertEqual(res_unscaled["per_weight"][first_key]["num_passes"], 2)
        self.assertTrue(math.isfinite(res_scaled["mean_cosine_sim"]))
        self.assertAlmostEqual(res_unscaled["mean_cosine_sim"], res_scaled["mean_cosine_sim"], places=4)

    def test_decode_bench_cpu_dtype_fallback_logging(self) -> None:
        report = run_decode_benchmark(
            arch="b0_vanilla",
            d_model=128,
            seq_len=32,
            decode_steps=4,
            warmup_steps=1,
            dtype_str="fp16",
            kv_mode="separate",
            device=torch.device("cpu"),
        )
        self.assertEqual(report["requested_dtype"], "fp16")
        self.assertEqual(report["dtype"], "fp32")

    def test_scaler_unscale_before_grad_clip(self) -> None:
        src_text = Path("src/train.py").read_text(encoding="utf-8")
        unscale_idx = src_text.index("scaler.unscale_(optimizer)")
        clip_idx = src_text.index("clip_grad_norm_(model.parameters(), cfg.train.grad_clip)", unscale_idx)
        self.assertLess(unscale_idx, clip_idx)


if __name__ == "__main__":
    unittest.main()
