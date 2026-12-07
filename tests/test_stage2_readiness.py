import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from src.bench.run_stage2_sweep import (
    ALL_CONFIGS,
    _build_backup_sync_cmd,
    _restore_from_drive,
    compute_stage2a_plan,
)
from src.core.config import load_config
from src.data.prepare_shards import generate_synthetic_shards
from src.train import _resolve_precision, train


class TestStage2Readiness(unittest.TestCase):
    def test_bf16_disables_grad_scaler(self) -> None:
        prec_cuda, scaler_cuda = _resolve_precision("bf16", torch.device("cuda"))
        self.assertEqual(prec_cuda, "bf16")
        self.assertIsNone(scaler_cuda)

        prec_cpu, scaler_cpu = _resolve_precision("bf16", torch.device("cpu"))
        self.assertEqual(prec_cpu, "bf16")
        self.assertIsNone(scaler_cpu)

    def test_track_a_gate_init_configs(self) -> None:
        self.assertAlmostEqual(load_config("configs/a1_local_3x.yaml").model.gate_init, 0.3333, places=4)
        self.assertAlmostEqual(load_config("configs/a2_block_3x.yaml").model.gate_init, 0.3333, places=4)
        self.assertAlmostEqual(load_config("configs/a3_hybrid_2x2.yaml").model.gate_init, 0.25, places=4)

    def test_auto_resume_from_latest_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            shard_dir = tmp / "shards"
            runs_dir = tmp / "runs"
            generate_synthetic_shards(
                output_dir=shard_dir,
                vocab_size=256,
                num_train_shards=1,
                tokens_per_train_shard=16384,
                val_tokens=2048,
                seed=42,
            )

            base_overrides = [
                f"data.data_dir={shard_dir}",
                "data.seq_len=64",
                "model.vocab_size=256",
                "model.d_model=64",
                "model.n_heads=4",
                "model.n_kv_heads=2",
                "model.d_ff=128",
                "model.max_seq_len=64",
                f"train.output_dir={runs_dir}",
                "train.exp_name=resume_test",
                "train.precision=fp32",
                "train.micro_batch_size=2",
                "train.grad_accum_steps=1",
                "train.eval_interval=4",
                "train.eval_batches=1",
                "train.log_interval=1",
                "train.diag_interval=0",
                "train.ckpt_interval=2",
                "train.save_final_ckpt_only=true",
                "train.enforce_param_budget=false",
            ]
            # Phase 1: train 4 steps (512 tokens) -> writes latest.pt & final.pt at step 4
            cfg1 = load_config("configs/b0_vanilla.yaml", overrides=base_overrides + ["train.max_tokens=512"])
            run_dir = train(cfg1, device=torch.device("cpu"))
            self.assertTrue((run_dir / "latest.pt").exists())
            self.assertTrue((run_dir / "final.pt").exists())
            ckpt4 = torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=False)
            self.assertEqual(int(ckpt4["step"]), 4)

            # Phase 2: resume with max_tokens=1024 (8 steps total) -> continues from step 5 to 8
            cfg2 = load_config("configs/b0_vanilla.yaml", overrides=base_overrides + ["train.max_tokens=1024"])
            train(cfg2, device=torch.device("cpu"), resume=True)
            ckpt8 = torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=False)
            self.assertEqual(int(ckpt8["step"]), 8)
            lines = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual([r["step"] for r in lines], [1, 2, 3, 4, 5, 6, 7, 8])

    def test_stage2a_milestone_plan_and_dry_run(self) -> None:
        plan = compute_stage2a_plan(ALL_CONFIGS, iso_token_target=250_000_000, seq_len=512)
        self.assertEqual(set(plan.keys()), set(ALL_CONFIGS))
        self.assertAlmostEqual(plan["b0_vanilla"]["iso_flop_tokens"] / 1e6, 424.8, places=0)
        self.assertAlmostEqual(plan["a1_local_3x"]["iso_flop_tokens"] / 1e6, 250.0, places=0)
        self.assertAlmostEqual(plan["a3_hybrid_2x2"]["iso_flop_tokens"] / 1e6, 207.3, places=0)
        self.assertAlmostEqual(plan["m0_standard_moe"]["iso_flop_tokens"] / 1e6, 344.9, places=0)
        self.assertAlmostEqual(plan["m3a_partial_sticky_parallel"]["iso_flop_tokens"] / 1e6, 375.6, places=0)
        self.assertTrue(plan["a1_local_3x"]["merged_milestones"])
        self.assertFalse(plan["b0_vanilla"]["merged_milestones"])

        with tempfile.TemporaryDirectory() as tmpdir:
            res = subprocess.run(
                [sys.executable, "-m", "src.bench.run_stage2_sweep", "--wave", "wave1", "--out-root", tmpdir, "--dry-run"],
                capture_output=True,
                text=True,
                check=True,
            )
            parsed = json.loads(res.stdout)
            self.assertEqual(len(parsed), 6)

    def test_drive_backup_restore_on_resume_and_skip_on_done(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            shard_dir = tmp / "shards"
            drive_dir = tmp / "drive_backup"
            vm1_out = tmp / "vm1_out" / "b0_vanilla"
            vm2_out = tmp / "vm2_out" / "b0_vanilla"
            generate_synthetic_shards(
                output_dir=shard_dir,
                vocab_size=256,
                num_train_shards=1,
                tokens_per_train_shard=16384,
                val_tokens=2048,
                seed=42,
            )

            base_overrides = [
                f"data.data_dir={shard_dir}",
                "data.seq_len=64",
                "model.vocab_size=256",
                "model.d_model=64",
                "model.n_heads=4",
                "model.n_kv_heads=2",
                "model.d_ff=128",
                "model.max_seq_len=64",
                "train.exp_name=plateau",
                "train.precision=fp32",
                "train.micro_batch_size=2",
                "train.grad_accum_steps=1",
                "train.eval_interval=2",
                "train.eval_batches=1",
                "train.log_interval=1",
                "train.diag_interval=0",
                "train.ckpt_interval=2",
                "train.save_final_ckpt_only=true",
                "train.enforce_param_budget=false",
            ]
            # VM1 trains 2 steps and syncs to Drive
            cfg1 = load_config(
                "configs/b0_vanilla.yaml",
                overrides=base_overrides + [f"train.output_dir={vm1_out}", "train.max_tokens=256"],
            )
            sync_cmd1 = _build_backup_sync_cmd(vm1_out, None, drive_dir, "b0_vanilla")
            train(cfg1, device=torch.device("cpu"), sync_cmd=sync_cmd1)
            self.assertTrue((drive_dir / "b0_vanilla" / "plateau" / "latest.pt").exists())

            # Fresh VM2 restores from Drive and resumes to 4 steps
            skipped = _restore_from_drive(vm2_out, drive_dir, "b0_vanilla")
            self.assertFalse(skipped)
            self.assertTrue((vm2_out / "plateau" / "latest.pt").exists())
            cfg2 = load_config(
                "configs/b0_vanilla.yaml",
                overrides=base_overrides + [f"train.output_dir={vm2_out}", "train.max_tokens=512"],
            )
            train(cfg2, device=torch.device("cpu"), resume=True)
            ckpt4 = torch.load(vm2_out / "plateau" / "latest.pt", map_location="cpu", weights_only=False)
            self.assertEqual(int(ckpt4["step"]), 4)

            # Once done.json exists on Drive, _restore_from_drive copies it and signals skip=True
            (drive_dir / "b0_vanilla" / "done.json").write_text('{"config": "b0_vanilla"}', encoding="utf-8")
            vm3_out = tmp / "vm3_out" / "b0_vanilla"
            self.assertTrue(_restore_from_drive(vm3_out, drive_dir, "b0_vanilla"))
            self.assertTrue((vm3_out / "done.json").exists())

    def test_batched_synth_bio_completion_eval_parity(self) -> None:
        from src.core.base_model import ModelRegistry
        from src.eval.evaluate import evaluate_synth_bio

        class _MockTok:
            def encode(self, text: str):
                class _Enc:
                    ids = [1 + (ord(c) % 60) for c in text[-12:]]
                return _Enc()

            def decode(self, ids) -> str:
                return " ".join(str(i) for i in ids)

        torch.manual_seed(0)
        cfg = load_config(
            "configs/b0_vanilla.yaml",
            overrides=[
                "model.vocab_size=128",
                "model.d_model=64",
                "model.n_heads=4",
                "model.n_kv_heads=2",
                "model.d_ff=128",
                "model.max_seq_len=64",
            ],
        ).model
        model = ModelRegistry.build(cfg).eval()
        tok = _MockTok()
        r1 = evaluate_synth_bio(model, tok, 1000, num_entities=4, probe_mode="completion", batch_size=1, max_gen_tokens=4)
        r8 = evaluate_synth_bio(model, tok, 1000, num_entities=4, probe_mode="completion", batch_size=8, max_gen_tokens=4)
        self.assertEqual(r1["total_probes"], 20.0)
        self.assertAlmostEqual(r1["exact_match_acc"], r8["exact_match_acc"])
        self.assertAlmostEqual(r1["bits_per_param"], r8["bits_per_param"])


if __name__ == "__main__":
    unittest.main()
