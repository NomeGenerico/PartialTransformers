import tempfile
import unittest
from pathlib import Path

import torch

from src.data.dataset import DeterministicDataLoader, MemmapShardDataset
from src.data.prepare_shards import generate_synthetic_shards
from src.train import WSDScheduler


class TestDatasetAndWSD(unittest.TestCase):
    def test_deterministic_dataloader_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            shard_dir = Path(tmpdir) / "shards"
            generate_synthetic_shards(
                output_dir=shard_dir,
                vocab_size=512,
                num_train_shards=2,
                tokens_per_train_shard=8192,
                val_tokens=2048,
                seed=77,
            )

            ds1 = MemmapShardDataset(shard_dir, split="train", seq_len=64, seed=42)
            ds2 = MemmapShardDataset(shard_dir, split="train", seq_len=64, seed=42)
            dl1 = DeterministicDataLoader(ds1, batch_size=4, shuffle=True)
            dl2 = DeterministicDataLoader(ds2, batch_size=4, shuffle=True)

            saved_state = None
            for step in range(6):
                x1, y1 = dl1.next_batch()
                x2, y2 = dl2.next_batch()
                self.assertTrue(torch.equal(x1, x2))
                self.assertTrue(torch.equal(y1, y2))
                if step == 2:
                    saved_state = dl1.state_dict()

            # Resume a third dataloader from step 2 and confirm batches 3..5 match
            ds3 = MemmapShardDataset(shard_dir, split="train", seq_len=64, seed=42)
            dl3 = DeterministicDataLoader(ds3, batch_size=4, shuffle=True)
            dl3.load_state_dict(saved_state)

            ds_ref = MemmapShardDataset(shard_dir, split="train", seq_len=64, seed=42)
            dl_ref = DeterministicDataLoader(ds_ref, batch_size=4, shuffle=True)
            for _ in range(3):
                dl_ref.next_batch()

            for _ in range(3):
                xr, yr = dl_ref.next_batch()
                x3, y3 = dl3.next_batch()
                self.assertTrue(torch.equal(xr, x3))
                self.assertTrue(torch.equal(yr, y3))

    def test_wsd_scheduler_and_cooldown_branch(self) -> None:
        sched = WSDScheduler(
            total_steps=100,
            peak_lr=1e-3,
            min_lr=0.0,
            warmup_frac=0.10,
            decay_frac=0.20,
            mode="wsd",
        )
        # Warmup: steps 0..9
        self.assertAlmostEqual(sched.get_lr(0), 1e-4, places=7)
        self.assertAlmostEqual(sched.get_lr(9), 1e-3, places=7)
        # Plateau: steps 10..79
        self.assertAlmostEqual(sched.get_lr(10), 1e-3, places=7)
        self.assertAlmostEqual(sched.get_lr(50), 1e-3, places=7)
        self.assertAlmostEqual(sched.get_lr(79), 1e-3, places=7)
        # Decay: steps 80..100
        self.assertAlmostEqual(sched.get_lr(80), 1e-3, places=7)
        self.assertAlmostEqual(sched.get_lr(90), 5e-4, places=7)
        self.assertAlmostEqual(sched.get_lr(100), 0.0, places=7)

        # Branched cooldown
        cd = WSDScheduler(total_steps=10, peak_lr=1e-3, min_lr=0.0, mode="cooldown", start_lr=1e-3)
        self.assertAlmostEqual(cd.get_lr(0), 1e-3, places=7)
        self.assertAlmostEqual(cd.get_lr(5), 5e-4, places=7)
        self.assertAlmostEqual(cd.get_lr(10), 0.0, places=7)


if __name__ == "__main__":
    unittest.main()
