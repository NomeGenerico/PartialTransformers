from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


class MemmapShardDataset:
    """Zero-copy np.memmap dataset over uint16 binary shards with deterministic indexing."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        seq_len: int = 512,
        seed: int = 42,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.seq_len = seq_len
        self.seed = seed

        meta_path = self.data_dir / "metadata.json"
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as f:
                self.metadata = json.load(f)
            key = "train_shards" if split == "train" else "val_shards"
            shard_names = self.metadata.get(key, [])
        else:
            self.metadata = {}
            prefix = "train_" if split == "train" else "val"
            shard_names = sorted(p.name for p in self.data_dir.glob(f"{prefix}*.bin"))

        if not shard_names:
            raise FileNotFoundError(f"No shards found for split '{split}' in {self.data_dir}")

        self.shards: List[np.memmap] = []
        self.shard_windows: List[int] = []
        self.cumulative_windows: List[int] = [0]

        for name in shard_names:
            mm = np.memmap(self.data_dir / name, dtype=np.uint16, mode="r")
            n_windows = max(0, (len(mm) - 1) // self.seq_len)
            if n_windows > 0:
                self.shards.append(mm)
                self.shard_windows.append(n_windows)
                self.cumulative_windows.append(self.cumulative_windows[-1] + n_windows)

        self.total_windows = self.cumulative_windows[-1]
        if self.total_windows == 0:
            raise ValueError(f"Dataset split '{split}' in {self.data_dir} has 0 complete windows of seq_len={seq_len}")

    def __len__(self) -> int:
        return self.total_windows

    def get_window(self, window_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        if window_idx < 0 or window_idx >= self.total_windows:
            raise IndexError(f"window_idx {window_idx} out of bounds [0, {self.total_windows})")

        # Binary search for shard
        lo, hi = 0, len(self.shards) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if self.cumulative_windows[mid] <= window_idx < self.cumulative_windows[mid + 1]:
                shard_idx = mid
                break
            elif window_idx < self.cumulative_windows[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        else:
            raise RuntimeError(f"Failed to locate window_idx {window_idx}")

        local_idx = window_idx - self.cumulative_windows[shard_idx]
        start = local_idx * self.seq_len
        end = start + self.seq_len + 1
        chunk = np.asarray(self.shards[shard_idx][start:end], dtype=np.int64)
        return chunk[:-1], chunk[1:]


class DeterministicDataLoader:
    """Deterministic dataloader with exact state_dict()/load_state_dict() for checkpoint resume."""

    def __init__(
        self,
        dataset: MemmapShardDataset,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = True,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

        self.epoch = 0
        self.cursor = 0
        self._order = self._build_order(self.epoch)

    def _build_order(self, epoch: int) -> np.ndarray:
        n = len(self.dataset)
        if not self.shuffle:
            return np.arange(n, dtype=np.int64)
        rng = np.random.default_rng(self.dataset.seed + epoch * 1000003)
        return rng.permutation(n).astype(np.int64)

    def __len__(self) -> int:
        n = len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def state_dict(self) -> Dict[str, Any]:
        return {
            "epoch": self.epoch,
            "cursor": self.cursor,
            "seed": self.dataset.seed,
            "seq_len": self.dataset.seq_len,
            "batch_size": self.batch_size,
            "shuffle": self.shuffle,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.epoch = int(state["epoch"])
        self.cursor = int(state["cursor"])
        self._order = self._build_order(self.epoch)

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        n = len(self._order)
        if self.cursor + self.batch_size > n:
            if not self.drop_last and self.cursor < n:
                indices = self._order[self.cursor:n]
                self.cursor = n
            else:
                self.epoch += 1
                self.cursor = 0
                self._order = self._build_order(self.epoch)
                indices = self._order[self.cursor:self.cursor + self.batch_size]
                self.cursor += len(indices)
        else:
            indices = self._order[self.cursor:self.cursor + self.batch_size]
            self.cursor += len(indices)

        x_list = []
        y_list = []
        for idx in indices:
            x, y = self.dataset.get_window(int(idx))
            x_list.append(x)
            y_list.append(y)

        x_batch = torch.from_numpy(np.stack(x_list, axis=0))
        y_batch = torch.from_numpy(np.stack(y_list, axis=0))
        return x_batch, y_batch

    def __iter__(self):
        self.cursor = 0
        self._order = self._build_order(self.epoch)
        while self.cursor < len(self._order):
            if self.drop_last and self.cursor + self.batch_size > len(self._order):
                break
            indices = self._order[self.cursor:self.cursor + self.batch_size]
            self.cursor += len(indices)
            x_list = []
            y_list = []
            for idx in indices:
                x, y = self.dataset.get_window(int(idx))
                x_list.append(x)
                y_list.append(y)
            yield (
                torch.from_numpy(np.stack(x_list, axis=0)),
                torch.from_numpy(np.stack(y_list, axis=0)),
            )
