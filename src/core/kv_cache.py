from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class MELTGate(nn.Module):
    """Learnable per-pass sigmoid update gate for shared_melt KV cache mode."""

    def __init__(self, n_passes: int, n_kv_heads: int, init_logit: float = 0.0) -> None:
        super().__init__()
        self.n_passes = n_passes
        self.n_kv_heads = n_kv_heads
        self.k_logits = nn.Parameter(torch.full((n_passes, n_kv_heads), float(init_logit)))
        self.v_logits = nn.Parameter(torch.full((n_passes, n_kv_heads), float(init_logit)))

    def get_gates(self, pass_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        idx = min(pass_idx, self.n_passes - 1)
        g_k = torch.sigmoid(self.k_logits[idx]).view(1, self.n_kv_heads, 1, 1)
        g_v = torch.sigmoid(self.v_logits[idx]).view(1, self.n_kv_heads, 1, 1)
        return g_k, g_v


class KVCache:
    """Static pre-allocated KV-cache supporting both `separate` and `shared_melt` modes."""

    def __init__(
        self,
        n_slots: int,
        batch_size: int,
        n_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        mode: str = "separate",
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if mode not in {"separate", "shared_melt"}:
            raise ValueError(f"Unsupported KV cache mode: {mode}")
        self.n_slots = n_slots
        self.batch_size = batch_size
        self.n_kv_heads = n_kv_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.mode = mode
        self.dtype = dtype

        shape = (n_slots, batch_size, n_kv_heads, max_seq_len, head_dim)
        self.k_cache = torch.zeros(shape, device=device, dtype=dtype)
        self.v_cache = torch.zeros(shape, device=device, dtype=dtype)

    def reset(self) -> None:
        self.k_cache.zero_()
        self.v_cache.zero_()

    def update(
        self,
        slot_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        pos_offset: int,
        pass_idx: int = 0,
        gate_k: Optional[torch.Tensor] = None,
        gate_v: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = k.shape[-2]
        end_pos = pos_offset + seq_len
        if end_pos > self.max_seq_len:
            raise ValueError(f"Sequence position {end_pos} exceeds max_seq_len {self.max_seq_len}")
        if slot_idx < 0 or slot_idx >= self.n_slots:
            raise ValueError(f"slot_idx {slot_idx} out of range [0, {self.n_slots})")

        k_cast = k.to(dtype=self.dtype)
        v_cast = v.to(dtype=self.dtype)

        if self.mode == "separate" or pass_idx == 0:
            self.k_cache[slot_idx, :, :, pos_offset:end_pos, :] = k_cast
            self.v_cache[slot_idx, :, :, pos_offset:end_pos, :] = v_cast
        else:
            gk = gate_k.to(dtype=self.dtype) if gate_k is not None else 0.5
            gv = gate_v.to(dtype=self.dtype) if gate_v is not None else 0.5
            k_prev = self.k_cache[slot_idx, :, :, pos_offset:end_pos, :]
            v_prev = self.v_cache[slot_idx, :, :, pos_offset:end_pos, :]
            self.k_cache[slot_idx, :, :, pos_offset:end_pos, :] = (1.0 - gk) * k_prev + gk * k_cast
            self.v_cache[slot_idx, :, :, pos_offset:end_pos, :] = (1.0 - gv) * v_prev + gv * v_cast

        return (
            self.k_cache[slot_idx, :, :, :end_pos, :],
            self.v_cache[slot_idx, :, :, :end_pos, :],
        )

    def memory_bytes(self) -> int:
        return (self.k_cache.numel() + self.v_cache.numel()) * self.k_cache.element_size()

    def bytes_read_per_token(self, seq_len: int) -> int:
        elem_bytes = self.k_cache.element_size()
        return 2 * self.n_slots * self.n_kv_heads * seq_len * self.head_dim * elem_bytes
