from __future__ import annotations

import math
from typing import Any, Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with FP32 variance accumulation."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = (x_fp32 * inv_rms).to(dtype=x.dtype)
        return normed * self.weight


class RoPE(nn.Module):
    """Rotary Position Embedding with dynamic sequence extension and offset indexing."""

    def __init__(self, head_dim: int, max_seq_len: int = 4096, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        self.head_dim = head_dim
        self.theta = float(theta)
        inv_freq = 1.0 / (self.theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._max_seq_len_cached = 0
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self._build_cache(max_seq_len, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        if seq_len <= self._max_seq_len_cached and self.cos_cached.device == device:
            return
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device=device))
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_cached = emb.cos()
        self.sin_cached = emb.sin()
        self._max_seq_len_cached = seq_len

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        return torch.cat((-x2, x1), dim=-1)

    def apply(self, x: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
        """Apply RoPE to tensor of shape (B, H, T, D) starting at pos_offset."""
        seq_len = x.shape[-2]
        needed = pos_offset + seq_len
        if needed > self._max_seq_len_cached or self.cos_cached.device != x.device:
            self._build_cache(max(needed, max(1, self._max_seq_len_cached * 2)), device=x.device)

        cos = self.cos_cached[pos_offset:needed].unsqueeze(0).unsqueeze(0)  # (1, 1, T, D)
        sin = self.sin_cached[pos_offset:needed].unsqueeze(0).unsqueeze(0)
        x_fp32 = x.float()
        out = (x_fp32 * cos) + (self._rotate_half(x_fp32) * sin)
        return out.to(dtype=x.dtype)


class LoRALinear(nn.Module):
    """Low-rank adapter linear layer: y = B(A(x)) * scaling (+ optional base)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: Optional[float] = None,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = float(alpha) if alpha is not None else float(rank)
        self.scaling = self.alpha / float(rank)

        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        if self.bias is not None:
            out = out + self.bias
        return out


class SharedWithLoRALinear(nn.Module):
    """Computes F.linear(x, W_shared) + B(A(x)) * scaling without merging weights."""

    def __init__(
        self,
        shared_weight: nn.Parameter,
        rank: int,
        alpha: Optional[float] = None,
        layer_name: str = "",
        branch_tracker: Optional[Callable[[str, torch.Tensor, torch.Tensor], None]] = None,
    ) -> None:
        super().__init__()
        if shared_weight.ndim != 2:
            raise ValueError(f"shared_weight must be 2D, got shape {tuple(shared_weight.shape)}")
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")

        self.shared_weight = shared_weight
        self.out_features, self.in_features = shared_weight.shape
        self.rank = rank
        self.alpha = float(alpha) if alpha is not None else float(rank)
        self.scaling = self.alpha / float(rank)
        self.layer_name = layer_name
        self.branch_tracker = branch_tracker

        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_shared = F.linear(x, self.shared_weight)
        y_priv = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        if self.branch_tracker is not None:
            self.branch_tracker(self.layer_name, y_shared, y_priv)
        return y_shared + y_priv


class PassGate(nn.Module):
    """Per-pass residual or FiLM modulation gate initialized cleanly for step 0."""

    def __init__(self, dim: int, mode: str = "scalar", init_value: float = 1.0) -> None:
        super().__init__()
        if mode not in {"scalar", "channel", "film"}:
            raise ValueError(f"Unsupported PassGate mode: {mode}")
        self.dim = dim
        self.mode = mode
        if mode == "scalar":
            self.scale = nn.Parameter(torch.tensor(float(init_value)))
            self.shift = None
        elif mode == "channel":
            self.scale = nn.Parameter(torch.full((dim,), float(init_value)))
            self.shift = None
        else:  # film
            self.scale = nn.Parameter(torch.full((dim,), float(init_value)))
            self.shift = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x * self.scale
        if self.shift is not None:
            out = out + self.shift
        return out


class GQAAttention(nn.Module):
    """Grouped-Query Attention with mandatory per-head QK-Norm and injectable projections."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        qk_norm: bool = True,
        norm_eps: float = 1e-6,
        dropout: float = 0.0,
        q_proj: Optional[nn.Module] = None,
        k_proj: Optional[nn.Module] = None,
        v_proj: Optional[nn.Module] = None,
        o_proj: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        if n_heads % n_kv_heads != 0:
            raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.qk_norm = qk_norm
        self.dropout = dropout

        self.q_proj = q_proj if q_proj is not None else nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = k_proj if k_proj is not None else nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = v_proj if v_proj is not None else nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = o_proj if o_proj is not None else nn.Linear(n_heads * self.head_dim, d_model, bias=False)

        if qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

    def forward(
        self,
        x: torch.Tensor,
        rope: RoPE,
        pos_offset: int = 0,
        kv_cache: Optional[Any] = None,
        slot_idx: int = 0,
        pass_idx: int = 0,
        gate_k: Optional[torch.Tensor] = None,
        gate_v: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = rope.apply(q, pos_offset=pos_offset)
        k = rope.apply(k, pos_offset=pos_offset)

        if kv_cache is not None:
            k, v = kv_cache.update(
                slot_idx=slot_idx,
                k=k,
                v=v,
                pos_offset=pos_offset,
                pass_idx=pass_idx,
                gate_k=gate_k,
                gate_v=gate_v,
            )

        if self.n_rep > 1:
            k_attn = k.repeat_interleave(self.n_rep, dim=1)
            v_attn = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_attn = k
            v_attn = v

        attn_dropout = self.dropout if self.training else 0.0
        if kv_cache is None or (pos_offset == 0 and seq_len > 1):
            y = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=None, dropout_p=attn_dropout, is_causal=True
            )
        elif seq_len == 1:
            y = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=None, dropout_p=attn_dropout, is_causal=False
            )
        else:
            total_len = k_attn.shape[-2]
            q_pos = torch.arange(pos_offset, pos_offset + seq_len, device=q.device).unsqueeze(1)
            k_pos = torch.arange(total_len, device=q.device).unsqueeze(0)
            causal_mask = k_pos <= q_pos
            y = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=causal_mask, dropout_p=attn_dropout, is_causal=False
            )

        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(y)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network with injectable projections."""

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        gate_proj: Optional[nn.Module] = None,
        up_proj: Optional[nn.Module] = None,
        down_proj: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.gate_proj = gate_proj if gate_proj is not None else nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = up_proj if up_proj is not None else nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = down_proj if down_proj is not None else nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
