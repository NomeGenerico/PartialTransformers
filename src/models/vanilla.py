from __future__ import annotations

import math
from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.base_model import BaseTransformer, ExecutionStep, ModelOutput, register_model
from src.core.config import ModelConfig
from src.core.kv_cache import KVCache, MELTGate
from src.core.layers import GQAAttention, RMSNorm, RoPE, SwiGLU


class TransformerBlock(nn.Module):
    """Standard pre-norm GQA + SwiGLU Transformer block."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = GQAAttention(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_kv_heads,
            qk_norm=cfg.qk_norm,
            norm_eps=cfg.norm_eps,
            dropout=cfg.dropout,
        )
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn = SwiGLU(d_model=cfg.d_model, hidden_dim=cfg.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        rope: RoPE,
        pos_offset: int = 0,
        kv_cache: Optional[KVCache] = None,
        slot_idx: int = 0,
        pass_idx: int = 0,
        gate_k: Optional[torch.Tensor] = None,
        gate_v: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = x + self.attn(
            self.attn_norm(x),
            rope=rope,
            pos_offset=pos_offset,
            kv_cache=kv_cache,
            slot_idx=slot_idx,
            pass_idx=pass_idx,
            gate_k=gate_k,
            gate_v=gate_v,
        )
        out = h + self.ffn(self.ffn_norm(h))
        return out


@register_model("b0_vanilla")
class VanillaTransformer(BaseTransformer):
    """B0: Iso-Unique Vanilla Dense Transformer reference model."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.prelude = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_prelude_layers)])
        self.core = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_core_layers)])
        self.coda = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_coda_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self.rope = RoPE(
            head_dim=cfg.head_dim,
            max_seq_len=max(cfg.max_seq_len, 4096),
            theta=cfg.rope_theta,
        )
        self.melt_gate: Optional[MELTGate] = None
        if cfg.kv_mode == "shared_melt":
            # Optional learnable gate when testing shared_melt KV cache on B0
            self.melt_gate = MELTGate(n_passes=2, n_kv_heads=cfg.n_kv_heads)

        self._init_weights()

    def _init_weights(self) -> None:
        std = self.cfg.init_std
        n_total = max(1, self.num_physical_layers())
        resid_std = std / math.sqrt(2.0 * n_total)

        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=std)

        for block in self._all_blocks():
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.down_proj.weight, mean=0.0, std=resid_std)

        if self.cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    def _all_blocks(self) -> Iterable[TransformerBlock]:
        for b in self.prelude:
            yield b
        for b in self.core:
            yield b
        for b in self.coda:
            yield b

    def num_physical_layers(self) -> int:
        return len(self.prelude) + len(self.core) + len(self.coda)

    def num_effective_layers(self) -> int:
        return self.num_physical_layers()

    def create_kv_cache(
        self,
        batch_size: int = 1,
        max_seq_len: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> KVCache:
        seq_len = max_seq_len if max_seq_len is not None else self.cfg.max_seq_len
        n_slots = self.num_effective_layers()
        return KVCache(
            n_slots=n_slots,
            batch_size=batch_size,
            n_kv_heads=self.cfg.n_kv_heads,
            max_seq_len=seq_len,
            head_dim=self.cfg.head_dim,
            mode=self.cfg.kv_mode,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
    ) -> ModelOutput:
        h = self.tok_emb(input_ids)
        for block in self._all_blocks():
            h = block(h, rope=self.rope, pos_offset=0, kv_cache=None)
        h = self.final_norm(h)
        logits = self.lm_head(h)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

        return ModelOutput(logits=logits, loss=loss, aux_loss=None, diagnostics={})

    def forward_step(
        self,
        token_id: torch.Tensor,
        pos: int,
        kv_cache: KVCache,
    ) -> torch.Tensor:
        if token_id.ndim == 1:
            token_id = token_id.unsqueeze(1)
        h = self.tok_emb(token_id)

        gate_k, gate_v = (None, None)
        if self.melt_gate is not None:
            gate_k, gate_v = self.melt_gate.get_gates(0)

        for slot_idx, block in enumerate(self._all_blocks()):
            h = block(
                h,
                rope=self.rope,
                pos_offset=pos,
                kv_cache=kv_cache,
                slot_idx=slot_idx,
                pass_idx=0,
                gate_k=gate_k,
                gate_v=gate_v,
            )

        h = self.final_norm(h)
        logits = self.lm_head(h)
        return logits

    def iter_execution_trace(self) -> Iterable[ExecutionStep]:
        yield ExecutionStep(name="tok_emb", module=self.tok_emb, is_embedding=True)

        slot_idx = 0
        for prefix, blocks in (("prelude", self.prelude), ("core", self.core), ("coda", self.coda)):
            for i, block in enumerate(blocks):
                yield ExecutionStep(
                    name=f"{prefix}_block_{i}",
                    module=block,
                    pass_idx=0,
                    block_idx=slot_idx,
                    active_fraction=1.0,
                    is_embedding=False,
                    is_attention=True,
                    n_heads=self.cfg.n_heads,
                    n_kv_heads=self.cfg.n_kv_heads,
                    head_dim=self.cfg.head_dim,
                    kv_slot_idx=slot_idx,
                )
                slot_idx += 1

        yield ExecutionStep(name="final_norm", module=self.final_norm, is_embedding=False)
        yield ExecutionStep(name="lm_head", module=self.lm_head, is_embedding=True)
