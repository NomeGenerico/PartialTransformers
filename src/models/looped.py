from __future__ import annotations

import math
from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.base_model import BaseTransformer, ExecutionStep, ModelOutput, register_model
from src.core.config import ModelConfig
from src.core.kv_cache import KVCache, MELTGate
from src.core.layers import PassGate, RMSNorm, RoPE
from src.models.vanilla import TransformerBlock


class LoopedTransformer(BaseTransformer):
    """Base class for Track A looped dense transformers (A1, A2, A3)."""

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

        self._schedule: List[Tuple[int, int]] = self._build_schedule()
        n_core_eff = len(self._schedule)

        self.attn_gates: Optional[nn.ModuleList] = None
        self.ffn_gates: Optional[nn.ModuleList] = None
        if cfg.diff_mode == "gates":
            self.attn_gates = nn.ModuleList(
                [PassGate(cfg.d_model, mode=cfg.gate_mode, init_value=cfg.gate_init) for _ in range(n_core_eff)]
            )
            self.ffn_gates = nn.ModuleList(
                [PassGate(cfg.d_model, mode=cfg.gate_mode, init_value=cfg.gate_init) for _ in range(n_core_eff)]
            )

        max_pass = max((p for _, p in self._schedule), default=0) + 1
        self.melt_gate: Optional[MELTGate] = None
        if cfg.kv_mode == "shared_melt":
            self.melt_gate = MELTGate(n_passes=max(2, max_pass), n_kv_heads=cfg.n_kv_heads)

        self._init_weights()

    def _build_schedule(self) -> List[Tuple[int, int]]:
        raise NotImplementedError

    def _init_weights(self) -> None:
        std = self.cfg.init_std
        n_eff = max(1, self.num_effective_layers())
        resid_std = std / math.sqrt(2.0 * n_eff)

        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=std)

        for block in list(self.prelude) + list(self.core) + list(self.coda):
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.down_proj.weight, mean=0.0, std=resid_std)

        if self.cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    def num_physical_layers(self) -> int:
        return len(self.prelude) + len(self.core) + len(self.coda)

    def num_effective_layers(self) -> int:
        return len(self.prelude) + len(self._schedule) + len(self.coda)

    def create_kv_cache(
        self,
        batch_size: int = 1,
        max_seq_len: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> KVCache:
        seq_len = max_seq_len if max_seq_len is not None else self.cfg.max_seq_len
        n_slots = (
            self.num_physical_layers()
            if self.cfg.kv_mode == "shared_melt"
            else self.num_effective_layers()
        )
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

    def _run_core_step(
        self,
        h: torch.Tensor,
        eff_idx: int,
        phys_idx: int,
        pass_idx: int,
        pos_offset: int,
        kv_cache: Optional[KVCache],
        slot_idx: int,
        gate_k: Optional[torch.Tensor],
        gate_v: Optional[torch.Tensor],
    ) -> torch.Tensor:
        block = self.core[phys_idx]
        attn_out = block.attn(
            block.attn_norm(h),
            rope=self.rope,
            pos_offset=pos_offset,
            kv_cache=kv_cache,
            slot_idx=slot_idx,
            pass_idx=pass_idx,
            gate_k=gate_k,
            gate_v=gate_v,
        )
        if self.attn_gates is not None:
            attn_out = self.attn_gates[eff_idx](attn_out)
        h = h + attn_out

        ffn_out = block.ffn(block.ffn_norm(h))
        if self.ffn_gates is not None:
            ffn_out = self.ffn_gates[eff_idx](ffn_out)
        return h + ffn_out

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
    ) -> ModelOutput:
        h = self.tok_emb(input_ids)
        for block in self.prelude:
            h = block(h, rope=self.rope, pos_offset=0, kv_cache=None)

        for eff_idx, (phys_idx, pass_idx) in enumerate(self._schedule):
            h = self._run_core_step(
                h=h,
                eff_idx=eff_idx,
                phys_idx=phys_idx,
                pass_idx=pass_idx,
                pos_offset=0,
                kv_cache=None,
                slot_idx=0,
                gate_k=None,
                gate_v=None,
            )

        for block in self.coda:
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

        n_prelude = len(self.prelude)
        n_core_phys = len(self.core)

        for idx, block in enumerate(self.prelude):
            h = block(h, rope=self.rope, pos_offset=pos, kv_cache=kv_cache, slot_idx=idx, pass_idx=0)

        for eff_idx, (phys_idx, pass_idx) in enumerate(self._schedule):
            if self.cfg.kv_mode == "shared_melt":
                slot_idx = n_prelude + phys_idx
                gate_k, gate_v = self.melt_gate.get_gates(pass_idx) if self.melt_gate is not None else (None, None)
            else:
                slot_idx = n_prelude + eff_idx
                gate_k, gate_v = (None, None)

            h = self._run_core_step(
                h=h,
                eff_idx=eff_idx,
                phys_idx=phys_idx,
                pass_idx=pass_idx,
                pos_offset=pos,
                kv_cache=kv_cache,
                slot_idx=slot_idx,
                gate_k=gate_k,
                gate_v=gate_v,
            )

        coda_offset = n_prelude + (n_core_phys if self.cfg.kv_mode == "shared_melt" else len(self._schedule))
        for idx, block in enumerate(self.coda):
            h = block(
                h,
                rope=self.rope,
                pos_offset=pos,
                kv_cache=kv_cache,
                slot_idx=coda_offset + idx,
                pass_idx=0,
            )

        h = self.final_norm(h)
        return self.lm_head(h)

    def iter_execution_trace(self) -> Iterable[ExecutionStep]:
        yield ExecutionStep(name="tok_emb", module=self.tok_emb, is_embedding=True)

        n_prelude = len(self.prelude)
        for i, block in enumerate(self.prelude):
            yield ExecutionStep(
                name=f"prelude_block_{i}",
                module=block,
                pass_idx=0,
                block_idx=i,
                active_fraction=1.0,
                is_attention=True,
                n_heads=self.cfg.n_heads,
                n_kv_heads=self.cfg.n_kv_heads,
                head_dim=self.cfg.head_dim,
                kv_slot_idx=i,
            )

        for eff_idx, (phys_idx, pass_idx) in enumerate(self._schedule):
            slot_idx = (
                n_prelude + phys_idx
                if self.cfg.kv_mode == "shared_melt"
                else n_prelude + eff_idx
            )
            yield ExecutionStep(
                name=f"core_block_{phys_idx}_pass_{pass_idx}",
                module=self.core[phys_idx],
                pass_idx=pass_idx,
                block_idx=n_prelude + eff_idx,
                active_fraction=1.0,
                is_attention=True,
                n_heads=self.cfg.n_heads,
                n_kv_heads=self.cfg.n_kv_heads,
                head_dim=self.cfg.head_dim,
                kv_slot_idx=slot_idx,
            )
            if self.attn_gates is not None:
                yield ExecutionStep(
                    name=f"core_attn_gate_{eff_idx}",
                    module=self.attn_gates[eff_idx],
                    pass_idx=pass_idx,
                    block_idx=n_prelude + eff_idx,
                    active_fraction=1.0,
                )
            if self.ffn_gates is not None:
                yield ExecutionStep(
                    name=f"core_ffn_gate_{eff_idx}",
                    module=self.ffn_gates[eff_idx],
                    pass_idx=pass_idx,
                    block_idx=n_prelude + eff_idx,
                    active_fraction=1.0,
                )

        coda_offset = n_prelude + (len(self.core) if self.cfg.kv_mode == "shared_melt" else len(self._schedule))
        for i, block in enumerate(self.coda):
            yield ExecutionStep(
                name=f"coda_block_{i}",
                module=block,
                pass_idx=0,
                block_idx=n_prelude + len(self._schedule) + i,
                active_fraction=1.0,
                is_attention=True,
                n_heads=self.cfg.n_heads,
                n_kv_heads=self.cfg.n_kv_heads,
                head_dim=self.cfg.head_dim,
                kv_slot_idx=coda_offset + i,
            )

        yield ExecutionStep(name="final_norm", module=self.final_norm, is_embedding=False)
        yield ExecutionStep(name="lm_head", module=self.lm_head, is_embedding=True)


@register_model("a1_local_loop")
class A1LocalLoopTransformer(LoopedTransformer):
    """A1: Local Layer Loop (L1^r1 -> L2^r1 -> ... -> Lm^r1)."""

    def _build_schedule(self) -> List[Tuple[int, int]]:
        r1 = max(1, self.cfg.r1)
        return [(phys_i, pass_t) for phys_i in range(self.cfg.n_core_layers) for pass_t in range(r1)]


@register_model("a2_block_loop")
class A2BlockLoopTransformer(LoopedTransformer):
    """A2: Block Loop ((L1 -> ... -> Lk)^r2)."""

    def _build_schedule(self) -> List[Tuple[int, int]]:
        r2 = max(1, self.cfg.r2)
        return [(phys_i, outer_t) for outer_t in range(r2) for phys_i in range(self.cfg.n_core_layers)]


@register_model("a3_hybrid_nested")
class A3HybridNestedTransformer(LoopedTransformer):
    """A3: Hybrid Nested Loop ((L1^r1 -> ... -> Lk^r1)^r2)."""

    def _build_schedule(self) -> List[Tuple[int, int]]:
        r1 = max(1, self.cfg.r1)
        r2 = max(1, self.cfg.r2)
        schedule: List[Tuple[int, int]] = []
        for outer_t in range(r2):
            for phys_i in range(self.cfg.n_core_layers):
                for inner_t in range(r1):
                    schedule.append((phys_i, outer_t * r1 + inner_t))
        return schedule
