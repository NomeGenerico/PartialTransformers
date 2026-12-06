from __future__ import annotations

import math
from typing import Iterable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.base_model import BaseTransformer, ExecutionStep, ModelOutput, register_model
from src.core.config import ModelConfig
from src.core.diagnostics import BranchNormTracker
from src.core.kv_cache import KVCache, MELTGate
from src.core.layers import GQAAttention, PassGate, RMSNorm, RoPE, SharedWithLoRALinear, SwiGLU
from src.models.vanilla import TransformerBlock


class SharedBandTrunk(nn.Module):
    """Owns shared projection weights for a depth band in P1."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        q_dim = cfg.n_heads * cfg.head_dim
        kv_dim = cfg.n_kv_heads * cfg.head_dim
        self.w_q = nn.Parameter(torch.empty(q_dim, cfg.d_model))
        self.w_k = nn.Parameter(torch.empty(kv_dim, cfg.d_model))
        self.w_v = nn.Parameter(torch.empty(kv_dim, cfg.d_model))
        self.w_o = nn.Parameter(torch.empty(cfg.d_model, q_dim)) if cfg.share_o_proj else None
        self.w_gate = nn.Parameter(torch.empty(cfg.d_ff, cfg.d_model))
        self.w_up = nn.Parameter(torch.empty(cfg.d_ff, cfg.d_model))
        self.w_down = nn.Parameter(torch.empty(cfg.d_model, cfg.d_ff))


class P1LayerBlock(nn.Module):
    """Effective core layer referencing a SharedBandTrunk via SharedWithLoRALinear."""

    def __init__(
        self,
        cfg: ModelConfig,
        trunk: SharedBandTrunk,
        layer_idx: int,
        branch_tracker: BranchNormTracker,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        q_proj = SharedWithLoRALinear(
            trunk.w_q, rank=cfg.lora_rank, alpha=cfg.lora_alpha,
            layer_name=f"core_{layer_idx}.q_proj", branch_tracker=branch_tracker.record,
        )
        k_proj = SharedWithLoRALinear(
            trunk.w_k, rank=cfg.lora_rank, alpha=cfg.lora_alpha,
            layer_name=f"core_{layer_idx}.k_proj", branch_tracker=branch_tracker.record,
        )
        v_proj = SharedWithLoRALinear(
            trunk.w_v, rank=cfg.lora_rank, alpha=cfg.lora_alpha,
            layer_name=f"core_{layer_idx}.v_proj", branch_tracker=branch_tracker.record,
        )
        if trunk.w_o is not None:
            o_proj: nn.Module = SharedWithLoRALinear(
                trunk.w_o, rank=cfg.lora_rank, alpha=cfg.lora_alpha,
                layer_name=f"core_{layer_idx}.o_proj", branch_tracker=branch_tracker.record,
            )
        else:
            o_proj = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)

        self.attn = GQAAttention(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_kv_heads,
            qk_norm=cfg.qk_norm,
            norm_eps=cfg.norm_eps,
            dropout=cfg.dropout,
            q_proj=q_proj,
            k_proj=k_proj,
            v_proj=v_proj,
            o_proj=o_proj,
        )

        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn = SwiGLU(
            d_model=cfg.d_model,
            hidden_dim=cfg.d_ff,
            gate_proj=SharedWithLoRALinear(
                trunk.w_gate, rank=cfg.lora_rank, alpha=cfg.lora_alpha,
                layer_name=f"core_{layer_idx}.gate_proj", branch_tracker=branch_tracker.record,
            ),
            up_proj=SharedWithLoRALinear(
                trunk.w_up, rank=cfg.lora_rank, alpha=cfg.lora_alpha,
                layer_name=f"core_{layer_idx}.up_proj", branch_tracker=branch_tracker.record,
            ),
            down_proj=SharedWithLoRALinear(
                trunk.w_down, rank=cfg.lora_rank, alpha=cfg.lora_alpha,
                layer_name=f"core_{layer_idx}.down_proj", branch_tracker=branch_tracker.record,
            ),
        )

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
        return h + self.ffn(self.ffn_norm(h))


@register_model("p1_pinned_lora")
class P1PinnedLoRATransformer(BaseTransformer):
    """P1: Pinned Trunk + Streamed LoRA across S depth bands."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.branch_tracker = BranchNormTracker()
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.prelude = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_prelude_layers)])

        n_bands = max(1, cfg.n_bands)
        n_eff_core = max(1, cfg.n_effective_core_layers)
        self.trunks = nn.ModuleList([SharedBandTrunk(cfg) for _ in range(n_bands)])
        self.core_layers = nn.ModuleList(
            [
                P1LayerBlock(
                    cfg=cfg,
                    trunk=self.trunks[(i * n_bands) // n_eff_core],
                    layer_idx=i,
                    branch_tracker=self.branch_tracker,
                )
                for i in range(n_eff_core)
            ]
        )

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
            self.melt_gate = MELTGate(n_passes=2, n_kv_heads=cfg.n_kv_heads)

        self._init_weights()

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

        for block in list(self.prelude) + list(self.coda):
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.down_proj.weight, mean=0.0, std=resid_std)

        if not self.cfg.share_o_proj:
            for layer in self.core_layers:
                if isinstance(layer.attn.o_proj, nn.Linear):
                    nn.init.normal_(layer.attn.o_proj.weight, mean=0.0, std=resid_std)

        for trunk in self.trunks:
            nn.init.normal_(trunk.w_q, mean=0.0, std=std)
            nn.init.normal_(trunk.w_k, mean=0.0, std=std)
            nn.init.normal_(trunk.w_v, mean=0.0, std=std)
            if trunk.w_o is not None:
                nn.init.normal_(trunk.w_o, mean=0.0, std=resid_std)
            nn.init.normal_(trunk.w_gate, mean=0.0, std=std)
            nn.init.normal_(trunk.w_up, mean=0.0, std=std)
            nn.init.normal_(trunk.w_down, mean=0.0, std=resid_std)

        if self.cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    def num_physical_layers(self) -> int:
        return len(self.prelude) + len(self.trunks) + len(self.coda)

    def num_effective_layers(self) -> int:
        return len(self.prelude) + len(self.core_layers) + len(self.coda)

    def create_kv_cache(
        self,
        batch_size: int = 1,
        max_seq_len: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> KVCache:
        seq_len = max_seq_len if max_seq_len is not None else self.cfg.max_seq_len
        return KVCache(
            n_slots=self.num_effective_layers(),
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
        self.branch_tracker.reset()
        self.branch_tracker.enabled = return_diagnostics
        try:
            h = self.tok_emb(input_ids)
            for block in self.prelude:
                h = block(h, rope=self.rope, pos_offset=0, kv_cache=None)
            for layer in self.core_layers:
                h = layer(h, rope=self.rope, pos_offset=0, kv_cache=None)
            for block in self.coda:
                h = block(h, rope=self.rope, pos_offset=0, kv_cache=None)
            h = self.final_norm(h)
            logits = self.lm_head(h)

            loss = None
            if targets is not None:
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

            diag = {"branch_norm_ratio": self.branch_tracker.summary()} if return_diagnostics else {}
            return ModelOutput(logits=logits, loss=loss, aux_loss=None, diagnostics=diag)
        finally:
            self.branch_tracker.enabled = False

    def forward_step(
        self,
        token_id: torch.Tensor,
        pos: int,
        kv_cache: KVCache,
    ) -> torch.Tensor:
        if token_id.ndim == 1:
            token_id = token_id.unsqueeze(1)
        h = self.tok_emb(token_id)

        slot_idx = 0
        for block in self.prelude:
            h = block(h, rope=self.rope, pos_offset=pos, kv_cache=kv_cache, slot_idx=slot_idx, pass_idx=0)
            slot_idx += 1
        for layer in self.core_layers:
            h = layer(h, rope=self.rope, pos_offset=pos, kv_cache=kv_cache, slot_idx=slot_idx, pass_idx=0)
            slot_idx += 1
        for block in self.coda:
            h = block(h, rope=self.rope, pos_offset=pos, kv_cache=kv_cache, slot_idx=slot_idx, pass_idx=0)
            slot_idx += 1

        h = self.final_norm(h)
        return self.lm_head(h)

    def iter_execution_trace(self) -> Iterable[ExecutionStep]:
        yield ExecutionStep(name="tok_emb", module=self.tok_emb, is_embedding=True)

        slot_idx = 0
        for i, block in enumerate(self.prelude):
            yield ExecutionStep(
                name=f"prelude_block_{i}",
                module=block,
                block_idx=slot_idx,
                is_attention=True,
                n_heads=self.cfg.n_heads,
                n_kv_heads=self.cfg.n_kv_heads,
                head_dim=self.cfg.head_dim,
                kv_slot_idx=slot_idx,
            )
            slot_idx += 1

        for i, layer in enumerate(self.core_layers):
            yield ExecutionStep(
                name=f"core_block_{i}",
                module=layer,
                block_idx=slot_idx,
                is_attention=True,
                n_heads=self.cfg.n_heads,
                n_kv_heads=self.cfg.n_kv_heads,
                head_dim=self.cfg.head_dim,
                kv_slot_idx=slot_idx,
            )
            slot_idx += 1

        for i, block in enumerate(self.coda):
            yield ExecutionStep(
                name=f"coda_block_{i}",
                module=block,
                block_idx=slot_idx,
                is_attention=True,
                n_heads=self.cfg.n_heads,
                n_kv_heads=self.cfg.n_kv_heads,
                head_dim=self.cfg.head_dim,
                kv_slot_idx=slot_idx,
            )
            slot_idx += 1

        yield ExecutionStep(name="final_norm", module=self.final_norm, is_embedding=False)
        yield ExecutionStep(name="lm_head", module=self.lm_head, is_embedding=True)


class _WeightLinear(nn.Module):
    """Linear projection referencing a shared nn.Parameter without owning a duplicate parameter."""

    def __init__(self, shared_weight: nn.Parameter) -> None:
        super().__init__()
        self.shared_weight = shared_weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.shared_weight)


class SharedQKVTrunk(nn.Module):
    """Owns shared Q, K, V projection parameters for a depth band while keeping W_O unshared."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        q_dim = cfg.n_heads * cfg.head_dim
        kv_dim = cfg.n_kv_heads * cfg.head_dim
        self.w_q = nn.Parameter(torch.empty(q_dim, cfg.d_model))
        self.w_k = nn.Parameter(torch.empty(kv_dim, cfg.d_model))
        self.w_v = nn.Parameter(torch.empty(kv_dim, cfg.d_model))


class P2LayerShell(nn.Module):
    """Per-layer norms, gate, optional per-layer/QKV-shared attention, and private FFN for P2."""

    def __init__(
        self,
        cfg: ModelConfig,
        d_ff_priv: int,
        qkv_trunk: Optional[SharedQKVTrunk] = None,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn_gate = PassGate(cfg.d_model, mode="channel", init_value=1.0)
        self.attn_priv: Optional[GQAAttention] = None
        if qkv_trunk is not None:
            self.attn_priv = GQAAttention(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                n_kv_heads=cfg.n_kv_heads,
                qk_norm=cfg.qk_norm,
                norm_eps=cfg.norm_eps,
                dropout=cfg.dropout,
                q_proj=_WeightLinear(qkv_trunk.w_q),
                k_proj=_WeightLinear(qkv_trunk.w_k),
                v_proj=_WeightLinear(qkv_trunk.w_v),
                o_proj=None,
            )
        elif cfg.attn_mode == "per_layer":
            self.attn_priv = GQAAttention(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                n_kv_heads=cfg.n_kv_heads,
                qk_norm=cfg.qk_norm,
                norm_eps=cfg.norm_eps,
                dropout=cfg.dropout,
            )
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn_priv = SwiGLU(d_model=cfg.d_model, hidden_dim=d_ff_priv)


@register_model("p2_parallel_ffn")
class P2ParallelFFNTransformer(BaseTransformer):
    """P2: Parallel Shared + Private FFN across S depth bands."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.branch_tracker = BranchNormTracker()
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.prelude = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_prelude_layers)])

        d_ff_shared = (
            cfg.d_ff_shared
            if cfg.d_ff_shared is not None
            else max(16, int(round(cfg.d_ff * cfg.shared_ffn_ratio)))
        )
        d_ff_priv = (
            cfg.d_ff_priv
            if cfg.d_ff_priv is not None
            else max(16, cfg.d_ff - d_ff_shared)
        )

        n_bands = max(1, cfg.n_bands)
        n_eff_core = max(1, cfg.n_effective_core_layers)
        self._band_map: List[int] = [(i * n_bands) // n_eff_core for i in range(n_eff_core)]

        self.band_attns: Optional[nn.ModuleList] = None
        self.band_qkv_trunks: Optional[nn.ModuleList] = None
        if cfg.attn_mode == "block_shared" and cfg.share_o_proj:
            self.band_attns = nn.ModuleList(
                [
                    GQAAttention(
                        d_model=cfg.d_model,
                        n_heads=cfg.n_heads,
                        n_kv_heads=cfg.n_kv_heads,
                        qk_norm=cfg.qk_norm,
                        norm_eps=cfg.norm_eps,
                        dropout=cfg.dropout,
                    )
                    for _ in range(n_bands)
                ]
            )
        elif cfg.attn_mode == "block_shared" and not cfg.share_o_proj:
            self.band_qkv_trunks = nn.ModuleList([SharedQKVTrunk(cfg) for _ in range(n_bands)])

        self.band_ffns = nn.ModuleList(
            [SwiGLU(d_model=cfg.d_model, hidden_dim=d_ff_shared) for _ in range(n_bands)]
        )
        self.core_shells = nn.ModuleList(
            [
                P2LayerShell(
                    cfg,
                    d_ff_priv,
                    qkv_trunk=(self.band_qkv_trunks[self._band_map[i]] if self.band_qkv_trunks is not None else None),
                )
                for i in range(n_eff_core)
            ]
        )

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
        self._init_weights()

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

        for block in list(self.prelude) + list(self.coda):
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.down_proj.weight, mean=0.0, std=resid_std)

        if self.band_attns is not None:
            for attn in self.band_attns:
                nn.init.normal_(attn.o_proj.weight, mean=0.0, std=resid_std)
        if self.band_qkv_trunks is not None:
            for trunk in self.band_qkv_trunks:
                nn.init.normal_(trunk.w_q, mean=0.0, std=std)
                nn.init.normal_(trunk.w_k, mean=0.0, std=std)
                nn.init.normal_(trunk.w_v, mean=0.0, std=std)
        for ffn in self.band_ffns:
            nn.init.normal_(ffn.down_proj.weight, mean=0.0, std=resid_std)
        for shell in self.core_shells:
            if shell.attn_priv is not None:
                nn.init.normal_(shell.attn_priv.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(shell.ffn_priv.down_proj.weight, mean=0.0, std=resid_std)

        if self.cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    def num_physical_layers(self) -> int:
        return len(self.prelude) + len(self.band_ffns) + len(self.coda)

    def num_effective_layers(self) -> int:
        return len(self.prelude) + len(self.core_shells) + len(self.coda)

    def create_kv_cache(
        self,
        batch_size: int = 1,
        max_seq_len: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> KVCache:
        seq_len = max_seq_len if max_seq_len is not None else self.cfg.max_seq_len
        return KVCache(
            n_slots=self.num_effective_layers(),
            batch_size=batch_size,
            n_kv_heads=self.cfg.n_kv_heads,
            max_seq_len=seq_len,
            head_dim=self.cfg.head_dim,
            mode=self.cfg.kv_mode,
            device=device,
            dtype=dtype,
        )

    def _run_core_layer(
        self,
        h: torch.Tensor,
        layer_idx: int,
        pos_offset: int,
        kv_cache: Optional[KVCache],
        slot_idx: int,
    ) -> torch.Tensor:
        band_idx = self._band_map[layer_idx]
        shell = self.core_shells[layer_idx]
        attn_mod = self.band_attns[band_idx] if self.band_attns is not None else shell.attn_priv
        assert attn_mod is not None

        attn_out = shell.attn_gate(
            attn_mod(
                shell.attn_norm(h),
                rope=self.rope,
                pos_offset=pos_offset,
                kv_cache=kv_cache,
                slot_idx=slot_idx,
                pass_idx=0,
            )
        )
        h = h + attn_out

        h_norm = shell.ffn_norm(h)
        y_shared = self.band_ffns[band_idx](h_norm)
        y_priv = shell.ffn_priv(h_norm)
        self.branch_tracker.record(f"core_{layer_idx}.ffn", y_shared, y_priv)
        return h + y_shared + y_priv

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
    ) -> ModelOutput:
        self.branch_tracker.reset()
        self.branch_tracker.enabled = return_diagnostics
        try:
            h = self.tok_emb(input_ids)
            for block in self.prelude:
                h = block(h, rope=self.rope, pos_offset=0, kv_cache=None)
            for idx in range(len(self.core_shells)):
                h = self._run_core_layer(h, layer_idx=idx, pos_offset=0, kv_cache=None, slot_idx=0)
            for block in self.coda:
                h = block(h, rope=self.rope, pos_offset=0, kv_cache=None)
            h = self.final_norm(h)
            logits = self.lm_head(h)

            loss = None
            if targets is not None:
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

            diag = {"branch_norm_ratio": self.branch_tracker.summary()} if return_diagnostics else {}
            return ModelOutput(logits=logits, loss=loss, aux_loss=None, diagnostics=diag)
        finally:
            self.branch_tracker.enabled = False

    def forward_step(
        self,
        token_id: torch.Tensor,
        pos: int,
        kv_cache: KVCache,
    ) -> torch.Tensor:
        if token_id.ndim == 1:
            token_id = token_id.unsqueeze(1)
        h = self.tok_emb(token_id)

        slot_idx = 0
        for block in self.prelude:
            h = block(h, rope=self.rope, pos_offset=pos, kv_cache=kv_cache, slot_idx=slot_idx, pass_idx=0)
            slot_idx += 1
        for idx in range(len(self.core_shells)):
            h = self._run_core_layer(h, layer_idx=idx, pos_offset=pos, kv_cache=kv_cache, slot_idx=slot_idx)
            slot_idx += 1
        for block in self.coda:
            h = block(h, rope=self.rope, pos_offset=pos, kv_cache=kv_cache, slot_idx=slot_idx, pass_idx=0)
            slot_idx += 1

        h = self.final_norm(h)
        return self.lm_head(h)

    def iter_execution_trace(self) -> Iterable[ExecutionStep]:
        yield ExecutionStep(name="tok_emb", module=self.tok_emb, is_embedding=True)

        slot_idx = 0
        for i, block in enumerate(self.prelude):
            yield ExecutionStep(
                name=f"prelude_block_{i}",
                module=block,
                block_idx=slot_idx,
                is_attention=True,
                n_heads=self.cfg.n_heads,
                n_kv_heads=self.cfg.n_kv_heads,
                head_dim=self.cfg.head_dim,
                kv_slot_idx=slot_idx,
            )
            slot_idx += 1

        for i, shell in enumerate(self.core_shells):
            band_idx = self._band_map[i]
            if self.band_attns is not None:
                yield ExecutionStep(
                    name=f"core_band_attn_{i}",
                    module=self.band_attns[band_idx],
                    block_idx=slot_idx,
                    is_attention=True,
                    n_heads=self.cfg.n_heads,
                    n_kv_heads=self.cfg.n_kv_heads,
                    head_dim=self.cfg.head_dim,
                    kv_slot_idx=slot_idx,
                )
            yield ExecutionStep(
                name=f"core_shell_{i}",
                module=shell,
                block_idx=slot_idx,
                is_attention=(self.band_attns is None),
                n_heads=self.cfg.n_heads,
                n_kv_heads=self.cfg.n_kv_heads,
                head_dim=self.cfg.head_dim,
                kv_slot_idx=slot_idx,
            )
            yield ExecutionStep(
                name=f"core_band_ffn_{i}",
                module=self.band_ffns[band_idx],
                block_idx=slot_idx,
            )
            slot_idx += 1

        for i, block in enumerate(self.coda):
            yield ExecutionStep(
                name=f"coda_block_{i}",
                module=block,
                block_idx=slot_idx,
                is_attention=True,
                n_heads=self.cfg.n_heads,
                n_kv_heads=self.cfg.n_kv_heads,
                head_dim=self.cfg.head_dim,
                kv_slot_idx=slot_idx,
            )
            slot_idx += 1

        yield ExecutionStep(name="final_norm", module=self.final_norm, is_embedding=False)
        yield ExecutionStep(name="lm_head", module=self.lm_head, is_embedding=True)
