from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.base_model import BaseTransformer, ExecutionStep, ModelOutput, register_model
from src.core.config import ModelConfig
from src.core.diagnostics import BranchNormTracker, compute_router_stats
from src.core.kv_cache import KVCache, MELTGate
from src.core.layers import GQAAttention, PassGate, RMSNorm, RoPE
from src.models.vanilla import TransformerBlock


class TopKRouter(nn.Module):
    """Top-K MoE router supporting auxiliary-loss-free dynamic bias or Switch aux loss."""

    def __init__(
        self,
        d_model: int,
        n_experts: int,
        top_k: int,
        aux_loss_coef: float = 0.01,
        use_aux_free_balancing: bool = True,
        router_bias_lr: float = 1e-3,
    ) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.top_k = min(top_k, n_experts)
        self.aux_loss_coef = aux_loss_coef
        self.use_aux_free_balancing = use_aux_free_balancing
        self.router_bias_lr = router_bias_lr

        self.gate = nn.Linear(d_model, n_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(n_experts))
        self.register_buffer("_accum_counts", torch.zeros(n_experts), persistent=False)
        self._has_accum_counts: bool = False

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        logits = self.gate(x)
        biased = logits + self.expert_bias.to(dtype=logits.dtype)
        _, topk_idx = torch.topk(biased, k=self.top_k, dim=-1)
        topk_logits = torch.gather(logits, dim=-1, index=topk_idx)
        topk_weights = F.softmax(topk_logits.float(), dim=-1).to(dtype=x.dtype)

        aux_loss: Optional[torch.Tensor] = None
        if self.training:
            flat_idx = topk_idx.reshape(-1)
            counts = torch.bincount(flat_idx, minlength=self.n_experts).float()
            if self.use_aux_free_balancing:
                with torch.no_grad():
                    self._accum_counts.add_(counts.to(dtype=self._accum_counts.dtype))
                    self._has_accum_counts = True
            else:
                probs = F.softmax(logits.float(), dim=-1).reshape(-1, self.n_experts)
                mean_probs = probs.mean(dim=0)
                frac = counts / counts.sum().clamp_min(1.0)
                aux_loss = self.aux_loss_coef * float(self.n_experts) * (frac * mean_probs).sum()

        return topk_idx, topk_weights, logits, aux_loss

    @torch.no_grad()
    def update_bias(self) -> bool:
        """Apply one zero-centered aux-free bias update using accumulated micro-batch counts."""
        if not self.use_aux_free_balancing or not self._has_accum_counts:
            return False
        mean_load = self._accum_counts.mean()
        delta = self.router_bias_lr * torch.sign(mean_load - self._accum_counts)
        self.expert_bias.add_(delta.to(dtype=self.expert_bias.dtype))
        self.expert_bias.sub_(self.expert_bias.mean())
        self._accum_counts.zero_()
        self._has_accum_counts = False
        return True


def update_router_biases(model: nn.Module) -> int:
    """Update dynamic expert biases for all TopKRouter modules once per optimizer step."""
    updated = 0
    for mod in model.modules():
        if isinstance(mod, TopKRouter) and mod.update_bias():
            updated += 1
    return updated


class _DispatchPlan:
    """Pre-sorted token-to-expert routing plan reusable across all B passes of a sticky block."""

    def __init__(self, topk_idx: torch.Tensor, topk_weights: torch.Tensor, n_experts: int) -> None:
        idx_flat = topk_idx.reshape(-1)
        w_flat = topk_weights.reshape(-1)
        top_k = topk_idx.shape[-1]
        order = torch.argsort(idx_flat, stable=False)
        sorted_experts = idx_flat[order]
        self.tok_pos = order // top_k
        self.sorted_w = w_flat[order].unsqueeze(-1)
        self.counts: List[int] = torch.bincount(sorted_experts, minlength=n_experts).tolist()


def dispatch_experts_with_plan(
    x: torch.Tensor,
    plan: _DispatchPlan,
    expert_fn: Callable[[int, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Dispatch tokens using a precomputed sort-and-split plan (single host sync per routing)."""
    orig_shape = x.shape
    x_flat = x.reshape(-1, orig_shape[-1])
    gathered_x = x_flat.index_select(0, plan.tok_pos)
    chunks = gathered_x.split(plan.counts, dim=0)

    y_parts: List[torch.Tensor] = []
    for e_idx, chunk in enumerate(chunks):
        if plan.counts[e_idx] > 0:
            y_parts.append(expert_fn(e_idx, chunk))
        else:
            y_parts.append(chunk)

    y_cat = torch.cat(y_parts, dim=0)
    weighted = (y_cat * plan.sorted_w).to(dtype=x_flat.dtype)
    out = torch.zeros_like(x_flat)
    out.index_add_(0, plan.tok_pos, weighted)
    return out.view(orig_shape)


def dispatch_experts(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_fn: Callable[[int, torch.Tensor], torch.Tensor],
    n_experts: Optional[int] = None,
) -> torch.Tensor:
    """Sort-and-split expert dispatch for training forward()."""
    num_e = n_experts if n_experts is not None else int(topk_idx.max().item()) + 1
    plan = _DispatchPlan(topk_idx, topk_weights, num_e)
    return dispatch_experts_with_plan(x, plan, expert_fn)


class StackedSwiGLUExperts(nn.Module):
    """Stacked 3D expert pool supporting sync-free GPU gather + bmm for batch-1 decode."""

    def __init__(self, n_experts: int, d_model: int, d_exp: int) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.d_model = d_model
        self.d_exp = d_exp
        self.w_gate = nn.Parameter(torch.empty(n_experts, d_exp, d_model))
        self.w_up = nn.Parameter(torch.empty(n_experts, d_exp, d_model))
        self.w_down = nn.Parameter(torch.empty(n_experts, d_model, d_exp))

    def init_weights(self, std: float, resid_std: float) -> None:
        nn.init.normal_(self.w_gate, mean=0.0, std=std)
        nn.init.normal_(self.w_up, mean=0.0, std=std)
        nn.init.normal_(self.w_down, mean=0.0, std=resid_std)

    def gather_weights(self, topk_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat_idx = topk_idx.reshape(-1)
        return (
            self.w_gate.index_select(0, flat_idx),
            self.w_up.index_select(0, flat_idx),
            self.w_down.index_select(0, flat_idx),
        )

    @staticmethod
    def forward_gathered_unweighted(
        x: torch.Tensor,
        gathered_w: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        top_k: int,
    ) -> torch.Tensor:
        bsz = x.shape[0]
        x_rep = x.expand(bsz, top_k, -1).reshape(bsz * top_k, -1, 1)
        wg, wu, wd = gathered_w
        h = F.silu(torch.bmm(wg, x_rep)) * torch.bmm(wu, x_rep)
        return torch.bmm(wd, h).view(bsz, top_k, -1)

    @classmethod
    def forward_gathered(
        cls,
        x: torch.Tensor,
        gathered_w: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        bsz = x.shape[0]
        top_k = topk_weights.shape[-1]
        y = cls.forward_gathered_unweighted(x, gathered_w, top_k)
        return torch.bmm(topk_weights.view(bsz, 1, top_k), y).view(bsz, 1, -1)

    def forward_expert(self, e_idx: int, inp: torch.Tensor) -> torch.Tensor:
        h = F.silu(F.linear(inp, self.w_gate[e_idx])) * F.linear(inp, self.w_up[e_idx])
        return F.linear(h, self.w_down[e_idx])

    def forward_train(
        self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor
    ) -> torch.Tensor:
        return dispatch_experts(x, topk_idx, topk_weights, self.forward_expert, n_experts=self.n_experts)


class _StackedSwiGLULoRA(nn.Module):
    """Stacked per-expert LoRA adapters for M3b without merging W_shared + BA."""

    def __init__(self, n_experts: int, d_model: int, d_exp: int, rank: int) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.d_model = d_model
        self.d_exp = d_exp
        self.rank = rank

        self.gate_A = nn.Parameter(torch.empty(n_experts, rank, d_model))
        self.gate_B = nn.Parameter(torch.zeros(n_experts, d_exp, rank))
        self.up_A = nn.Parameter(torch.empty(n_experts, rank, d_model))
        self.up_B = nn.Parameter(torch.zeros(n_experts, d_exp, rank))
        self.down_A = nn.Parameter(torch.empty(n_experts, rank, d_exp))
        self.down_B = nn.Parameter(torch.zeros(n_experts, d_model, rank))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for e in range(self.n_experts):
            nn.init.kaiming_uniform_(self.gate_A[e], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.up_A[e], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.down_A[e], a=math.sqrt(5))
        nn.init.zeros_(self.gate_B)
        nn.init.zeros_(self.up_B)
        nn.init.zeros_(self.down_B)

    def gather_weights(
        self, topk_idx: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        flat_idx = topk_idx.reshape(-1)
        return (
            self.gate_A.index_select(0, flat_idx),
            self.gate_B.index_select(0, flat_idx),
            self.up_A.index_select(0, flat_idx),
            self.up_B.index_select(0, flat_idx),
            self.down_A.index_select(0, flat_idx),
            self.down_B.index_select(0, flat_idx),
        )

    @staticmethod
    def forward_gathered_with_base(
        x: torch.Tensor,
        base_w: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        lora_w: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        bsz = x.shape[0]
        top_k = topk_weights.shape[-1]
        x_rep = x.expand(bsz, top_k, -1).reshape(bsz * top_k, -1, 1)
        wg, wu, wd = base_w
        gA, gB, uA, uB, dA, dB = lora_w

        g = torch.bmm(wg, x_rep) + torch.bmm(gB, torch.bmm(gA, x_rep))
        u = torch.bmm(wu, x_rep) + torch.bmm(uB, torch.bmm(uA, x_rep))
        h = F.silu(g) * u
        y = (torch.bmm(wd, h) + torch.bmm(dB, torch.bmm(dA, h))).view(bsz, top_k, -1)
        return torch.bmm(topk_weights.view(bsz, 1, top_k), y).view(bsz, 1, -1)

    def forward_expert_with_base(
        self,
        e_idx: int,
        inp: torch.Tensor,
        base_pool: StackedSwiGLUExperts,
        branch_tracker: Optional[BranchNormTracker] = None,
        name_prefix: str = "",
    ) -> torch.Tensor:
        g_s = F.linear(inp, base_pool.w_gate[e_idx])
        g_p = F.linear(F.linear(inp, self.gate_A[e_idx]), self.gate_B[e_idx])
        u_s = F.linear(inp, base_pool.w_up[e_idx])
        u_p = F.linear(F.linear(inp, self.up_A[e_idx]), self.up_B[e_idx])
        h = F.silu(g_s + g_p) * (u_s + u_p)
        d_s = F.linear(h, base_pool.w_down[e_idx])
        d_p = F.linear(F.linear(h, self.down_A[e_idx]), self.down_B[e_idx])
        if branch_tracker is not None:
            branch_tracker.record(f"{name_prefix}_e{e_idx}.gate", g_s, g_p)
            branch_tracker.record(f"{name_prefix}_e{e_idx}.up", u_s, u_p)
            branch_tracker.record(f"{name_prefix}_e{e_idx}.down", d_s, d_p)
        return d_s + d_p


class _MoEBaseTransformer(BaseTransformer):
    """Shared base for Track M MoE transformers."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.prelude = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_prelude_layers)])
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

    def _init_base_weights(self) -> None:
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
            elif isinstance(mod, StackedSwiGLUExperts):
                mod.init_weights(std=std, resid_std=resid_std)

        for mod in self.modules():
            if isinstance(mod, GQAAttention):
                nn.init.normal_(mod.o_proj.weight, mean=0.0, std=resid_std)

        for block in list(self.prelude) + list(self.coda):
            nn.init.normal_(block.ffn.down_proj.weight, mean=0.0, std=resid_std)

        if self.cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight


class M0Layer(nn.Module):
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
        self.router = TopKRouter(
            d_model=cfg.d_model,
            n_experts=cfg.n_experts,
            top_k=cfg.top_k,
            aux_loss_coef=cfg.aux_loss_coef,
            use_aux_free_balancing=cfg.use_aux_free_balancing,
            router_bias_lr=cfg.router_bias_lr,
        )
        self.experts = StackedSwiGLUExperts(cfg.n_experts, cfg.d_model, cfg.d_exp)

    def forward(
        self,
        x: torch.Tensor,
        rope: RoPE,
        pos_offset: int = 0,
        kv_cache: Optional[KVCache] = None,
        slot_idx: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        h = x + self.attn(
            self.attn_norm(x),
            rope=rope,
            pos_offset=pos_offset,
            kv_cache=kv_cache,
            slot_idx=slot_idx,
            pass_idx=0,
        )
        h_norm = self.ffn_norm(h)
        topk_idx, topk_w, logits, aux_loss = self.router(h_norm)
        if kv_cache is not None:
            # Sync-free GPU gather + bmm for batch-1 decode
            gathered = self.experts.gather_weights(topk_idx)
            moe_out = self.experts.forward_gathered(h_norm, gathered, topk_w)
        else:
            moe_out = self.experts.forward_train(h_norm, topk_idx, topk_w)
        return h + moe_out, logits, aux_loss


@register_model("m0_standard_moe")
class M0StandardMoETransformer(_MoEBaseTransformer):
    """M0: Standard Per-Layer Top-K MoE control."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.core_layers = nn.ModuleList([M0Layer(cfg) for _ in range(cfg.n_core_layers)])
        self._init_base_weights()

    def num_physical_layers(self) -> int:
        return len(self.prelude) + len(self.core_layers) + len(self.coda)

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
        h = self.tok_emb(input_ids)
        for block in self.prelude:
            h = block(h, rope=self.rope, pos_offset=0, kv_cache=None)

        aux_losses: List[torch.Tensor] = []
        router_stats: Dict[str, Any] = {}
        for idx, layer in enumerate(self.core_layers):
            h, r_logits, aux = layer(h, rope=self.rope, pos_offset=0, kv_cache=None)
            if aux is not None:
                aux_losses.append(aux)
            if return_diagnostics:
                router_stats[f"layer_{idx}"] = compute_router_stats(
                    r_logits, self.cfg.top_k, expert_bias=layer.router.expert_bias
                )

        for block in self.coda:
            h = block(h, rope=self.rope, pos_offset=0, kv_cache=None)

        h = self.final_norm(h)
        logits = self.lm_head(h)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)) if targets is not None else None
        total_aux = sum(aux_losses) if aux_losses else None
        diag = {"router_stats": router_stats} if return_diagnostics else {}
        return ModelOutput(logits=logits, loss=loss, aux_loss=total_aux, diagnostics=diag)

    def forward_step(self, token_id: torch.Tensor, pos: int, kv_cache: KVCache) -> torch.Tensor:
        if token_id.ndim == 1:
            token_id = token_id.unsqueeze(1)
        h = self.tok_emb(token_id)
        slot_idx = 0
        for block in self.prelude:
            h = block(h, rope=self.rope, pos_offset=pos, kv_cache=kv_cache, slot_idx=slot_idx)
            slot_idx += 1
        for layer in self.core_layers:
            h, _, _ = layer(h, rope=self.rope, pos_offset=pos, kv_cache=kv_cache, slot_idx=slot_idx)
            slot_idx += 1
        for block in self.coda:
            h = block(h, rope=self.rope, pos_offset=pos, kv_cache=kv_cache, slot_idx=slot_idx)
            slot_idx += 1
        return self.lm_head(self.final_norm(h))

    def iter_execution_trace(self) -> Iterable[ExecutionStep]:
        yield ExecutionStep(name="tok_emb", module=self.tok_emb, is_embedding=True)
        slot_idx = 0
        for i, block in enumerate(self.prelude):
            yield ExecutionStep(
                name=f"prelude_block_{i}", module=block, block_idx=slot_idx, is_attention=True,
                n_heads=self.cfg.n_heads, n_kv_heads=self.cfg.n_kv_heads, head_dim=self.cfg.head_dim, kv_slot_idx=slot_idx,
            )
            slot_idx += 1

        exp_frac = float(self.cfg.top_k) / float(max(1, self.cfg.n_experts))
        for i, layer in enumerate(self.core_layers):
            yield ExecutionStep(
                name=f"core_attn_{i}", module=layer.attn, block_idx=slot_idx, is_attention=True,
                n_heads=self.cfg.n_heads, n_kv_heads=self.cfg.n_kv_heads, head_dim=self.cfg.head_dim, kv_slot_idx=slot_idx,
            )
            yield ExecutionStep(name=f"core_norms_router_{i}", module=layer.router, block_idx=slot_idx)
            yield ExecutionStep(name=f"core_experts_{i}", module=layer.experts, block_idx=slot_idx, active_fraction=exp_frac)
            slot_idx += 1

        for i, block in enumerate(self.coda):
            yield ExecutionStep(
                name=f"coda_block_{i}", module=block, block_idx=slot_idx, is_attention=True,
                n_heads=self.cfg.n_heads, n_kv_heads=self.cfg.n_kv_heads, head_dim=self.cfg.head_dim, kv_slot_idx=slot_idx,
            )
            slot_idx += 1
        yield ExecutionStep(name="final_norm", module=self.final_norm)
        yield ExecutionStep(name="lm_head", module=self.lm_head, is_embedding=True)


class _PassNormGate(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn_gate = PassGate(cfg.d_model, mode="channel", init_value=1.0)
        self.ffn_gate = PassGate(cfg.d_model, mode="channel", init_value=1.0)


class M1Block(nn.Module):
    """Shared-pool MoE block: shared experts + shared attn, but per-layer re-routing."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.block_depth = max(1, cfg.block_depth)
        self.shared_attn: Optional[GQAAttention] = None
        if cfg.attn_mode == "block_shared":
            self.shared_attn = GQAAttention(
                d_model=cfg.d_model, n_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads,
                qk_norm=cfg.qk_norm, norm_eps=cfg.norm_eps, dropout=cfg.dropout,
            )
        else:
            self.layer_attns = nn.ModuleList(
                [
                    GQAAttention(
                        d_model=cfg.d_model, n_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads,
                        qk_norm=cfg.qk_norm, norm_eps=cfg.norm_eps, dropout=cfg.dropout,
                    )
                    for _ in range(self.block_depth)
                ]
            )
        self.experts = StackedSwiGLUExperts(cfg.n_experts, cfg.d_model, cfg.d_exp)
        self.routers = nn.ModuleList(
            [
                TopKRouter(
                    d_model=cfg.d_model, n_experts=cfg.n_experts, top_k=cfg.top_k,
                    aux_loss_coef=cfg.aux_loss_coef, use_aux_free_balancing=cfg.use_aux_free_balancing,
                    router_bias_lr=cfg.router_bias_lr,
                )
                for _ in range(self.block_depth)
            ]
        )
        self.pass_mods = nn.ModuleList([_PassNormGate(cfg) for _ in range(self.block_depth)])


@register_model("m1_shared_pool_moe")
class M1SharedPoolMoETransformer(_MoEBaseTransformer):
    """M1: Shared-Pool MoE (Meta-Expert) re-routed every layer."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        n_eff_core = max(1, cfg.n_effective_core_layers)
        b_depth = max(1, cfg.block_depth)
        if n_eff_core % b_depth != 0:
            raise ValueError(f"n_effective_core_layers ({n_eff_core}) must be divisible by block_depth ({b_depth})")
        self.blocks = nn.ModuleList([M1Block(cfg) for _ in range(n_eff_core // b_depth)])
        self._init_base_weights()

    def num_physical_layers(self) -> int:
        return len(self.prelude) + len(self.blocks) + len(self.coda)

    def num_effective_layers(self) -> int:
        return len(self.prelude) + len(self.blocks) * max(1, self.cfg.block_depth) + len(self.coda)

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

    def _run_block(
        self,
        h: torch.Tensor,
        blk: M1Block,
        pos_offset: int,
        kv_cache: Optional[KVCache],
        slot_start: int,
        collect_stats: bool,
        stats_out: Dict[str, Any],
        blk_idx: int,
        aux_losses: List[torch.Tensor],
    ) -> torch.Tensor:
        for t in range(blk.block_depth):
            pm = blk.pass_mods[t]
            attn_mod = blk.shared_attn if blk.shared_attn is not None else blk.layer_attns[t]
            h = h + pm.attn_gate(
                attn_mod(pm.attn_norm(h), rope=self.rope, pos_offset=pos_offset, kv_cache=kv_cache, slot_idx=slot_start + t)
            )
            h_norm = pm.ffn_norm(h)
            topk_idx, topk_w, r_logits, aux = blk.routers[t](h_norm)
            if aux is not None:
                aux_losses.append(aux)
            if collect_stats:
                stats_out[f"block_{blk_idx}_layer_{t}"] = compute_router_stats(
                    r_logits, self.cfg.top_k, expert_bias=blk.routers[t].expert_bias
                )
            if kv_cache is not None:
                gathered = blk.experts.gather_weights(topk_idx)
                moe_out = blk.experts.forward_gathered(h_norm, gathered, topk_w)
            else:
                moe_out = blk.experts.forward_train(h_norm, topk_idx, topk_w)
            h = h + pm.ffn_gate(moe_out)
        return h

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
    ) -> ModelOutput:
        h = self.tok_emb(input_ids)
        for block in self.prelude:
            h = block(h, rope=self.rope, pos_offset=0, kv_cache=None)

        aux_losses: List[torch.Tensor] = []
        router_stats: Dict[str, Any] = {}
        for b_idx, blk in enumerate(self.blocks):
            h = self._run_block(h, blk, 0, None, 0, return_diagnostics, router_stats, b_idx, aux_losses)

        for block in self.coda:
            h = block(h, rope=self.rope, pos_offset=0, kv_cache=None)

        logits = self.lm_head(self.final_norm(h))
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)) if targets is not None else None
        total_aux = sum(aux_losses) if aux_losses else None
        diag = {"router_stats": router_stats} if return_diagnostics else {}
        return ModelOutput(logits=logits, loss=loss, aux_loss=total_aux, diagnostics=diag)

    def forward_step(self, token_id: torch.Tensor, pos: int, kv_cache: KVCache) -> torch.Tensor:
        if token_id.ndim == 1:
            token_id = token_id.unsqueeze(1)
        h = self.tok_emb(token_id)
        slot_idx = 0
        for block in self.prelude:
            h = block(h, rope=self.rope, pos_offset=pos, kv_cache=kv_cache, slot_idx=slot_idx)
            slot_idx += 1
        for b_idx, blk in enumerate(self.blocks):
            h = self._run_block(h, blk, pos, kv_cache, slot_idx, False, {}, b_idx, [])
            slot_idx += blk.block_depth
        for block in self.coda:
            h = block(h, rope=self.rope, pos_offset=pos, kv_cache=kv_cache, slot_idx=slot_idx)
            slot_idx += 1
        return self.lm_head(self.final_norm(h))

    def iter_execution_trace(self) -> Iterable[ExecutionStep]:
        yield ExecutionStep(name="tok_emb", module=self.tok_emb, is_embedding=True)
        slot_idx = 0
        for i, block in enumerate(self.prelude):
            yield ExecutionStep(
                name=f"prelude_block_{i}", module=block, block_idx=slot_idx, is_attention=True,
                n_heads=self.cfg.n_heads, n_kv_heads=self.cfg.n_kv_heads, head_dim=self.cfg.head_dim, kv_slot_idx=slot_idx,
            )
            slot_idx += 1

        exp_frac = float(self.cfg.top_k) / float(max(1, self.cfg.n_experts))
        miss_rate = 1.0 - exp_frac
        for b_idx, blk in enumerate(self.blocks):
            for t in range(blk.block_depth):
                attn_mod = blk.shared_attn if blk.shared_attn is not None else blk.layer_attns[t]
                yield ExecutionStep(
                    name=f"m1_b{b_idx}_t{t}_attn", module=attn_mod, pass_idx=t, block_idx=slot_idx, is_attention=True,
                    n_heads=self.cfg.n_heads, n_kv_heads=self.cfg.n_kv_heads, head_dim=self.cfg.head_dim, kv_slot_idx=slot_idx,
                )
                yield ExecutionStep(name=f"m1_b{b_idx}_t{t}_router", module=blk.routers[t], pass_idx=t, block_idx=slot_idx)
                yield ExecutionStep(name=f"m1_b{b_idx}_t{t}_pass", module=blk.pass_mods[t], pass_idx=t, block_idx=slot_idx)
                yield ExecutionStep(
                    name=f"m1_b{b_idx}_t{t}_experts", module=blk.experts, pass_idx=t, block_idx=slot_idx,
                    active_fraction=exp_frac, reroute_miss_rate=(miss_rate if t > 0 else 0.0),
                )
                slot_idx += 1

        for i, block in enumerate(self.coda):
            yield ExecutionStep(
                name=f"coda_block_{i}", module=block, block_idx=slot_idx, is_attention=True,
                n_heads=self.cfg.n_heads, n_kv_heads=self.cfg.n_kv_heads, head_dim=self.cfg.head_dim, kv_slot_idx=slot_idx,
            )
            slot_idx += 1
        yield ExecutionStep(name="final_norm", module=self.final_norm)
        yield ExecutionStep(name="lm_head", module=self.lm_head, is_embedding=True)


class M2StickyBlock(nn.Module):
    """M2: Depth-Block Sticky MoE block (route once per B-pass block)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.block_depth = max(1, cfg.block_depth)
        self.shared_attn = GQAAttention(
            d_model=cfg.d_model, n_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads,
            qk_norm=cfg.qk_norm, norm_eps=cfg.norm_eps, dropout=cfg.dropout,
        )
        self.router = TopKRouter(
            d_model=cfg.d_model, n_experts=cfg.n_experts, top_k=cfg.top_k,
            aux_loss_coef=cfg.aux_loss_coef, use_aux_free_balancing=cfg.use_aux_free_balancing,
            router_bias_lr=cfg.router_bias_lr,
        )
        self.experts = StackedSwiGLUExperts(cfg.n_experts, cfg.d_model, cfg.d_exp)
        self.pass_mods = nn.ModuleList([_PassNormGate(cfg) for _ in range(self.block_depth)])


@register_model("m2_sticky_moe")
class M2StickyMoETransformer(_MoEBaseTransformer):
    """M2: Pure Depth-Block Sticky MoE."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        n_eff_core = max(1, cfg.n_effective_core_layers)
        b_depth = max(1, cfg.block_depth)
        if n_eff_core % b_depth != 0:
            raise ValueError(f"n_effective_core_layers ({n_eff_core}) must be divisible by block_depth ({b_depth})")
        self.blocks = nn.ModuleList([M2StickyBlock(cfg) for _ in range(n_eff_core // b_depth)])
        self.melt_gate: Optional[MELTGate] = None
        if cfg.kv_mode == "shared_melt":
            self.melt_gate = MELTGate(n_passes=max(2, b_depth), n_kv_heads=cfg.n_kv_heads)
        self._init_base_weights()

    def num_physical_layers(self) -> int:
        return len(self.prelude) + len(self.blocks) + len(self.coda)

    def num_effective_layers(self) -> int:
        return len(self.prelude) + len(self.blocks) * max(1, self.cfg.block_depth) + len(self.coda)

    def create_kv_cache(
        self,
        batch_size: int = 1,
        max_seq_len: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> KVCache:
        seq_len = max_seq_len if max_seq_len is not None else self.cfg.max_seq_len
        n_slots = self.num_physical_layers() if self.cfg.kv_mode == "shared_melt" else self.num_effective_layers()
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

    def _run_block(
        self,
        h: torch.Tensor,
        blk: M2StickyBlock,
        b_idx: int,
        pos_offset: int,
        kv_cache: Optional[KVCache],
        slot_base: int,
        collect_stats: bool,
        stats_out: Dict[str, Any],
        aux_losses: List[torch.Tensor],
    ) -> torch.Tensor:
        # Route once at block entrance
        topk_idx, topk_w, r_logits, aux = blk.router(blk.pass_mods[0].attn_norm(h))
        if aux is not None:
            aux_losses.append(aux)
        if collect_stats:
            stats_out[f"block_{b_idx}"] = compute_router_stats(
                r_logits, self.cfg.top_k, expert_bias=blk.router.expert_bias
            )

        # Sticky block optimization: gather selected top_k weights ONCE at block entry
        gathered_experts = blk.experts.gather_weights(topk_idx) if kv_cache is not None else None
        plan = _DispatchPlan(topk_idx, topk_w, self.cfg.n_experts) if kv_cache is None else None

        for t in range(blk.block_depth):
            pm = blk.pass_mods[t]
            if self.cfg.kv_mode == "shared_melt":
                slot_idx = slot_base
                gk, gv = self.melt_gate.get_gates(t) if self.melt_gate is not None else (None, None)
            else:
                slot_idx = slot_base + t
                gk, gv = (None, None)

            h = h + pm.attn_gate(
                blk.shared_attn(
                    pm.attn_norm(h), rope=self.rope, pos_offset=pos_offset,
                    kv_cache=kv_cache, slot_idx=slot_idx, pass_idx=t, gate_k=gk, gate_v=gv,
                )
            )
            h_norm = pm.ffn_norm(h)
            if gathered_experts is not None:
                moe_out = blk.experts.forward_gathered(h_norm, gathered_experts, topk_w)
            else:
                assert plan is not None
                moe_out = dispatch_experts_with_plan(h_norm, plan, blk.experts.forward_expert)
            h = h + pm.ffn_gate(moe_out)
        return h

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
    ) -> ModelOutput:
        h = self.tok_emb(input_ids)
        for block in self.prelude:
            h = block(h, rope=self.rope, pos_offset=0, kv_cache=None)

        aux_losses: List[torch.Tensor] = []
        router_stats: Dict[str, Any] = {}
        for b_idx, blk in enumerate(self.blocks):
            h = self._run_block(h, blk, b_idx, 0, None, 0, return_diagnostics, router_stats, aux_losses)

        for block in self.coda:
            h = block(h, rope=self.rope, pos_offset=0, kv_cache=None)

        logits = self.lm_head(self.final_norm(h))
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)) if targets is not None else None
        total_aux = sum(aux_losses) if aux_losses else None
        diag = {"router_stats": router_stats} if return_diagnostics else {}
        return ModelOutput(logits=logits, loss=loss, aux_loss=total_aux, diagnostics=diag)

    def forward_step(self, token_id: torch.Tensor, pos: int, kv_cache: KVCache) -> torch.Tensor:
        if token_id.ndim == 1:
            token_id = token_id.unsqueeze(1)
        h = self.tok_emb(token_id)
        slot_idx = 0
        for block in self.prelude:
            h = block(h, rope=self.rope, pos_offset=pos, kv_cache=kv_cache, slot_idx=slot_idx)
            slot_idx += 1
        for b_idx, blk in enumerate(self.blocks):
            h = self._run_block(h, blk, b_idx, pos, kv_cache, slot_idx, False, {}, [])
            slot_idx += 1 if self.cfg.kv_mode == "shared_melt" else blk.block_depth
        for block in self.coda:
            h = block(h, rope=self.rope, pos_offset=pos, kv_cache=kv_cache, slot_idx=slot_idx)
            slot_idx += 1
        return self.lm_head(self.final_norm(h))

    def iter_execution_trace(self) -> Iterable[ExecutionStep]:
        yield ExecutionStep(name="tok_emb", module=self.tok_emb, is_embedding=True)
        slot_idx = 0
        for i, block in enumerate(self.prelude):
            yield ExecutionStep(
                name=f"prelude_block_{i}", module=block, block_idx=slot_idx, is_attention=True,
                n_heads=self.cfg.n_heads, n_kv_heads=self.cfg.n_kv_heads, head_dim=self.cfg.head_dim, kv_slot_idx=slot_idx,
            )
            slot_idx += 1

        exp_frac = float(self.cfg.top_k) / float(max(1, self.cfg.n_experts))
        for b_idx, blk in enumerate(self.blocks):
            yield ExecutionStep(name=f"m2_b{b_idx}_router", module=blk.router, block_idx=slot_idx)
            for t in range(blk.block_depth):
                kv_s = slot_idx if self.cfg.kv_mode == "shared_melt" else (slot_idx + t)
                yield ExecutionStep(
                    name=f"m2_b{b_idx}_t{t}_attn", module=blk.shared_attn, pass_idx=t, block_idx=slot_idx + t, is_attention=True,
                    n_heads=self.cfg.n_heads, n_kv_heads=self.cfg.n_kv_heads, head_dim=self.cfg.head_dim, kv_slot_idx=kv_s,
                )
                yield ExecutionStep(name=f"m2_b{b_idx}_t{t}_pass", module=blk.pass_mods[t], pass_idx=t, block_idx=slot_idx + t)
                yield ExecutionStep(
                    name=f"m2_b{b_idx}_t{t}_experts", module=blk.experts, pass_idx=t, block_idx=slot_idx + t, active_fraction=exp_frac,
                )
            slot_idx += 1 if self.cfg.kv_mode == "shared_melt" else blk.block_depth

        for i, block in enumerate(self.coda):
            yield ExecutionStep(
                name=f"coda_block_{i}", module=block, block_idx=slot_idx, is_attention=True,
                n_heads=self.cfg.n_heads, n_kv_heads=self.cfg.n_kv_heads, head_dim=self.cfg.head_dim, kv_slot_idx=slot_idx,
            )
            slot_idx += 1
        yield ExecutionStep(name="final_norm", module=self.final_norm)
        yield ExecutionStep(name="lm_head", module=self.lm_head, is_embedding=True)


class M3PartialStickyBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, block_idx: int, branch_tracker: BranchNormTracker) -> None:
        super().__init__()
        self.block_depth = max(1, cfg.block_depth)
        self.m3_mode = cfg.m3_mode
        self.block_idx = block_idx
        self.branch_tracker = branch_tracker
        self.shared_attn = GQAAttention(
            d_model=cfg.d_model, n_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads,
            qk_norm=cfg.qk_norm, norm_eps=cfg.norm_eps, dropout=cfg.dropout,
        )
        self.router = TopKRouter(
            d_model=cfg.d_model, n_experts=cfg.n_experts, top_k=cfg.top_k,
            aux_loss_coef=cfg.aux_loss_coef, use_aux_free_balancing=cfg.use_aux_free_balancing,
            router_bias_lr=cfg.router_bias_lr,
        )
        self.pass_mods = nn.ModuleList([_PassNormGate(cfg) for _ in range(self.block_depth)])

        if cfg.m3_mode == "parallel":
            d_shared = cfg.d_exp_shared if cfg.d_exp_shared is not None else max(16, cfg.d_exp // 2)
            d_priv = cfg.d_exp_priv if cfg.d_exp_priv is not None else max(16, cfg.d_exp - d_shared)
            self.shared_pool = StackedSwiGLUExperts(cfg.n_experts, cfg.d_model, d_shared)
            self.priv_pools = nn.ModuleList(
                [StackedSwiGLUExperts(cfg.n_experts, cfg.d_model, d_priv) for _ in range(self.block_depth)]
            )
        elif cfg.m3_mode == "lora":
            self.base_pool = StackedSwiGLUExperts(cfg.n_experts, cfg.d_model, cfg.d_exp)
            self.lora_pools = nn.ModuleList(
                [
                    _StackedSwiGLULoRA(cfg.n_experts, cfg.d_model, cfg.d_exp, cfg.expert_lora_rank)
                    for _ in range(self.block_depth)
                ]
            )
        else:
            raise ValueError(f"Unsupported m3_mode: {cfg.m3_mode}")


@register_model("m3_partial_sticky_moe")
class M3PartialStickyMoETransformer(_MoEBaseTransformer):
    """M3a (parallel split) & M3b (expert-local pass LoRA) Partially-Shared Sticky MoE."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.branch_tracker = BranchNormTracker()
        n_eff_core = max(1, cfg.n_effective_core_layers)
        b_depth = max(1, cfg.block_depth)
        if n_eff_core % b_depth != 0:
            raise ValueError(f"n_effective_core_layers ({n_eff_core}) must be divisible by block_depth ({b_depth})")

        self.blocks = nn.ModuleList(
            [M3PartialStickyBlock(cfg, b_idx, self.branch_tracker) for b_idx in range(n_eff_core // b_depth)]
        )
        self.melt_gate: Optional[MELTGate] = None
        if cfg.kv_mode == "shared_melt":
            self.melt_gate = MELTGate(n_passes=max(2, b_depth), n_kv_heads=cfg.n_kv_heads)

        self._init_base_weights()
        self._init_m3_weights()

    def _init_m3_weights(self) -> None:
        std = self.cfg.init_std
        n_eff = max(1, self.num_effective_layers())
        resid_std = std / math.sqrt(2.0 * n_eff)
        for blk in self.blocks:
            nn.init.normal_(blk.shared_attn.o_proj.weight, mean=0.0, std=resid_std)
            if blk.m3_mode == "lora":
                blk.base_pool.init_weights(std=std, resid_std=resid_std)
                for lp in blk.lora_pools:
                    lp.reset_parameters()
            else:
                blk.shared_pool.init_weights(std=std, resid_std=resid_std)
                for pp in blk.priv_pools:
                    pp.init_weights(std=std, resid_std=resid_std)

    def num_physical_layers(self) -> int:
        return len(self.prelude) + len(self.blocks) + len(self.coda)

    def num_effective_layers(self) -> int:
        return len(self.prelude) + len(self.blocks) * max(1, self.cfg.block_depth) + len(self.coda)

    def create_kv_cache(
        self,
        batch_size: int = 1,
        max_seq_len: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> KVCache:
        seq_len = max_seq_len if max_seq_len is not None else self.cfg.max_seq_len
        n_slots = self.num_physical_layers() if self.cfg.kv_mode == "shared_melt" else self.num_effective_layers()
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

    def _run_block(
        self,
        h: torch.Tensor,
        blk: M3PartialStickyBlock,
        b_idx: int,
        pos_offset: int,
        kv_cache: Optional[KVCache],
        slot_base: int,
        collect_stats: bool,
        stats_out: Dict[str, Any],
        aux_losses: List[torch.Tensor],
    ) -> torch.Tensor:
        topk_idx, topk_w, r_logits, aux = blk.router(blk.pass_mods[0].attn_norm(h))
        if aux is not None:
            aux_losses.append(aux)
        if collect_stats:
            stats_out[f"block_{b_idx}"] = compute_router_stats(
                r_logits, self.cfg.top_k, expert_bias=blk.router.expert_bias
            )

        # Sticky block optimization: gather shared expert weights ONCE at block entry
        if kv_cache is not None:
            shared_gathered = (
                blk.shared_pool.gather_weights(topk_idx)
                if blk.m3_mode == "parallel"
                else blk.base_pool.gather_weights(topk_idx)
            )
            plan = None
        else:
            shared_gathered = None
            plan = _DispatchPlan(topk_idx, topk_w, self.cfg.n_experts)

        for t in range(blk.block_depth):
            pm = blk.pass_mods[t]
            if self.cfg.kv_mode == "shared_melt":
                slot_idx = slot_base
                gk, gv = self.melt_gate.get_gates(t) if self.melt_gate is not None else (None, None)
            else:
                slot_idx = slot_base + t
                gk, gv = (None, None)

            h = h + pm.attn_gate(
                blk.shared_attn(
                    pm.attn_norm(h), rope=self.rope, pos_offset=pos_offset,
                    kv_cache=kv_cache, slot_idx=slot_idx, pass_idx=t, gate_k=gk, gate_v=gv,
                )
            )
            h_norm = pm.ffn_norm(h)

            if shared_gathered is not None:
                if blk.m3_mode == "parallel":
                    priv_gathered = blk.priv_pools[t].gather_weights(topk_idx)
                    y_shared = StackedSwiGLUExperts.forward_gathered(h_norm, shared_gathered, topk_w)
                    y_priv = StackedSwiGLUExperts.forward_gathered(h_norm, priv_gathered, topk_w)
                    moe_out = y_shared + y_priv
                else:
                    lora_gathered = blk.lora_pools[t].gather_weights(topk_idx)
                    moe_out = _StackedSwiGLULoRA.forward_gathered_with_base(
                        h_norm, shared_gathered, lora_gathered, topk_w
                    )
            else:
                assert plan is not None
                if blk.m3_mode == "parallel":
                    def _run_m3a(e_idx: int, inp: torch.Tensor) -> torch.Tensor:
                        ys = blk.shared_pool.forward_expert(e_idx, inp)
                        yp = blk.priv_pools[t].forward_expert(e_idx, inp)
                        self.branch_tracker.record(f"m3a_b{b_idx}_t{t}_e{e_idx}", ys, yp)
                        return ys + yp

                    moe_out = dispatch_experts_with_plan(h_norm, plan, _run_m3a)
                else:
                    lp = blk.lora_pools[t]
                    moe_out = dispatch_experts_with_plan(
                        h_norm,
                        plan,
                        lambda e_idx, inp: lp.forward_expert_with_base(
                            e_idx,
                            inp,
                            blk.base_pool,
                            branch_tracker=self.branch_tracker,
                            name_prefix=f"m3b_b{b_idx}_t{t}",
                        ),
                    )

            h = h + pm.ffn_gate(moe_out)
        return h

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

            aux_losses: List[torch.Tensor] = []
            router_stats: Dict[str, Any] = {}
            for b_idx, blk in enumerate(self.blocks):
                h = self._run_block(h, blk, b_idx, 0, None, 0, return_diagnostics, router_stats, aux_losses)

            for block in self.coda:
                h = block(h, rope=self.rope, pos_offset=0, kv_cache=None)

            logits = self.lm_head(self.final_norm(h))
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)) if targets is not None else None
            total_aux = sum(aux_losses) if aux_losses else None
            diag = (
                {"router_stats": router_stats, "branch_norm_ratio": self.branch_tracker.summary()}
                if return_diagnostics
                else {}
            )
            return ModelOutput(logits=logits, loss=loss, aux_loss=total_aux, diagnostics=diag)
        finally:
            self.branch_tracker.enabled = False

    def forward_step(self, token_id: torch.Tensor, pos: int, kv_cache: KVCache) -> torch.Tensor:
        if token_id.ndim == 1:
            token_id = token_id.unsqueeze(1)
        h = self.tok_emb(token_id)
        slot_idx = 0
        for block in self.prelude:
            h = block(h, rope=self.rope, pos_offset=pos, kv_cache=kv_cache, slot_idx=slot_idx)
            slot_idx += 1
        for b_idx, blk in enumerate(self.blocks):
            h = self._run_block(h, blk, b_idx, pos, kv_cache, slot_idx, False, {}, [])
            slot_idx += 1 if self.cfg.kv_mode == "shared_melt" else blk.block_depth
        for block in self.coda:
            h = block(h, rope=self.rope, pos_offset=pos, kv_cache=kv_cache, slot_idx=slot_idx)
            slot_idx += 1
        return self.lm_head(self.final_norm(h))

    def iter_execution_trace(self) -> Iterable[ExecutionStep]:
        yield ExecutionStep(name="tok_emb", module=self.tok_emb, is_embedding=True)
        slot_idx = 0
        for i, block in enumerate(self.prelude):
            yield ExecutionStep(
                name=f"prelude_block_{i}", module=block, block_idx=slot_idx, is_attention=True,
                n_heads=self.cfg.n_heads, n_kv_heads=self.cfg.n_kv_heads, head_dim=self.cfg.head_dim, kv_slot_idx=slot_idx,
            )
            slot_idx += 1

        exp_frac = float(self.cfg.top_k) / float(max(1, self.cfg.n_experts))
        for b_idx, blk in enumerate(self.blocks):
            yield ExecutionStep(name=f"m3_b{b_idx}_router", module=blk.router, block_idx=slot_idx)
            for t in range(blk.block_depth):
                kv_s = slot_idx if self.cfg.kv_mode == "shared_melt" else (slot_idx + t)
                yield ExecutionStep(
                    name=f"m3_b{b_idx}_t{t}_attn", module=blk.shared_attn, pass_idx=t, block_idx=slot_idx + t, is_attention=True,
                    n_heads=self.cfg.n_heads, n_kv_heads=self.cfg.n_kv_heads, head_dim=self.cfg.head_dim, kv_slot_idx=kv_s,
                )
                yield ExecutionStep(name=f"m3_b{b_idx}_t{t}_pass", module=blk.pass_mods[t], pass_idx=t, block_idx=slot_idx + t)
                if blk.m3_mode == "parallel":
                    yield ExecutionStep(
                        name=f"m3a_b{b_idx}_t{t}_shared_exp", module=blk.shared_pool,
                        pass_idx=t, block_idx=slot_idx + t, active_fraction=exp_frac,
                    )
                    yield ExecutionStep(
                        name=f"m3a_b{b_idx}_t{t}_priv_exp", module=blk.priv_pools[t],
                        pass_idx=t, block_idx=slot_idx + t, active_fraction=exp_frac,
                    )
                else:
                    yield ExecutionStep(
                        name=f"m3b_b{b_idx}_t{t}_base_exp", module=blk.base_pool,
                        pass_idx=t, block_idx=slot_idx + t, active_fraction=exp_frac,
                    )
                    yield ExecutionStep(
                        name=f"m3b_b{b_idx}_t{t}_lora_exp", module=blk.lora_pools[t],
                        pass_idx=t, block_idx=slot_idx + t, active_fraction=exp_frac,
                    )
            slot_idx += 1 if self.cfg.kv_mode == "shared_melt" else blk.block_depth

        for i, block in enumerate(self.coda):
            yield ExecutionStep(
                name=f"coda_block_{i}", module=block, block_idx=slot_idx, is_attention=True,
                n_heads=self.cfg.n_heads, n_kv_heads=self.cfg.n_kv_heads, head_dim=self.cfg.head_dim, kv_slot_idx=slot_idx,
            )
            slot_idx += 1
        yield ExecutionStep(name="final_norm", module=self.final_norm)
        yield ExecutionStep(name="lm_head", module=self.lm_head, is_embedding=True)
