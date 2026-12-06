from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import SharedWithLoRALinear


class BranchNormTracker:
    """Opt-in tracker for ||y_private||_2 / (||y_shared||_2 + eps) per effective layer."""

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps
        self.enabled: bool = False
        self._records: Dict[str, List[float]] = defaultdict(list)

    def reset(self) -> None:
        self._records.clear()

    def record(self, layer_name: str, y_shared: torch.Tensor, y_priv: torch.Tensor) -> None:
        if not self.enabled:
            return
        with torch.no_grad():
            shared_norm = torch.linalg.vector_norm(y_shared.float()).item()
            priv_norm = torch.linalg.vector_norm(y_priv.float()).item()
            ratio = priv_norm / (shared_norm + self.eps)
            self._records[layer_name].append(ratio)

    def summary(self) -> Dict[str, Any]:
        if not self._records:
            return {"per_layer": {}, "mean_ratio": None}
        per_layer = {k: sum(v) / len(v) for k, v in self._records.items()}
        mean_ratio = sum(per_layer.values()) / len(per_layer)
        return {"per_layer": per_layer, "mean_ratio": mean_ratio}


def compute_shared_grad_cosine_sim(
    model: nn.Module,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    grad_scale: float = 1.0,
) -> Dict[str, Any]:
    """Compute pairwise gradient cosine similarity across passes sharing physical weights.

    Only invoked on designated diagnostic steps; leaves no overhead on normal steps.
    """
    was_training = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    # Group strictly by weight.data_ptr() with a LIFO stack per ptr to match reverse backward order.
    pass_inputs: Dict[int, List[torch.Tensor]] = defaultdict(list)
    pass_grads: Dict[int, List[torch.Tensor]] = defaultdict(list)
    ptr_names: Dict[int, str] = {}
    handles = []

    def _register_weight_hook(mod: nn.Module, w_ptr: int) -> None:
        def _fwd_hook(_m: nn.Module, inp: tuple, out: torch.Tensor) -> None:
            x = inp[0].detach()
            pass_inputs[w_ptr].append(x)

            def _bwd_hook(grad_out: torch.Tensor) -> None:
                x_lifo = pass_inputs[w_ptr].pop()
                # Cast both dy and x to fp32 before dy^T @ x so GradScaler in FP16 cannot overflow.
                x_2d = x_lifo.reshape(-1, x_lifo.shape[-1]).float()
                dy_2d = grad_out.detach().reshape(-1, grad_out.shape[-1]).float()
                g_w = dy_2d.t().matmul(x_2d)
                pass_grads[w_ptr].append(g_w.flatten())

            if out.requires_grad:
                out.register_hook(_bwd_hook)

        handles.append(mod.register_forward_hook(_fwd_hook))

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            ptr = mod.weight.data_ptr()
            ptr_names.setdefault(ptr, name)
            _register_weight_hook(mod, ptr)
        elif isinstance(mod, SharedWithLoRALinear):
            ptr = mod.shared_weight.data_ptr()
            ptr_names.setdefault(ptr, name)
            _register_weight_hook(mod, ptr)

    try:
        out = model(input_ids, targets=targets)
        loss = out.loss if hasattr(out, "loss") else out[1]
        if loss is None:
            raise ValueError("Model forward did not return a loss for diagnostic gradient computation")
        scaled_loss = loss * grad_scale if grad_scale != 1.0 else loss
        scaled_loss.backward()
    finally:
        for h in handles:
            h.remove()
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()

    per_weight: Dict[str, Any] = {}
    all_sims: List[float] = []

    for ptr, grads in pass_grads.items():
        if len(grads) < 2:
            continue
        # Backward hooks fire in reverse execution order; reverse to get forward pass order
        ordered = list(reversed(grads))
        n_passes = len(ordered)
        early = ordered[0]
        mid = ordered[n_passes // 2]
        late = ordered[-1]

        def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
            a_f = a.float()
            b_f = b.float()
            denom = (a_f.norm() * b_f.norm()).item()
            if not math.isfinite(denom) or denom < 1e-12:
                return 0.0
            return float(F.cosine_similarity(a_f.unsqueeze(0), b_f.unsqueeze(0)).item())

        sim_em = _cos(early, mid)
        sim_el = _cos(early, late)
        sim_ml = _cos(mid, late)
        mean_sim = (sim_em + sim_el + sim_ml) / 3.0 if n_passes > 2 else sim_el
        per_weight[ptr_names[ptr]] = {
            "num_passes": n_passes,
            "early_mid": sim_em,
            "early_late": sim_el,
            "mid_late": sim_ml,
            "mean": mean_sim,
        }
        all_sims.append(mean_sim)

    return {
        "shared_weight_count": len(per_weight),
        "mean_cosine_sim": (sum(all_sims) / len(all_sims)) if all_sims else None,
        "per_weight": per_weight,
    }


def compute_router_stats(
    router_logits: torch.Tensor,
    top_k: int,
    expert_bias: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Compute normalized routing entropy, expert utilization histogram, and max-to-mean load ratio."""
    with torch.no_grad():
        flat_logits = router_logits.reshape(-1, router_logits.shape[-1]).float()
        num_tokens, num_experts = flat_logits.shape
        probs = F.softmax(flat_logits, dim=-1)
        mean_probs = probs.mean(dim=0)

        entropy = -(mean_probs * torch.log(mean_probs.clamp_min(1e-12))).sum().item()
        max_entropy = math.log(max(1, num_experts))
        norm_entropy = entropy / max_entropy if max_entropy > 0 else 1.0

        k = min(top_k, num_experts)
        _, unbiased_idx = torch.topk(flat_logits, k=k, dim=-1)
        unbiased_counts = torch.bincount(unbiased_idx.reshape(-1), minlength=num_experts).float()
        unbiased_mean = unbiased_counts.mean().item()
        unbiased_m2m = (unbiased_counts.max().item() / unbiased_mean) if unbiased_mean > 0 else 0.0

        sel_logits = (
            flat_logits + expert_bias.to(device=flat_logits.device, dtype=flat_logits.dtype)
            if expert_bias is not None
            else flat_logits
        )
        _, topk_idx = torch.topk(sel_logits, k=k, dim=-1)
        counts = torch.bincount(topk_idx.reshape(-1), minlength=num_experts).float()
        total_assignments = float(counts.sum().item())
        utilization = (counts / max(1.0, total_assignments)).tolist()
        mean_count = counts.mean().item()
        max_to_mean = (counts.max().item() / mean_count) if mean_count > 0 else 0.0

        return {
            "num_tokens": int(num_tokens),
            "num_experts": int(num_experts),
            "top_k": int(top_k),
            "normalized_entropy": float(norm_entropy),
            "expert_utilization": [float(u) for u in utilization],
            "max_to_mean_load_ratio": float(max_to_mean),
            "unbiased_max_to_mean_load_ratio": float(unbiased_m2m),
        }
