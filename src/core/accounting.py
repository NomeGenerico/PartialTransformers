from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn

from .base_model import BaseTransformer, ExecutionStep


def _collect_embedding_ptrs(model: nn.Module) -> Set[int]:
    emb_ptrs: Set[int] = set()
    for mod in model.modules():
        if isinstance(mod, nn.Embedding):
            emb_ptrs.add(mod.weight.data_ptr())
    return emb_ptrs


def count_unique_params(model: nn.Module) -> Dict[str, int]:
    """Count unique parameters deduplicated by tensor.data_ptr()."""
    emb_ptrs = _collect_embedding_ptrs(model)
    seen_ptrs: Set[int] = set()
    unique_total = 0
    unique_emb = 0
    unique_non_emb = 0

    for p in model.parameters():
        ptr = p.data_ptr()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        n = p.numel()
        unique_total += n
        if ptr in emb_ptrs:
            unique_emb += n
        else:
            unique_non_emb += n

    return {
        "unique_total_params": unique_total,
        "unique_emb_params": unique_emb,
        "unique_non_emb_params": unique_non_emb,
    }


def _module_unique_tensors(module: nn.Module, emb_ptrs: Set[int]) -> List[Tuple[int, int, bool]]:
    """Return list of (data_ptr, numel, is_embedding) for unique tensors inside a module."""
    seen: Set[int] = set()
    items: List[Tuple[int, int, bool]] = []
    for p in module.parameters():
        ptr = p.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        items.append((ptr, p.numel(), ptr in emb_ptrs))
    # Also handle non-parameter tensor attributes (e.g., SharedWithLoRALinear.shared_weight)
    shared_w = getattr(module, "shared_weight", None)
    if isinstance(shared_w, torch.Tensor):
        ptr = shared_w.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            items.append((ptr, shared_w.numel(), ptr in emb_ptrs))
    return items


def _trace_with_hooks(model: nn.Module, sample_input: torch.Tensor) -> List[ExecutionStep]:
    """Fallback trace via temporary forward hooks for arbitrary nn.Modules."""
    steps: List[ExecutionStep] = []
    handles = []
    for name, mod in model.named_modules():
        if len(list(mod.children())) == 0:
            is_emb = isinstance(mod, nn.Embedding)

            def _make_hook(mod_name: str, emb_flag: bool):
                def _hook(m: nn.Module, _inp: Any, _out: Any) -> None:
                    steps.append(
                        ExecutionStep(
                            name=mod_name or type(m).__name__,
                            module=m,
                            active_fraction=1.0,
                            is_embedding=emb_flag,
                        )
                    )

                return _hook

            handles.append(mod.register_forward_hook(_make_hook(name, is_emb)))

    try:
        with torch.no_grad():
            model(sample_input)
    finally:
        for h in handles:
            h.remove()
    return steps


def _simulate_decode_weight_bytes(
    steps: List[ExecutionStep],
    emb_ptrs: Set[int],
    dtype_bytes: int,
    l2_cache_bytes: int,
) -> Tuple[int, int, int]:
    """Compute decode weight bytes: no_cache_reuse, lru_decode_weight_bytes, ideal_pinned_weight_bytes."""
    no_reuse_bytes = 0
    lru_bytes = 0
    lru: OrderedDict[int, int] = OrderedDict()
    used_l2 = 0

    # Pre-count executions per data_ptr to distinguish pinned/reused trunks from streaming private slices.
    exec_counts: Dict[int, int] = {}
    for step in steps:
        if step.is_embedding:
            continue
        for ptr, _numel, is_emb in _module_unique_tensors(step.module, emb_ptrs):
            if is_emb:
                continue
            exec_counts[ptr] = exec_counts.get(ptr, 0) + 1

    ideal_pinned_bytes = 0
    pinned_lru: OrderedDict[int, int] = OrderedDict()
    used_pinned_l2 = 0

    for step in steps:
        if step.is_embedding:
            continue
        for ptr, numel, is_emb in _module_unique_tensors(step.module, emb_ptrs):
            if is_emb:
                continue
            # Scale working-set size by active_fraction so sparse MoE top-k does not falsely evict L2.
            byte_size = int(round(numel * step.active_fraction * dtype_bytes))
            no_reuse_bytes += byte_size

            # 1. Standard LRU cache simulation over all non-embedding tensors
            if ptr in lru:
                if step.reroute_miss_rate > 0.0:
                    lru_bytes += int(round(byte_size * step.reroute_miss_rate))
                lru.move_to_end(ptr)
            else:
                lru_bytes += byte_size
                if byte_size <= l2_cache_bytes:
                    while used_l2 + byte_size > l2_cache_bytes and lru:
                        _, evicted_size = lru.popitem(last=False)
                        used_l2 -= evicted_size
                    lru[ptr] = byte_size
                    used_l2 += byte_size

            # 2. Ideal pinning: reused trunks/sticky experts stay resident if <= l2_cache_bytes;
            # single-use private/LoRA tensors stream without evicting pinned trunks.
            if exec_counts.get(ptr, 1) > 1:
                if ptr in pinned_lru:
                    if step.reroute_miss_rate > 0.0:
                        ideal_pinned_bytes += int(round(byte_size * step.reroute_miss_rate))
                    pinned_lru.move_to_end(ptr)
                else:
                    ideal_pinned_bytes += byte_size
                    if byte_size <= l2_cache_bytes:
                        while used_pinned_l2 + byte_size > l2_cache_bytes and pinned_lru:
                            _, evicted_size = pinned_lru.popitem(last=False)
                            used_pinned_l2 -= evicted_size
                        pinned_lru[ptr] = byte_size
                        used_pinned_l2 += byte_size
            else:
                ideal_pinned_bytes += byte_size

    return no_reuse_bytes, lru_bytes, ideal_pinned_bytes


def compute_model_accounting(
    model: nn.Module,
    seq_len: int = 512,
    dtype_bytes: int = 2,
    l2_cache_mb: float = 32.0,
    sample_input: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Compute exact unique/active params, FLOPs, and decode VRAM byte accounting."""
    unique_counts = count_unique_params(model)
    emb_ptrs = _collect_embedding_ptrs(model)

    if isinstance(model, BaseTransformer):
        steps = list(model.iter_execution_trace())
        d_model = model.cfg.d_model
        n_eff_layers = model.num_effective_layers()
        n_phys_layers = model.num_physical_layers()
    elif hasattr(model, "iter_execution_trace"):
        steps = list(model.iter_execution_trace())
        d_model = getattr(getattr(model, "cfg", None), "d_model", 0)
        n_eff_layers = len(steps)
        n_phys_layers = len(steps)
    else:
        if sample_input is None:
            raise ValueError("sample_input is required to account for a non-BaseTransformer nn.Module")
        steps = _trace_with_hooks(model, sample_input)
        d_model = 0
        n_eff_layers = len(steps)
        n_phys_layers = len(steps)

    active_non_emb = 0.0
    active_emb = 0.0
    attn_flops_train = 0
    attn_flops_decode = 0
    block_param_counts: List[int] = []

    for step in steps:
        tensors = _module_unique_tensors(step.module, emb_ptrs)
        step_non_emb = sum(n for _, n, is_e in tensors if not is_e)
        step_emb = sum(n for _, n, is_e in tensors if is_e)

        if step.is_embedding:
            # Embedding lookup / tied unembedding projection
            active_emb += step_emb * step.active_fraction
        else:
            active_non_emb += step_non_emb * step.active_fraction
            active_emb += step_emb * step.active_fraction
            if "block" in step.name or "layer" in step.name:
                block_param_counts.append(step_non_emb)

        if step.is_attention and d_model > 0:
            # Causal attention FLOPs per token: 2 * 2 * d_model * seq_len (QK^T + AV) in fwd; 3x for fwd+bwd
            attn_flops_decode += 2 * d_model * seq_len
            attn_flops_train += 6 * d_model * seq_len

    active_non_emb_int = int(round(active_non_emb))
    active_emb_int = int(round(active_emb))
    active_total_int = active_non_emb_int + active_emb_int

    train_flops_per_token = 6 * active_total_int + attn_flops_train
    decode_flops_per_token = 2 * active_total_int + attn_flops_decode

    l2_cache_bytes = int(l2_cache_mb * 1024 * 1024)
    no_reuse_bytes, lru_bytes, ideal_pinned_bytes = _simulate_decode_weight_bytes(
        steps=steps,
        emb_ptrs=emb_ptrs,
        dtype_bytes=dtype_bytes,
        l2_cache_bytes=l2_cache_bytes,
    )

    single_layer_params = block_param_counts[0] if block_param_counts else (
        unique_counts["unique_non_emb_params"] // max(1, n_phys_layers)
    )
    single_layer_fp16_mb = (single_layer_params * 2) / (1024.0 * 1024.0)

    return {
        "unique_non_emb_params": unique_counts["unique_non_emb_params"],
        "unique_emb_params": unique_counts["unique_emb_params"],
        "unique_total_params": unique_counts["unique_total_params"],
        "active_non_emb_params": active_non_emb_int,
        "active_total_params": active_total_int,
        "num_physical_layers": n_phys_layers,
        "num_effective_layers": n_eff_layers,
        "train_flops_per_token": train_flops_per_token,
        "decode_flops_per_token": decode_flops_per_token,
        "theoretical_decode_weight_bytes": {
            "no_cache_reuse": no_reuse_bytes,
            "lru_decode_weight_bytes": lru_bytes,
            "ideal_pinned_weight_bytes": ideal_pinned_bytes,
            "ideal_l2_pinning": ideal_pinned_bytes,
            "l2_cache_mb": l2_cache_mb,
            "dtype_bytes": dtype_bytes,
        },
        "single_layer_fp16_mb": round(single_layer_fp16_mb, 4),
        "fits_l2_single_layer": single_layer_fp16_mb <= l2_cache_mb,
    }


def assert_unique_param_budget(model: nn.Module, target_non_emb: int, tol: float = 0.02) -> None:
    """Enforce the +/- tol Iso-Unique non-embedding parameter bracket."""
    actual = count_unique_params(model)["unique_non_emb_params"]
    rel_err = abs(actual - target_non_emb) / float(target_non_emb)
    if rel_err > tol:
        raise AssertionError(
            f"Unique non-emb params {actual:,} outside +/-{tol * 100:.1f}% of target {target_non_emb:,} "
            f"(rel_err={rel_err * 100:.2f}%)"
        )


def save_accounting_json(summary: Dict[str, Any], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def print_accounting_summary(summary: Dict[str, Any]) -> None:
    print(json.dumps(summary, indent=2))
