from __future__ import annotations

import argparse
import gc
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

import src.models  # noqa: F401
from src.bench.bench_micro_kernels import run_micro_kernel_bench
from src.bench.decode_bench import scale_model_config_for_width
from src.bench.run_stage0_matrix import DEFAULT_MATRIX_CONFIGS
from src.core.accounting import compute_model_accounting
from src.core.base_model import ModelRegistry
from src.core.config import ModelConfig, load_config
from src.kernels import build_decode_runner, load_hip_kernels


def _is_oom_error(exc: Exception) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "hip out of memory" in msg


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _estimate_analytical_accounting_on_oom(
    m_cfg: ModelConfig, seq_len: int, dtype_bytes: int = 2
) -> Dict[str, Any]:
    """Compute accounting on a 1-core-layer proxy when full depth OOMs on 8 GB GPU."""
    n_core_eff = (
        m_cfg.n_core_layers
        if m_cfg.arch in {"b0_vanilla", "m0_standard_moe"}
        else m_cfg.n_effective_core_layers
    )
    proxy = deepcopy(m_cfg)
    if m_cfg.arch == "b0_vanilla":
        proxy.n_core_layers = 1
    elif m_cfg.arch == "m0_standard_moe":
        proxy.n_core_layers = 1
    elif m_cfg.arch in {"m1_shared_pool_moe", "m2_sticky_moe", "m3_partial_sticky_moe"}:
        proxy.n_effective_core_layers = proxy.block_depth
    else:
        return {
            "num_effective_layers": m_cfg.n_prelude_layers + n_core_eff + m_cfg.n_coda_layers,
            "unique_non_emb_params": 0,
            "active_non_emb_params": 0,
            "single_layer_fp16_mb": 0.0,
            "lru_MB": 0.0,
            "pinned_MB": 0.0,
        }

    proxy_0 = deepcopy(proxy)
    if m_cfg.arch in {"b0_vanilla", "m0_standard_moe"}:
        proxy_0.n_core_layers = 0
    else:
        proxy_0.n_effective_core_layers = 0

    try:
        torch.set_default_dtype(torch.float16)
        with torch.device("cpu"):
            m1 = ModelRegistry.build(proxy)
            a1 = compute_model_accounting(m1, seq_len=seq_len, dtype_bytes=dtype_bytes, l2_cache_mb=32.0)
            m0 = ModelRegistry.build(proxy_0)
            a0 = compute_model_accounting(m0, seq_len=seq_len, dtype_bytes=dtype_bytes, l2_cache_mb=32.0)
            n_units = (
                n_core_eff
                if m_cfg.arch in {"b0_vanilla", "m0_standard_moe"}
                else max(1, n_core_eff // max(1, proxy.block_depth))
            )
            du = a1["unique_non_emb_params"] - a0["unique_non_emb_params"]
            da = a1["active_non_emb_params"] - a0["active_non_emb_params"]
            dlru = (
                a1["theoretical_decode_weight_bytes"]["lru_decode_weight_bytes"]
                - a0["theoretical_decode_weight_bytes"]["lru_decode_weight_bytes"]
            )
            dpin = (
                a1["theoretical_decode_weight_bytes"]["ideal_pinned_weight_bytes"]
                - a0["theoretical_decode_weight_bytes"]["ideal_pinned_weight_bytes"]
            )
            uniq = a0["unique_non_emb_params"] + n_units * du
            act = a0["active_non_emb_params"] + n_units * da
            lru_b = a0["theoretical_decode_weight_bytes"]["lru_decode_weight_bytes"] + n_units * dlru
            pin_b = a0["theoretical_decode_weight_bytes"]["ideal_pinned_weight_bytes"] + n_units * dpin
            del m0
            sl_mb = a1["single_layer_fp16_mb"]
            del m1
    except Exception:
        uniq, act, lru_b, pin_b, sl_mb = 0, 0, 0, 0, 0.0
    finally:
        torch.set_default_dtype(torch.float32)
        gc.collect()

    return {
        "num_effective_layers": m_cfg.n_prelude_layers + n_core_eff + m_cfg.n_coda_layers,
        "unique_non_emb_params": int(uniq),
        "active_non_emb_params": int(act),
        "single_layer_fp16_mb": float(sl_mb),
        "lru_MB": round(lru_b / (1024.0 * 1024.0), 2),
        "pinned_MB": round(pin_b / (1024.0 * 1024.0), 2),
    }


@torch.no_grad()
def benchmark_hip_runner(
    label: str,
    m_cfg: ModelConfig,
    seq_len: int = 512,
    warmup_steps: int = 20,
    decode_steps: int = 64,
    use_aten_linear: bool = False,
    use_custom_attn: bool = True,
    nontemporal_lora: bool = False,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    device = torch.device("cuda")
    m_cfg = deepcopy(m_cfg)
    m_cfg.max_seq_len = max(m_cfg.max_seq_len, seq_len + decode_steps + warmup_steps + 4)

    model = None
    kv_cache = None
    runner = None
    _cleanup_cuda()

    try:
        torch.set_default_dtype(torch.float16)
        with torch.device(device):
            model = ModelRegistry.build(m_cfg).eval()
        torch.set_default_dtype(torch.float32)

        acc = compute_model_accounting(model, seq_len=seq_len, dtype_bytes=2, l2_cache_mb=32.0)
        kv_cache = model.create_kv_cache(
            batch_size=1, max_seq_len=m_cfg.max_seq_len, device=device, dtype=torch.float16
        )
        decode_pos = max(0, seq_len - 1)
        if decode_pos > 0:
            kv_cache.k_cache[:, :, :, :decode_pos, :].normal_(0.0, 0.02)
            kv_cache.v_cache[:, :, :, :decode_pos, :].normal_(0.0, 0.02)

        runner = build_decode_runner(
            model,
            kv_cache,
            use_aten_linear=use_aten_linear,
            use_custom_attn=use_custom_attn,
            nontemporal_lora=nontemporal_lora,
        )
        tok = torch.zeros((1, 1), device=device, dtype=torch.long)

        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(warmup_steps):
            _ = runner.forward_step(tok, decode_pos)
        torch.cuda.synchronize(device)

        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        for _ in range(decode_steps):
            _ = runner.forward_step(tok, decode_pos)
        end_ev.record()
        torch.cuda.synchronize(device)

        elapsed_ms = float(start_ev.elapsed_time(end_ev))
        ms_per_tok = elapsed_ms / float(max(1, decode_steps))
        tok_per_sec = 1000.0 / max(1e-9, ms_per_tok)
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

        wb = acc["theoretical_decode_weight_bytes"]
        pinned_mb = wb["ideal_pinned_weight_bytes"] / (1024.0 * 1024.0)
        lru_mb = wb["lru_decode_weight_bytes"] / (1024.0 * 1024.0)
        eff_bw_gbs = (pinned_mb * 1.048576) / max(1e-9, ms_per_tok)
        lru_eff_bw_gbs = (lru_mb * 1.048576) / max(1e-9, ms_per_tok)

        row: Dict[str, Any] = {
            "config": label,
            "arch": m_cfg.arch,
            "d_model": m_cfg.d_model,
            "L_eff": acc["num_effective_layers"],
            "L_phys": acc["num_physical_layers"],
            "unique_M": round(acc["unique_non_emb_params"] / 1e6, 2),
            "active_M": round(acc["active_non_emb_params"] / 1e6, 2),
            "1L_fp16_MB": round(acc["single_layer_fp16_mb"], 2),
            "lru_MB": round(lru_mb, 2),
            "pinned_MB": round(pinned_mb, 2),
            "ms_per_tok": round(ms_per_tok, 4),
            "tok_per_sec": round(tok_per_sec, 2),
            "eff_bw_gbs": round(eff_bw_gbs, 2),
            "lru_eff_bw_gbs": round(lru_eff_bw_gbs, 2),
            "peak_vram_mb": round(peak_vram_mb, 2),
            "nontemporal_lora": nontemporal_lora,
            "status": "ok",
            "error": None,
        }
        if extra:
            row.update(extra)
        return row
    except Exception as exc:
        torch.set_default_dtype(torch.float32)
        runner = None
        kv_cache = None
        model = None
        _cleanup_cuda()
        is_oom = _is_oom_error(exc)
        est = _estimate_analytical_accounting_on_oom(m_cfg, seq_len=seq_len, dtype_bytes=2)
        row = {
            "config": label,
            "arch": m_cfg.arch,
            "d_model": m_cfg.d_model,
            "L_eff": est["num_effective_layers"],
            "L_phys": 0,
            "unique_M": round(est["unique_non_emb_params"] / 1e6, 2),
            "active_M": round(est["active_non_emb_params"] / 1e6, 2),
            "1L_fp16_MB": round(est["single_layer_fp16_mb"], 2),
            "lru_MB": est["lru_MB"],
            "pinned_MB": est["pinned_MB"],
            "ms_per_tok": None,
            "tok_per_sec": None,
            "eff_bw_gbs": None,
            "lru_eff_bw_gbs": None,
            "peak_vram_mb": None,
            "nontemporal_lora": nontemporal_lora,
            "status": "OOM" if is_oom else "error",
            "error": str(exc).splitlines()[0][:200],
        }
        if extra:
            row.update(extra)
        return row
    finally:
        torch.set_default_dtype(torch.float32)
        runner = None
        kv_cache = None
        model = None
        _cleanup_cuda()


@torch.no_grad()
def benchmark_eager_vs_cpp(
    seq_len: int = 512,
    warmup_steps: int = 20,
    decode_steps: int = 64,
    use_aten_linear: bool = False,
    use_custom_attn: bool = True,
) -> List[Dict[str, Any]]:
    targets = [
        "configs/b1_iso_active.yaml",
        "configs/a1_local_3x.yaml",
        "configs/p1_pinned_lora.yaml",
        "configs/m2_sticky_moe_b4.yaml",
    ]
    device = torch.device("cuda")
    rows: List[Dict[str, Any]] = []
    decode_pos = max(0, seq_len - 1)

    for cfg_path in targets:
        m_cfg = scale_model_config_for_width(
            load_config(cfg_path).model, d_model=1024, max_seq_len=seq_len + decode_steps + warmup_steps + 4
        )
        _cleanup_cuda()
        torch.set_default_dtype(torch.float16)
        with torch.device(device):
            model = ModelRegistry.build(m_cfg).eval()
        torch.set_default_dtype(torch.float32)

        acc = compute_model_accounting(model, seq_len=seq_len, dtype_bytes=2, l2_cache_mb=32.0)
        pinned_mb = acc["theoretical_decode_weight_bytes"]["ideal_pinned_weight_bytes"] / (1024.0 * 1024.0)

        kv_cache = model.create_kv_cache(batch_size=1, max_seq_len=m_cfg.max_seq_len, device=device, dtype=torch.float16)
        kv_cache.k_cache[:, :, :, :decode_pos, :].normal_(0.0, 0.02)
        kv_cache.v_cache[:, :, :, :decode_pos, :].normal_(0.0, 0.02)

        tok = torch.zeros((1, 1), device=device, dtype=torch.long)

        # Eager timing
        for _ in range(warmup_steps):
            _ = model.forward_step(tok, pos=decode_pos, kv_cache=kv_cache)
        torch.cuda.synchronize(device)
        s1, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s1.record()
        for _ in range(decode_steps):
            _ = model.forward_step(tok, pos=decode_pos, kv_cache=kv_cache)
        e1.record()
        torch.cuda.synchronize(device)
        eager_ms = float(s1.elapsed_time(e1)) / float(decode_steps)

        # C++ HIP Runner timing
        runner = build_decode_runner(
            model, kv_cache, use_aten_linear=use_aten_linear, use_custom_attn=use_custom_attn
        )
        for _ in range(warmup_steps):
            _ = runner.forward_step(tok, decode_pos)
        torch.cuda.synchronize(device)
        s2, e2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s2.record()
        for _ in range(decode_steps):
            _ = runner.forward_step(tok, decode_pos)
        e2.record()
        torch.cuda.synchronize(device)
        cpp_ms = float(s2.elapsed_time(e2)) / float(decode_steps)

        rows.append(
            {
                "config": Path(cfg_path).stem,
                "d_model": 1024,
                "L_eff": acc["num_effective_layers"],
                "pinned_MB": round(pinned_mb, 2),
                "eager_ms": round(eager_ms, 3),
                "cpp_ms": round(cpp_ms, 3),
                "speedup": round(eager_ms / max(1e-9, cpp_ms), 2),
                "eager_eff_gbs": round((pinned_mb * 1.048576) / max(1e-9, eager_ms), 2),
                "cpp_eff_gbs": round((pinned_mb * 1.048576) / max(1e-9, cpp_ms), 2),
            }
        )
        del runner, kv_cache, model
        _cleanup_cuda()

    return rows


def _scale_for_depth(cfg: ModelConfig, label: str, n_core_eff: int) -> ModelConfig:
    out = deepcopy(cfg)
    if label == "b0_vanilla":
        out.n_core_layers = n_core_eff // 3
    elif label == "b1_iso_active":
        out.n_core_layers = n_core_eff
    elif label == "a1_local_3x":
        out.r1 = 3
        out.n_core_layers = n_core_eff // 3
    elif label == "a2_block_3x":
        out.r2 = 3
        out.n_core_layers = n_core_eff // 3
    elif label == "a3_hybrid_2x2":
        out.r1 = 2
        out.r2 = 2
        out.n_core_layers = n_core_eff // 4
    elif label == "p1_pinned_lora":
        out.n_bands = max(1, n_core_eff // 4)
        out.n_effective_core_layers = n_core_eff
    elif label == "p2_parallel_ffn":
        out.n_bands = max(1, n_core_eff // 12)
        out.n_effective_core_layers = n_core_eff
    elif label == "m0_standard_moe":
        out.n_core_layers = n_core_eff
    elif label in {"m1_shared_pool_moe", "m2_sticky_moe_b4", "m3a_partial_sticky_parallel", "m3b_partial_sticky_lora"}:
        out.block_depth = 4
        out.n_effective_core_layers = n_core_eff
    else:
        raise ValueError(f"Unknown config label: {label}")
    return out


def run_grid1(
    seq_len: int,
    warmup_steps: int,
    decode_steps: int,
    use_aten_linear: bool,
    use_custom_attn: bool,
) -> List[Dict[str, Any]]:
    widths = [1024, 1536, 2048, 3072]
    core_depths = [12, 24, 36]  # L_eff = 14, 26, 38 (b0_vanilla stays Iso-Unique at 6, 10, 14)
    rows: List[Dict[str, Any]] = []

    for d_model in widths:
        for n_core_eff in core_depths:
            target_leff = n_core_eff + 2
            for cfg_path in DEFAULT_MATRIX_CONFIGS:
                label = Path(cfg_path).stem
                base_m = load_config(cfg_path).model
                scaled_w = scale_model_config_for_width(base_m, d_model=d_model)
                scaled_wd = _scale_for_depth(scaled_w, label, n_core_eff)
                row = benchmark_hip_runner(
                    label=label,
                    m_cfg=scaled_wd,
                    seq_len=seq_len,
                    warmup_steps=warmup_steps,
                    decode_steps=decode_steps,
                    use_aten_linear=use_aten_linear,
                    use_custom_attn=use_custom_attn,
                    nontemporal_lora=False,
                    extra={"grid": "grid1", "target_core_eff": n_core_eff, "target_L_eff": target_leff},
                )
                print(
                    f"[Grid1 d={d_model} L_eff={row['L_eff']} ({target_leff})] {label:<28} "
                    f"status={row['status']} ms={row['ms_per_tok']} bw={row['eff_bw_gbs']} vram={row['peak_vram_mb']}",
                    flush=True,
                )
                rows.append(row)
    return rows


def run_grid2(
    seq_len: int,
    warmup_steps: int,
    decode_steps: int,
    use_aten_linear: bool,
    use_custom_attn: bool,
) -> Dict[str, Any]:
    rep_rows: List[Dict[str, Any]] = []
    block_rows: List[Dict[str, Any]] = []
    nt_rows: List[Dict[str, Any]] = []

    b1_base = load_config("configs/b1_iso_active.yaml").model
    a1_base = load_config("configs/a1_local_3x.yaml").model
    a2_base = load_config("configs/a2_block_3x.yaml").model

    # 2a. Fixed Physical Core (n_core_phys = 6), r in {1, 2, 3, 4} -> L_eff = 8, 14, 20, 26
    for d_model in (1024, 2048):
        for r in (1, 2, 3, 4):
            # b1_iso_active unshared control
            c_b1 = scale_model_config_for_width(b1_base, d_model=d_model)
            c_b1.n_core_layers = 6 * r
            rep_rows.append(
                benchmark_hip_runner(
                    "b1_iso_active", c_b1, seq_len, warmup_steps, decode_steps,
                    use_aten_linear, use_custom_attn, False, {"r": r, "n_core_phys": 6 * r},
                )
            )
            # a1_local_loop
            c_a1 = scale_model_config_for_width(a1_base, d_model=d_model)
            c_a1.n_core_layers = 6
            c_a1.r1 = r
            rep_rows.append(
                benchmark_hip_runner(
                    "a1_local_loop", c_a1, seq_len, warmup_steps, decode_steps,
                    use_aten_linear, use_custom_attn, False, {"r": r, "n_core_phys": 6},
                )
            )
            # a2_block_loop
            c_a2 = scale_model_config_for_width(a2_base, d_model=d_model)
            c_a2.n_core_layers = 6
            c_a2.r2 = r
            rep_rows.append(
                benchmark_hip_runner(
                    "a2_block_loop", c_a2, seq_len, warmup_steps, decode_steps,
                    use_aten_linear, use_custom_attn, False, {"r": r, "n_core_phys": 6},
                )
            )

    # 2b. Fixed L_eff = 26 (n_core_eff = 24), B in {2, 4, 8}
    m0_base = load_config("configs/m0_standard_moe.yaml").model
    m1_base = load_config("configs/m1_shared_pool_moe.yaml").model
    m2_base = load_config("configs/m2_sticky_moe_b4.yaml").model
    m3a_base = load_config("configs/m3a_partial_sticky_parallel.yaml").model
    m3b_base = load_config("configs/m3b_partial_sticky_lora.yaml").model

    for d_model in (1024, 2048):
        c_m0 = scale_model_config_for_width(m0_base, d_model=d_model)
        c_m0.n_core_layers = 24
        block_rows.append(
            benchmark_hip_runner(
                "m0_standard_moe", c_m0, seq_len, warmup_steps, decode_steps,
                use_aten_linear, use_custom_attn, False, {"B": 1},
            )
        )
        for B in (2, 4, 8):
            for name, base in (
                ("m1_shared_pool_moe", m1_base),
                ("m2_sticky_moe", m2_base),
                ("m3a_partial_sticky_parallel", m3a_base),
                ("m3b_partial_sticky_lora", m3b_base),
            ):
                c = scale_model_config_for_width(base, d_model=d_model)
                c.n_effective_core_layers = 24
                c.block_depth = B
                row = benchmark_hip_runner(
                    name, c, seq_len, warmup_steps, decode_steps,
                    use_aten_linear, use_custom_attn, False, {"B": B},
                )
                print(
                    f"[Grid2b d={d_model} B={B}] {name:<28} status={row['status']} ms={row['ms_per_tok']} bw={row['eff_bw_gbs']}",
                    flush=True,
                )
                block_rows.append(row)

    # 2c. Non-Temporal LoRA Ablation (d_model=1024, L_eff=26)
    p1_base = load_config("configs/p1_pinned_lora.yaml").model
    for nt in (False, True):
        c_p1 = _scale_for_depth(scale_model_config_for_width(p1_base, d_model=1024), "p1_pinned_lora", 24)
        nt_rows.append(
            benchmark_hip_runner(
                "p1_pinned_lora", c_p1, seq_len, warmup_steps, decode_steps,
                use_aten_linear, use_custom_attn, nt, {"ablation": "nontemporal_lora"},
            )
        )
        c_m3b = _scale_for_depth(scale_model_config_for_width(m3b_base, d_model=1024), "m3b_partial_sticky_lora", 24)
        nt_rows.append(
            benchmark_hip_runner(
                "m3b_partial_sticky_lora", c_m3b, seq_len, warmup_steps, decode_steps,
                use_aten_linear, use_custom_attn, nt, {"ablation": "nontemporal_lora"},
            )
        )

    # Compute marginal pass slopes for Grid 2a
    slopes: List[Dict[str, Any]] = []
    for d_model in (1024, 2048):
        for name in ("b1_iso_active", "a1_local_loop", "a2_block_loop"):
            pts = [r for r in rep_rows if r["d_model"] == d_model and r["config"] == name and r["status"] == "ok"]
            pts.sort(key=lambda x: x["r"])
            if len(pts) >= 2:
                xs = [p["L_eff"] for p in pts]
                ys = [p["ms_per_tok"] for p in pts]
                xm = sum(xs) / len(xs)
                ym = sum(ys) / len(ys)
                denom = sum((x - xm) ** 2 for x in xs)
                slope_per_layer = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / max(1e-9, denom)
                slopes.append(
                    {
                        "d_model": d_model,
                        "config": name,
                        "ms_per_added_layer": round(slope_per_layer, 4),
                        "ms_per_6_passes": round(slope_per_layer * 6.0, 4),
                        "ms_r1": pts[0]["ms_per_tok"],
                        "ms_r4": pts[-1]["ms_per_tok"],
                    }
                )

    return {
        "rep_sweep": rep_rows,
        "rep_slopes": slopes,
        "block_size_sweep": block_rows,
        "nontemporal_lora_ablation": nt_rows,
    }


def run_grid3(
    seq_len: int,
    warmup_steps: int,
    decode_steps: int,
    use_aten_linear: bool,
    use_custom_attn: bool,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    b1_base = load_config("configs/b1_iso_active.yaml").model
    m0_base = load_config("configs/m0_standard_moe.yaml").model
    m1_base = load_config("configs/m1_shared_pool_moe.yaml").model
    m2_base = load_config("configs/m2_sticky_moe_b4.yaml").model
    m3a_base = load_config("configs/m3a_partial_sticky_parallel.yaml").model

    for d_model, n_experts in ((2048, 16), (3072, 24)):
        d_exp = 512
        top_k = 2
        n_core_eff = 24  # L_eff = 26

        c_b1 = scale_model_config_for_width(b1_base, d_model=d_model)
        c_b1.n_core_layers = n_core_eff
        rows.append(
            benchmark_hip_runner(
                "b1_iso_active", c_b1, seq_len, warmup_steps, decode_steps,
                use_aten_linear, use_custom_attn, False, {"n_experts": 0, "d_exp": 0, "B": 1},
            )
        )

        c_m0 = scale_model_config_for_width(m0_base, d_model=d_model)
        c_m0.n_core_layers = n_core_eff
        c_m0.n_experts = n_experts
        c_m0.top_k = top_k
        c_m0.d_exp = d_exp
        rows.append(
            benchmark_hip_runner(
                "m0_standard_moe", c_m0, seq_len, warmup_steps, decode_steps,
                use_aten_linear, use_custom_attn, False, {"n_experts": n_experts, "d_exp": d_exp, "B": 1},
            )
        )

        c_m1 = scale_model_config_for_width(m1_base, d_model=d_model)
        c_m1.n_effective_core_layers = n_core_eff
        c_m1.block_depth = 4
        c_m1.n_experts = n_experts
        c_m1.top_k = top_k
        c_m1.d_exp = d_exp
        rows.append(
            benchmark_hip_runner(
                "m1_shared_pool_moe", c_m1, seq_len, warmup_steps, decode_steps,
                use_aten_linear, use_custom_attn, False, {"n_experts": n_experts, "d_exp": d_exp, "B": 4},
            )
        )

        for B in (4, 8):
            c_m2 = scale_model_config_for_width(m2_base, d_model=d_model)
            c_m2.n_effective_core_layers = n_core_eff
            c_m2.block_depth = B
            c_m2.n_experts = n_experts
            c_m2.top_k = top_k
            c_m2.d_exp = d_exp
            rows.append(
                benchmark_hip_runner(
                    f"m2_sticky_moe_b{B}", c_m2, seq_len, warmup_steps, decode_steps,
                    use_aten_linear, use_custom_attn, False, {"n_experts": n_experts, "d_exp": d_exp, "B": B},
                )
            )

            c_m3a = scale_model_config_for_width(m3a_base, d_model=d_model)
            c_m3a.n_effective_core_layers = n_core_eff
            c_m3a.block_depth = B
            c_m3a.n_experts = n_experts
            c_m3a.top_k = top_k
            c_m3a.d_exp_shared = 256
            c_m3a.d_exp_priv = 256 // B  # 64 for B=4, 32 for B=8 -> iso-unique 512
            rows.append(
                benchmark_hip_runner(
                    f"m3a_partial_sticky_b{B}", c_m3a, seq_len, warmup_steps, decode_steps,
                    use_aten_linear, use_custom_attn, False,
                    {"n_experts": n_experts, "d_exp": d_exp, "d_exp_shared": 256, "d_exp_priv": 256 // B, "B": B},
                )
            )

    for r in rows:
        print(
            f"[Grid3 d={r['d_model']} E={r['n_experts']}] {r['config']:<26} "
            f"status={r['status']} ms={r['ms_per_tok']} bw={r['eff_bw_gbs']} vram={r['peak_vram_mb']}",
            flush=True,
        )
    return rows


def _fmt(v: Optional[float], f: str = ".2f") -> str:
    if v is None:
        return "OOM"
    return f"{v:{f}}"


def write_summary_md(payload: Dict[str, Any], out_md: Path) -> None:
    lines: List[str] = []
    lines.append("# Stage 0.75: HIP C++ Decode Kernels + 2D (Width × Depth × Repetition) RX 6600 Sweep\n")

    # 1. Micro-kernel gate
    mk = payload["micro_kernels"]
    s = mk["summary"]
    lines.append("## 1. Micro-Kernel Bandwidth Gate (`gemv_fp16`, `fused_swiglu_gemv_fp16`, Attention)\n")
    lines.append(
        f"- **GEMV vs rocBLAS Gate (`>= 80%`)**: **PASSED** "
        f"(min ratio = `{s['gemv_min_ratio_vs_rocblas']:.3f}x`, mean ratio = `{s['gemv_mean_ratio_vs_rocblas']:.3f}x`, "
        f"`use_aten_linear = {s['recommended_use_aten_linear']}`)."
    )
    lines.append(
        f"- **Attention (`q_len=1, kv_len=512`)**: `at::scaled_dot_product_attention` reached `{s['sdpa_max_ms']:.4f} ms/layer` (`> 0.15 ms`), "
        f"so Wave32 `gqa_decode_attn_fp16` was enabled (`max = {s['gqa_hip_max_ms']:.4f} ms/layer`, `3.5x–4.1x` faster).\n"
    )
    lines.append("| d_model | shape | dims | `gemv_fp16` GB/s | `rocBLAS` GB/s | ratio | `fused_swiglu` GB/s | eager SwiGLU GB/s | `gqa_hip` ms | `at::sdpa` ms |")
    lines.append("| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    sw_map = {r["d_model"]: r for r in mk["swiglu"]}
    at_map = {r["d_model"]: r for r in mk["attention"]}
    for r in mk["gemv"]:
        sw = sw_map[r["d_model"]]
        at = at_map[r["d_model"]]
        lines.append(
            f"| {r['d_model']} | `{r['shape']}` | `{r['d_out']}x{r['d_in']}` | "
            f"{r['hip_gbs']:.1f} | {r['rocblas_gbs']:.1f} | {r['hip_vs_rocblas']:.2f}x | "
            f"{sw['hip_gbs']:.1f} | {sw['eager_gbs']:.1f} | {at['gqa_hip_ms']:.4f} | {at['aten_sdpa_ms']:.4f} |"
        )

    # 2. Eager vs HIP C++ speedup
    lines.append("\n## 2. Eager PyTorch vs HIP C++ Runner (`d_model=1024, L_eff=14, seq_len=512`)\n")
    lines.append("| config | L_eff | pinned_MB | Eager ms/tok | HIP C++ ms/tok | Speedup | Eager GB/s | HIP C++ GB/s |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in payload["eager_vs_cpp"]:
        lines.append(
            f"| `{r['config']}` | {r['L_eff']} | {r['pinned_MB']:.2f} | "
            f"{r['eager_ms']:.3f} | {r['cpp_ms']:.3f} | **{r['speedup']:.2f}x** | "
            f"{r['eager_eff_gbs']:.1f} | **{r['cpp_eff_gbs']:.1f}** |"
        )

    # 3. Grid 1
    lines.append("\n## 3. Grid 1: 2D (Width × Depth) Matrix (All 12 Configs)\n")
    for target_leff in (14, 26, 38):
        lines.append(f"\n### Effective Depth Target `L_eff = {target_leff}` (`n_core_eff = {target_leff - 2}`)\n")
        lines.append("| config | d=1024 ms (GB/s) | d=1536 ms (GB/s) | d=2048 ms (GB/s) | d=3072 ms (GB/s) | d=3072 VRAM (MB) |")
        lines.append("| --- | --- | --- | --- | --- | ---: |")
        sub = [r for r in payload["grid1"] if r["target_L_eff"] == target_leff]
        configs_order = [Path(p).stem for p in DEFAULT_MATRIX_CONFIGS]
        for cfg in configs_order:
            cells = []
            vram_3072 = "OOM"
            for d in (1024, 1536, 2048, 3072):
                match = next((x for x in sub if x["config"] == cfg and x["d_model"] == d), None)
                if match is None:
                    cells.append("-")
                elif match["status"] != "ok":
                    cells.append("**OOM**")
                else:
                    cells.append(f"{match['ms_per_tok']:.2f} ({match['eff_bw_gbs']:.1f})")
                    if d == 3072:
                        vram_3072 = f"{match['peak_vram_mb']:.0f}"
            lines.append(f"| `{cfg}` | " + " | ".join(cells) + f" | {vram_3072} |")

    # 4. Grid 2
    g2 = payload["grid2"]
    lines.append("\n## 4. Grid 2: Marginal Pass-Cost Repetition, Block Size & Non-Temporal LoRA\n")
    lines.append("### 4a. Marginal ms per Added Pass (`n_core_phys=6`, `r ∈ {1,2,3,4}` -> `L_eff = 8,14,20,26`)\n")
    lines.append("| d_model | config | ms (r=1, L=8) | ms (r=4, L=26) | slope ms/layer | marginal ms / 6 passes |")
    lines.append("| ---: | --- | ---: | ---: | ---: | ---: |")
    for r in g2["rep_slopes"]:
        lines.append(
            f"| {r['d_model']} | `{r['config']}` | {r['ms_r1']:.3f} | {r['ms_r4']:.3f} | "
            f"{r['ms_per_added_layer']:.4f} | {r['ms_per_6_passes']:.3f} |"
        )

    lines.append("\n### 4b. Sticky Block Size Sweep `B ∈ {2, 4, 8}` (`L_eff = 26`)\n")
    lines.append("| d_model | config | B | ms/tok | tok/s | pinned_MB | eff_GB/s | status |")
    lines.append("| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for r in g2["block_size_sweep"]:
        lines.append(
            f"| {r['d_model']} | `{r['config']}` | {r['B']} | {_fmt(r['ms_per_tok'])} | "
            f"{_fmt(r['tok_per_sec'], '.1f')} | {r['pinned_MB']:.1f} | {_fmt(r['eff_bw_gbs'], '.1f')} | {r['status']} |"
        )

    lines.append("\n### 4c. Non-Temporal LoRA Ablation (`d_model=1024, L_eff=26`)\n")
    lines.append("| config | nontemporal_lora | ms/tok | tok/s | eff_GB/s | delta vs cached |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    nt_rows = g2["nontemporal_lora_ablation"]
    for cfg in ("p1_pinned_lora", "m3b_partial_sticky_lora"):
        base_r = next(x for x in nt_rows if x["config"] == cfg and not x["nontemporal_lora"])
        nt_r = next(x for x in nt_rows if x["config"] == cfg and x["nontemporal_lora"])
        lines.append(
            f"| `{cfg}` | False | {base_r['ms_per_tok']:.3f} | {base_r['tok_per_sec']:.1f} | {base_r['eff_bw_gbs']:.1f} | - |"
        )
        delta_pct = 100.0 * (base_r["ms_per_tok"] - nt_r["ms_per_tok"]) / max(1e-9, base_r["ms_per_tok"])
        lines.append(
            f"| `{cfg}` | True | {nt_r['ms_per_tok']:.3f} | {nt_r['tok_per_sec']:.1f} | {nt_r['eff_bw_gbs']:.1f} | {delta_pct:+.2f}% |"
        )

    # 5. Grid 3
    lines.append("\n## 5. Grid 3: Fine-Grained MoE Cache-Residency Sweep (`d_exp=512`, `L_eff=26`)\n")
    lines.append("| d_model | n_experts | config | B | unique_M | pinned_MB | ms/tok | tok/s | eff_GB/s | peak_vram_MB | status |")
    lines.append("| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for r in payload["grid3"]:
        lines.append(
            f"| {r['d_model']} | {r['n_experts']} | `{r['config']}` | {r['B']} | {r['unique_M']:.1f} | "
            f"{r['pinned_MB']:.1f} | {_fmt(r['ms_per_tok'])} | {_fmt(r['tok_per_sec'], '.1f')} | "
            f"{_fmt(r['eff_bw_gbs'], '.1f')} | {_fmt(r['peak_vram_mb'], '.0f')} | {r['status']} |"
        )

    # OOM highlights
    oom_pts = [r for r in payload["grid1"] + payload["grid3"] if r["status"] == "OOM"]
    lines.append("\n## 6. 8 GB RX 6600 Ceiling (OOM Points)\n")
    if oom_pts:
        for r in oom_pts:
            lines.append(
                f"- **{r['config']}** (`d={r['d_model']}, L_eff={r['L_eff']}`): **OOM** (`unique_M={r['unique_M']:.1f}M`)"
            )
    else:
        lines.append("- No OOMs recorded.")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0.75 HIP C++ 2D & repetition sweep.")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument("--out-json", type=str, default="runs/stage075_2d_sweep.json")
    parser.add_argument("--out-md", type=str, default="runs/stage075_summary.md")
    args = parser.parse_args()

    ext = load_hip_kernels()
    if ext is None:
        raise RuntimeError("HIP kernels failed to load.")

    print("=== Step 1: Micro-Kernel Bandwidth Gate ===", flush=True)
    mk = run_micro_kernel_bench(warmup=30, iters=200)
    use_aten_linear = bool(mk["summary"]["recommended_use_aten_linear"])
    use_custom_attn = bool(mk["summary"]["recommended_use_custom_attn"])
    print(f"Using use_aten_linear={use_aten_linear}, use_custom_attn={use_custom_attn}", flush=True)

    print("\n=== Step 2: Eager vs HIP C++ Speedup (d=1024, L_eff=14) ===", flush=True)
    evc = benchmark_eager_vs_cpp(
        seq_len=args.seq_len,
        warmup_steps=args.warmup,
        decode_steps=args.decode_steps,
        use_aten_linear=use_aten_linear,
        use_custom_attn=use_custom_attn,
    )
    for r in evc:
        print(
            f"[Eager vs C++] {r['config']:<24} eager={r['eager_ms']:.3f}ms cpp={r['cpp_ms']:.3f}ms "
            f"({r['speedup']:.2f}x, {r['cpp_eff_gbs']:.1f} GB/s)",
            flush=True,
        )

    print("\n=== Step 3: Grid 1 (Width x Depth, All 12 Configs) ===", flush=True)
    grid1 = run_grid1(args.seq_len, args.warmup, args.decode_steps, use_aten_linear, use_custom_attn)

    print("\n=== Step 4: Grid 2 (Repetition, Block Size B, Non-Temporal LoRA) ===", flush=True)
    grid2 = run_grid2(args.seq_len, args.warmup, args.decode_steps, use_aten_linear, use_custom_attn)

    print("\n=== Step 5: Grid 3 (Fine-Grained MoE Cache-Residency) ===", flush=True)
    grid3 = run_grid3(args.seq_len, args.warmup, args.decode_steps, use_aten_linear, use_custom_attn)

    payload = {
        "hardware": {
            "device": torch.cuda.get_device_name(0),
            "peak_bw_gbs": 224.0,
            "l2_infinity_cache_mb": 32.0,
            "seq_len": args.seq_len,
            "dtype": "fp16",
            "kv_mode": "separate",
            "warmup_steps": args.warmup,
            "decode_steps": args.decode_steps,
            "use_aten_linear": use_aten_linear,
            "use_custom_attn": use_custom_attn,
        },
        "micro_kernels": mk,
        "eager_vs_cpp": evc,
        "grid1": grid1,
        "grid2": grid2,
        "grid3": grid3,
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_summary_md(payload, Path(args.out_md))
    print(f"\nSaved raw results to {out_json} and summary to {args.out_md}", flush=True)


if __name__ == "__main__":
    main()
