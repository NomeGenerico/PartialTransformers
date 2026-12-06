from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch

import src.models  # noqa: F401
from src.core.accounting import compute_model_accounting
from src.core.base_model import ModelRegistry
from src.core.config import ModelConfig, load_config


def _round_128(val: float) -> int:
    return max(128, int(round(val / 128.0)) * 128)


def _scale_width(val: Optional[int], scale: float) -> Optional[int]:
    if val is None:
        return None
    return max(16, int(round((val * scale) / 16.0)) * 16)


def scale_model_config_for_width(
    m_cfg: ModelConfig,
    d_model: int,
    max_seq_len: Optional[int] = None,
    kv_mode: Optional[str] = None,
) -> ModelConfig:
    """Proportionally scale ModelConfig to target d_model while preserving head_dim=64 and 4:1 GQA."""
    from copy import deepcopy

    scaled = deepcopy(m_cfg)
    orig_d_model = scaled.d_model
    scaled.d_model = d_model
    scaled.n_heads = max(1, d_model // 64)
    scaled.n_kv_heads = max(1, scaled.n_heads // 4)
    scaled.d_ff = _round_128(2.75 * d_model)
    if d_model != orig_d_model:
        scale = float(d_model) / float(orig_d_model)
        scaled.d_ff_shared = _scale_width(scaled.d_ff_shared, scale)
        scaled.d_ff_priv = _scale_width(scaled.d_ff_priv, scale)
        scaled_exp = _scale_width(scaled.d_exp, scale)
        if scaled_exp is not None:
            scaled.d_exp = scaled_exp
        scaled.d_exp_shared = _scale_width(scaled.d_exp_shared, scale)
        scaled.d_exp_priv = _scale_width(scaled.d_exp_priv, scale)
        scaled.lora_rank = max(2, int(round(scaled.lora_rank * scale)))
        scaled.expert_lora_rank = max(2, int(round(scaled.expert_lora_rank * scale)))
    if max_seq_len is not None:
        scaled.max_seq_len = max(scaled.max_seq_len, max_seq_len)
    if kv_mode is not None:
        scaled.kv_mode = kv_mode
    return scaled


def _dtype_from_str(dtype_str: str, device: torch.device) -> torch.dtype:
    if device.type == "cpu" and dtype_str == "fp16":
        return torch.float32
    if dtype_str == "fp16":
        return torch.float16
    if dtype_str == "bf16":
        return torch.bfloat16
    if dtype_str == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_str}")


@torch.no_grad()
def run_decode_benchmark(
    arch: Optional[str] = "b0_vanilla",
    d_model: int = 512,
    seq_len: int = 512,
    decode_steps: int = 64,
    warmup_steps: int = 20,
    dtype_str: str = "fp16",
    kv_mode: str = "separate",
    config_path: Optional[str] = None,
    device: Optional[torch.device] = None,
    prefill_mode: str = "synthetic_fast",
    use_cudagraph: bool = False,
) -> Dict[str, Any]:
    """Run Stage 0 batch-1 decode micro-benchmark on any registered model."""
    if prefill_mode not in {"synthetic_fast", "step"}:
        raise ValueError(f"Unsupported prefill_mode: {prefill_mode}")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if config_path is not None:
        exp_cfg = load_config(config_path)
        m_cfg = exp_cfg.model
        if arch is not None:
            m_cfg.arch = arch
        else:
            arch = m_cfg.arch
        m_cfg = scale_model_config_for_width(
            m_cfg,
            d_model=d_model,
            max_seq_len=seq_len + decode_steps + warmup_steps + 4,
            kv_mode=kv_mode,
        )
    else:
        n_heads = max(1, d_model // 64)
        n_kv_heads = max(1, n_heads // 4)
        m_cfg = ModelConfig(
            arch=arch,
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            d_ff=_round_128(2.75 * d_model),
            max_seq_len=seq_len + decode_steps + warmup_steps + 4,
            kv_mode=kv_mode,
        )

    dtype = _dtype_from_str(dtype_str, device)
    dtype_bytes = 2 if dtype in (torch.float16, torch.bfloat16) else 4

    model = ModelRegistry.build(m_cfg).to(device=device, dtype=dtype)
    model.eval()

    accounting = compute_model_accounting(model, seq_len=seq_len, dtype_bytes=dtype_bytes)
    kv_cache = model.create_kv_cache(
        batch_size=1,
        max_seq_len=m_cfg.max_seq_len,
        device=device,
        dtype=dtype,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    decode_pos = max(0, seq_len - 1)
    if prefill_mode == "synthetic_fast":
        if decode_pos > 0:
            kv_cache.k_cache[:, :, :, :decode_pos, :].normal_(0.0, 0.02)
            kv_cache.v_cache[:, :, :, :decode_pos, :].normal_(0.0, 0.02)
    else:
        prompt_tokens = torch.randint(0, m_cfg.vocab_size, (1, max(1, decode_pos)), device=device, dtype=torch.long)
        for pos in range(decode_pos):
            _ = model.forward_step(prompt_tokens[:, pos : pos + 1], pos=pos, kv_cache=kv_cache)

    static_token = torch.zeros((1, 1), device=device, dtype=torch.long)
    graphed = False
    graph_error: Optional[str] = None

    if use_cudagraph and device.type == "cuda":
        for _ in range(warmup_steps):
            _ = model.forward_step(static_token, pos=decode_pos, kv_cache=kv_cache)
        torch.cuda.synchronize(device)

        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _static_logits = model.forward_step(static_token, pos=decode_pos, kv_cache=kv_cache)
            torch.cuda.synchronize(device)
            for _ in range(5):
                g.replay()
            torch.cuda.synchronize(device)
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            for _ in range(decode_steps):
                g.replay()
            end_ev.record()
            torch.cuda.synchronize(device)
            elapsed_ms = float(start_ev.elapsed_time(end_ev))
            peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            graphed = True
        except Exception as exc:
            graphed = False
            graph_error = str(exc)

    if not graphed:
        for _ in range(warmup_steps):
            _ = model.forward_step(static_token, pos=decode_pos, kv_cache=kv_cache)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            for _ in range(decode_steps):
                _ = model.forward_step(static_token, pos=decode_pos, kv_cache=kv_cache)
            end_ev.record()
            torch.cuda.synchronize(device)
            elapsed_ms = float(start_ev.elapsed_time(end_ev))
            peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        else:
            t0 = time.perf_counter()
            for _ in range(decode_steps):
                _ = model.forward_step(static_token, pos=decode_pos, kv_cache=kv_cache)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            peak_vram_mb = 0.0

    ms_per_tok = elapsed_ms / float(max(1, decode_steps))
    tok_per_sec = 1000.0 / max(1e-9, ms_per_tok)

    wb = accounting["theoretical_decode_weight_bytes"]
    weight_bytes = wb["ideal_pinned_weight_bytes"]
    lru_bytes = wb["lru_decode_weight_bytes"]
    ideal_pinned_mb = weight_bytes / (1024.0 * 1024.0)
    lru_mb = lru_bytes / (1024.0 * 1024.0)
    eff_bw_gbs = (ideal_pinned_mb * 1.048576) / max(1e-9, ms_per_tok)
    lru_eff_bw_gbs = (lru_mb * 1.048576) / max(1e-9, ms_per_tok)

    kv_bytes = kv_cache.bytes_read_per_token(seq_len)
    total_bytes_per_tok = weight_bytes + kv_bytes
    implied_bw_gb_s = (total_bytes_per_tok * tok_per_sec) / 1e9

    dtype_name_map = {
        torch.float32: "fp32",
        torch.float16: "fp16",
        torch.bfloat16: "bf16",
    }
    resolved_dtype_str = dtype_name_map.get(dtype, str(dtype).replace("torch.", ""))

    return {
        "arch": arch,
        "device": str(device),
        "dtype": resolved_dtype_str,
        "requested_dtype": dtype_str,
        "kv_mode": kv_mode,
        "prefill_mode": prefill_mode,
        "graphed": graphed,
        "graph_error": graph_error,
        "d_model": d_model,
        "seq_len": seq_len,
        "decode_steps": decode_steps,
        "ms_per_tok": round(ms_per_tok, 4),
        "tok_per_sec": round(tok_per_sec, 2),
        "eff_bw_gbs": round(eff_bw_gbs, 2),
        "lru_eff_bw_gbs": round(lru_eff_bw_gbs, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "single_layer_fp16_mb": accounting["single_layer_fp16_mb"],
        "fits_32mb_l2": accounting["fits_l2_single_layer"],
        "weight_bytes_per_tok_ideal_l2": weight_bytes,
        "kv_bytes_per_tok": kv_bytes,
        "implied_effective_bw_gb_s": round(implied_bw_gb_s, 3),
    }


def _print_table(report: Dict[str, Any]) -> None:
    headers = [
        "arch", "d_model", "seq_len", "kv_mode", "dtype",
        "ms/tok", "tok/s", "peak_vram_mb", "1L_fp16_mb", "fits_32MB", "bw_GB/s",
    ]
    vals = [
        str(report["arch"]),
        str(report["d_model"]),
        str(report["seq_len"]),
        str(report["kv_mode"]),
        str(report["dtype"]),
        f"{report['ms_per_tok']:.2f}",
        f"{report['tok_per_sec']:.1f}",
        f"{report['peak_vram_mb']:.1f}",
        f"{report['single_layer_fp16_mb']:.2f}",
        str(report["fits_32mb_l2"]),
        f"{report['implied_effective_bw_gb_s']:.2f}",
    ]
    widths = [max(len(h), len(v)) + 2 for h, v in zip(headers, vals)]
    print("".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("-" * sum(widths))
    print("".join(v.ljust(w) for v, w in zip(vals, widths)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0 batch-1 decode micro-benchmark.")
    parser.add_argument("--arch", type=str, default="b0_vanilla")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--kv-mode", type=str, default="separate", choices=["separate", "shared_melt"])
    parser.add_argument("--prefill-mode", type=str, default="synthetic_fast", choices=["synthetic_fast", "step"])
    parser.add_argument("--cudagraph", action="store_true")
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    report = run_decode_benchmark(
        arch=args.arch,
        d_model=args.d_model,
        seq_len=args.seq_len,
        decode_steps=args.decode_steps,
        warmup_steps=args.warmup_steps,
        dtype_str=args.dtype,
        kv_mode=args.kv_mode,
        config_path=args.config,
        prefill_mode=args.prefill_mode,
        use_cudagraph=args.cudagraph,
    )
    _print_table(report)
    print()
    print(json.dumps(report, indent=2))
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
