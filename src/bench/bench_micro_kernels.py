from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn.functional as F

from src.kernels import load_hip_kernels

RX6600_PEAK_BW_GBS = 224.0


def _round_128(val: float) -> int:
    return max(128, int(round(val / 128.0)) * 128)


def _time_gpu_op(fn: Callable[[], Any], warmup: int = 25, iters: int = 200) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)) / float(iters)


@torch.no_grad()
def run_micro_kernel_bench(warmup: int = 30, iters: int = 200) -> Dict[str, Any]:
    ext = load_hip_kernels()
    if ext is None:
        raise RuntimeError("HIP kernels failed to load.")

    device = torch.device("cuda")
    dtype = torch.float16
    dims = [1024, 2048, 3072]

    gemv_rows: List[Dict[str, Any]] = []
    swiglu_rows: List[Dict[str, Any]] = []
    attn_rows: List[Dict[str, Any]] = []

    for d_model in dims:
        d_ff = _round_128(2.75 * d_model)
        shapes = [
            ("q_o_proj", d_model, d_model),
            ("kv_proj", d_model // 4, d_model),
            ("ffn_up", d_ff, d_model),
            ("ffn_down", d_model, d_ff),
        ]
        for label, d_out, d_in in shapes:
            x = torch.randn((1, 1, d_in), device=device, dtype=dtype)
            w = torch.randn((d_out, d_in), device=device, dtype=dtype)
            bytes_moved = (d_out * d_in + d_in + d_out) * 2

            ms_hip = _time_gpu_op(lambda: ext.gemv_fp16(x, w), warmup=warmup, iters=iters)
            ms_blas = _time_gpu_op(lambda: F.linear(x, w), warmup=warmup, iters=iters)

            gb_s_hip = bytes_moved / (ms_hip * 1e6)
            gb_s_blas = bytes_moved / (ms_blas * 1e6)
            ratio = gb_s_hip / max(1e-9, gb_s_blas)
            gemv_rows.append(
                {
                    "d_model": d_model,
                    "shape": label,
                    "d_out": d_out,
                    "d_in": d_in,
                    "hip_ms": round(ms_hip, 5),
                    "rocblas_ms": round(ms_blas, 5),
                    "hip_gbs": round(gb_s_hip, 2),
                    "rocblas_gbs": round(gb_s_blas, 2),
                    "hip_vs_rocblas": round(ratio, 3),
                    "hip_pct_peak": round(100.0 * gb_s_hip / RX6600_PEAK_BW_GBS, 1),
                    "rocblas_pct_peak": round(100.0 * gb_s_blas / RX6600_PEAK_BW_GBS, 1),
                }
            )

        # Fused SwiGLU vs Eager SwiGLU
        x = torch.randn((1, 1, d_model), device=device, dtype=dtype)
        w_gate = torch.randn((d_ff, d_model), device=device, dtype=dtype)
        w_up = torch.randn((d_ff, d_model), device=device, dtype=dtype)
        swiglu_bytes = (2 * d_ff * d_model + d_model + d_ff) * 2
        ms_swiglu_hip = _time_gpu_op(
            lambda: ext.fused_swiglu_gemv_fp16(x, w_gate, w_up), warmup=warmup, iters=iters
        )
        ms_swiglu_eager = _time_gpu_op(
            lambda: F.silu(F.linear(x, w_gate)) * F.linear(x, w_up), warmup=warmup, iters=iters
        )
        gbs_swiglu_hip = swiglu_bytes / (ms_swiglu_hip * 1e6)
        gbs_swiglu_eager = swiglu_bytes / (ms_swiglu_eager * 1e6)
        swiglu_rows.append(
            {
                "d_model": d_model,
                "d_ff": d_ff,
                "hip_ms": round(ms_swiglu_hip, 5),
                "eager_ms": round(ms_swiglu_eager, 5),
                "hip_gbs": round(gbs_swiglu_hip, 2),
                "eager_gbs": round(gbs_swiglu_eager, 2),
                "speedup": round(ms_swiglu_eager / max(1e-9, ms_swiglu_hip), 3),
                "hip_pct_peak": round(100.0 * gbs_swiglu_hip / RX6600_PEAK_BW_GBS, 1),
            }
        )

        # Attention micro-bench: q_len=1, kv_len=512
        n_heads = d_model // 64
        n_kv_heads = max(1, n_heads // 4)
        head_dim = 64
        kv_len = 512
        q_2d = torch.randn((n_heads, head_dim), device=device, dtype=dtype)
        q_4d = q_2d.view(1, n_heads, 1, head_dim)
        k_cache = torch.randn((1, 1, n_kv_heads, kv_len, head_dim), device=device, dtype=dtype)
        v_cache = torch.randn((1, 1, n_kv_heads, kv_len, head_dim), device=device, dtype=dtype)

        ms_sdpa = _time_gpu_op(
            lambda: ext.aten_sdpa_gqa_bench(q_4d, k_cache, v_cache, 0, kv_len), warmup=warmup, iters=iters
        )
        ms_gqa_hip = _time_gpu_op(
            lambda: ext.gqa_decode_attn_fp16(q_2d, k_cache, v_cache, 0, kv_len), warmup=warmup, iters=iters
        )
        attn_rows.append(
            {
                "d_model": d_model,
                "n_heads": n_heads,
                "n_kv_heads": n_kv_heads,
                "kv_len": kv_len,
                "aten_sdpa_ms": round(ms_sdpa, 5),
                "gqa_hip_ms": round(ms_gqa_hip, 5),
                "speedup": round(ms_sdpa / max(1e-9, ms_gqa_hip), 2),
                "sdpa_exceeds_015ms": ms_sdpa > 0.15,
            }
        )

    min_ratio = min(r["hip_vs_rocblas"] for r in gemv_rows)
    mean_ratio = sum(r["hip_vs_rocblas"] for r in gemv_rows) / len(gemv_rows)
    gemv_gate_passed = min_ratio >= 0.80
    use_aten_linear = not gemv_gate_passed
    use_custom_attn = any(r["sdpa_exceeds_015ms"] or r["gqa_hip_ms"] < r["aten_sdpa_ms"] for r in attn_rows)

    return {
        "peak_bw_gbs": RX6600_PEAK_BW_GBS,
        "gemv": gemv_rows,
        "swiglu": swiglu_rows,
        "attention": attn_rows,
        "summary": {
            "gemv_min_ratio_vs_rocblas": round(min_ratio, 3),
            "gemv_mean_ratio_vs_rocblas": round(mean_ratio, 3),
            "gemv_gate_80pct_passed": gemv_gate_passed,
            "recommended_use_aten_linear": use_aten_linear,
            "sdpa_max_ms": round(max(r["aten_sdpa_ms"] for r in attn_rows), 5),
            "gqa_hip_max_ms": round(max(r["gqa_hip_ms"] for r in attn_rows), 5),
            "recommended_use_custom_attn": use_custom_attn,
        },
    }


def _print_report(rep: Dict[str, Any]) -> None:
    print("=== 1. GEMV (M=1 FP16): gemv_fp16 vs rocBLAS (F.linear) ===")
    print(f"{'d_model':>7} {'shape':<10} {'dims':<12} {'hip_ms':>8} {'blas_ms':>8} {'hip_GB/s':>9} {'blas_GB/s':>10} {'ratio':>7}")
    for r in rep["gemv"]:
        dims = f"{r['d_out']}x{r['d_in']}"
        print(
            f"{r['d_model']:>7} {r['shape']:<10} {dims:<12} "
            f"{r['hip_ms']:>8.4f} {r['rocblas_ms']:>8.4f} "
            f"{r['hip_gbs']:>9.1f} {r['rocblas_gbs']:>10.1f} {r['hip_vs_rocblas']:>7.3f}"
        )

    print("\n=== 2. Fused SwiGLU GEMV vs Eager PyTorch ===")
    print(f"{'d_model':>7} {'d_ff':>6} {'hip_ms':>8} {'eager_ms':>9} {'hip_GB/s':>9} {'eager_GB/s':>11} {'speedup':>8}")
    for r in rep["swiglu"]:
        print(
            f"{r['d_model']:>7} {r['d_ff']:>6} {r['hip_ms']:>8.4f} {r['eager_ms']:>9.4f} "
            f"{r['hip_gbs']:>9.1f} {r['eager_gbs']:>11.1f} {r['speedup']:>8.2f}x"
        )

    print("\n=== 3. Attention (q_len=1, kv_len=512): at::sdpa vs gqa_decode_attn_fp16 ===")
    print(f"{'d_model':>7} {'heads':<8} {'sdpa_ms':>9} {'hip_ms':>9} {'speedup':>8} {'sdpa>0.15ms':>12}")
    for r in rep["attention"]:
        heads = f"{r['n_heads']}/{r['n_kv_heads']}"
        print(
            f"{r['d_model']:>7} {heads:<8} {r['aten_sdpa_ms']:>9.4f} {r['gqa_hip_ms']:>9.4f} "
            f"{r['speedup']:>8.2f}x {str(r['sdpa_exceeds_015ms']):>12}"
        )

    print("\nSummary:", json.dumps(rep["summary"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0.75 micro-kernel bandwidth gate.")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    rep = run_micro_kernel_bench(warmup=args.warmup, iters=args.iters)
    _print_report(rep)
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
