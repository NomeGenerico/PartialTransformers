from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

import src.models  # noqa: F401
from src.bench.decode_bench import run_decode_benchmark, scale_model_config_for_width
from src.core.accounting import compute_model_accounting
from src.core.base_model import ModelRegistry
from src.core.config import load_config


DEFAULT_MATRIX_CONFIGS = [
    "configs/b0_vanilla.yaml",
    "configs/b1_iso_active.yaml",
    "configs/a1_local_3x.yaml",
    "configs/a2_block_3x.yaml",
    "configs/a3_hybrid_2x2.yaml",
    "configs/p1_pinned_lora.yaml",
    "configs/p2_parallel_ffn.yaml",
    "configs/m0_standard_moe.yaml",
    "configs/m1_shared_pool_moe.yaml",
    "configs/m2_sticky_moe_b4.yaml",
    "configs/m3a_partial_sticky_parallel.yaml",
    "configs/m3b_partial_sticky_lora.yaml",
]


def run_stage0_matrix(
    config_paths: Optional[List[str]] = None,
    d_model: int = 512,
    seq_len: int = 512,
    decode_steps: int = 64,
    warmup_steps: int = 20,
    dtype_str: str = "fp16",
    kv_mode: str = "separate",
    device: Optional[torch.device] = None,
    accounting_only: bool = False,
    prefill_mode: str = "synthetic_fast",
    use_cudagraph: bool = False,
) -> List[Dict[str, Any]]:
    """Run accounting + Stage 0/0.5 batch-1 decode sweep across all registered variants."""
    paths = config_paths if config_paths is not None else DEFAULT_MATRIX_CONFIGS
    results: List[Dict[str, Any]] = []

    for cfg_path in paths:
        exp_cfg = load_config(cfg_path)
        scaled_cfg = scale_model_config_for_width(
            exp_cfg.model, d_model=d_model, max_seq_len=seq_len + decode_steps + warmup_steps + 4, kv_mode=kv_mode
        )
        ref_model = ModelRegistry.build(scaled_cfg)
        ref_acc = compute_model_accounting(ref_model, seq_len=seq_len, dtype_bytes=2, l2_cache_mb=32.0)
        del ref_model

        if accounting_only:
            bench = {
                "dtype": dtype_str,
                "graphed": False,
                "graph_error": None,
                "ms_per_tok": 0.0,
                "tok_per_sec": 0.0,
                "eff_bw_gbs": 0.0,
                "lru_eff_bw_gbs": 0.0,
                "peak_vram_mb": 0.0,
            }
        else:
            if use_cudagraph and torch.cuda.is_available():
                # Isolate each HIP/CUDA Graph capture in its own subprocess to avoid
                # ROCm 7.1 gfx1032 multi-graph-per-process driver crashes.
                with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
                    tmp_json = Path(tf.name)
                try:
                    cmd = [
                        sys.executable,
                        "-m",
                        "src.bench.decode_bench",
                        "--arch",
                        exp_cfg.model.arch,
                        "--config",
                        cfg_path,
                        "--d-model",
                        str(d_model),
                        "--seq-len",
                        str(seq_len),
                        "--decode-steps",
                        str(decode_steps),
                        "--warmup-steps",
                        str(warmup_steps),
                        "--dtype",
                        dtype_str,
                        "--kv-mode",
                        kv_mode,
                        "--prefill-mode",
                        prefill_mode,
                        "--cudagraph",
                        "--out-json",
                        str(tmp_json),
                    ]
                    try:
                        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        bench = json.loads(tmp_json.read_text(encoding="utf-8"))
                    except subprocess.CalledProcessError as exc:
                        bench = run_decode_benchmark(
                            arch=None,
                            d_model=d_model,
                            seq_len=seq_len,
                            decode_steps=decode_steps,
                            warmup_steps=warmup_steps,
                            dtype_str=dtype_str,
                            kv_mode=kv_mode,
                            config_path=cfg_path,
                            device=device,
                            prefill_mode=prefill_mode,
                            use_cudagraph=False,
                        )
                        bench["graphed"] = False
                        bench["graph_error"] = f"Subprocess graph capture failed: {exc}"
                finally:
                    tmp_json.unlink(missing_ok=True)
            else:
                bench = run_decode_benchmark(
                    arch=None,
                    d_model=d_model,
                    seq_len=seq_len,
                    decode_steps=decode_steps,
                    warmup_steps=warmup_steps,
                    dtype_str=dtype_str,
                    kv_mode=kv_mode,
                    config_path=cfg_path,
                    device=device,
                    prefill_mode=prefill_mode,
                    use_cudagraph=use_cudagraph,
                )

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        wb = ref_acc["theoretical_decode_weight_bytes"]
        row = {
            "config": Path(cfg_path).stem,
            "arch": exp_cfg.model.arch,
            "L_eff": ref_acc["num_effective_layers"],
            "unique_M": round(ref_acc["unique_non_emb_params"] / 1e6, 2),
            "active_M": round(ref_acc["active_non_emb_params"] / 1e6, 2),
            "1L_fp16_MB": round(ref_acc["single_layer_fp16_mb"], 2),
            "lru_MB": round(wb["lru_decode_weight_bytes"] / (1024.0 * 1024.0), 2),
            "pinned_MB": round(wb["ideal_pinned_weight_bytes"] / (1024.0 * 1024.0), 2),
            "bench_d_model": d_model,
            "bench_dtype": bench["dtype"],
            "graphed": bench["graphed"],
            "graph_error": bench.get("graph_error"),
            "ms_per_tok": bench["ms_per_tok"],
            "tok_per_sec": bench["tok_per_sec"],
            "eff_bw_gbs": bench["eff_bw_gbs"],
            "lru_eff_bw_gbs": bench["lru_eff_bw_gbs"],
            "peak_vram_mb": bench["peak_vram_mb"],
        }
        results.append(row)

    return results


def _print_matrix_table(rows: List[Dict[str, Any]]) -> None:
    headers = [
        "config", "L_eff", "unique_M", "active_M", "1L_MB",
        "lru_MB", "pinned_MB", "graphed", "ms/tok", "tok/s", "eff_GB/s", "lru_GB/s", "vram_MB",
    ]
    formatted = [
        [
            r["config"],
            str(r["L_eff"]),
            f"{r['unique_M']:.2f}",
            f"{r['active_M']:.2f}",
            f"{r['1L_fp16_MB']:.2f}",
            f"{r['lru_MB']:.2f}",
            f"{r['pinned_MB']:.2f}",
            str(r["graphed"]),
            f"{r['ms_per_tok']:.2f}",
            f"{r['tok_per_sec']:.1f}",
            f"{r['eff_bw_gbs']:.1f}",
            f"{r['lru_eff_bw_gbs']:.1f}",
            f"{r['peak_vram_mb']:.1f}",
        ]
        for r in rows
    ]
    widths = [
        max(len(h), max((len(row[i]) for row in formatted), default=0)) + 2
        for i, h in enumerate(headers)
    ]
    print("".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("-" * sum(widths))
    for row in formatted:
        print("".join(v.ljust(w) for v, w in zip(row, widths)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0/0.5 accounting + batch-1 decode matrix sweep.")
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--kv-mode", type=str, default="separate", choices=["separate", "shared_melt"])
    parser.add_argument("--prefill-mode", type=str, default="synthetic_fast", choices=["synthetic_fast", "step"])
    parser.add_argument("--cudagraph", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke sweep at d_model=128, seq_len=32.")
    parser.add_argument("--accounting-only", action="store_true", help="Print accounting table without running decode.")
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    d_model = 128 if args.smoke else args.d_model
    seq_len = 32 if args.smoke else args.seq_len
    decode_steps = 8 if args.smoke else args.decode_steps
    warmup_steps = 1 if args.smoke else args.warmup_steps

    rows = run_stage0_matrix(
        d_model=d_model,
        seq_len=seq_len,
        decode_steps=decode_steps,
        warmup_steps=warmup_steps,
        dtype_str=args.dtype,
        kv_mode=args.kv_mode,
        accounting_only=args.accounting_only,
        prefill_mode=args.prefill_mode,
        use_cudagraph=args.cudagraph,
    )
    _print_matrix_table(rows)
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
