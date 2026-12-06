from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

import src.models  # noqa: F401
from src.bench.run_stage0_matrix import DEFAULT_MATRIX_CONFIGS
from src.core.base_model import ModelRegistry
from src.core.config import load_config
from src.train import _autocast_ctx, _resolve_precision, build_optimizer


def profile_single_model(
    cfg_path: str,
    target_eff_tokens: int = 65536,
    warmup_steps: int = 3,
    profile_steps: int = 20,
    vram_limit_mb: float = 6800.0,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Run a 20-step fwd+bwd+AdamW micro-profile, auto-falling back from micro_batch=8 to 4."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = load_config(cfg_path)
    seq_len = cfg.data.seq_len
    eff_precision, scaler = _resolve_precision(cfg.train.precision, device)

    for micro_batch in (8, 4):
        grad_accum = max(1, target_eff_tokens // (micro_batch * seq_len))
        model = None
        optimizer = None
        try:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)

            model = ModelRegistry.build(cfg.model).to(device)
            model.train()
            optimizer = build_optimizer(model, cfg.train)

            x = torch.randint(0, cfg.model.vocab_size, (micro_batch, seq_len), device=device, dtype=torch.long)
            y = torch.randint(0, cfg.model.vocab_size, (micro_batch, seq_len), device=device, dtype=torch.long)

            def _run_one_micro_step() -> None:
                optimizer.zero_grad(set_to_none=True)
                with _autocast_ctx(device, eff_precision):
                    out = model(x, targets=y)
                    loss = out.loss
                    if out.aux_loss is not None:
                        loss = loss + out.aux_loss
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
                    optimizer.step()

            for _ in range(warmup_steps):
                _run_one_micro_step()

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(profile_steps):
                _run_one_micro_step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = max(1e-6, time.perf_counter() - t0)

            peak_vram_mb = (
                torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
            )
            if peak_vram_mb > vram_limit_mb and micro_batch > 4:
                del model, optimizer
                continue

            step_ms = (dt / float(profile_steps)) * 1000.0
            tokens_per_micro = micro_batch * seq_len
            train_tok_s = (tokens_per_micro * profile_steps) / dt
            est_stage1_15m_min = (15_073_280.0 / train_tok_s) / 60.0
            est_stage2_500m_hrs = (500_000_000.0 / train_tok_s) / 3600.0

            return {
                "config": Path(cfg_path).stem,
                "config_path": cfg_path,
                "arch": cfg.model.arch,
                "micro_batch": micro_batch,
                "grad_accum": grad_accum,
                "train_tok_s": round(train_tok_s, 1),
                "step_ms": round(step_ms, 2),
                "peak_vram_mb": round(peak_vram_mb, 1),
                "est_stage1_15M_min": round(est_stage1_15m_min, 2),
                "est_stage2_500M_hrs": round(est_stage2_500m_hrs, 2),
            }
        except torch.cuda.OutOfMemoryError:
            del model, optimizer
            gc.collect()
            torch.cuda.empty_cache()
            if micro_batch == 4:
                raise
        finally:
            if "model" in locals() and model is not None:
                del model
            if "optimizer" in locals() and optimizer is not None:
                del optimizer
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    raise RuntimeError(f"Failed to profile {cfg_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 training throughput & VRAM micro-profile.")
    parser.add_argument("--out-json", type=str, default="runs/stage1_profile.json")
    parser.add_argument("--profile-steps", type=int, default=20)
    args = parser.parse_args()

    rows: List[Dict[str, Any]] = []
    for cfg_path in DEFAULT_MATRIX_CONFIGS:
        row = profile_single_model(cfg_path, profile_steps=args.profile_steps)
        rows.append(row)
        print(
            f"{row['config']:28s} | mb={row['micro_batch']} ga={row['grad_accum']:2d} | "
            f"{row['train_tok_s']:7.1f} tok/s | {row['step_ms']:6.1f} ms | "
            f"{row['peak_vram_mb']:6.1f} MB | s1={row['est_stage1_15M_min']:5.2f}m | s2={row['est_stage2_500M_hrs']:5.2f}h"
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
