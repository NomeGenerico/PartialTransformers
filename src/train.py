from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):  # type: ignore[misc]
        return iterable

import src.models  # noqa: F401
from src.core.accounting import (
    assert_unique_param_budget,
    compute_model_accounting,
    print_accounting_summary,
    save_accounting_json,
)
from src.core.base_model import BaseTransformer, ModelRegistry
from src.core.config import ExperimentConfig, load_config, save_config
from src.core.diagnostics import compute_shared_grad_cosine_sim
from src.data.dataset import DeterministicDataLoader, MemmapShardDataset
from src.eval.evaluate import evaluate_validation
from src.models.moe import update_router_biases


class WSDScheduler:
    """Warmup-Stable-Decay learning rate scheduler with cooldown-branch support."""

    def __init__(
        self,
        total_steps: int,
        peak_lr: float,
        min_lr: float = 0.0,
        warmup_frac: float = 0.02,
        decay_frac: float = 0.15,
        mode: str = "wsd",
        start_lr: Optional[float] = None,
        warmup_steps: Optional[int] = None,
        decay_steps: Optional[int] = None,
    ) -> None:
        if total_steps <= 0:
            raise ValueError(f"total_steps must be positive, got {total_steps}")
        if mode not in {"wsd", "cooldown"}:
            raise ValueError(f"Unsupported WSDScheduler mode: {mode}")

        self.total_steps = total_steps
        self.peak_lr = float(peak_lr)
        self.min_lr = float(min_lr)
        self.warmup_frac = float(warmup_frac)
        self.decay_frac = float(decay_frac)
        self.mode = mode
        self.start_lr = float(start_lr) if start_lr is not None else float(peak_lr)

        if mode == "cooldown":
            self.warmup_steps = 0
            self.decay_steps = total_steps
        else:
            self.warmup_steps = int(warmup_steps) if warmup_steps is not None else int(round(total_steps * warmup_frac))
            self.decay_steps = int(decay_steps) if decay_steps is not None else int(round(total_steps * decay_frac))
        self.stable_end = max(self.warmup_steps, total_steps - self.decay_steps)

    def get_lr(self, step: int) -> float:
        s = max(0, min(step, self.total_steps))
        if self.mode == "cooldown":
            progress = s / float(max(1, self.total_steps))
            return self.start_lr + (self.min_lr - self.start_lr) * progress

        if self.warmup_steps > 0 and s < self.warmup_steps:
            return self.peak_lr * (float(s + 1) / float(self.warmup_steps))
        if s < self.stable_end:
            return self.peak_lr
        if self.decay_steps <= 0:
            return self.min_lr
        decay_pos = s - self.stable_end
        progress = min(1.0, decay_pos / float(max(1, self.total_steps - self.stable_end)))
        return self.peak_lr + (self.min_lr - self.peak_lr) * progress


def build_optimizer(model: nn.Module, train_cfg) -> torch.optim.AdamW:
    """Build AdamW excluding 1D tensors, norms, biases, gates, and router weights from decay."""
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    seen_ptrs: Set[int] = set()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        ptr = param.data_ptr()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)

        lower = name.lower()
        is_no_decay = (
            param.ndim < 2
            or "norm" in lower
            or "bias" in lower
            or "router" in lower
        )
        if is_no_decay:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": train_cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        param_groups,
        lr=train_cfg.lr,
        betas=(train_cfg.beta1, train_cfg.beta2),
        eps=train_cfg.adam_eps,
    )


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_precision(precision: str, device: torch.device) -> Tuple[str, Optional[torch.amp.GradScaler]]:
    if device.type == "cuda":
        if precision == "fp16":
            return "fp16", torch.amp.GradScaler("cuda")
        if precision == "bf16":
            return "bf16", None
        return "fp32", None
    # On CPU, fp16 autocast is unsupported/unstable; fall back cleanly to fp32
    if precision == "fp16":
        return "fp32", None
    return precision, None


def _autocast_ctx(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "fp16":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    if precision == "bf16":
        return torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
    return nullcontext()


def _run_sync_cmd(sync_cmd: Optional[str]) -> None:
    if not sync_cmd:
        return
    subprocess.run(sync_cmd, shell=True, check=False)


def _save_checkpoint(
    path: Path,
    model: BaseTransformer,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    train_loader: DeterministicDataLoader,
    step: int,
    cumulative_tokens: int,
    cumulative_active_flops: float,
    cfg: ExperimentConfig,
    scaler_skips: int = 0,
    iso_flop_triggered: bool = False,
    iso_token_triggered: bool = False,
    local_step_done: int = 0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "local_step_done": local_step_done,
        "cumulative_tokens": cumulative_tokens,
        "cumulative_active_flops": cumulative_active_flops,
        "scaler_skips": scaler_skips,
        "iso_flop_triggered": iso_flop_triggered,
        "iso_token_triggered": iso_token_triggered,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "loader_state_dict": train_loader.state_dict(),
        "lr": optimizer.param_groups[0]["lr"],
        "config": cfg,
    }
    tmp_path = path.with_name(f"{path.name}.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def train(
    cfg: ExperimentConfig,
    cooldown_from: Optional[str | Path] = None,
    cooldown_tokens: Optional[int] = None,
    device: Optional[torch.device] = None,
    resume: bool = False,
    sync_cmd: Optional[str] = None,
    cooldown_out_name: Optional[str] = None,
    init_from_plateau: Optional[str | Path] = None,
) -> Path:
    """Run WSD training (or a branched cooldown run) and return the run directory."""
    _set_seed(cfg.train.seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    eff_precision, scaler = _resolve_precision(cfg.train.precision, device)

    run_dir = Path(cfg.train.output_dir) / cfg.train.exp_name
    if cooldown_from is not None:
        cd_dir_name = cooldown_out_name if cooldown_out_name else f"{cfg.train.exp_name}_cooldown"
        run_dir = Path(cfg.train.output_dir) / cd_dir_name
    run_dir.mkdir(parents=True, exist_ok=True)

    model = ModelRegistry.build(cfg.model).to(device)
    if cfg.train.enforce_param_budget:
        assert_unique_param_budget(
            model,
            target_non_emb=cfg.train.target_non_emb,
            tol=cfg.train.param_budget_tol,
        )

    accounting = compute_model_accounting(model, seq_len=cfg.data.seq_len)
    save_config(cfg, run_dir / "config.yaml")
    save_accounting_json(accounting, run_dir / "accounting.json")
    print_accounting_summary(accounting)

    train_ds = MemmapShardDataset(cfg.data.data_dir, split="train", seq_len=cfg.data.seq_len, seed=cfg.data.seed)
    val_ds = MemmapShardDataset(cfg.data.data_dir, split="val", seq_len=cfg.data.seq_len, seed=cfg.data.seed)
    train_loader = DeterministicDataLoader(train_ds, batch_size=cfg.train.micro_batch_size, shuffle=True)
    val_loader = DeterministicDataLoader(val_ds, batch_size=cfg.train.micro_batch_size, shuffle=False)

    optimizer = build_optimizer(model, cfg.train)

    tokens_per_step = cfg.train.micro_batch_size * cfg.train.grad_accum_steps * cfg.data.seq_len
    flops_per_token = float(accounting["train_flops_per_token"])

    start_step = 0
    cumulative_tokens = 0
    cumulative_active_flops = 0.0

    if cooldown_from is not None:
        ckpt = torch.load(cooldown_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scaler is not None and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        train_loader.load_state_dict(ckpt["loader_state_dict"])
        start_step = int(ckpt["step"])
        cumulative_tokens = int(ckpt["cumulative_tokens"])
        cumulative_active_flops = float(ckpt["cumulative_active_flops"])
        cd_tokens = cooldown_tokens if cooldown_tokens is not None else max(tokens_per_step, cfg.train.max_tokens // 10)
        total_steps = max(1, math.ceil(cd_tokens / float(tokens_per_step)))
        scheduler = WSDScheduler(
            total_steps=total_steps,
            peak_lr=cfg.train.lr,
            min_lr=cfg.train.min_lr,
            mode="cooldown",
            start_lr=float(ckpt.get("lr", cfg.train.lr)),
        )
    else:
        total_steps = max(1, math.ceil(cfg.train.max_tokens / float(tokens_per_step)))
        scheduler = WSDScheduler(
            total_steps=total_steps,
            peak_lr=cfg.train.lr,
            min_lr=cfg.train.min_lr,
            warmup_frac=cfg.train.warmup_frac,
            decay_frac=cfg.train.decay_frac,
            mode="wsd",
            warmup_steps=cfg.train.warmup_steps,
            decay_steps=cfg.train.decay_steps,
        )

    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.exists():
        metrics_path.write_text("", encoding="utf-8")

    iso_flop_triggered = False
    iso_token_triggered = False
    scaler_skips = 0
    local_start = 0

    latest_ckpt_path = run_dir / "latest.pt"
    if resume and latest_ckpt_path.exists():
        res_ckpt = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(res_ckpt["model_state_dict"])
        optimizer.load_state_dict(res_ckpt["optimizer_state_dict"])
        if scaler is not None and res_ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(res_ckpt["scaler_state_dict"])
        train_loader.load_state_dict(res_ckpt["loader_state_dict"])
        cumulative_tokens = int(res_ckpt["cumulative_tokens"])
        cumulative_active_flops = float(res_ckpt["cumulative_active_flops"])
        scaler_skips = int(res_ckpt.get("scaler_skips", 0))
        iso_flop_triggered = bool(res_ckpt.get("iso_flop_triggered", False))
        iso_token_triggered = bool(res_ckpt.get("iso_token_triggered", False))
        local_start = int(res_ckpt.get("local_step_done", res_ckpt["step"] - start_step))
        if local_start >= total_steps:
            return run_dir
    elif init_from_plateau is not None and cooldown_from is None:
        init_ckpt = torch.load(init_from_plateau, map_location=device, weights_only=False)
        model.load_state_dict(init_ckpt["model_state_dict"])
        optimizer.load_state_dict(init_ckpt["optimizer_state_dict"])
        if scaler is not None and init_ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(init_ckpt["scaler_state_dict"])
        train_loader.load_state_dict(init_ckpt["loader_state_dict"])
        cumulative_tokens = int(init_ckpt["cumulative_tokens"])
        cumulative_active_flops = float(init_ckpt["cumulative_active_flops"])
        scaler_skips = int(init_ckpt.get("scaler_skips", 0))
        local_start = int(init_ckpt["step"])
        if local_start >= total_steps:
            return run_dir

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    pbar = tqdm(
        range(local_start, total_steps),
        desc=run_dir.name,
        initial=local_start,
        total=total_steps,
        unit="step",
        mininterval=1.0,
        dynamic_ncols=True,
    )
    for local_step in pbar:
        global_step = start_step + local_step + 1
        lr = scheduler.get_lr(local_step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        last_x = None
        last_y = None

        for _ in range(cfg.train.grad_accum_steps):
            x, y = train_loader.next_batch()
            x = x.to(device=device, non_blocking=True)
            y = y.to(device=device, non_blocking=True)
            last_x, last_y = x, y

            with _autocast_ctx(device, eff_precision):
                out = model(x, targets=y)
                loss = out.loss
                if out.aux_loss is not None:
                    loss = loss + out.aux_loss
                scaled_loss = loss / float(cfg.train.grad_accum_steps)

            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            accum_loss += float(loss.item()) / float(cfg.train.grad_accum_steps)

        if not math.isfinite(accum_loss):
            raise FloatingPointError(f"Non-finite training loss ({accum_loss}) at step {global_step}")

        if scaler is not None:
            prev_scale = scaler.get_scale()
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip))
            scaler.step(optimizer)
            scaler.update()
            scaler_scale = float(scaler.get_scale())
            if scaler_scale < prev_scale:
                scaler_skips += 1
        else:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip))
            optimizer.step()
            scaler_scale = 1.0

        update_router_biases(model)

        dt = max(1e-6, time.perf_counter() - t0)
        cumulative_tokens += tokens_per_step
        cumulative_active_flops += tokens_per_step * flops_per_token
        tok_per_sec = tokens_per_step / dt
        peak_vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
        )

        # Milestone checks
        hit_iso_flop = (
            not iso_flop_triggered
            and cfg.train.iso_flop_target is not None
            and cumulative_active_flops >= float(cfg.train.iso_flop_target)
        )
        hit_iso_token = (
            not iso_token_triggered
            and cfg.train.iso_token_target is not None
            and cumulative_tokens >= int(cfg.train.iso_token_target)
        )

        is_last = (local_step + 1) == total_steps
        do_eval = (
            (cfg.train.eval_interval > 0 and global_step % cfg.train.eval_interval == 0)
            or hit_iso_flop
            or hit_iso_token
            or is_last
        )
        do_diag = (cfg.train.diag_interval > 0 and global_step % cfg.train.diag_interval == 0) or is_last
        do_log = (cfg.train.log_interval > 0 and global_step % cfg.train.log_interval == 0) or do_eval or do_diag

        val_metrics: Dict[str, float] = {}
        if do_eval:
            val_metrics = evaluate_validation(
                model=model,
                val_loader=val_loader,
                max_batches=cfg.train.eval_batches,
                device=device,
                precision=eff_precision,
                bytes_per_token=cfg.eval.bytes_per_token,
            )

        diag_metrics: Dict[str, Any] = {}
        if do_diag and last_x is not None and last_y is not None:
            grad_cos = compute_shared_grad_cosine_sim(model, last_x[:1], last_y[:1])
            per_w_means = [v["mean"] for v in grad_cos.get("per_weight", {}).values()]
            grad_cos["min_cosine_sim"] = min(per_w_means) if per_w_means else None
            diag_metrics["shared_grad_cosine_sim"] = grad_cos

            was_tr = model.training
            model.eval()
            with torch.no_grad(), _autocast_ctx(device, eff_precision):
                diag_out = model(last_x[:1], targets=last_y[:1], return_diagnostics=True)
            if was_tr:
                model.train()

            if "branch_norm_ratio" in diag_out.diagnostics:
                diag_metrics["branch_norm_ratio"] = diag_out.diagnostics["branch_norm_ratio"]
            if "router_stats" in diag_out.diagnostics:
                r_stats = diag_out.diagnostics["router_stats"]
                bias_norms = [
                    float(torch.linalg.vector_norm(m.expert_bias.float()).item())
                    for m in model.modules()
                    if hasattr(m, "expert_bias") and isinstance(m.expert_bias, torch.Tensor)
                ]
                for entry in r_stats.values():
                    util = entry.get("expert_utilization", [])
                    if util:
                        entry["min_expert_frac"] = float(min(util))
                        entry["max_expert_frac"] = float(max(util))
                diag_metrics["router_stats"] = {
                    "per_block": r_stats,
                    "mean_entropy": sum(v["normalized_entropy"] for v in r_stats.values()) / max(1, len(r_stats)),
                    "max_to_mean_load": max(v["max_to_mean_load_ratio"] for v in r_stats.values()),
                    "min_expert_frac": min((v.get("min_expert_frac", 0.0) for v in r_stats.values()), default=0.0),
                    "max_expert_frac": max((v.get("max_expert_frac", 0.0) for v in r_stats.values()), default=0.0),
                    "expert_bias_norm": (sum(bias_norms) / len(bias_norms)) if bias_norms else 0.0,
                }

            from src.core.layers import PassGate
            pg_scales = [
                m.scale.detach().float()
                for m in model.modules()
                if isinstance(m, PassGate)
            ]
            if pg_scales:
                cat_pg = torch.cat([s.reshape(-1) for s in pg_scales])
                diag_metrics["pass_gate_stats"] = {
                    "min": float(cat_pg.min().item()),
                    "max": float(cat_pg.max().item()),
                    "mean": float(cat_pg.mean().item()),
                }

        if hit_iso_flop:
            iso_flop_triggered = True
            _save_checkpoint(
                run_dir / "plateau_iso_flop.pt",
                model,
                optimizer,
                scaler,
                train_loader,
                global_step,
                cumulative_tokens,
                cumulative_active_flops,
                cfg,
                scaler_skips=scaler_skips,
                iso_flop_triggered=iso_flop_triggered,
                iso_token_triggered=iso_token_triggered,
                local_step_done=local_step + 1,
            )
            _run_sync_cmd(sync_cmd)

        if hit_iso_token:
            iso_token_triggered = True
            _save_checkpoint(
                run_dir / "plateau_iso_token.pt",
                model,
                optimizer,
                scaler,
                train_loader,
                global_step,
                cumulative_tokens,
                cumulative_active_flops,
                cfg,
                scaler_skips=scaler_skips,
                iso_flop_triggered=iso_flop_triggered,
                iso_token_triggered=iso_token_triggered,
                local_step_done=local_step + 1,
            )
            _run_sync_cmd(sync_cmd)

        periodic_ckpt = cfg.train.ckpt_interval > 0 and global_step % cfg.train.ckpt_interval == 0
        if periodic_ckpt or is_last:
            _save_checkpoint(
                run_dir / "latest.pt",
                model,
                optimizer,
                scaler,
                train_loader,
                global_step,
                cumulative_tokens,
                cumulative_active_flops,
                cfg,
                scaler_skips=scaler_skips,
                iso_flop_triggered=iso_flop_triggered,
                iso_token_triggered=iso_token_triggered,
                local_step_done=local_step + 1,
            )
            if is_last:
                _save_checkpoint(
                    run_dir / "final.pt",
                    model,
                    optimizer,
                    scaler,
                    train_loader,
                    global_step,
                    cumulative_tokens,
                    cumulative_active_flops,
                    cfg,
                    scaler_skips=scaler_skips,
                    iso_flop_triggered=iso_flop_triggered,
                    iso_token_triggered=iso_token_triggered,
                    local_step_done=local_step + 1,
                )
            if is_last or not cfg.train.save_final_ckpt_only:
                _save_checkpoint(
                    run_dir / f"ckpt_step_{global_step}.pt",
                    model,
                    optimizer,
                    scaler,
                    train_loader,
                    global_step,
                    cumulative_tokens,
                    cumulative_active_flops,
                    cfg,
                    scaler_skips=scaler_skips,
                    iso_flop_triggered=iso_flop_triggered,
                    iso_token_triggered=iso_token_triggered,
                    local_step_done=local_step + 1,
                )
            _run_sync_cmd(sync_cmd)

        if do_log:
            record = {
                "step": global_step,
                "tokens": cumulative_tokens,
                "active_flops": cumulative_active_flops,
                "train_loss": accum_loss,
                "val_loss": val_metrics.get("val_loss"),
                "val_bpb": val_metrics.get("val_bpb"),
                "val_ppl": val_metrics.get("val_ppl"),
                "tok_per_sec": tok_per_sec,
                "peak_vram_mb": peak_vram_mb,
                "grad_norm": grad_norm,
                "scaler_scale": scaler_scale,
                "scaler_skips": scaler_skips,
                "lr": lr,
                "diagnostics": diag_metrics,
                "milestone": "iso_flop" if hit_iso_flop else ("iso_token" if hit_iso_token else None),
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            if hasattr(pbar, "set_postfix"):
                postfix: Dict[str, str] = {
                    "loss": f"{accum_loss:.4f}",
                    "tok/s": f"{tok_per_sec:.0f}",
                    "lr": f"{lr:.1e}",
                }
                if "val_loss" in val_metrics:
                    postfix["val"] = f"{val_metrics['val_loss']:.4f}"
                pbar.set_postfix(postfix, refresh=False)

    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="WSD training loop for Phase 1 & Phase 2 models.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--cooldown-from", type=str, default=None)
    parser.add_argument("--cooldown-tokens", type=int, default=None)
    parser.add_argument("--cooldown-out-name", type=str, default=None)
    parser.add_argument("--dtype", type=str, default=None, choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--micro-batch", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--checkpoint-interval-steps", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--init-from-plateau", type=str, default=None)
    parser.add_argument("--sync-cmd", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.override)
    if args.dtype is not None:
        cfg.train.precision = args.dtype
    if args.micro_batch is not None:
        cfg.train.micro_batch_size = int(args.micro_batch)
    if args.grad_accum is not None:
        cfg.train.grad_accum_steps = int(args.grad_accum)
    if args.data_dir is not None:
        cfg.data.data_dir = args.data_dir
    if args.out_dir is not None:
        cfg.train.output_dir = args.out_dir
    if args.checkpoint_interval_steps is not None:
        cfg.train.ckpt_interval = int(args.checkpoint_interval_steps)

    train(
        cfg,
        cooldown_from=args.cooldown_from,
        cooldown_tokens=args.cooldown_tokens,
        resume=args.resume,
        sync_cmd=args.sync_cmd,
        cooldown_out_name=args.cooldown_out_name,
        init_from_plateau=args.init_from_plateau,
    )


if __name__ == "__main__":
    main()
