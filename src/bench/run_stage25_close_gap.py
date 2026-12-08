from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

import src.models  # noqa: F401
from src.bench.decode_bench import run_decode_benchmark
from src.bench.run_stage2_sweep import (
    _apply_common_train_cfg,
    _build_backup_sync_cmd,
    _read_last_metrics,
    _read_metadata,
    _restore_from_drive,
    _sync_dir_to_drive,
    _sync_summaries_to_drive,
)
from src.core.accounting import compute_model_accounting
from src.core.base_model import ModelRegistry
from src.core.config import load_config
from src.data.dataset import DeterministicDataLoader, MemmapShardDataset
from src.eval.evaluate import evaluate_synth_bio, evaluate_validation
from src.train import train


def _eval_full_val(ckpt_path: Path, data_dir: Path, dtype: str, bytes_per_token: float) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = ModelRegistry.build(ckpt["config"].model).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    val_ds = MemmapShardDataset(data_dir, split="val", seq_len=512, seed=42)
    val_loader = DeterministicDataLoader(val_ds, batch_size=16, shuffle=False)
    metrics = evaluate_validation(
        model=model,
        val_loader=val_loader,
        max_batches=len(val_loader),
        device=device,
        precision=dtype,
        bytes_per_token=bytes_per_token,
    )
    out = {
        "step": int(ckpt["step"]),
        "tokens": int(ckpt["cumulative_tokens"]),
        **metrics,
    }
    del model, ckpt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def compute_stage25_plan(
    ext_tokens: int = 650_000_000,
    iso_token_target: int = 250_000_000,
    seq_len: int = 512,
) -> Dict[str, Any]:
    """Compute exact Stage 2.5A (ext650) and Stage 2.5B (iso_vram E=36) schedules."""
    acc: Dict[str, Dict[str, Any]] = {}
    for name in ("b0_vanilla", "a1_local_3x", "m0_standard_moe", "m3a_partial_sticky_parallel", "m3a_iso_vram_e36"):
        cfg = load_config(f"configs/{name}.yaml")
        acc[name] = compute_model_accounting(ModelRegistry.build(cfg.model), seq_len=seq_len)

    b0_fpt = float(acc["b0_vanilla"]["train_flops_per_token"])
    m3a_fpt = float(acc["m3a_partial_sticky_parallel"]["train_flops_per_token"])
    ext_flops = float(ext_tokens) * b0_fpt
    m3a_ext_iso_flop_toks = int(round(ext_flops / m3a_fpt))

    a1_fpt = float(acc["a1_local_3x"]["train_flops_per_token"])
    stage2a_flops = float(iso_token_target) * a1_fpt
    e36_fpt = float(acc["m3a_iso_vram_e36"]["train_flops_per_token"])
    e36_iso_flop_toks = int(round(stage2a_flops / e36_fpt))

    return {
        "ext650": {
            "anchor_flops": ext_flops,
            "b0_vanilla": {
                "unique_non_emb_params": int(acc["b0_vanilla"]["unique_non_emb_params"]),
                "train_flops_per_token": int(b0_fpt),
                "target_tokens": ext_tokens,
                "plateau_tokens": int(round(ext_tokens * 0.85)),
                "cooldown_tokens": ext_tokens - int(round(ext_tokens * 0.85)),
            },
            "m3a_partial_sticky_parallel": {
                "unique_non_emb_params": int(acc["m3a_partial_sticky_parallel"]["unique_non_emb_params"]),
                "train_flops_per_token": int(m3a_fpt),
                "iso_flop_tokens": m3a_ext_iso_flop_toks,
                "plateau_iso_flop_tokens": int(round(m3a_ext_iso_flop_toks * 0.85)),
                "cooldown_iso_flop_tokens": m3a_ext_iso_flop_toks - int(round(m3a_ext_iso_flop_toks * 0.85)),
                "iso_token_tokens": ext_tokens,
                "plateau_iso_token_tokens": int(round(ext_tokens * 0.85)),
                "cooldown_iso_token_tokens": ext_tokens - int(round(ext_tokens * 0.85)),
            },
        },
        "iso_vram": {
            "stage2a_anchor_flops": stage2a_flops,
            "m0_unique_non_emb_params": int(acc["m0_standard_moe"]["unique_non_emb_params"]),
            "m3a_iso_vram_e36": {
                "unique_non_emb_params": int(acc["m3a_iso_vram_e36"]["unique_non_emb_params"]),
                "active_non_emb_params": int(acc["m3a_iso_vram_e36"]["active_non_emb_params"]),
                "train_flops_per_token": int(e36_fpt),
                "iso_token_tokens": iso_token_target,
                "plateau_iso_token_tokens": int(round(iso_token_target * 0.85)),
                "cooldown_iso_token_tokens": iso_token_target - int(round(iso_token_target * 0.85)),
                "iso_flop_tokens": e36_iso_flop_toks,
                "plateau_iso_flop_tokens": int(round(e36_iso_flop_toks * 0.85)),
                "cooldown_iso_flop_tokens": e36_iso_flop_toks - int(round(e36_iso_flop_toks * 0.85)),
            },
        },
    }


def _resolve_stage2a_plateau(stage2a_dir: Path, model_name: str) -> Path:
    cand = stage2a_dir / model_name / "plateau" / "plateau_iso_flop.pt"
    if cand.exists():
        return cand
    fallback = stage2a_dir / model_name / "plateau" / "final.pt"
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Could not find Stage 2A plateau checkpoint for {model_name} under {stage2a_dir}")


def run_ext650(
    plan: Dict[str, Any],
    data_dir: Path,
    stage2a_dir: Path,
    out_root: Path,
    dtype: str,
    micro_batch: int,
    grad_accum: int,
    ckpt_interval: int,
    drive_backup: Optional[Path],
) -> Dict[str, Any]:
    meta = _read_metadata(data_dir)
    bytes_per_token = float(meta.get("bytes_per_token", 4.283266))
    results: Dict[str, Any] = {}

    for name in ("b0_vanilla", "m3a_partial_sticky_parallel"):
        sub_name = f"ext650_{name}"
        model_root = out_root / sub_name
        done_path = model_root / "done.json"
        if done_path.exists() or _restore_from_drive(model_root, drive_backup, sub_name):
            print(f"[Stage 2.5 ext650] Skipping {name} (done.json already exists)")
            results[name] = json.loads(done_path.read_text(encoding="utf-8"))
            continue

        model_root.mkdir(parents=True, exist_ok=True)
        sync_cmd = _build_backup_sync_cmd(model_root, None, drive_backup, sub_name)
        init_ckpt = _resolve_stage2a_plateau(stage2a_dir, name)
        p = plan["ext650"][name]

        cfg = load_config(f"configs/{name}.yaml")
        _apply_common_train_cfg(
            cfg=cfg, exp_name="plateau", out_root=model_root, data_dir=data_dir,
            dtype=dtype, micro_batch=micro_batch, grad_accum=grad_accum,
            ckpt_interval=ckpt_interval, bytes_per_token=bytes_per_token,
        )
        cfg.train.warmup_steps = 100
        cfg.train.decay_steps = 0
        cfg.train.eval_interval = 250
        cfg.train.diag_interval = 500

        if name == "b0_vanilla":
            cfg.train.max_tokens = p["plateau_tokens"]
            cfg.train.iso_token_target = p["plateau_tokens"]
            cfg.train.iso_flop_target = None
            plateau_dir = train(cfg, resume=True, sync_cmd=sync_cmd, init_from_plateau=init_ckpt)
            cd_dir = train(
                cfg, cooldown_from=plateau_dir / "final.pt", cooldown_tokens=p["cooldown_tokens"],
                resume=True, sync_cmd=sync_cmd, cooldown_out_name="cooldown_650m",
            )
            payload = {
                "config": name,
                "init_from": str(init_ckpt),
                "eval_650m": _eval_full_val(cd_dir / "final.pt", data_dir, dtype, bytes_per_token),
            }
        else:
            cfg.train.max_tokens = p["plateau_iso_token_tokens"]
            cfg.train.iso_flop_target = float(p["plateau_iso_flop_tokens"]) * float(p["train_flops_per_token"])
            cfg.train.iso_token_target = p["plateau_iso_token_tokens"]
            plateau_dir = train(cfg, resume=True, sync_cmd=sync_cmd, init_from_plateau=init_ckpt)

            flop_ckpt = plateau_dir / "plateau_iso_flop.pt"
            if not flop_ckpt.exists():
                flop_ckpt = plateau_dir / "final.pt"
            cd_flop = train(
                cfg, cooldown_from=flop_ckpt, cooldown_tokens=p["cooldown_iso_flop_tokens"],
                resume=True, sync_cmd=sync_cmd, cooldown_out_name="cooldown_iso_flop_575m",
            )
            cd_tok = train(
                cfg, cooldown_from=plateau_dir / "final.pt", cooldown_tokens=p["cooldown_iso_token_tokens"],
                resume=True, sync_cmd=sync_cmd, cooldown_out_name="cooldown_iso_token_650m",
            )
            payload = {
                "config": name,
                "init_from": str(init_ckpt),
                "eval_iso_flop_575m": _eval_full_val(cd_flop / "final.pt", data_dir, dtype, bytes_per_token),
                "eval_iso_token_650m": _eval_full_val(cd_tok / "final.pt", data_dir, dtype, bytes_per_token),
            }

        done_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if drive_backup is not None:
            _sync_dir_to_drive(model_root, drive_backup / sub_name)
        results[name] = payload

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


def run_iso_vram(
    plan: Dict[str, Any],
    data_dir: Path,
    synth_bio_dir: Path,
    out_root: Path,
    dtype: str,
    micro_batch: int,
    grad_accum: int,
    ckpt_interval: int,
    drive_backup: Optional[Path],
) -> Dict[str, Any]:
    sub_name = "iso_vram_m3a_e36"
    model_root = out_root / sub_name
    done_path = model_root / "done.json"
    if done_path.exists() or _restore_from_drive(model_root, drive_backup, sub_name):
        print(f"[Stage 2.5 iso_vram] Skipping {sub_name} (done.json already exists)")
        return json.loads(done_path.read_text(encoding="utf-8"))

    model_root.mkdir(parents=True, exist_ok=True)
    sync_cmd = _build_backup_sync_cmd(model_root, None, drive_backup, sub_name)
    p = plan["iso_vram"]["m3a_iso_vram_e36"]

    # 1. FineWeb-Edu (Stage 2A parity: 250M Iso-Token + 375M Iso-FLOP)
    fw_meta = _read_metadata(data_dir)
    fw_bpt = float(fw_meta.get("bytes_per_token", 4.283266))
    cfg = load_config("configs/m3a_iso_vram_e36.yaml")
    _apply_common_train_cfg(
        cfg=cfg, exp_name="fineweb_plateau", out_root=model_root, data_dir=data_dir,
        dtype=dtype, micro_batch=micro_batch, grad_accum=grad_accum,
        ckpt_interval=ckpt_interval, bytes_per_token=fw_bpt,
    )
    cfg.train.max_tokens = p["plateau_iso_flop_tokens"]
    cfg.train.warmup_steps = 100
    cfg.train.decay_steps = 0
    cfg.train.eval_interval = 250
    cfg.train.diag_interval = 500
    cfg.train.iso_token_target = p["plateau_iso_token_tokens"]
    cfg.train.iso_flop_target = float(p["plateau_iso_flop_tokens"]) * float(p["train_flops_per_token"])

    plateau_dir = train(cfg, resume=True, sync_cmd=sync_cmd)
    tok_ckpt = plateau_dir / "plateau_iso_token.pt"
    if not tok_ckpt.exists():
        tok_ckpt = plateau_dir / "final.pt"
    cd_tok = train(
        cfg, cooldown_from=tok_ckpt, cooldown_tokens=p["cooldown_iso_token_tokens"],
        resume=True, sync_cmd=sync_cmd, cooldown_out_name="fineweb_cooldown_iso_token_250m",
    )
    cd_flop = train(
        cfg, cooldown_from=plateau_dir / "final.pt", cooldown_tokens=p["cooldown_iso_flop_tokens"],
        resume=True, sync_cmd=sync_cmd, cooldown_out_name="fineweb_cooldown_iso_flop_375m",
    )
    fw_tok_eval = _eval_full_val(cd_tok / "final.pt", data_dir, dtype, fw_bpt)
    fw_flop_eval = _eval_full_val(cd_flop / "final.pt", data_dir, dtype, fw_bpt)

    # 2. SynthBio 20k (30 epochs + batched completion eval on 19,000 entities)
    sb_meta = _read_metadata(synth_bio_dir)
    sb_bpt = float(sb_meta.get("bytes_per_token", 3.268268))
    sb_tokens = 30 * int(sb_meta.get("total_train_tokens", 920_804))
    sb_cfg = load_config("configs/m3a_iso_vram_e36.yaml")
    _apply_common_train_cfg(
        cfg=sb_cfg, exp_name="synth_bio_train", out_root=model_root, data_dir=synth_bio_dir,
        dtype=dtype, micro_batch=micro_batch, grad_accum=grad_accum,
        ckpt_interval=ckpt_interval, bytes_per_token=sb_bpt,
    )
    sb_cfg.train.max_tokens = sb_tokens
    sb_cfg.train.warmup_steps = 50
    sb_cfg.train.decay_frac = 0.15
    sb_cfg.train.eval_interval = 100
    sb_cfg.train.diag_interval = 200
    sb_dir = train(sb_cfg, resume=True, sync_cmd=sync_cmd)

    from tokenizers import Tokenizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sb_ckpt = torch.load(sb_dir / "final.pt", map_location=device, weights_only=False)
    sb_model = ModelRegistry.build(sb_cfg.model).to(device)
    sb_model.load_state_dict(sb_ckpt["model_state_dict"])
    sb_metrics = evaluate_synth_bio(
        model=sb_model,
        tokenizer=Tokenizer.from_file(sb_cfg.data.tokenizer_path),
        unique_non_emb_params=p["unique_non_emb_params"],
        num_entities=19_000,
        seed=sb_cfg.eval.synth_bio_seed,
        device=device,
        max_gen_tokens=8,
        probe_mode="completion",
        batch_size=128,
        precision=dtype,
        show_progress=True,
    )
    del sb_model, sb_ckpt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. CUDA Graph Decode Bench at d=1024 and d=2048
    decode_1024 = run_decode_benchmark(
        config_path="configs/m3a_iso_vram_e36.yaml", d_model=1024, seq_len=512,
        dtype_str="fp16", kv_mode="separate", use_cudagraph=True,
    )
    decode_2048 = run_decode_benchmark(
        config_path="configs/m3a_iso_vram_e36.yaml", d_model=2048, seq_len=512,
        dtype_str="fp16", kv_mode="separate", use_cudagraph=True,
    )

    payload = {
        "config": "m3a_iso_vram_e36",
        "plan": p,
        "fineweb_iso_token_250m": fw_tok_eval,
        "fineweb_iso_flop_375m": fw_flop_eval,
        "synth_bio_train": _read_last_metrics(sb_dir),
        "synth_bio_eval": sb_metrics,
        "decode_d1024": decode_1024,
        "decode_d2048": decode_2048,
    }
    done_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if drive_backup is not None:
        _sync_dir_to_drive(model_root, drive_backup / sub_name)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2.5 Close-the-Gap experiments (ext650 + iso_vram E=36).")
    parser.add_argument("--mode", type=str, default="all", choices=["ext650", "iso_vram", "all"])
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--data-dir", type=str, default="data/fineweb_edu_16k")
    parser.add_argument("--synth-bio-dir", type=str, default="data/synth_bio_20k_16k")
    parser.add_argument("--stage2a-dir", type=str, default=None)
    parser.add_argument("--out-root", type=str, default="runs/stage25")
    parser.add_argument("--drive-backup", type=str, default=None)
    parser.add_argument("--checkpoint-interval-steps", type=int, default=250)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    drive_backup = Path(args.drive_backup) if args.drive_backup else None
    plan = compute_stage25_plan()
    (out_root / "stage25_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")

    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return

    if args.stage2a_dir:
        stage2a_dir = Path(args.stage2a_dir)
    elif drive_backup is not None and (drive_backup.parent / "stage2a_fineweb").exists():
        stage2a_dir = drive_backup.parent / "stage2a_fineweb"
    else:
        stage2a_dir = Path("runs/stage2_remote/stage2a_fineweb")

    summary: Dict[str, Any] = {"plan": plan}
    if args.mode in ("ext650", "all"):
        summary["ext650"] = run_ext650(
            plan=plan, data_dir=Path(args.data_dir), stage2a_dir=stage2a_dir, out_root=out_root,
            dtype=args.dtype, micro_batch=args.micro_batch, grad_accum=args.grad_accum,
            ckpt_interval=args.checkpoint_interval_steps, drive_backup=drive_backup,
        )
    if args.mode in ("iso_vram", "all"):
        summary["iso_vram"] = run_iso_vram(
            plan=plan, data_dir=Path(args.data_dir), synth_bio_dir=Path(args.synth_bio_dir), out_root=out_root,
            dtype=args.dtype, micro_batch=args.micro_batch, grad_accum=args.grad_accum,
            ckpt_interval=args.checkpoint_interval_steps, drive_backup=drive_backup,
        )

    (out_root / "stage25_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _sync_summaries_to_drive(out_root, drive_backup, ["stage25_plan.json", "stage25_summary.json"])


if __name__ == "__main__":
    main()
