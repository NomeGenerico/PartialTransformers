from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

import src.models  # noqa: F401
from src.core.accounting import compute_model_accounting
from src.core.base_model import ModelRegistry
from src.core.config import ExperimentConfig, load_config
from src.eval.evaluate import evaluate_synth_bio
from src.train import train

WAVE1_CONFIGS: List[str] = [
    "b0_vanilla",
    "b1_iso_active",
    "a1_local_3x",
    "m0_standard_moe",
    "m2_sticky_moe_b4",
    "m3a_partial_sticky_parallel",
]

WAVE2_CONFIGS: List[str] = [
    "a2_block_3x",
    "a3_hybrid_2x2",
    "p1_pinned_lora",
    "p2_parallel_ffn",
    "m1_shared_pool_moe",
    "m3b_partial_sticky_lora",
]

ALL_CONFIGS: List[str] = WAVE1_CONFIGS + WAVE2_CONFIGS


def _build_gcs_sync_cmd(local_dir: Path, gcs_backup: Optional[str], sub_name: str) -> Optional[str]:
    if not gcs_backup:
        return None
    dest = f"{gcs_backup.rstrip('/')}/{sub_name}"
    if shutil.which("gcloud"):
        return f'gcloud storage rsync -r "{local_dir}" "{dest}"'
    return f'gsutil -m rsync -r "{local_dir}" "{dest}"'


def _copy_dir_atomic(src_dir: Path, dst_dir: Path) -> None:
    if not src_dir.exists():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.rglob("*"):
        if item.is_dir() or item.name.endswith(".tmp"):
            continue
        rel = item.relative_to(src_dir)
        target = dst_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.name}.tmp")
        shutil.copy2(item, tmp)
        tmp.replace(target)


def _sync_dir_to_drive(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    if shutil.which("rsync"):
        subprocess.run(
            ["rsync", "-a", "--partial", "--inplace", f"{src_dir}/", f"{dst_dir}/"],
            check=False,
        )
    else:
        _copy_dir_atomic(src_dir, dst_dir)


def _build_drive_sync_cmd(src_dir: Path, dst_dir: Path) -> str:
    if shutil.which("rsync"):
        return f'mkdir -p "{dst_dir}" && rsync -a --partial --inplace "{src_dir}/" "{dst_dir}/"'
    return (
        f'"{sys.executable}" -c "from pathlib import Path; '
        f'from src.bench.run_stage2_sweep import _copy_dir_atomic; '
        f'_copy_dir_atomic(Path({str(src_dir)!r}), Path({str(dst_dir)!r}))"'
    )


def _build_backup_sync_cmd(
    model_root: Path,
    gcs_backup: Optional[str],
    drive_backup: Optional[Path],
    sub_name: str,
) -> Optional[str]:
    cmds: List[str] = []
    if drive_backup is not None:
        cmds.append(_build_drive_sync_cmd(model_root, drive_backup / sub_name))
    gcs_cmd = _build_gcs_sync_cmd(model_root, gcs_backup, sub_name)
    if gcs_cmd:
        cmds.append(gcs_cmd)
    return " && ".join(cmds) if cmds else None


def _restore_from_drive(
    model_root: Path,
    drive_backup: Optional[Path],
    sub_name: str,
) -> bool:
    """Restore checkpoints from Drive backup before training; return True if done.json exists."""
    if drive_backup is None:
        return False
    remote_dir = drive_backup / sub_name
    if not remote_dir.exists():
        return False
    remote_done = remote_dir / "done.json"
    if remote_done.exists():
        model_root.mkdir(parents=True, exist_ok=True)
        shutil.copy2(remote_done, model_root / "done.json")
        return True
    _copy_dir_atomic(remote_dir, model_root)
    return False


def _sync_summaries_to_drive(out_root: Path, drive_backup: Optional[Path], filenames: List[str]) -> None:
    if drive_backup is None:
        return
    drive_backup.mkdir(parents=True, exist_ok=True)
    for fname in filenames:
        src = out_root / fname
        if src.exists():
            tmp = drive_backup / f"{fname}.tmp"
            shutil.copy2(src, tmp)
            tmp.replace(drive_backup / fname)


def _run_gcs_sync(local_dir: Path, gcs_backup: Optional[str], sub_name: str) -> None:
    cmd = _build_gcs_sync_cmd(local_dir, gcs_backup, sub_name)
    if cmd:
        subprocess.run(cmd, shell=True, check=False)


def _read_metadata(data_dir: Path) -> Dict[str, Any]:
    for fname in ("metadata.json", "meta.json"):
        p = data_dir / fname
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return {}


def _read_last_metrics(run_dir: Path) -> Dict[str, Any]:
    mp = run_dir / "metrics.jsonl"
    if not mp.exists():
        return {}
    lines = [json.loads(line) for line in mp.read_text(encoding="utf-8").splitlines() if line.strip()]
    return lines[-1] if lines else {}


def compute_stage2a_plan(
    config_names: List[str],
    iso_token_target: int = 250_000_000,
    seq_len: int = 512,
) -> Dict[str, Dict[str, Any]]:
    """Compute exact Iso-Token and Iso-FLOP (anchored to a1_local_3x) plateau + cooldown schedules."""
    acc_map: Dict[str, Dict[str, Any]] = {}
    for name in ALL_CONFIGS:
        cfg = load_config(f"configs/{name}.yaml")
        model = ModelRegistry.build(cfg.model)
        acc_map[name] = compute_model_accounting(model, seq_len=seq_len)

    anchor_fpt = float(acc_map["a1_local_3x"]["train_flops_per_token"])
    iso_flop_target = float(iso_token_target) * anchor_fpt

    plan: Dict[str, Dict[str, Any]] = {}
    for name in config_names:
        acc = acc_map[name]
        fpt = float(acc["train_flops_per_token"])
        iso_flop_tokens = int(round(iso_flop_target / fpt))
        plateau_iso_token = int(round(iso_token_target * 0.85))
        cd_iso_token = iso_token_target - plateau_iso_token
        plateau_iso_flop = int(round(iso_flop_tokens * 0.85))
        cd_iso_flop = iso_flop_tokens - plateau_iso_flop
        merged = abs(iso_flop_tokens - iso_token_target) / float(max(1, iso_token_target)) < 0.03
        max_plateau_tokens = plateau_iso_token if merged else max(plateau_iso_token, plateau_iso_flop)

        plan[name] = {
            "config": name,
            "unique_non_emb_params": int(acc["unique_non_emb_params"]),
            "active_non_emb_params": int(acc["active_non_emb_params"]),
            "train_flops_per_token": int(fpt),
            "iso_flop_target": iso_flop_target,
            "iso_token_target": int(iso_token_target),
            "iso_flop_tokens": iso_flop_tokens,
            "merged_milestones": merged,
            "plateau_iso_token_tokens": plateau_iso_token,
            "cooldown_iso_token_tokens": cd_iso_token,
            "plateau_iso_flop_tokens": plateau_iso_flop,
            "cooldown_iso_flop_tokens": cd_iso_flop,
            "max_plateau_tokens": max_plateau_tokens,
        }
    return plan


def _apply_common_train_cfg(
    cfg: ExperimentConfig,
    exp_name: str,
    out_root: Path,
    data_dir: Path,
    dtype: str,
    micro_batch: int,
    grad_accum: int,
    ckpt_interval: int,
    bytes_per_token: float,
) -> None:
    cfg.train.exp_name = exp_name
    cfg.train.output_dir = str(out_root)
    cfg.data.data_dir = str(data_dir)
    cfg.train.precision = dtype
    cfg.train.micro_batch_size = micro_batch
    cfg.train.grad_accum_steps = grad_accum
    cfg.train.ckpt_interval = ckpt_interval
    cfg.train.save_final_ckpt_only = True
    cfg.train.lr = 6e-4
    cfg.train.min_lr = 6e-5
    cfg.eval.bytes_per_token = bytes_per_token


def _write_stage2a_summary(out_root: Path, config_names: List[str]) -> None:
    rows: List[Dict[str, Any]] = []
    for name in config_names:
        done_p = out_root / name / "done.json"
        if done_p.exists():
            rows.append(json.loads(done_p.read_text(encoding="utf-8")))
    (out_root / "stage2a_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    md = [
        "# Stage 2A FineWeb-Edu Results\n",
        "| config | unique_M | iso_tok_val_loss | iso_tok_bpb | iso_flop_tokens_M | iso_flop_val_loss | iso_flop_bpb |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        it = r.get("iso_token") or {}
        ifl = r.get("iso_flop") or {}
        p = r.get("plan") or {}
        it_vl = f"{it['val_loss']:.4f}" if isinstance(it.get("val_loss"), (int, float)) else "-"
        it_bpb = f"{it['val_bpb']:.4f}" if isinstance(it.get("val_bpb"), (int, float)) else "-"
        if_vl = f"{ifl['val_loss']:.4f}" if isinstance(ifl.get("val_loss"), (int, float)) else "-"
        if_bpb = f"{ifl['val_bpb']:.4f}" if isinstance(ifl.get("val_bpb"), (int, float)) else "-"
        md.append(
            f"| `{r['config']}` | {p.get('unique_non_emb_params', 0)/1e6:.2f} | "
            f"{it_vl} | {it_bpb} | {p.get('iso_flop_tokens', 0)/1e6:.1f} | {if_vl} | {if_bpb} |"
        )
    (out_root / "stage2a_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def _write_stage2b_summary(out_root: Path, config_names: List[str]) -> None:
    rows: List[Dict[str, Any]] = []
    for name in config_names:
        done_p = out_root / name / "done.json"
        if done_p.exists():
            rows.append(json.loads(done_p.read_text(encoding="utf-8")))
    (out_root / "stage2b_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    md = [
        "# Stage 2B SynthBio 20k Factual Recall Results\n",
        "| config | unique_M | exact_match_acc | raw_bits_per_param | adj_bits_per_param | val_loss |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        sb = r.get("synth_bio") or {}
        tr = r.get("train") or {}
        vl = f"{tr['val_loss']:.4f}" if isinstance(tr.get("val_loss"), (int, float)) else "-"
        md.append(
            f"| `{r['config']}` | {r.get('unique_non_emb_params', 0)/1e6:.2f} | "
            f"{sb.get('exact_match_acc', 0.0):.4f} | {sb.get('bits_per_param', 0.0):.6f} | "
            f"{sb.get('chance_adjusted_bits_per_param', 0.0):.6f} | {vl} |"
        )
    (out_root / "stage2b_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def run_stage2a(
    config_names: List[str],
    data_dir: Path,
    out_root: Path,
    dtype: str,
    micro_batch: int,
    grad_accum: int,
    ckpt_interval: int,
    iso_token_target: int,
    gcs_backup: Optional[str],
    drive_backup: Optional[Path],
    dry_run: bool,
) -> None:
    plan = compute_stage2a_plan(config_names, iso_token_target=iso_token_target, seq_len=512)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "stage2a_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")

    if dry_run:
        print(json.dumps(plan, indent=2))
        return

    _sync_summaries_to_drive(out_root, drive_backup, ["stage2a_plan.json"])
    meta = _read_metadata(data_dir)
    bytes_per_token = float(meta.get("bytes_per_token", 4.283266))

    for name in config_names:
        model_root = out_root / name
        done_path = model_root / "done.json"
        if done_path.exists() or _restore_from_drive(model_root, drive_backup, name):
            print(f"[Stage 2A] Skipping {name} (done.json already exists)")
            _write_stage2a_summary(out_root, config_names)
            _sync_summaries_to_drive(out_root, drive_backup, ["stage2a_summary.json", "stage2a_summary.md"])
            continue

        model_root.mkdir(parents=True, exist_ok=True)
        p = plan[name]
        sync_cmd = _build_backup_sync_cmd(model_root, gcs_backup, drive_backup, name)

        cfg = load_config(f"configs/{name}.yaml")
        _apply_common_train_cfg(
            cfg=cfg,
            exp_name="plateau",
            out_root=model_root,
            data_dir=data_dir,
            dtype=dtype,
            micro_batch=micro_batch,
            grad_accum=grad_accum,
            ckpt_interval=ckpt_interval,
            bytes_per_token=bytes_per_token,
        )
        cfg.train.max_tokens = p["max_plateau_tokens"]
        cfg.train.warmup_steps = 100
        cfg.train.decay_steps = 0
        cfg.train.eval_interval = 250
        cfg.train.diag_interval = 500
        cfg.train.iso_token_target = p["plateau_iso_token_tokens"]
        cfg.train.iso_flop_target = (
            None if p["merged_milestones"] else float(p["plateau_iso_flop_tokens"]) * float(p["train_flops_per_token"])
        )

        print(f"\n=== [Stage 2A] {name}: plateau up to {p['max_plateau_tokens']/1e6:.1f}M tokens ===")
        plateau_dir = train(cfg, resume=True, sync_cmd=sync_cmd)

        tok_ckpt = plateau_dir / "plateau_iso_token.pt"
        if not tok_ckpt.exists():
            tok_ckpt = plateau_dir / "final.pt"
        print(f"=== [Stage 2A] {name}: Iso-Token cooldown ({p['cooldown_iso_token_tokens']/1e6:.1f}M tokens) ===")
        cd_tok_dir = train(
            cfg,
            cooldown_from=tok_ckpt,
            cooldown_tokens=p["cooldown_iso_token_tokens"],
            resume=True,
            sync_cmd=sync_cmd,
            cooldown_out_name="cooldown_iso_token",
        )
        tok_metrics = _read_last_metrics(cd_tok_dir)

        if p["merged_milestones"]:
            flop_metrics = tok_metrics
        else:
            flop_ckpt = plateau_dir / "plateau_iso_flop.pt"
            if not flop_ckpt.exists():
                flop_ckpt = plateau_dir / "final.pt"
            print(f"=== [Stage 2A] {name}: Iso-FLOP cooldown ({p['cooldown_iso_flop_tokens']/1e6:.1f}M tokens) ===")
            cd_flop_dir = train(
                cfg,
                cooldown_from=flop_ckpt,
                cooldown_tokens=p["cooldown_iso_flop_tokens"],
                resume=True,
                sync_cmd=sync_cmd,
                cooldown_out_name="cooldown_iso_flop",
            )
            flop_metrics = _read_last_metrics(cd_flop_dir)

        done_payload = {
            "config": name,
            "plan": p,
            "iso_token": tok_metrics,
            "iso_flop": flop_metrics,
        }
        done_path.write_text(json.dumps(done_payload, indent=2), encoding="utf-8")
        if drive_backup is not None:
            _sync_dir_to_drive(model_root, drive_backup / name)
        _run_gcs_sync(model_root, gcs_backup, name)
        _write_stage2a_summary(out_root, config_names)
        _sync_summaries_to_drive(out_root, drive_backup, ["stage2a_summary.json", "stage2a_summary.md"])

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_stage2b(
    config_names: List[str],
    data_dir: Path,
    out_root: Path,
    dtype: str,
    micro_batch: int,
    grad_accum: int,
    ckpt_interval: int,
    epochs: int,
    max_entities: int,
    eval_batch_size: int,
    gcs_backup: Optional[str],
    drive_backup: Optional[Path],
    dry_run: bool,
) -> None:
    meta = _read_metadata(data_dir)
    train_tokens_per_epoch = int(meta.get("total_train_tokens", 920_804))
    bytes_per_token = float(meta.get("bytes_per_token", 3.268268))
    total_tokens = epochs * train_tokens_per_epoch

    if dry_run:
        print(json.dumps({
            "stage": "2B_synth_bio",
            "configs": config_names,
            "epochs": epochs,
            "train_tokens_per_epoch": train_tokens_per_epoch,
            "total_tokens": total_tokens,
            "max_entities": max_entities,
        }, indent=2))
        return

    from tokenizers import Tokenizer

    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for name in config_names:
        model_root = out_root / name
        done_path = model_root / "done.json"
        if done_path.exists() or _restore_from_drive(model_root, drive_backup, name):
            print(f"[Stage 2B] Skipping {name} (done.json already exists)")
            _write_stage2b_summary(out_root, config_names)
            _sync_summaries_to_drive(out_root, drive_backup, ["stage2b_summary.json", "stage2b_summary.md"])
            continue

        model_root.mkdir(parents=True, exist_ok=True)
        sync_cmd = _build_backup_sync_cmd(model_root, gcs_backup, drive_backup, name)
        cfg = load_config(f"configs/{name}.yaml")
        _apply_common_train_cfg(
            cfg=cfg,
            exp_name="train",
            out_root=model_root,
            data_dir=data_dir,
            dtype=dtype,
            micro_batch=micro_batch,
            grad_accum=grad_accum,
            ckpt_interval=ckpt_interval,
            bytes_per_token=bytes_per_token,
        )
        cfg.train.max_tokens = total_tokens
        cfg.train.warmup_steps = 50
        cfg.train.decay_frac = 0.15
        cfg.train.eval_interval = 100
        cfg.train.diag_interval = 200

        print(f"\n=== [Stage 2B] {name}: SynthBio {epochs} epochs ({total_tokens/1e6:.2f}M tokens) ===")
        run_dir = train(cfg, resume=True, sync_cmd=sync_cmd)
        train_metrics = _read_last_metrics(run_dir)

        ckpt = torch.load(run_dir / "final.pt", map_location=device, weights_only=False)
        model = ModelRegistry.build(cfg.model).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        acc = compute_model_accounting(model, seq_len=cfg.data.seq_len)
        tokenizer = Tokenizer.from_file(cfg.data.tokenizer_path)
        sb_metrics = evaluate_synth_bio(
            model=model,
            tokenizer=tokenizer,
            unique_non_emb_params=int(acc["unique_non_emb_params"]),
            num_entities=max_entities,
            seed=cfg.eval.synth_bio_seed,
            device=device,
            max_gen_tokens=8,
            probe_mode="completion",
            batch_size=eval_batch_size,
            precision=dtype,
            show_progress=True,
        )

        done_payload = {
            "config": name,
            "unique_non_emb_params": int(acc["unique_non_emb_params"]),
            "train": train_metrics,
            "synth_bio": sb_metrics,
        }
        done_path.write_text(json.dumps(done_payload, indent=2), encoding="utf-8")
        if drive_backup is not None:
            _sync_dir_to_drive(model_root, drive_backup / name)
        _run_gcs_sync(model_root, gcs_backup, name)
        _write_stage2b_summary(out_root, config_names)
        _sync_summaries_to_drive(out_root, drive_backup, ["stage2b_summary.json", "stage2b_summary.md"])

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable Stage 2A (FineWeb-Edu) & Stage 2B (SynthBio) runner.")
    parser.add_argument("--wave", type=str, default="wave1", choices=["wave1", "wave2", "all", "synth_bio"])
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--out-root", type=str, default="runs/stage2")
    parser.add_argument("--gcs-backup", type=str, default=None)
    parser.add_argument("--drive-backup", type=str, default=None)
    parser.add_argument("--checkpoint-interval-steps", type=int, default=250)
    parser.add_argument("--iso-token-target", type=int, default=250_000_000)
    parser.add_argument("--synth-bio-epochs", type=int, default=30)
    parser.add_argument("--synth-bio-max-entities", type=int, default=19_000)
    parser.add_argument("--synth-bio-eval-batch-size", type=int, default=128)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    drive_backup = Path(args.drive_backup) if args.drive_backup else None
    if args.wave == "synth_bio":
        data_dir = Path(args.data_dir or "data/synth_bio_20k_16k")
        run_stage2b(
            config_names=ALL_CONFIGS,
            data_dir=data_dir,
            out_root=out_root,
            dtype=args.dtype,
            micro_batch=args.micro_batch,
            grad_accum=args.grad_accum,
            ckpt_interval=args.checkpoint_interval_steps,
            epochs=args.synth_bio_epochs,
            max_entities=args.synth_bio_max_entities,
            eval_batch_size=args.synth_bio_eval_batch_size,
            gcs_backup=args.gcs_backup,
            drive_backup=drive_backup,
            dry_run=args.dry_run,
        )
    else:
        data_dir = Path(args.data_dir or "data/fineweb_edu_16k")
        configs = WAVE1_CONFIGS if args.wave == "wave1" else (WAVE2_CONFIGS if args.wave == "wave2" else ALL_CONFIGS)
        run_stage2a(
            config_names=configs,
            data_dir=data_dir,
            out_root=out_root,
            dtype=args.dtype,
            micro_batch=args.micro_batch,
            grad_accum=args.grad_accum,
            ckpt_interval=args.checkpoint_interval_steps,
            iso_token_target=args.iso_token_target,
            gcs_backup=args.gcs_backup,
            drive_backup=drive_backup,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
