from __future__ import annotations

import argparse
import gc
import json
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

import src.models  # noqa: F401
from src.bench.run_stage0_matrix import DEFAULT_MATRIX_CONFIGS
from src.core.config import load_config
from src.train import train


def _load_profile_map(profile_path: Path) -> Dict[str, Dict[str, Any]]:
    if not profile_path.exists():
        return {}
    rows = json.loads(profile_path.read_text(encoding="utf-8"))
    return {r["config"]: r for r in rows}


def _extract_final_summary(
    cfg_name: str,
    run_dir: Path,
    profile_row: Optional[Dict[str, Any]],
    status: str,
    error_msg: Optional[str] = None,
) -> Dict[str, Any]:
    acc_path = run_dir / "accounting.json"
    metrics_path = run_dir / "metrics.jsonl"

    acc = json.loads(acc_path.read_text(encoding="utf-8")) if acc_path.exists() else {}
    records = (
        [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if metrics_path.exists()
        else []
    )

    last = records[-1] if records else {}
    diag = last.get("diagnostics") or {}
    grad_cos = diag.get("shared_grad_cosine_sim") or {}
    branch_ratio = diag.get("branch_norm_ratio") or {}
    router_stats = diag.get("router_stats") or {}
    pg_stats = diag.get("pass_gate_stats") or {}

    tok_rates = [r["tok_per_sec"] for r in records[2:] if r.get("tok_per_sec")] or [
        r["tok_per_sec"] for r in records if r.get("tok_per_sec")
    ]
    mean_tok_s = (sum(tok_rates) / len(tok_rates)) if tok_rates else (profile_row["train_tok_s"] if profile_row else 0.0)
    peak_vram_mb = max((r.get("peak_vram_mb", 0.0) for r in records), default=(profile_row["peak_vram_mb"] if profile_row else 0.0))

    return {
        "config": cfg_name,
        "status": status,
        "error": error_msg,
        "micro_batch": profile_row["micro_batch"] if profile_row else 8,
        "grad_accum": profile_row["grad_accum"] if profile_row else 16,
        "unique_M": round(acc.get("unique_non_emb_params", 0) / 1e6, 2),
        "active_M": round(acc.get("active_non_emb_params", 0) / 1e6, 2),
        "train_flops_per_token": acc.get("train_flops_per_token", 0),
        "train_tok_s": round(mean_tok_s, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "scaler_skips": last.get("scaler_skips", 0),
        "final_step": last.get("step", 0),
        "train_loss": last.get("train_loss"),
        "val_loss": last.get("val_loss"),
        "val_bpb": last.get("val_bpb"),
        "val_ppl": last.get("val_ppl"),
        "grad_cos_mean": grad_cos.get("mean_cosine_sim"),
        "grad_cos_min": grad_cos.get("min_cosine_sim"),
        "branch_norm_ratio": branch_ratio.get("mean_ratio"),
        "router_entropy": router_stats.get("mean_entropy"),
        "router_max_mean_load": router_stats.get("max_to_mean_load"),
        "router_min_frac": router_stats.get("min_expert_frac"),
        "router_max_frac": router_stats.get("max_expert_frac"),
        "expert_bias_norm": router_stats.get("expert_bias_norm"),
        "pass_gate_min": pg_stats.get("min"),
        "pass_gate_max": pg_stats.get("max"),
        "pass_gate_mean": pg_stats.get("mean"),
    }


def _write_summary_markdown(rows: List[Dict[str, Any]], out_md: Path) -> None:
    a1_row = next((r for r in rows if r["config"] == "a1_local_3x"), None)
    c_ref = (a1_row["train_flops_per_token"] * 500_000_000.0) if (a1_row and a1_row["train_flops_per_token"]) else 0.0

    lines: List[str] = []
    lines.append("# Stage 1 TinyStories Stability & Diagnostics Summary\n")
    lines.append("## 1. Throughput, VRAM & Stage 2 Time Projections\n")
    lines.append("| config | mb | ga | train_tok/s | peak_vram_mb | scaler_skips | iso_token_500M_hrs | iso_flop_tokens_M | iso_flop_hrs |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    for r in rows:
        tok_s = max(1e-6, float(r["train_tok_s"]))
        iso_tok_hrs = (500_000_000.0 / tok_s) / 3600.0
        fpt = float(r["train_flops_per_token"] or 0.0)
        if c_ref > 0 and fpt > 0:
            iso_flop_tok = c_ref / fpt
            iso_flop_hrs = (iso_flop_tok / tok_s) / 3600.0
            iso_flop_tok_m = iso_flop_tok / 1e6
        else:
            iso_flop_tok_m = 500.0
            iso_flop_hrs = iso_tok_hrs
        lines.append(
            f"| `{r['config']}` | {r['micro_batch']} | {r['grad_accum']} | {r['train_tok_s']:.1f} | "
            f"{r['peak_vram_mb']:.1f} | {r['scaler_skips']} | {iso_tok_hrs:.2f} | {iso_flop_tok_m:.1f} | {iso_flop_hrs:.2f} |"
        )

    lines.append("\n## 2. TinyStories Quality & Health (Step 230)\n")
    lines.append("| config | unique_M | active_M | val_loss | val_bpb | val_ppl | grad_cos (mean/min) | branch_ratio | router_max_mean | status |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |")

    def _fmt(val: Optional[float], fmt: str = ".4f") -> str:
        return f"{val:{fmt}}" if isinstance(val, (int, float)) else "-"

    for r in rows:
        cos_str = (
            f"{_fmt(r['grad_cos_mean'], '.3f')} / {_fmt(r['grad_cos_min'], '.3f')}"
            if r["grad_cos_mean"] is not None
            else "-"
        )
        lines.append(
            f"| `{r['config']}` | {r['unique_M']:.2f} | {r['active_M']:.2f} | {_fmt(r['val_loss'])} | "
            f"{_fmt(r['val_bpb'])} | {_fmt(r['val_ppl'], '.2f')} | {cos_str} | "
            f"{_fmt(r['branch_norm_ratio'], '.3f')} | {_fmt(r['router_max_mean_load'], '.3f')} | {r['status']} |"
        )

    lines.append("\n## 3. Diagnostic Flags Before Stage 2\n")
    flags: List[str] = []
    for r in rows:
        name = r["config"]
        if r["status"] != "ok":
            flags.append(f"- **{name}**: FAILED (`{r['error']}`)")
        if r["router_max_mean_load"] is not None and r["router_max_mean_load"] > 1.35:
            flags.append(f"- **{name}**: `max_to_mean_load = {r['router_max_mean_load']:.3f} > 1.35` (router bias update rate may need tuning)")
        if r["grad_cos_mean"] is not None and r["grad_cos_mean"] < 0.0:
            flags.append(f"- **{name}**: negative `shared_grad_cosine_sim = {r['grad_cos_mean']:.3f}` (cross-depth gradient conflict)")
        if r["branch_norm_ratio"] is not None and (r["branch_norm_ratio"] < 0.01 or r["branch_norm_ratio"] > 10.0):
            flags.append(f"- **{name}**: `branch_norm_ratio = {r['branch_norm_ratio']:.4f}` (branch collapse or explosion)")
        if r["pass_gate_min"] is not None and (r["pass_gate_min"] < 0.05 or r["pass_gate_max"] > 10.0):
            flags.append(f"- **{name}**: `pass_gate` range `[{r['pass_gate_min']:.3f}, {r['pass_gate_max']:.3f}]`")
    if not flags:
        flags.append("- None! All 12 models passed stability, router load balance, gradient cosine, and branch-ratio checks cleanly.")
    lines.extend(flags)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 12-model Stage 1 TinyStories stability & diagnostics sweep.")
    parser.add_argument("--data-dir", type=str, default="data/tinystories_16k")
    parser.add_argument("--profile-json", type=str, default="runs/stage1_profile.json")
    parser.add_argument("--out-dir", type=str, default="runs/stage1")
    parser.add_argument("--max-tokens", type=int, default=15_073_280)
    args = parser.parse_args()

    meta_path = Path(args.data_dir) / "meta.json"
    bytes_per_token = 3.724212
    if meta_path.exists():
        bytes_per_token = float(json.loads(meta_path.read_text(encoding="utf-8")).get("bytes_per_token", bytes_per_token))

    profile_map = _load_profile_map(Path(args.profile_json))
    summaries: List[Dict[str, Any]] = []

    for cfg_path in DEFAULT_MATRIX_CONFIGS:
        cfg_name = Path(cfg_path).stem
        prof = profile_map.get(cfg_name)
        mb = int(prof["micro_batch"]) if prof else 8
        ga = int(prof["grad_accum"]) if prof else 16

        overrides = [
            f"data.data_dir={args.data_dir}",
            "data.seq_len=512",
            "data.seed=42",
            f"train.output_dir={args.out_dir}",
            f"train.exp_name={cfg_name}",
            "train.precision=fp16",
            f"train.micro_batch_size={mb}",
            f"train.grad_accum_steps={ga}",
            f"train.max_tokens={args.max_tokens}",
            "train.lr=6.0e-4",
            "train.min_lr=6.0e-5",
            "train.warmup_steps=25",
            "train.decay_steps=50",
            "train.eval_interval=50",
            "train.eval_batches=20",
            "train.diag_interval=50",
            "train.log_interval=10",
            "train.save_final_ckpt_only=true",
            "train.seed=42",
            f"eval.bytes_per_token={bytes_per_token}",
        ]

        print(f"\n=== Stage 1: {cfg_name} (mb={mb}, ga={ga}) ===", flush=True)
        run_dir = Path(args.out_dir) / cfg_name
        status = "ok"
        err_msg = None
        try:
            cfg = load_config(cfg_path, overrides=overrides)
            run_dir = train(cfg)
        except Exception as exc:
            status = "failed"
            err_msg = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        row = _extract_final_summary(cfg_name, run_dir, prof, status, err_msg)
        summaries.append(row)
        print(
            f"Done {cfg_name}: status={status}, val_loss={row['val_loss']}, "
            f"val_bpb={row['val_bpb']}, tok/s={row['train_tok_s']}",
            flush=True,
        )

        # Save incremental summary after each model
        Path("runs/stage1_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
        _write_summary_markdown(summaries, Path("runs/stage1_summary.md"))


if __name__ == "__main__":
    main()
