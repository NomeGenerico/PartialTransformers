from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import yaml


@dataclass
class ModelConfig:
    arch: str = "b0_vanilla"
    vocab_size: int = 16384
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int = 2
    d_ff: int = 1408
    n_prelude_layers: int = 1
    n_core_layers: int = 4
    n_coda_layers: int = 1
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    tie_embeddings: bool = True
    qk_norm: bool = True
    dropout: float = 0.0
    kv_mode: str = "separate"  # "separate" | "shared_melt"
    diff_mode: str = "none"  # "none" | "gates" | "lora"
    attn_mode: str = "per_layer"  # "per_layer" | "block_shared"
    init_std: float = 0.02

    # Track A (Looped Dense)
    r1: int = 1
    r2: int = 1
    gate_mode: str = "channel"  # "scalar" | "channel" | "film"
    gate_init: float = 1.0

    # Track P (Partial Cross-Layer Sharing)
    n_bands: int = 3
    n_effective_core_layers: int = 12
    lora_rank: int = 16
    lora_alpha: Optional[float] = None
    share_o_proj: bool = True
    shared_ffn_ratio: float = 0.50
    d_ff_shared: Optional[int] = None
    d_ff_priv: Optional[int] = None

    # Track M (Standard, Shared-Pool, Sticky & Partially-Shared Sticky MoE)
    n_experts: int = 8
    top_k: int = 2
    block_depth: int = 4
    d_exp: int = 256
    d_exp_shared: Optional[int] = None
    d_exp_priv: Optional[int] = None
    m3_mode: str = "parallel"  # "parallel" | "lora"
    expert_lora_rank: int = 8
    aux_loss_coef: float = 0.01
    use_aux_free_balancing: bool = True
    router_bias_lr: float = 1e-3
    n_shared_always: int = 0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        if self.kv_mode not in {"separate", "shared_melt"}:
            raise ValueError(f"Unsupported kv_mode: {self.kv_mode}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


@dataclass
class DataConfig:
    data_dir: str = "data/shards"
    tokenizer_path: str = "data/tokenizer_16k.json"
    seq_len: int = 512
    seed: int = 42


@dataclass
class TrainConfig:
    exp_name: str = "base"
    output_dir: str = "runs"
    precision: str = "fp16"  # "fp16" | "bf16" | "fp32"
    micro_batch_size: int = 8
    grad_accum_steps: int = 16
    max_tokens: int = 500_000_000
    iso_flop_target: Optional[float] = None
    iso_token_target: Optional[int] = None
    lr: float = 6e-4
    min_lr: float = 0.0
    warmup_frac: float = 0.02
    decay_frac: float = 0.15
    warmup_steps: Optional[int] = None
    decay_steps: Optional[int] = None
    save_final_ckpt_only: bool = False
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    adam_eps: float = 1e-8
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_batches: int = 20
    log_interval: int = 10
    diag_interval: int = 500
    ckpt_interval: int = 1000
    seed: int = 42
    target_non_emb: int = 16_915_712
    param_budget_tol: float = 0.02
    enforce_param_budget: bool = False


@dataclass
class EvalConfig:
    val_batches: int = 50
    bytes_per_token: float = 4.0
    synth_bio_num_entities: int = 1000
    synth_bio_seed: int = 1234


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


def _deep_merge(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for k, v in update.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def _load_yaml_with_inheritance(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in config {path}")
    base_ref = raw.pop("base", None)
    if base_ref is not None:
        base_path = Path(base_ref)
        if not base_path.is_absolute():
            base_path = (path.parent / base_path).resolve()
        base_dict = _load_yaml_with_inheritance(base_path)
        return _deep_merge(base_dict, raw)
    return raw


def _parse_override_value(raw_val: str) -> Any:
    return yaml.safe_load(raw_val)


def _apply_overrides(cfg_dict: Dict[str, Any], overrides: Iterable[str]) -> Dict[str, Any]:
    out = dict(cfg_dict)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got: {item}")
        key_path, raw_val = item.split("=", 1)
        parts = key_path.strip().split(".")
        cur = out
        for p in parts[:-1]:
            if p not in cur or not isinstance(cur[p], dict):
                cur[p] = {}
            cur = cur[p]
        cur[parts[-1]] = _parse_override_value(raw_val.strip())
    return out


def config_to_dict(cfg: ExperimentConfig) -> Dict[str, Any]:
    return asdict(cfg)


def load_config(path: str | Path, overrides: Optional[Iterable[str]] = None) -> ExperimentConfig:
    cfg_path = Path(path).resolve()
    raw = _load_yaml_with_inheritance(cfg_path)
    if overrides:
        raw = _apply_overrides(raw, overrides)

    return ExperimentConfig(
        model=ModelConfig(**(raw.get("model") or {})),
        data=DataConfig(**(raw.get("data") or {})),
        train=TrainConfig(**(raw.get("train") or {})),
        eval=EvalConfig(**(raw.get("eval") or {})),
    )


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config_to_dict(cfg), f, sort_keys=False)
