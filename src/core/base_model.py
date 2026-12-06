from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Type

import torch
import torch.nn as nn

from .config import ModelConfig
from .kv_cache import KVCache


@dataclass
class ModelOutput:
    logits: torch.Tensor
    loss: Optional[torch.Tensor] = None
    aux_loss: Optional[torch.Tensor] = None
    diagnostics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionStep:
    name: str
    module: nn.Module
    pass_idx: int = 0
    block_idx: int = 0
    active_fraction: float = 1.0
    is_embedding: bool = False
    is_attention: bool = False
    n_heads: int = 0
    n_kv_heads: int = 0
    head_dim: int = 0
    kv_slot_idx: int = 0
    reroute_miss_rate: float = 0.0


class ModelRegistry:
    """Global registry mapping architecture names to BaseTransformer subclasses."""

    _registry: Dict[str, Type["BaseTransformer"]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[Type["BaseTransformer"]], Type["BaseTransformer"]]:
        def decorator(model_cls: Type["BaseTransformer"]) -> Type["BaseTransformer"]:
            if name in cls._registry and cls._registry[name] is not model_cls:
                raise ValueError(f"Model architecture '{name}' is already registered")
            cls._registry[name] = model_cls
            return model_cls

        return decorator

    @classmethod
    def get(cls, name: str) -> Type["BaseTransformer"]:
        if name not in cls._registry:
            available = ", ".join(sorted(cls._registry.keys()))
            raise KeyError(f"Unknown model architecture '{name}'. Available: [{available}]")
        return cls._registry[name]

    @classmethod
    def build(cls, cfg: ModelConfig) -> "BaseTransformer":
        model_cls = cls.get(cfg.arch)
        return model_cls(cfg)

    @classmethod
    def list_models(cls) -> List[str]:
        return sorted(cls._registry.keys())


def register_model(name: str) -> Callable[[Type["BaseTransformer"]], Type["BaseTransformer"]]:
    return ModelRegistry.register(name)


def build_model(cfg: ModelConfig) -> "BaseTransformer":
    return ModelRegistry.build(cfg)


class BaseTransformer(nn.Module, ABC):
    """Abstract base class for all Phase 1 and Phase 2 transformer architectures."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

    @abstractmethod
    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
    ) -> ModelOutput:
        raise NotImplementedError

    @abstractmethod
    def forward_step(
        self,
        token_id: torch.Tensor,
        pos: int,
        kv_cache: KVCache,
    ) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def iter_execution_trace(self) -> Iterable[ExecutionStep]:
        raise NotImplementedError

    @abstractmethod
    def create_kv_cache(
        self,
        batch_size: int = 1,
        max_seq_len: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> KVCache:
        raise NotImplementedError

    @abstractmethod
    def num_effective_layers(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def num_physical_layers(self) -> int:
        raise NotImplementedError
