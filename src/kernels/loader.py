from __future__ import annotations

import glob
import hashlib
import importlib.util
import os
import sysconfig
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional

import torch

from src.core.base_model import BaseTransformer
from src.core.kv_cache import KVCache, MELTGate
from src.core.layers import SharedWithLoRALinear

_EXT_CACHE: Optional[ModuleType] = None
_EXT_LOAD_ERROR: Optional[str] = None


def _kernels_dir() -> Path:
    return Path(__file__).resolve().parent


def _discover_python_include_dir() -> Optional[str]:
    inc = sysconfig.get_paths().get("include")
    if inc and (Path(inc) / "Python.h").exists():
        return inc
    candidates = [
        "/home/ricardo/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/include/python3.12",
        f"/usr/include/python{sysconfig.get_python_version()}",
        f"/usr/local/include/python{sysconfig.get_python_version()}",
    ]
    for cand in candidates:
        if (Path(cand) / "Python.h").exists():
            return cand
    return None


def _source_digest(paths: List[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def _target_gfx_arch() -> str:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        arch = getattr(props, "gcnArchName", "") or "gfx1030"
        return arch.split(":")[0]
    return "gfx1030"


def is_hip_available() -> bool:
    return bool(torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None)


def get_hip_load_error() -> Optional[str]:
    return _EXT_LOAD_ERROR


def load_hip_kernels(verbose: bool = False, force_rebuild: bool = False) -> Optional[ModuleType]:
    """Compile (if needed) and load the Wave32 FP16 HIP decode extension with fallback guard."""
    global _EXT_CACHE, _EXT_LOAD_ERROR
    if _EXT_CACHE is not None and not force_rebuild:
        return _EXT_CACHE

    if not is_hip_available():
        _EXT_LOAD_ERROR = "HIP/ROCm GPU device is not available."
        return None

    kdir = _kernels_dir()
    src_hip = kdir / "decode_hip.hip"
    src_cpp = kdir / "decode_runner.cpp"
    src_hdr = kdir / "decode_hip.h"
    digest = _source_digest([src_hdr, src_hip, src_cpp])
    ext_name = f"loops_decode_hip_{digest}"

    cache_root = Path(os.environ.get("TORCH_EXTENSIONS_DIR", Path.home() / ".cache" / "torch_extensions"))
    build_dir = cache_root / ext_name
    build_dir.mkdir(parents=True, exist_ok=True)

    # Fast path: reuse cached shared library if already built for this exact source digest
    if not force_rebuild:
        existing_so = sorted(build_dir.glob(f"{ext_name}*.so"))
        if existing_so:
            spec = importlib.util.spec_from_file_location(ext_name, str(existing_so[0]))
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _EXT_CACHE = mod
                _EXT_LOAD_ERROR = None
                return mod

    py_inc = _discover_python_include_dir()
    extra_includes = [str(kdir)]
    if py_inc is not None and py_inc != sysconfig.get_paths().get("include"):
        extra_includes.append(py_inc)

    gfx_arch = _target_gfx_arch()
    hip_flags = ["-O3", f"--offload-arch={gfx_arch}"]
    if gfx_arch != "gfx1032":
        hip_flags.append("--offload-arch=gfx1032")
    cpp_flags = ["-O3", "-D__HIP_PLATFORM_AMD__=1"]

    try:
        from torch.utils.cpp_extension import is_ninja_available, load

        if is_ninja_available():
            mod = load(
                name=ext_name,
                sources=[str(src_hip), str(src_cpp)],
                extra_cflags=cpp_flags,
                extra_cuda_cflags=hip_flags,
                extra_include_paths=extra_includes,
                build_directory=str(build_dir),
                verbose=verbose,
            )
            _EXT_CACHE = mod
            _EXT_LOAD_ERROR = None
            return mod

        # Fallback when ninja is not installed: use torch BuildExtension(use_ninja=False)
        from setuptools import setup
        from torch.utils.cpp_extension import BuildExtension, CUDAExtension
        from torch.utils.hipify import hipify_python

        hipify_res = hipify_python.hipify(
            project_directory=str(kdir),
            output_directory=str(build_dir),
            header_include_dirs=[],
            extra_files=[str(src_hip), str(src_cpp)],
            is_pytorch_extension=True,
        )
        hipified_sources = []
        for s in (src_hip, src_cpp):
            s_abs = os.path.abspath(str(s))
            if s_abs in hipify_res and hipify_res[s_abs].hipified_path is not None:
                hipified_sources.append(hipify_res[s_abs].hipified_path)
            else:
                hipified_sources.append(s_abs)

        ext = CUDAExtension(
            name=ext_name,
            sources=hipified_sources,
            include_dirs=extra_includes,
            extra_compile_args={"cxx": cpp_flags, "nvcc": hip_flags},
        )
        setup(
            name=ext_name,
            ext_modules=[ext],
            cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)},
            script_args=[
                "build_ext",
                "--build-lib",
                str(build_dir),
                "--build-temp",
                str(build_dir / "tmp"),
            ],
        )
        so_files = sorted(glob.glob(str(build_dir / f"{ext_name}*.so")))
        if not so_files:
            raise RuntimeError(f"HIP extension build succeeded but no .so found in {build_dir}")
        spec = importlib.util.spec_from_file_location(ext_name, so_files[0])
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to create module spec for {so_files[0]}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT_CACHE = mod
        _EXT_LOAD_ERROR = None
        return mod
    except Exception as exc:
        _EXT_LOAD_ERROR = str(exc)
        return None


def _extract_linear(mod: torch.nn.Module) -> Dict[str, Any]:
    if isinstance(mod, SharedWithLoRALinear):
        return {
            "weight": mod.shared_weight.data,
            "lora_A": mod.lora_A.data,
            "lora_B": mod.lora_B.data,
            "lora_scale": float(mod.scaling),
        }
    shared_w = getattr(mod, "shared_weight", None)
    if isinstance(shared_w, torch.Tensor):
        return {"weight": shared_w.data}
    return {"weight": mod.weight.data}


def _extract_pass_gate(pg: Optional[torch.nn.Module]) -> tuple[int, Optional[torch.Tensor], Optional[torch.Tensor]]:
    if pg is None:
        return 0, None, None
    mode = getattr(pg, "mode", "channel")
    if mode == "scalar":
        return 1, pg.scale.data, None
    if mode == "channel":
        return 2, pg.scale.data, None
    return 3, pg.scale.data, pg.shift.data


def _extract_pool(pool: torch.nn.Module) -> Dict[str, Any]:
    return {
        "w_gate": pool.w_gate.data,
        "w_up": pool.w_up.data,
        "w_down": pool.w_down.data,
    }


def _extract_moe_lora_pool(lp: torch.nn.Module) -> Dict[str, Any]:
    return {
        "gate_A": lp.gate_A.data,
        "gate_B": lp.gate_B.data,
        "up_A": lp.up_A.data,
        "up_B": lp.up_B.data,
        "down_A": lp.down_A.data,
        "down_B": lp.down_B.data,
    }


def _make_dense_step(
    attn_norm: torch.nn.Module,
    attn_mod: torch.nn.Module,
    ffn_norm: torch.nn.Module,
    ffn_mod: torch.nn.Module,
    kv_slot_idx: int,
    pass_idx: int = 0,
    melt_gate: Optional[MELTGate] = None,
    attn_gate: Optional[torch.nn.Module] = None,
    ffn_gate: Optional[torch.nn.Module] = None,
) -> Dict[str, Any]:
    gk, gv = (None, None)
    if melt_gate is not None and pass_idx > 0:
        gk_t, gv_t = melt_gate.get_gates(pass_idx)
        gk = gk_t.detach().view(-1).float().contiguous()
        gv = gv_t.detach().view(-1).float().contiguous()

    ag_mode, ag_s, ag_b = _extract_pass_gate(attn_gate)
    fg_mode, fg_s, fg_b = _extract_pass_gate(ffn_gate)
    return {
        "has_entry_router": False,
        "entry_router_w": None,
        "entry_router_bias": None,
        "entry_top_k": 0,
        "attn_norm_w": attn_norm.weight.data,
        "q_proj": _extract_linear(attn_mod.q_proj),
        "k_proj": _extract_linear(attn_mod.k_proj),
        "v_proj": _extract_linear(attn_mod.v_proj),
        "o_proj": _extract_linear(attn_mod.o_proj),
        "q_norm_w": attn_mod.q_norm.weight.data if attn_mod.q_norm is not None else None,
        "k_norm_w": attn_mod.k_norm.weight.data if attn_mod.k_norm is not None else None,
        "kv_slot_idx": kv_slot_idx,
        "pass_idx": pass_idx,
        "gate_k": gk,
        "gate_v": gv,
        "attn_gate_mode": ag_mode,
        "attn_gate_scale": ag_s,
        "attn_gate_shift": ag_b,
        "ffn_norm_w": ffn_norm.weight.data,
        "ffn_type": 0,
        "gate_proj": _extract_linear(ffn_mod.gate_proj),
        "up_proj": _extract_linear(ffn_mod.up_proj),
        "down_proj": _extract_linear(ffn_mod.down_proj),
        "ffn_gate_mode": fg_mode,
        "ffn_gate_scale": fg_s,
        "ffn_gate_shift": fg_b,
    }


def extract_runner_layer_specs(model: BaseTransformer, kv_cache: KVCache) -> List[Dict[str, Any]]:
    """Build flat LayerStep dicts covering prelude + core + coda for all 12 architectures."""
    arch = model.cfg.arch
    dtype = kv_cache.k_cache.dtype
    melt_gate = getattr(model, "melt_gate", None)
    layers: List[Dict[str, Any]] = []
    slot_idx = 0

    for block in model.prelude:
        layers.append(_make_dense_step(block.attn_norm, block.attn, block.ffn_norm, block.ffn, slot_idx, 0, melt_gate))
        slot_idx += 1

    if arch == "b0_vanilla":
        for block in model.core:
            layers.append(_make_dense_step(block.attn_norm, block.attn, block.ffn_norm, block.ffn, slot_idx, 0, melt_gate))
            slot_idx += 1

    elif arch in {"a1_local_loop", "a2_block_loop", "a3_hybrid_nested"}:
        n_prelude = len(model.prelude)
        for eff_idx, (phys_idx, pass_idx) in enumerate(model._schedule):
            block = model.core[phys_idx]
            s_idx = (n_prelude + phys_idx) if model.cfg.kv_mode == "shared_melt" else (n_prelude + eff_idx)
            a_gate = model.attn_gates[eff_idx] if model.attn_gates is not None else None
            f_gate = model.ffn_gates[eff_idx] if model.ffn_gates is not None else None
            layers.append(
                _make_dense_step(
                    block.attn_norm, block.attn, block.ffn_norm, block.ffn,
                    s_idx, pass_idx, melt_gate, a_gate, f_gate,
                )
            )
        slot_idx = n_prelude + (len(model.core) if model.cfg.kv_mode == "shared_melt" else len(model._schedule))

    elif arch == "p1_pinned_lora":
        for layer in model.core_layers:
            layers.append(_make_dense_step(layer.attn_norm, layer.attn, layer.ffn_norm, layer.ffn, slot_idx, 0, None))
            slot_idx += 1

    elif arch == "p2_parallel_ffn":
        for i, shell in enumerate(model.core_shells):
            band_idx = model._band_map[i]
            attn_mod = model.band_attns[band_idx] if model.band_attns is not None else shell.attn_priv
            shared_ffn = model.band_ffns[band_idx]
            priv_ffn = shell.ffn_priv
            ag_mode, ag_s, ag_b = _extract_pass_gate(shell.attn_gate)
            layers.append(
                {
                    "has_entry_router": False,
                    "entry_router_w": None,
                    "entry_router_bias": None,
                    "entry_top_k": 0,
                    "attn_norm_w": shell.attn_norm.weight.data,
                    "q_proj": _extract_linear(attn_mod.q_proj),
                    "k_proj": _extract_linear(attn_mod.k_proj),
                    "v_proj": _extract_linear(attn_mod.v_proj),
                    "o_proj": _extract_linear(attn_mod.o_proj),
                    "q_norm_w": attn_mod.q_norm.weight.data if attn_mod.q_norm is not None else None,
                    "k_norm_w": attn_mod.k_norm.weight.data if attn_mod.k_norm is not None else None,
                    "kv_slot_idx": slot_idx,
                    "pass_idx": 0,
                    "gate_k": None,
                    "gate_v": None,
                    "attn_gate_mode": ag_mode,
                    "attn_gate_scale": ag_s,
                    "attn_gate_shift": ag_b,
                    "ffn_norm_w": shell.ffn_norm.weight.data,
                    "ffn_type": 1,
                    "shared_gate": _extract_linear(shared_ffn.gate_proj),
                    "shared_up": _extract_linear(shared_ffn.up_proj),
                    "shared_down": _extract_linear(shared_ffn.down_proj),
                    "priv_gate": _extract_linear(priv_ffn.gate_proj),
                    "priv_up": _extract_linear(priv_ffn.up_proj),
                    "priv_down": _extract_linear(priv_ffn.down_proj),
                    "ffn_gate_mode": 0,
                    "ffn_gate_scale": None,
                    "ffn_gate_shift": None,
                }
            )
            slot_idx += 1

    elif arch == "m0_standard_moe":
        for layer in model.core_layers:
            layers.append(
                {
                    "has_entry_router": False,
                    "entry_router_w": None,
                    "entry_router_bias": None,
                    "entry_top_k": 0,
                    "attn_norm_w": layer.attn_norm.weight.data,
                    "q_proj": _extract_linear(layer.attn.q_proj),
                    "k_proj": _extract_linear(layer.attn.k_proj),
                    "v_proj": _extract_linear(layer.attn.v_proj),
                    "o_proj": _extract_linear(layer.attn.o_proj),
                    "q_norm_w": layer.attn.q_norm.weight.data if layer.attn.q_norm is not None else None,
                    "k_norm_w": layer.attn.k_norm.weight.data if layer.attn.k_norm is not None else None,
                    "kv_slot_idx": slot_idx,
                    "pass_idx": 0,
                    "gate_k": None,
                    "gate_v": None,
                    "attn_gate_mode": 0,
                    "attn_gate_scale": None,
                    "attn_gate_shift": None,
                    "ffn_norm_w": layer.ffn_norm.weight.data,
                    "ffn_type": 2,
                    "has_ffn_router": True,
                    "ffn_router_w": layer.router.gate.weight.data,
                    "ffn_router_bias": layer.router.expert_bias.data.to(dtype=dtype).contiguous(),
                    "moe_type": 0,
                    "moe_top_k": layer.router.top_k,
                    "moe_main": _extract_pool(layer.experts),
                    "ffn_gate_mode": 0,
                    "ffn_gate_scale": None,
                    "ffn_gate_shift": None,
                }
            )
            slot_idx += 1

    elif arch == "m1_shared_pool_moe":
        for blk in model.blocks:
            for t in range(blk.block_depth):
                pm = blk.pass_mods[t]
                attn_mod = blk.shared_attn if blk.shared_attn is not None else blk.layer_attns[t]
                ag_mode, ag_s, ag_b = _extract_pass_gate(pm.attn_gate)
                fg_mode, fg_s, fg_b = _extract_pass_gate(pm.ffn_gate)
                router = blk.routers[t]
                layers.append(
                    {
                        "has_entry_router": False,
                        "entry_router_w": None,
                        "entry_router_bias": None,
                        "entry_top_k": 0,
                        "attn_norm_w": pm.attn_norm.weight.data,
                        "q_proj": _extract_linear(attn_mod.q_proj),
                        "k_proj": _extract_linear(attn_mod.k_proj),
                        "v_proj": _extract_linear(attn_mod.v_proj),
                        "o_proj": _extract_linear(attn_mod.o_proj),
                        "q_norm_w": attn_mod.q_norm.weight.data if attn_mod.q_norm is not None else None,
                        "k_norm_w": attn_mod.k_norm.weight.data if attn_mod.k_norm is not None else None,
                        "kv_slot_idx": slot_idx,
                        "pass_idx": t,
                        "gate_k": None,
                        "gate_v": None,
                        "attn_gate_mode": ag_mode,
                        "attn_gate_scale": ag_s,
                        "attn_gate_shift": ag_b,
                        "ffn_norm_w": pm.ffn_norm.weight.data,
                        "ffn_type": 2,
                        "has_ffn_router": True,
                        "ffn_router_w": router.gate.weight.data,
                        "ffn_router_bias": router.expert_bias.data.to(dtype=dtype).contiguous(),
                        "moe_type": 0,
                        "moe_top_k": router.top_k,
                        "moe_main": _extract_pool(blk.experts),
                        "ffn_gate_mode": fg_mode,
                        "ffn_gate_scale": fg_s,
                        "ffn_gate_shift": fg_b,
                    }
                )
                slot_idx += 1

    elif arch in {"m2_sticky_moe", "m3_partial_sticky_moe"}:
        for blk in model.blocks:
            slot_base = slot_idx
            router = blk.router
            r_bias = router.expert_bias.data.to(dtype=dtype).contiguous()
            for t in range(blk.block_depth):
                pm = blk.pass_mods[t]
                s_idx = slot_base if model.cfg.kv_mode == "shared_melt" else (slot_base + t)
                gk, gv = (None, None)
                if melt_gate is not None and t > 0:
                    gk_t, gv_t = melt_gate.get_gates(t)
                    gk = gk_t.detach().view(-1).float().contiguous()
                    gv = gv_t.detach().view(-1).float().contiguous()
                ag_mode, ag_s, ag_b = _extract_pass_gate(pm.attn_gate)
                fg_mode, fg_s, fg_b = _extract_pass_gate(pm.ffn_gate)
                step: Dict[str, Any] = {
                    "has_entry_router": (t == 0),
                    "entry_router_w": router.gate.weight.data if t == 0 else None,
                    "entry_router_bias": r_bias if t == 0 else None,
                    "entry_top_k": router.top_k if t == 0 else 0,
                    "attn_norm_w": pm.attn_norm.weight.data,
                    "q_proj": _extract_linear(blk.shared_attn.q_proj),
                    "k_proj": _extract_linear(blk.shared_attn.k_proj),
                    "v_proj": _extract_linear(blk.shared_attn.v_proj),
                    "o_proj": _extract_linear(blk.shared_attn.o_proj),
                    "q_norm_w": blk.shared_attn.q_norm.weight.data if blk.shared_attn.q_norm is not None else None,
                    "k_norm_w": blk.shared_attn.k_norm.weight.data if blk.shared_attn.k_norm is not None else None,
                    "kv_slot_idx": s_idx,
                    "pass_idx": t,
                    "gate_k": gk,
                    "gate_v": gv,
                    "attn_gate_mode": ag_mode,
                    "attn_gate_scale": ag_s,
                    "attn_gate_shift": ag_b,
                    "ffn_norm_w": pm.ffn_norm.weight.data,
                    "ffn_type": 2,
                    "has_ffn_router": False,
                    "ffn_router_w": None,
                    "ffn_router_bias": None,
                    "moe_top_k": router.top_k,
                    "ffn_gate_mode": fg_mode,
                    "ffn_gate_scale": fg_s,
                    "ffn_gate_shift": fg_b,
                }
                if arch == "m2_sticky_moe":
                    step["moe_type"] = 0
                    step["moe_main"] = _extract_pool(blk.experts)
                elif blk.m3_mode == "parallel":
                    step["moe_type"] = 1
                    step["moe_main"] = _extract_pool(blk.shared_pool)
                    step["moe_priv"] = _extract_pool(blk.priv_pools[t])
                else:
                    step["moe_type"] = 2
                    step["moe_main"] = _extract_pool(blk.base_pool)
                    step["moe_lora"] = _extract_moe_lora_pool(blk.lora_pools[t])
                layers.append(step)
            slot_idx += 1 if model.cfg.kv_mode == "shared_melt" else blk.block_depth
    else:
        raise ValueError(f"Unsupported architecture for DecodeRunner: {arch}")

    for block in model.coda:
        layers.append(_make_dense_step(block.attn_norm, block.attn, block.ffn_norm, block.ffn, slot_idx, 0, melt_gate))
        slot_idx += 1

    return layers


def build_decode_runner(
    model: BaseTransformer,
    kv_cache: KVCache,
    use_aten_linear: bool = False,
    use_custom_attn: bool = True,
    nontemporal_lora: bool = False,
) -> Any:
    """Create a C++ DecodeRunner bound to the model's GPU weights and KVCache."""
    ext = load_hip_kernels()
    if ext is None:
        raise RuntimeError(f"HIP extension unavailable: {_EXT_LOAD_ERROR}")

    device = kv_cache.k_cache.device
    model.rope._build_cache(kv_cache.max_seq_len, device=device)
    cos_fp32 = model.rope.cos_cached.to(device=device, dtype=torch.float32).contiguous()
    sin_fp32 = model.rope.sin_cached.to(device=device, dtype=torch.float32).contiguous()
    layer_specs = extract_runner_layer_specs(model, kv_cache)

    return ext.DecodeRunner(
        model.tok_emb.weight.data,
        model.final_norm.weight.data,
        model.lm_head.weight.data,
        kv_cache.k_cache,
        kv_cache.v_cache,
        cos_fp32,
        sin_fp32,
        int(model.cfg.d_model),
        int(model.cfg.n_heads),
        int(model.cfg.n_kv_heads),
        int(model.cfg.head_dim),
        int(kv_cache.max_seq_len),
        float(model.cfg.norm_eps),
        bool(model.cfg.qk_norm),
        bool(model.cfg.kv_mode == "shared_melt"),
        bool(use_aten_linear),
        bool(use_custom_attn),
        bool(nontemporal_lora),
        layer_specs,
    )
