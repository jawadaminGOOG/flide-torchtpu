"""CPU-staged safetensors loader with TP sharding and FP8 quantization for TorchTPU.

Why CPU-staged: `safetensors.safe_open(..., device="tpu:0")` does not support PyTorch's
`PrivateUse1` (`tpu`) device directly. Loading each tensor slice to CPU, sharding/quantizing
on CPU (or transferring the shard only to TPU), keeps peak HBM low and supports TP=1/2/4.
"""
from __future__ import annotations

import fcntl
import inspect
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import torch

from .device import is_tpu_device
from .kernels.fp8 import FP8, quantize_rows

log = logging.getLogger("flide_torchtpu.loader")


def checkpoint_files(model_dir: str) -> list[Path]:
    d = Path(model_dir)
    index = d / "model.safetensors.index.json"
    if index.is_file():
        files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        return [d / f for f in files]
    single = d / "model.safetensors"
    if single.is_file():
        return [single]
    found = sorted(d.glob("*.safetensors"))
    if not found:
        raise FileNotFoundError(f"no safetensors weights in {model_dir}")
    return found


def split_dim(n: int, rank: int, size: int) -> slice:
    if n % size:
        raise ValueError(f"{n} heads/columns do not divide evenly over TP={size}")
    return slice(rank * n // size, (rank + 1) * n // size)


def split_kv_heads(nkv: int, rank: int, size: int) -> slice:
    """Slice KV heads for TP; replicates each KV head across rank groups when `size > nkv`."""
    if size <= nkv:
        return split_dim(nkv, rank, size)
    if size % nkv:
        raise ValueError(f"TP={size} must be a multiple of n_kv_heads={nkv} when TP > n_kv_heads")
    kv_idx = rank // (size // nkv)
    return slice(kv_idx, kv_idx + 1)


def slice_tensor(t: torch.Tensor, idx: slice | tuple[slice, ...], dim: int = 0) -> torch.Tensor:
    if isinstance(idx, tuple):
        return torch.cat([t.narrow(dim, s.start, s.stop - s.start) for s in idx], dim).contiguous()
    return t.narrow(dim, idx.start, idx.stop - idx.start).clone(memory_format=torch.contiguous_format)


def qwen35_tp_cuts(layers: Any, layer_types: list[str], rank: int, size: int) -> list[dict[str, tuple[int, Any]]]:
    """Compute per-layer TP weight slices matching `flide/backbones/qwen35/decoder.py:_tp_cuts`."""
    out = []
    for i, layer in enumerate(layers):
        mlp = layer.mlp
        part = split_dim(mlp.gate_proj.weight.shape[0], rank, size)
        cuts: dict[str, tuple[int, Any]] = {
            "mlp.gate_proj.weight": (0, part),
            "mlp.up_proj.weight": (0, part),
            "mlp.down_proj.weight": (1, part),
        }
        if layer_types[i] == "linear_attention":
            m = layer.linear_attn
            kd, vd, nv = m.key_dim, m.value_dim, m.num_v_heads
            split_dim(m.num_k_heads, rank, size)
            ks = split_dim(kd, rank, size)
            vs = split_dim(vd, rank, size)
            hs = split_dim(nv, rank, size)
            qkv = (ks, slice(kd + ks.start, kd + ks.stop), slice(2 * kd + vs.start, 2 * kd + vs.stop))
            cuts.update({
                "linear_attn.in_proj_qkv.weight": (0, qkv),
                "linear_attn.conv1d.weight": (0, qkv),
                "linear_attn.in_proj_z.weight": (0, vs),
                "linear_attn.in_proj_b.weight": (0, hs),
                "linear_attn.in_proj_a.weight": (0, hs),
                "linear_attn.A_log": (0, hs),
                "linear_attn.dt_bias": (0, hs),
                "linear_attn.out_proj.weight": (1, vs),
            })
        else:
            m = layer.self_attn
            hd = m.head_dim
            nh = m.q_proj.weight.shape[0] // (2 * hd)
            nkv = m.k_proj.weight.shape[0] // hd
            hq = split_dim(nh, rank, size)
            hk = split_kv_heads(nkv, rank, size)
            kv = slice(hk.start * hd, hk.stop * hd)
            cuts.update({
                "self_attn.q_proj.weight": (0, slice(hq.start * 2 * hd, hq.stop * 2 * hd)),
                "self_attn.k_proj.weight": (0, kv),
                "self_attn.v_proj.weight": (0, kv),
                "self_attn.o_proj.weight": (1, slice(hq.start * hd, hq.stop * hd)),
            })
        out.append(cuts)
    return out


_FP8_TARGET_RE = re.compile(
    r"(^|\.)layers\.\d+\.(mlp\.(gate_proj|up_proj|down_proj)"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
    r"|self_attn\.(q_proj|k_proj|v_proj|o_proj))\.weight$"
)


def is_fp8_target(name: str) -> bool:
    """True for Qwen3.5 decoder projections quantized in FP8 (keeps GDN gates a/b, norms, embeddings in BF16)."""
    return "visual" not in name and _FP8_TARGET_RE.search(name) is not None


def _reinit_rotary_module(rot_mod: torch.nn.Module, cfg: Any, device: torch.device) -> torch.nn.Module:
    """Re-instantiate a rotary embedding module on CPU (never leaving meta/zero `inv_freq`) and move to `device`."""
    rot_cls = type(rot_mod)
    try:
        params = set(inspect.signature(rot_cls.__init__).parameters)
    except (TypeError, ValueError):
        params = set()

    inv_b = rot_mod._buffers.get("inv_freq")
    rot_dim = int(inv_b.shape[0]) * 2 if inv_b is not None else None

    attempts: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    if cfg is not None and ("config" in params or not params):
        if "device" in params:
            attempts.append(((), {"config": cfg, "device": "cpu"}))
        attempts.append(((), {"config": cfg}))
        attempts.append(((cfg,), {}))
    if rot_dim is not None:
        attempts.append(((rot_dim,), {}))
    if cfg is not None and "config" not in params:
        attempts.append(((), {"config": cfg}))
        attempts.append(((cfg,), {}))

    last_err: Exception | None = None
    for args, kw in attempts:
        try:
            return rot_cls(*args, **kw).to(device)
        except (TypeError, AttributeError) as exc:
            last_err = exc
    if last_err is not None:
        raise last_err
    return rot_mod.to(device)


def is_vision_enabled(enable_vision: bool | None = None, *, config: Any = None) -> bool:
    """Return True when Qwen3.5 vision weights should be loaded.

    Enabled by default whenever `config` has `vision_config`, with opt-out via
    `enable_vision=False` or `FLIDE_TPU_DISABLE_VISION=1`.
    """
    if enable_vision is False:
        return False
    if enable_vision is True:
        return True
    if os.environ.get("FLIDE_TPU_DISABLE_VISION", "").strip().lower() in ("1", "true", "yes", "on"):
        return False
    if config is None:
        return True
    return getattr(config, "vision_config", None) is not None


@torch.inference_mode()
def load_qwen35_weights(
    model: torch.nn.Module,
    model_dir: str,
    device: torch.device,
    dtype: torch.dtype,
    *,
    key_map: list[tuple[str, str]] | None = None,
    skip: tuple[str, ...] = ("mtp.",),
    tp: tuple[int, int] | None = None,
    layer_types: list[str] | None = None,
    quantize_fp8: bool = False,
    shard_embed: bool = False,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], list | None]:
    """Load safetensors into `model` on `device` via CPU staging with optional TP slicing and FP8 quantization."""
    from safetensors import safe_open

    t0 = time.perf_counter()
    rules = [(re.compile(a), b) for a, b in (key_map or [])]
    layers = next(
        m for n, m in model.named_modules()
        if (n == "layers" or n.endswith(".layers")) and "visual" not in n and "mtp" not in n
        and isinstance(m, torch.nn.ModuleList)
    )
    cuts = None
    where_re = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
    embed_re = re.compile(r"(?:^|\.)embed_tokens\.weight$")
    if tp is not None and tp[1] > 1:
        assert layer_types is not None
        cuts = qwen35_tp_cuts(list(layers), layer_types, *tp)

    targets = model.state_dict(keep_vars=True)
    fp8_store: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    filled: set[str] = set()
    nbytes = 0

    lock_path = os.environ.get("FLIDE_TPU_LOAD_LOCK", "/tmp/flide_torchtpu_load.lock")
    lock_f = open(lock_path, "w") if is_tpu_device(device) else None
    if lock_f is not None:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
    try:
        for path in checkpoint_files(model_dir):
            with safe_open(str(path), framework="pt", device="cpu") as f:
                for key in f.keys():
                    name = key
                    for rx, rep in rules:
                        name = rx.sub(rep, name)
                    if name.startswith(skip) or name not in targets:
                        continue
                    t_param = targets[name]
                    src = f.get_tensor(key)
                    if src.dtype == FP8:
                        scale_key = key + "_scale"
                        scale = f.get_tensor(scale_key).float() if scale_key in f.keys() else torch.ones(src.shape[0], 1)
                        if scale.ndim == 1:
                            scale = scale.unsqueeze(1)
                        src = (src.float() * scale).to(dtype)
                    else:
                        src = src.to(dtype)

                    # Apply TP cut if active (never slice vision tower weights)
                    if cuts is not None and "visual" not in name:
                        m = where_re.search(name)
                        if m is not None:
                            li, sub = int(m.group(1)), m.group(2)
                            if li < len(cuts) and sub in cuts[li]:
                                dim, idx = cuts[li][sub]
                                src = slice_tensor(src, idx, dim)
                        elif shard_embed and tp is not None and embed_re.search(name):
                            src = slice_tensor(src, split_dim(src.shape[0], tp[0], tp[1]), 0)

                    if quantize_fp8 and is_fp8_target(name):
                        q, s = quantize_rows(src)
                        fp8_store[name] = (q.to(device), s.to(device))
                        mod_name, pn = name.rsplit(".", 1)
                        mod = model.get_submodule(mod_name)
                        setattr(mod, pn, torch.nn.Parameter(torch.empty(q.shape, dtype=dtype, device="meta"), requires_grad=False))
                        nbytes += q.numel() * q.element_size() + s.numel() * s.element_size()
                    else:
                        mod_name, pn = name.rsplit(".", 1)
                        mod = model.get_submodule(mod_name)
                        dev_t = src.to(device=device, dtype=t_param.dtype if t_param.dtype.is_floating_point else src.dtype)
                        if pn in mod._parameters:
                            setattr(mod, pn, torch.nn.Parameter(dev_t, requires_grad=False))
                        elif pn in mod._buffers:
                            mod._buffers[pn] = dev_t
                        else:
                            t_param.data.copy_(dev_t)
                        nbytes += dev_t.numel() * dev_t.element_size()
                    filled.add(name)
    finally:
        if lock_f is not None:
            fcntl.flock(lock_f, fcntl.LOCK_UN)
            lock_f.close()

    if hasattr(model, "tie_weights"):
        model.tie_weights()
    # Ensure tied lm_head is never left on meta device after CPU-staged load
    out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    in_emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if out_emb is not None and in_emb is not None and getattr(out_emb, "weight", None) is not None and out_emb.weight.is_meta:
        out_emb.weight = in_emb.weight

    # Re-instantiate rotary_emb on CPU (never torch.empty!) so inv_freq is exact float32, then move to device
    inner = getattr(model, "model", model)
    lm_mod = getattr(inner, "language_model", inner)
    reinit_rotary_mods: set[int] = set()
    if hasattr(lm_mod, "rotary_emb") and hasattr(lm_mod, "config"):
        lm_mod.rotary_emb = _reinit_rotary_module(lm_mod.rotary_emb, lm_mod.config, device)
        reinit_rotary_mods.add(id(lm_mod.rotary_emb))

    vis_mod = getattr(inner, "visual", None)
    if vis_mod is not None:
        vis_cfg = getattr(vis_mod, "config", None)
        for rot_attr in ("rotary_emb", "rotary_pos_emb"):
            vis_rot = getattr(vis_mod, rot_attr, None)
            if vis_rot is not None and any(b is not None and b.is_meta for b in vis_rot._buffers.values()):
                new_rot = _reinit_rotary_module(vis_rot, vis_cfg, device)
                setattr(vis_mod, rot_attr, new_rot)
                reinit_rotary_mods.add(id(new_rot))

    # Materialize any other remaining meta buffers on CPU with zeros before _init_weights
    for mod in model.modules():
        for bn, b in list(mod._buffers.items()):
            if b is not None and b.is_meta:
                mod._buffers[bn] = torch.zeros(b.shape, device="cpu", dtype=b.dtype)

    init_fn = getattr(model, "_init_weights", None)
    if init_fn is not None:
        for mod in model.modules():
            if getattr(mod, "_non_persistent_buffers_set", None) and next(mod.parameters(recurse=False), None) is None:
                if id(mod) in reinit_rotary_mods:
                    continue
                init_fn(mod)

    for mod in model.modules():
        for bn, b in list(mod._buffers.items()):
            if b is not None and b.device != device:
                mod._buffers[bn] = b.to(device)

    # Update head counts on TP-sharded linear_attn modules
    if tp is not None and tp[1] > 1:
        size = tp[1]
        for i, layer in enumerate(layers):
            if layer_types[i] == "linear_attention":
                m = layer.linear_attn
                m.num_k_heads //= size
                m.num_v_heads //= size
                m.key_dim //= size
                m.value_dim //= size
                m.conv_dim = 2 * m.key_dim + m.value_dim

    dt = time.perf_counter() - t0
    log.info("loaded %.2f GB onto %s in %.1fs (tp=%s, fp8=%s)", nbytes / 1e9, device, dt, tp, quantize_fp8)
    return fp8_store, cuts
