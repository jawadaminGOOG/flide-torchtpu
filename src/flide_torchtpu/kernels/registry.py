# SPDX-License-Identifier: Apache-2.0
"""Central TorchTPU custom-op registry for `flide_torchtpu` Mosaic Pallas kernels.

Manages lazy registration, fake-tensor shape binding, and thread-safe caching of
`torch_tpu._internal.pallas.jax_op` custom ops keyed by
`(kernel_name, geometry, mark_dtype, donate_pools, backend)`.

All experimental prefix-tree kernels (`gdn_pallas`, `paged_3span_attention`) are
self-contained inside `flide_torchtpu` with zero runtime dependency on `vllm_torchtpu`.
"""
from __future__ import annotations

import dataclasses
import inspect
import threading
from typing import Any, Callable

_REGISTRY_LOCK = threading.Lock()


@dataclasses.dataclass(frozen=True)
class KernelRegistration:
    """Metadata record for one registered TorchTPU custom op."""

    kernel_name: str
    op_name: str
    backend: str
    geometry: tuple[Any, ...]
    mark_dtype: str
    donate_pools: bool
    donate_argnums: tuple[int, ...]
    op: Callable[..., Any]


_KERNEL_REGISTRY: dict[tuple[str, tuple[Any, ...], str, bool, str], KernelRegistration] = {}


def register_tpu_kernel(
    kernel_name: str,
    geometry: tuple[Any, ...],
    *,
    op_name: str,
    fn: Callable[..., Any],
    fake_fn: Callable[..., Any],
    mark_dtype: str = "fp32",
    donate_pools: bool = False,
    donate_argnums: tuple[int, ...] = (),
    backend: str = "pallas",
) -> Callable[..., Any]:
    """Register and cache a `torch_tpu._internal.pallas.jax_op` custom op.

    Never passes `donate_argnums` for eager ops (`donate_pools=False`).
    """
    key = (str(kernel_name), tuple(geometry), str(mark_dtype), bool(donate_pools), str(backend))
    cached = _KERNEL_REGISTRY.get(key)
    if cached is not None:
        return cached.op

    with _REGISTRY_LOCK:
        cached = _KERNEL_REGISTRY.get(key)
        if cached is not None:
            return cached.op

        from torch_tpu._internal import pallas

        jax_op_kw: dict[str, Any] = {}
        effective_donate: tuple[int, ...] = ()
        if donate_pools and donate_argnums:
            try:
                jax_op_params = inspect.signature(pallas.jax_op).parameters
            except (TypeError, ValueError):
                jax_op_params = {}
            if "donate_argnums" in jax_op_params:
                effective_donate = tuple(int(i) for i in donate_argnums)
                jax_op_kw["donate_argnums"] = effective_donate

        eff_op_name = f"{op_name}_donated" if (donate_pools and not op_name.endswith("_donated")) else op_name
        op = pallas.jax_op(eff_op_name, fn, **jax_op_kw)
        op.register_fake(fake_fn)

        _KERNEL_REGISTRY[key] = KernelRegistration(
            kernel_name=str(kernel_name),
            op_name=eff_op_name,
            backend=str(backend),
            geometry=tuple(geometry),
            mark_dtype=str(mark_dtype),
            donate_pools=bool(donate_pools),
            donate_argnums=effective_donate,
            op=op,
        )
        return op


def get_kernel_backend_info() -> dict[str, Any]:
    """Return backend capability and zero-dependency status for `flide_torchtpu` TPU kernels."""
    has_jax = False
    has_pallas_tpu = False
    has_torch_tpu_pallas = False
    try:
        import jax  # noqa: F401
        has_jax = True
        from jax.experimental import pallas as pl  # noqa: F401
        from jax.experimental.pallas import tpu as pltpu  # noqa: F401
        has_pallas_tpu = True
    except Exception:
        pass
    try:
        from torch_tpu._internal import pallas as _tpallas  # noqa: F401
        has_torch_tpu_pallas = hasattr(_tpallas, "jax_op")
    except Exception:
        pass

    return {
        "native_kernels": ("gdn_pallas", "paged_3span_attention", "fork_attention"),
        "default_tree_gdn_backend": "pallas",
        "vllm_torchtpu_required": False,
        "has_jax": has_jax,
        "has_pallas_tpu": has_pallas_tpu,
        "has_torch_tpu_pallas": has_torch_tpu_pallas,
        "registered_count": len(_KERNEL_REGISTRY),
    }


def list_registered_kernels() -> list[dict[str, Any]]:
    """Return sorted metadata dicts for all currently registered TPU custom ops."""
    with _REGISTRY_LOCK:
        regs = sorted(_KERNEL_REGISTRY.values(), key=lambda r: (r.kernel_name, r.op_name))
    return [
        {
            "kernel_name": r.kernel_name,
            "op_name": r.op_name,
            "backend": r.backend,
            "geometry": r.geometry,
            "mark_dtype": r.mark_dtype,
            "donate_pools": r.donate_pools,
            "donate_argnums": r.donate_argnums,
        }
        for r in regs
    ]


def register_tpu_kernels(
    gdn_geometries: list[dict[str, Any]] | None = None,
    paged_attn_geometries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Pre-register requested native TPU kernel geometries and return backend info.

    Can be called with empty geometries to query backend availability without importing
    `torch_tpu` on CPU-only hosts.
    """
    registered: list[str] = []
    if gdn_geometries:
        from .gdn_pallas.wrapper import get_tpu_gdn_pallas_op

        for spec in gdn_geometries:
            get_tpu_gdn_pallas_op(
                int(spec["n_kq"]),
                int(spec["n_v"]),
                int(spec["d_k"]),
                int(spec["d_v"]),
                int(spec.get("kernel_size", 4)),
                snapshot_every=int(spec.get("snapshot_every", 0)),
                mark_dtype=str(spec.get("mark_dtype", "fp32")),
                donate_pools=bool(spec.get("donate_pools", False)),
            )
            registered.append(
                f"gdn_pallas:{spec['n_kq']}x{spec['n_v']}x{spec['d_k']}x{spec['d_v']}"
            )

    if paged_attn_geometries:
        from .fork_attention_paged import get_tpu_paged_3span_attn_op

        for spec in paged_attn_geometries:
            get_tpu_paged_3span_attn_op(
                int(spec["hq"]),
                int(spec["hkv"]),
                int(spec["head_dim"]),
                float(spec["scaling"]),
            )
            registered.append(
                f"paged_3span_attention:{spec['hq']}x{spec['hkv']}x{spec['head_dim']}"
            )

    info = get_kernel_backend_info()
    info["newly_registered"] = registered
    info["kernels"] = list_registered_kernels()
    return info


def clear_kernel_registry() -> None:
    """Clear all cached registrations (intended for unit tests)."""
    with _REGISTRY_LOCK:
        _KERNEL_REGISTRY.clear()


__all__ = [
    "KernelRegistration",
    "clear_kernel_registry",
    "get_kernel_backend_info",
    "list_registered_kernels",
    "register_tpu_kernel",
    "register_tpu_kernels",
]
