# SPDX-License-Identifier: Apache-2.0
"""Fused causal Conv1D (`K=4`) compute unit for `gdn_pallas`."""
from __future__ import annotations

from .config import GDNConfig


def causal_conv1d_tile(
    qkv_tile,     # [C, 1, group_conv_dim] float32
    prev_conv,    # [K - 1, 1, group_conv_dim] float32
    conv_weight,  # [K, 1, group_conv_dim] float32
    r_size,       # int32 scalar in [0, C]
    cfg: GDNConfig,
):
    """Run causal depthwise Conv1D + SiLU on one chunk tile and extract exact carry state.

    Zero dynamic VMEM slicing: uses static unrolled selection over `[0..chunk_size)`
    so Mosaic TPU compiles cleanly for arbitrary `r_size` (including partial tail tiles).
    """
    import jax
    import jax.numpy as jnp

    x_full = jnp.concatenate([prev_conv, qkv_tile], axis=0)  # [C + K - 1, 1, group_conv_dim]

    out_rows = []
    for c_idx in range(cfg.chunk_size):
        acc = x_full[c_idx] * conv_weight[0]
        for k_idx in range(1, cfg.kernel_size):
            acc = acc + x_full[c_idx + k_idx] * conv_weight[k_idx]
        out_rows.append(acc)
    qkv_silu = jax.nn.silu(jnp.stack(out_rows, axis=0))

    pk = cfg.prev_kernel_size
    new_conv = x_full[cfg.chunk_size : cfg.chunk_size + pk]
    for c_idx in range(cfg.chunk_size):
        new_conv = jnp.where(
            c_idx == r_size,
            x_full[c_idx : c_idx + pk],
            new_conv,
        )

    return qkv_silu, new_conv


__all__ = ["causal_conv1d_tile"]
