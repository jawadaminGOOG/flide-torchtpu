# SPDX-License-Identifier: Apache-2.0
"""HBM/VMEM layout packing and scratch allocation helpers for `gdn_pallas`."""
from __future__ import annotations

from .config import GDNConfig


def pack_qkv_for_groups(qkv, cfg: GDNConfig):
    """Pack `[T, conv_dim]` -> `[num_hg, T_pad, 1, group_conv_dim]` float32 with tail chunk padding."""
    import jax.numpy as jnp

    T = int(qkv.shape[0])
    pad_t = cfg.chunk_size
    qkv_f = jnp.pad(qkv.astype(jnp.float32), ((0, pad_t), (0, 0)))
    T_pad = T + pad_t
    kd = cfg.key_dim
    num_hg = cfg.num_head_groups
    kq_g = cfg.kq_per_group
    hg = int(cfg.head_group)
    pad_dk = cfg.d_k_pad - cfg.d_k
    pad_dv = cfg.d_v_pad - cfg.d_v

    q = qkv_f[:, :kd].reshape(T_pad, num_hg, kq_g, cfg.d_k)
    k = qkv_f[:, kd : 2 * kd].reshape(T_pad, num_hg, kq_g, cfg.d_k)
    v = qkv_f[:, 2 * kd :].reshape(T_pad, num_hg, hg, cfg.d_v)
    if pad_dk:
        q = jnp.pad(q, ((0, 0), (0, 0), (0, 0), (0, pad_dk)))
        k = jnp.pad(k, ((0, 0), (0, 0), (0, 0), (0, pad_dk)))
    if pad_dv:
        v = jnp.pad(v, ((0, 0), (0, 0), (0, 0), (0, pad_dv)))

    q_flat = jnp.swapaxes(q, 0, 1).reshape(num_hg, T_pad, 1, cfg.group_q_dim)
    k_flat = jnp.swapaxes(k, 0, 1).reshape(num_hg, T_pad, 1, cfg.group_q_dim)
    v_flat = jnp.swapaxes(v, 0, 1).reshape(num_hg, T_pad, 1, cfg.group_v_dim)
    return jnp.concatenate([q_flat, k_flat, v_flat], axis=-1)


def pack_gates_for_groups(x, cfg: GDNConfig):
    """Pack `[T, n_v]` -> `[num_hg, T_pad, 1, head_group_pad]` float32."""
    import jax.numpy as jnp

    T = int(x.shape[0])
    pad_t = cfg.chunk_size
    T_pad = T + pad_t
    num_hg = cfg.num_head_groups
    hg = int(cfg.head_group)
    pad_h = cfg.head_group_pad - hg

    x_f = jnp.pad(x.astype(jnp.float32), ((0, pad_t), (0, 0)))
    x_g = jnp.swapaxes(x_f.reshape(T_pad, num_hg, hg), 0, 1)  # [num_hg, T_pad, hg]
    if pad_h:
        x_g = jnp.pad(x_g, ((0, 0), (0, 0), (0, pad_h)))
    return x_g[:, :, None, :]


def pack_conv_weight_for_groups(conv_weight, cfg: GDNConfig):
    """Pack `[conv_dim, 1, K]` -> `[num_hg, K, 1, group_conv_dim]` float32."""
    import jax.numpy as jnp

    w = conv_weight[:, 0, :].astype(jnp.float32).T  # [K, conv_dim]
    K = cfg.kernel_size
    kd = cfg.key_dim
    num_hg = cfg.num_head_groups
    kq_g = cfg.kq_per_group
    hg = int(cfg.head_group)
    pad_dk = cfg.d_k_pad - cfg.d_k
    pad_dv = cfg.d_v_pad - cfg.d_v

    wq = w[:, :kd].reshape(K, num_hg, kq_g, cfg.d_k)
    wk = w[:, kd : 2 * kd].reshape(K, num_hg, kq_g, cfg.d_k)
    wv = w[:, 2 * kd :].reshape(K, num_hg, hg, cfg.d_v)
    if pad_dk:
        wq = jnp.pad(wq, ((0, 0), (0, 0), (0, 0), (0, pad_dk)))
        wk = jnp.pad(wk, ((0, 0), (0, 0), (0, 0), (0, pad_dk)))
    if pad_dv:
        wv = jnp.pad(wv, ((0, 0), (0, 0), (0, 0), (0, pad_dv)))

    wq_g = jnp.swapaxes(wq, 0, 1).reshape(num_hg, K, 1, cfg.group_q_dim)
    wk_g = jnp.swapaxes(wk, 0, 1).reshape(num_hg, K, 1, cfg.group_q_dim)
    wv_g = jnp.swapaxes(wv, 0, 1).reshape(num_hg, K, 1, cfg.group_v_dim)
    return jnp.concatenate([wq_g, wk_g, wv_g], axis=-1)


def pack_head_vec_for_groups(vec, cfg: GDNConfig):
    """Pack `[n_v]` -> `[num_hg, 1, head_group_pad]` float32."""
    import jax.numpy as jnp

    num_hg = cfg.num_head_groups
    hg = int(cfg.head_group)
    pad_h = cfg.head_group_pad - hg
    v = vec.astype(jnp.float32).reshape(num_hg, 1, hg)
    if pad_h:
        v = jnp.pad(v, ((0, 0), (0, 0), (0, pad_h)))
    return v


def pack_conv_pool_for_groups(conv_pool, cfg: GDNConfig):
    """Prepare `conv_pool` `[pool_size, K-1, conv_dim]` for Pallas HBM DMA.

    When `cfg.zero_copy_conv_pool` is True (all real TPU models where `d_k` and `d_v`
    are multiples of 128), returns a **zero-copy** view `[pool_size, K-1, 1, conv_dim]`
    so `donate_argnums` aliases `conv_pool` directly in HBM without full-pool copies.
    Otherwise falls back to padded `[pool_size, num_hg, K-1, 1, group_conv_dim]`.
    """
    import jax.numpy as jnp

    pool_size = int(conv_pool.shape[0])
    pk = cfg.prev_kernel_size
    if cfg.zero_copy_conv_pool:
        return conv_pool.reshape(pool_size, pk, 1, cfg.conv_dim)

    kd = cfg.key_dim
    num_hg = cfg.num_head_groups
    kq_g = cfg.kq_per_group
    hg = int(cfg.head_group)
    pad_dk = cfg.d_k_pad - cfg.d_k
    pad_dv = cfg.d_v_pad - cfg.d_v

    cp = conv_pool.astype(jnp.float32)
    cq = cp[:, :, :kd].reshape(pool_size, pk, num_hg, kq_g, cfg.d_k)
    ck = cp[:, :, kd : 2 * kd].reshape(pool_size, pk, num_hg, kq_g, cfg.d_k)
    cv = cp[:, :, 2 * kd :].reshape(pool_size, pk, num_hg, hg, cfg.d_v)
    if pad_dk:
        cq = jnp.pad(cq, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad_dk)))
        ck = jnp.pad(ck, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad_dk)))
    if pad_dv:
        cv = jnp.pad(cv, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad_dv)))

    cq_g = jnp.swapaxes(cq, 1, 2).reshape(pool_size, num_hg, pk, 1, cfg.group_q_dim)
    ck_g = jnp.swapaxes(ck, 1, 2).reshape(pool_size, num_hg, pk, 1, cfg.group_q_dim)
    cv_g = jnp.swapaxes(cv, 1, 2).reshape(pool_size, num_hg, pk, 1, cfg.group_v_dim)
    return jnp.concatenate([cq_g, ck_g, cv_g], axis=-1)


def unpack_conv_pool_from_groups(conv_pool_res, cfg: GDNConfig, out_dtype):
    """Unpack Pallas `conv_pool` result back to `[pool_size, K-1, conv_dim]` (zero-copy when 128-aligned)."""
    import jax.numpy as jnp

    pool_size = int(conv_pool_res.shape[0])
    pk = cfg.prev_kernel_size
    if cfg.zero_copy_conv_pool:
        out = conv_pool_res.reshape(pool_size, pk, cfg.conv_dim)
        return out if out.dtype == out_dtype else out.astype(out_dtype)

    num_hg = cfg.num_head_groups
    kq_g = cfg.kq_per_group
    hg = int(cfg.head_group)
    gq = cfg.group_q_dim

    flat = conv_pool_res[:, :, :, 0, :]
    cq = flat[:, :, :, :gq].reshape(pool_size, num_hg, pk, kq_g, cfg.d_k_pad)[..., : cfg.d_k]
    ck = flat[:, :, :, gq : 2 * gq].reshape(pool_size, num_hg, pk, kq_g, cfg.d_k_pad)[..., : cfg.d_k]
    cv = flat[:, :, :, 2 * gq :].reshape(pool_size, num_hg, pk, hg, cfg.d_v_pad)[..., : cfg.d_v]

    cq_o = jnp.swapaxes(cq, 1, 2).reshape(pool_size, pk, cfg.key_dim)
    ck_o = jnp.swapaxes(ck, 1, 2).reshape(pool_size, pk, cfg.key_dim)
    cv_o = jnp.swapaxes(cv, 1, 2).reshape(pool_size, pk, cfg.value_dim)
    return jnp.concatenate([cq_o, ck_o, cv_o], axis=-1).astype(out_dtype)


def pack_rec_pool_for_groups(rec_pool, cfg: GDNConfig):
    """Pack `[pool_size, n_v, d_k, d_v]` -> `[pool_size, num_hg, hg, d_k_pad, d_v_pad]`.

    Zero-copy reshape on real TPU models where `d_k % 128 == 0` and `d_v % 128 == 0`.
    """
    import jax.numpy as jnp

    pool_size = int(rec_pool.shape[0])
    num_hg = cfg.num_head_groups
    hg = int(cfg.head_group)
    pad_dk = cfg.d_k_pad - cfg.d_k
    pad_dv = cfg.d_v_pad - cfg.d_v

    rp = rec_pool.reshape(pool_size, num_hg, hg, cfg.d_k, cfg.d_v)
    if pad_dk or pad_dv:
        rp = jnp.pad(rp, ((0, 0), (0, 0), (0, 0), (0, pad_dk), (0, pad_dv)))
    return rp


def unpack_rec_pool_from_groups(rec_pool_hg, cfg: GDNConfig):
    """Unpack `[pool_size, num_hg, hg, d_k_pad, d_v_pad]` -> `[pool_size, n_v, d_k, d_v]`."""
    pool_size = int(rec_pool_hg.shape[0])
    if cfg.d_k_pad != cfg.d_k or cfg.d_v_pad != cfg.d_v:
        rec_pool_hg = rec_pool_hg[:, :, :, : cfg.d_k, : cfg.d_v]
    return rec_pool_hg.reshape(pool_size, cfg.num_v_heads, cfg.d_k, cfg.d_v)


def pack_out_for_groups(out_init, num_tokens: int, cfg: GDNConfig, out_dtype):
    """Pack optional `[T, n_v, d_v]` -> `[num_hg, T_pad, hg, d_v_pad]` in `out_dtype`."""
    import jax.numpy as jnp

    pad_t = cfg.chunk_size
    T_pad = num_tokens + pad_t
    num_hg = cfg.num_head_groups
    hg = int(cfg.head_group)
    pad_dv = cfg.d_v_pad - cfg.d_v

    if out_init is None:
        return jnp.zeros((num_hg, T_pad, hg, cfg.d_v_pad), dtype=out_dtype)

    o = out_init.astype(out_dtype).reshape(num_tokens, num_hg, hg, cfg.d_v)
    o = jnp.swapaxes(o, 0, 1)  # [num_hg, T, hg, d_v]
    if pad_t or pad_dv:
        o = jnp.pad(o, ((0, 0), (0, pad_t), (0, 0), (0, pad_dv)))
    return o


def unpack_out_from_groups(out_hg, num_tokens: int, cfg: GDNConfig):
    """Unpack `[num_hg, T_pad, hg, d_v_pad]` -> `[T, n_v, d_v]`."""
    import jax.numpy as jnp

    o = out_hg[:, :num_tokens, :, : cfg.d_v]  # [num_hg, T, hg, d_v]
    return jnp.swapaxes(o, 0, 1).reshape(num_tokens, cfg.num_v_heads, cfg.d_v)


def build_scratch_shapes(cfg: GDNConfig, rec_pool_dtype, out_dtype) -> list:
    """Build VMEM scratch ref shapes and DMA semaphore for `pl.pallas_call`."""
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    hg = int(cfg.head_group)
    return [
        pltpu.VMEM((cfg.chunk_size, 1, cfg.group_conv_dim), jnp.float32),      # qkv_vmem
        pltpu.VMEM((cfg.chunk_size, 1, cfg.head_group_pad), jnp.float32),      # b_vmem
        pltpu.VMEM((cfg.chunk_size, 1, cfg.head_group_pad), jnp.float32),      # a_vmem
        pltpu.VMEM((cfg.prev_kernel_size, 1, cfg.group_conv_dim), jnp.float32),  # conv_carry_vmem
        pltpu.VMEM((cfg.prev_kernel_size, 1, cfg.group_conv_dim), jnp.float32),  # conv_io_vmem
        pltpu.VMEM((hg, cfg.d_k_pad, cfg.d_v_pad), jnp.float32),               # rec_carry_vmem
        pltpu.VMEM((hg, cfg.d_k_pad, cfg.d_v_pad), rec_pool_dtype),            # rec_io_vmem
        pltpu.VMEM((cfg.chunk_size, hg, cfg.d_v_pad), out_dtype),              # out_vmem
        pltpu.SemaphoreType.DMA,                                               # dma_sem
    ]


__all__ = [
    "build_scratch_shapes",
    "pack_conv_pool_for_groups",
    "pack_conv_weight_for_groups",
    "pack_gates_for_groups",
    "pack_head_vec_for_groups",
    "pack_out_for_groups",
    "pack_qkv_for_groups",
    "pack_rec_pool_for_groups",
    "unpack_conv_pool_from_groups",
    "unpack_out_from_groups",
    "unpack_rec_pool_from_groups",
]
