# SPDX-License-Identifier: Apache-2.0
"""Chunk-64 WY-form Gated DeltaNet compute unit for `gdn_pallas`.

Implements exact unit-lower-triangular inversion `(I + strict_lower(K K^T beta exp(dG)))^{-1}`
via VMEM-friendly blocked forward substitution (avoiding `solve_triangular`, which does not
lower inside Mosaic Pallas TPU) and keeps all recurrence math in `fp32`.
"""
from __future__ import annotations

from .config import GDNConfig


def _safe_dot(lhs, rhs, dimension_numbers):
    """MXU contraction pinning `preferred_element_type=fp32` and `DEFAULT` precision for bf16."""
    import jax.numpy as jnp
    from jax import lax

    prec = lax.Precision.DEFAULT if (lhs.dtype == jnp.bfloat16 or rhs.dtype == jnp.bfloat16) else None
    return lax.dot_general(
        lhs,
        rhs,
        dimension_numbers=dimension_numbers,
        precision=prec,
        preferred_element_type=jnp.float32,
    )


def l2_normalize(x, eps: float = 1e-6):
    """L2-normalize along the last dimension in float32."""
    import jax.numpy as jnp
    from jax import lax

    xf = x.astype(jnp.float32)
    return xf * lax.rsqrt(jnp.sum(xf * xf, axis=-1, keepdims=True) + eps)


def fused_transpose_broadcast(x, src_dim: int, dst_dim: int, dst_size: int | None = None):
    """Mosaic-safe 1D transpose where `x.shape[dst_dim] == 1` (optional `dst_size` avoids padded temps)."""
    import jax.numpy as jnp
    from jax import lax

    assert x.shape[dst_dim] == 1
    mask_shape = list(x.shape)
    mask_shape[dst_dim] = mask_shape[src_dim] if dst_size is None else int(dst_size)
    src_mask = lax.broadcasted_iota(jnp.int32, tuple(mask_shape), src_dim)
    dst_mask = lax.broadcasted_iota(jnp.int32, tuple(mask_shape), dst_dim)
    return jnp.sum(jnp.where(src_mask == dst_mask, x, 0.0), axis=src_dim, keepdims=True, dtype=jnp.float32)


def invert_triangular_matrix(t_mat, block_size: int = 16):
    """Invert a batch of unit lower-triangular matrices `[H, C, C]` in fp32 via blocked forward substitution."""
    import jax.numpy as jnp
    from jax import lax

    chunk = int(t_mat.shape[-1])
    bs = min(int(block_size), chunk)
    if chunk % bs != 0:
        raise ValueError(f"chunk ({chunk}) must be divisible by block_size ({bs})")
    num_blocks = chunk // bs

    iota_r = lax.broadcasted_iota(jnp.int32, t_mat.shape, 1)
    iota_c = lax.broadcasted_iota(jnp.int32, t_mat.shape, 2)
    identity = jnp.where(iota_r == iota_c, 1.0, 0.0).astype(jnp.float32)

    def _local_forward_sub(local_t, b_block):
        rows = []
        for i in range(bs):
            b_i = b_block[:, i, :]
            if i == 0:
                x_i = b_i
            else:
                prev_x = jnp.stack(rows, axis=1)  # [H, i, C]
                t_row = local_t[:, i, :i]         # [H, i]
                prev_sum = jnp.sum(t_row[..., None] * prev_x, axis=1)
                x_i = b_i - prev_sum
            rows.append(x_i)
        return jnp.stack(rows, axis=1)

    solved_blocks = []
    for blk in range(num_blocks):
        s0 = blk * bs
        s1 = s0 + bs
        e_blk = identity[:, s0:s1, :]
        if blk == 0:
            rhs = e_blk
        else:
            inter_t = t_mat[:, s0:s1, :s0]
            prev_solved = jnp.concatenate(solved_blocks, axis=1)
            prev_sum = _safe_dot(inter_t, prev_solved, (((2,), (1,)), ((0,), (0,))))
            rhs = e_blk - prev_sum
        local_t = t_mat[:, s0:s1, s0:s1]
        solved_blocks.append(_local_forward_sub(local_t, rhs))

    return jnp.concatenate(solved_blocks, axis=1)


def chunked_gdn_tile(
    q,           # [kq_g, C, d_k_pad] float32
    k,           # [kq_g, C, d_k_pad] float32
    v,           # [hg, C, d_v_pad] float32
    b_2d,        # [C, hg_pad] float32
    a_2d,        # [C, hg_pad] float32
    a_log_2d,    # [1, hg_pad] float32
    dt_bias_2d,  # [1, hg_pad] float32
    state_prev,  # [hg, d_k_pad, d_v_pad] float32
    r_size,      # int32 scalar in [0, C]
    cfg: GDNConfig,
):
    """Execute one chunk-64 WY-form Gated DeltaNet tile for a head group in `fp32`."""
    import jax
    import jax.numpy as jnp
    from jax import lax

    C = cfg.chunk_size
    hg = int(cfg.head_group)
    hg_pad = cfg.head_group_pad

    # Mask out padded rows past `r_size` before normalization and recurrence.
    tok_3d = lax.broadcasted_iota(jnp.int32, (1, C, 1), 1) < r_size
    q = jnp.where(tok_3d, q.astype(jnp.float32), 0.0)
    k = jnp.where(tok_3d, k.astype(jnp.float32), 0.0)
    v = jnp.where(tok_3d, v.astype(jnp.float32), 0.0)

    q_scale = float(cfg.d_k ** -0.5)
    q = l2_normalize(q) * q_scale
    k = l2_normalize(k)

    tok_2d = lax.broadcasted_iota(jnp.int32, (C, hg_pad), 0) < r_size
    beta_2d = jnp.where(tok_2d, jax.nn.sigmoid(b_2d.astype(jnp.float32)), 0.0)
    g_2d = jnp.where(
        tok_2d,
        -jnp.exp(a_log_2d.astype(jnp.float32)) * jax.nn.softplus(a_2d.astype(jnp.float32) + dt_bias_2d.astype(jnp.float32)),
        0.0,
    )

    # Exact fp32 cumulative sum along chunk axis (C=64).
    g_cum_rows = [g_2d[0:1, :]]
    for row in range(1, C):
        g_cum_rows.append(g_cum_rows[-1] + g_2d[row : row + 1, :])
    g_cum_2d = jnp.concatenate(g_cum_rows, axis=0)  # [C, hg_pad]

    # Mosaic-safe transpose [1, C, hg_pad] -> [hg, C, 1] directly without oversized [128, C, 128] temp.
    g_cum_h = fused_transpose_broadcast(g_cum_2d[None, :, :], src_dim=2, dst_dim=0, dst_size=hg)
    beta_h = fused_transpose_broadcast(beta_2d[None, :, :], src_dim=2, dst_dim=0, dst_size=hg)

    g_cum_t = fused_transpose_broadcast(g_cum_h, src_dim=1, dst_dim=2)  # [hg, 1, C]
    beta_t = fused_transpose_broadcast(beta_h, src_dim=1, dst_dim=2)    # [hg, 1, C]

    iota_r = lax.broadcasted_iota(jnp.int32, (hg, C, C), 1)
    iota_c = lax.broadcasted_iota(jnp.int32, (hg, C, C), 2)
    identity_mask = iota_r == iota_c
    strictly_lower = iota_r > iota_c
    lower_incl = iota_r >= iota_c

    # Clamp non-positive causal differences BEFORE exp() to prevent +inf in upper triangle.
    g_diff = g_cum_h - g_cum_t
    g_diff_safe = jnp.where(lower_incl, jnp.minimum(g_diff, 0.0), 0.0)
    gating_map = jnp.exp(g_diff_safe)
    gating_strict = jnp.where(strictly_lower, gating_map, 0.0)

    gating_forward = jnp.exp(g_cum_h)  # [hg, C, 1]
    g_end = g_cum_h[:, -1:, :]         # [hg, 1, 1]
    gating_backward = jnp.exp(jnp.minimum(g_end - g_cum_h, 0.0))  # [hg, C, 1]
    gating_last = jnp.exp(g_end)       # [hg, 1, 1]

    # Contract K @ K^T per KQ head before repeating to V heads.
    k_k_t = _safe_dot(k, k, (((2,), (2,)), ((0,), (0,))))  # [kq_g, C, C]
    k_k_t_v = jnp.repeat(k_k_t, cfg.v_per_kq, axis=0) if cfg.v_per_kq > 1 else k_k_t
    t_mat = jnp.where(identity_mask, 1.0, gating_strict * (k_k_t_v * beta_t))

    t_inv = invert_triangular_matrix(t_mat, block_size=cfg.triangular_block_size)

    k_v = jnp.repeat(k, cfg.v_per_kq, axis=0) if cfg.v_per_kq > 1 else k
    q_v = jnp.repeat(q, cfg.v_per_kq, axis=0) if cfg.v_per_kq > 1 else q

    merged_kq = jnp.concatenate([k_v, q_v], axis=1)  # [hg, 2*C, d_k_pad]
    kq_state = _safe_dot(merged_kq, state_prev, (((2,), (1,)), ((0,), (0,))))  # [hg, 2*C, d_v_pad]
    k_state = kq_state[:, :C, :]
    q_state = kq_state[:, C:, :]

    # Push-through WY identity: (I + D_beta M)^{-1} D_beta v_diff = D_beta (I + M D_beta)^{-1} v_diff
    v_diff = v - k_state * gating_forward
    u_ws = _safe_dot(t_inv, v_diff, (((2,), (1,)), ((0,), (0,)))) * beta_h

    u_ws_gated = u_ws * gating_backward
    state_delta = _safe_dot(k_v, u_ws_gated, (((1,), (1,)), ((0,), (0,))))
    state_new = state_prev * gating_last + state_delta

    qk = _safe_dot(q, k, (((2,), (2,)), ((0,), (0,))))  # [kq_g, C, C]
    qk_v = jnp.repeat(qk, cfg.v_per_kq, axis=0) if cfg.v_per_kq > 1 else qk
    qk_attn = jnp.where(lower_incl, qk_v * gating_map, 0.0)
    o_intra = _safe_dot(qk_attn, u_ws, (((2,), (1,)), ((0,), (0,))))
    o_inter = q_state * gating_forward

    out_chunk = jnp.swapaxes(o_inter + o_intra, 0, 1)  # [C, hg, d_v_pad]
    return out_chunk, state_new


__all__ = [
    "chunked_gdn_tile",
    "fused_transpose_broadcast",
    "invert_triangular_matrix",
    "l2_normalize",
]
