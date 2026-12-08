"""Block-sparse Pallas + O(T) tiled range-masked Fork Attention for TorchTPU.

Semantics match `flide/kernels/attention.py` exactly:
  Every query token `q_idx in [0, T)` carries `ranges[:, q_idx] = (lo1, hi1, lo2, hi2)`
  defining two visible key spans: `[lo1, hi1)` (shared prefix) and `[lo2, hi2)` (query's own branch).
  A key `k_idx` is visible iff `(lo1 <= k_idx < hi1) or (lo2 <= k_idx < hi2)`.

On TPU, dispatches via `torch_tpu._internal.pallas.jax_op` (registered eagerly outside
`torch.compile` via `functools.partial`):
  1. `pallas` (default): Custom TPU Mosaic `pl.pallas_call` kernel using
     `pltpu.PrefetchScalarGridSpec` with runtime-dynamic block-sparse SMEM metadata:
       - `blk_mask == 0` (cross-request, sibling-branch, padding tiles): HBM->VMEM DMA elided
         via static `k_idx` carry-forward AND all MXU/VPU compute skipped via `@pl.when`.
       - `blk_mask == 2` (full unmasked tiles, e.g. branch attending to full shared prefix):
         pure MXU online-softmax update with zero elementwise mask overhead.
       - `blk_mask == 1` (boundary / causal diagonal tiles): exact dual-span VMEM mask.
  2. `scan` (`FLIDE_TPU_FORK_ATTN=scan` or fallback): O(T)-memory `jax.lax.scan` over K-blocks.
"""
import functools
import logging
import os
import threading
from typing import Callable

import numpy as np
import torch

from ..device import is_tpu_device

log = logging.getLogger("flide_torchtpu.fork_attention")

_ATTN_OPS: dict = {}
_ATTN_LOCK = threading.Lock()
_NEG_INF = -1.0e30
_PALLAS_BLOCK_Q = 256
_PALLAS_BLOCK_K = 512


def _resolve_pallas_blocks(
    block_q: int | None = None,
    block_k: int | None = None,
) -> tuple[int, int]:
    bq = int(block_q if block_q is not None else os.environ.get("FLIDE_TPU_ATTN_BQ", str(_PALLAS_BLOCK_Q)))
    bk = int(block_k if block_k is not None else os.environ.get("FLIDE_TPU_ATTN_BK", str(_PALLAS_BLOCK_K)))
    for name, val in (("block_q", bq), ("block_k", bk)):
        if val < 128 or val % 128 != 0:
            raise ValueError(f"{name} must be a multiple of 128 >= 128, got {val}")
    return bq, bk


def _scaling_tag(scaling: float) -> str:
    return f"{float(scaling):.8g}".replace(".", "p").replace("-", "m")


def build_block_sparse_plan_np(
    ranges: np.ndarray,
    block_q: int = _PALLAS_BLOCK_Q,
    block_k: int = _PALLAS_BLOCK_K,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact block-sparse metadata `(blk_mask, k_idx)` of shape `[NQ, NK]` (int32).

    `blk_mask[qb, kb]`:
      - `0`: empty (zero visible keys for every query in `qb` -> skip DMA & compute)
      - `1`: partial (requires exact dual-span elementwise mask)
      - `2`: full (every query in `qb` sees every key in `kb` -> skip elementwise mask)

    `k_idx[qb, kb]`: equals `kb` when `blk_mask[qb, kb] != 0`, and repeats the nearest
    active `kb` across empty runs so Mosaic's pipelined DMA elides redundant HBM loads.
    """
    T = int(ranges.shape[1])
    pad_q = (block_q - (T % block_q)) % block_q
    pad_k = (block_k - (T % block_k)) % block_k
    Tp_q = T + pad_q
    Tp_k = T + pad_k
    nq = Tp_q // block_q
    nk = Tp_k // block_k

    r_pad = np.zeros((4, Tp_q), dtype=np.int32)
    r_pad[:, :T] = ranges.astype(np.int32)
    r_blk = r_pad.reshape(4, nq, block_q)
    lo1, hi1, lo2, hi2 = r_blk[0], r_blk[1], r_blk[2], r_blk[3]

    k0 = (np.arange(nk, dtype=np.int32) * block_k)[None, None, :]
    k1 = k0 + block_k

    has_any = (
        ((hi1[:, :, None] > lo1[:, :, None]) & (lo1[:, :, None] < k1) & (hi1[:, :, None] > k0))
        | ((hi2[:, :, None] > lo2[:, :, None]) & (lo2[:, :, None] < k1) & (hi2[:, :, None] > k0))
    )
    has_all = (k1 <= T) & (
        ((lo1[:, :, None] <= k0) & (hi1[:, :, None] >= k1))
        | ((lo2[:, :, None] <= k0) & (hi2[:, :, None] >= k1))
    )

    any_vis = np.any(has_any, axis=1)
    all_vis = np.all(has_all, axis=1)
    blk_mask = np.where(all_vis, 2, np.where(any_vis, 1, 0)).astype(np.int32)

    k_idx = np.zeros((nq, nk), dtype=np.int32)
    for qb in range(nq):
        active = np.flatnonzero(blk_mask[qb] > 0)
        if active.size == 0:
            continue
        cur = int(active[0])
        for kb in range(nk):
            if blk_mask[qb, kb] > 0:
                cur = kb
            k_idx[qb, kb] = cur
    return blk_mask, k_idx


def _fork_attention_cpu_tiled(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ranges: torch.Tensor,
    scaling: float,
    k_block: int = 256,
    *,
    use_block_sparse_plan: bool = False,
    block_q: int = _PALLAS_BLOCK_Q,
) -> torch.Tensor:
    """Memory-efficient tiled range-masked online-softmax attention (CPU/PyTorch reference)."""
    T, Hq, D = q.shape
    Hkv = k.shape[1]
    groups = Hq // Hkv
    qf = q.float() * scaling
    kf = k.float().repeat_interleave(groups, dim=1)
    vf = v.float().repeat_interleave(groups, dim=1)

    lo1 = ranges[0].long()[:, None]
    hi1 = ranges[1].long()[:, None]
    lo2 = ranges[2].long()[:, None]
    hi2 = ranges[3].long()[:, None]

    if use_block_sparse_plan:
        blk_mask, _ = build_block_sparse_plan_np(ranges.cpu().numpy(), block_q=block_q, block_k=k_block)
        out = torch.zeros((T, Hq, D), dtype=torch.float32, device=q.device)
        nq, nk = blk_mask.shape
        for qb in range(nq):
            q0 = qb * block_q
            q1 = min(q0 + block_q, T)
            if q0 >= T:
                break
            m_i = torch.full((q1 - q0, Hq), _NEG_INF, dtype=torch.float32, device=q.device)
            l_i = torch.zeros((q1 - q0, Hq), dtype=torch.float32, device=q.device)
            acc = torch.zeros((q1 - q0, Hq, D), dtype=torch.float32, device=q.device)
            q_sub = qf[q0:q1]
            for kb_idx in range(nk):
                m_type = int(blk_mask[qb, kb_idx])
                if m_type == 0:
                    continue
                k0 = kb_idx * k_block
                k1 = min(k0 + k_block, T)
                scores = torch.einsum("thd,khd->thk", q_sub, kf[k0:k1])
                if m_type == 1:
                    kb = torch.arange(k0, k1, device=q.device)[None, :]
                    vis = ((kb >= lo1[q0:q1]) & (kb < hi1[q0:q1])) | ((kb >= lo2[q0:q1]) & (kb < hi2[q0:q1]))
                    scores = scores.masked_fill(~vis.unsqueeze(1), _NEG_INF)
                block_max = scores.max(dim=-1).values
                m_new = torch.maximum(m_i, block_max)
                alpha = torch.where(m_new > (_NEG_INF * 0.5), torch.exp(m_i - m_new), torch.zeros_like(m_i))
                p = torch.where(scores > (_NEG_INF * 0.5), torch.exp(scores - m_new.unsqueeze(-1)), torch.zeros_like(scores))
                l_i = l_i * alpha + p.sum(dim=-1)
                acc = acc * alpha.unsqueeze(-1) + torch.einsum("thk,khd->thd", p, vf[k0:k1])
                m_i = m_new
            out[q0:q1] = acc / torch.where(l_i > 0, l_i, torch.ones_like(l_i)).unsqueeze(-1)
        return out.to(q.dtype)

    m_i = torch.full((T, Hq), _NEG_INF, dtype=torch.float32, device=q.device)
    l_i = torch.zeros((T, Hq), dtype=torch.float32, device=q.device)
    acc = torch.zeros((T, Hq, D), dtype=torch.float32, device=q.device)

    for k0 in range(0, T, k_block):
        k1 = min(k0 + k_block, T)
        kb = torch.arange(k0, k1, device=q.device)[None, :]
        vis = ((kb >= lo1) & (kb < hi1)) | ((kb >= lo2) & (kb < hi2))
        scores = torch.einsum("thd,khd->thk", qf, kf[k0:k1])
        scores = scores.masked_fill(~vis.unsqueeze(1), _NEG_INF)
        block_max = scores.max(dim=-1).values
        m_new = torch.maximum(m_i, block_max)
        alpha = torch.where(m_new > (_NEG_INF * 0.5), torch.exp(m_i - m_new), torch.zeros_like(m_i))
        p = torch.where(vis.unsqueeze(1), torch.exp(scores - m_new.unsqueeze(-1)), torch.zeros_like(scores))
        l_i = l_i * alpha + p.sum(dim=-1)
        acc = acc * alpha.unsqueeze(-1) + torch.einsum("thk,khd->thd", p, vf[k0:k1])
        m_i = m_new

    out = acc / torch.where(l_i > 0, l_i, torch.ones_like(l_i)).unsqueeze(-1)
    return out.to(q.dtype)


def _make_tpu_scan_fork_attn_op(hq: int, hkv: int, head_dim: int, scaling: float, k_block: int) -> Callable:
    import jax
    import jax.numpy as jnp
    from jax import lax
    from torch_tpu._internal import pallas

    groups = hq // hkv

    def _fork_attn_core(
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        ranges: jax.Array,
        *,
        _hq: int,
        _hkv: int,
        _groups: int,
        _head_dim: int,
        _scaling: float,
        _k_block: int,
    ) -> jax.Array:
        T = q.shape[0]
        pad = (_k_block - (T % _k_block)) % _k_block
        Tp = T + pad
        num_blocks = Tp // _k_block

        q_f = (q.astype(jnp.float32) * _scaling).reshape(T, _hkv, _groups, _head_dim)
        k_p = jnp.pad(k, ((0, pad), (0, 0), (0, 0)))
        v_p = jnp.pad(v, ((0, pad), (0, 0), (0, 0)))

        lo1 = ranges[0][:, None]
        hi1 = ranges[1][:, None]
        lo2 = ranges[2][:, None]
        hi2 = ranges[3][:, None]

        k_blocks = k_p.reshape(num_blocks, _k_block, _hkv, _head_dim)
        v_blocks = v_p.reshape(num_blocks, _k_block, _hkv, _head_dim)
        k_offsets = jnp.arange(_k_block, dtype=jnp.int32)[None, :]

        def scan_step(carry, blk_idx):
            m_i, l_i, acc = carry
            k_base = blk_idx * _k_block
            kb = k_base + k_offsets
            vis = (((kb >= lo1) & (kb < hi1)) | ((kb >= lo2) & (kb < hi2))) & (kb < T)

            kb_val = k_blocks[blk_idx]
            vb_val = v_blocks[blk_idx]
            scores = jnp.einsum("thgd,khd->thgk", q_f, kb_val.astype(jnp.float32))
            scores = jnp.where(vis[:, None, None, :], scores, _NEG_INF)

            blk_max = jnp.max(scores, axis=-1)
            m_new = jnp.maximum(m_i, blk_max)
            valid_m = m_new > (_NEG_INF * 0.5)
            alpha = jnp.where(valid_m, jnp.exp(m_i - m_new), 0.0)
            p = jnp.where(vis[:, None, None, :], jnp.exp(scores - m_new[..., None]), 0.0)
            l_new = l_i * alpha + jnp.sum(p, axis=-1)
            acc_new = acc * alpha[..., None] + jnp.einsum("thgk,khd->thgd", p, vb_val.astype(jnp.float32))
            return (m_new, l_new, acc_new), None

        init_m = jnp.full((T, _hkv, _groups), _NEG_INF, dtype=jnp.float32)
        init_l = jnp.zeros((T, _hkv, _groups), dtype=jnp.float32)
        init_acc = jnp.zeros((T, _hkv, _groups, _head_dim), dtype=jnp.float32)
        (_, l_fin, acc_fin), _ = lax.scan(scan_step, (init_m, init_l, init_acc), jnp.arange(num_blocks))
        out = acc_fin / jnp.where(l_fin > 0.0, l_fin, 1.0)[..., None]
        return out.reshape(T, _hq, _head_dim).astype(q.dtype)

    wrapped = functools.partial(
        _fork_attn_core,
        _hq=hq,
        _hkv=hkv,
        _groups=groups,
        _head_dim=head_dim,
        _scaling=float(scaling),
        _k_block=k_block,
    )
    op = pallas.jax_op(f"pallas::flide_fork_attn_scan_{hq}_{hkv}_{head_dim}_{k_block}", wrapped)

    def _fake(q, k, v, ranges):
        del k, v, ranges
        return torch.empty_like(q)

    op.register_fake(_fake)
    return op


def build_block_sparse_plan_jax(
    ranges_p,
    T: int,
    block_q: int = _PALLAS_BLOCK_Q,
    block_k: int = _PALLAS_BLOCK_K,
):
    """Build exact block-sparse SMEM metadata `(blk_mask, k_idx)` in JAX."""
    import jax.numpy as jnp
    from jax import lax

    Tp = int(ranges_p.shape[1])
    nq = Tp // block_q
    nk = Tp // block_k
    r_blk = ranges_p.reshape(4, nq, block_q)
    lo1_b = r_blk[0][:, :, None]
    hi1_b = r_blk[1][:, :, None]
    lo2_b = r_blk[2][:, :, None]
    hi2_b = r_blk[3][:, :, None]

    k0 = (jnp.arange(nk, dtype=jnp.int32) * block_k)[None, None, :]
    k1 = k0 + block_k
    has_any = ((hi1_b > lo1_b) & (lo1_b < k1) & (hi1_b > k0)) | ((hi2_b > lo2_b) & (lo2_b < k1) & (hi2_b > k0))
    has_all = (k1 <= T) & (((lo1_b <= k0) & (hi1_b >= k1)) | ((lo2_b <= k0) & (hi2_b >= k1)))
    blk_mask = jnp.where(jnp.all(has_all, axis=1), 2, jnp.where(jnp.any(has_any, axis=1), 1, 0)).astype(jnp.int32)

    k_ar = jnp.broadcast_to(jnp.arange(nk, dtype=jnp.int32)[None, :], (nq, nk))
    first_active = jnp.argmax(blk_mask > 0, axis=-1, keepdims=True).astype(jnp.int32)
    prev_active = lax.associative_scan(jnp.maximum, jnp.where(blk_mask > 0, k_ar, -1), axis=-1)
    k_idx = jnp.where(prev_active >= 0, prev_active, first_active).astype(jnp.int32)
    return blk_mask, k_idx


def _make_tpu_pallas_fork_attn_op(
    hq: int,
    hkv: int,
    head_dim: int,
    scaling: float,
    block_q: int = _PALLAS_BLOCK_Q,
    block_k: int = _PALLAS_BLOCK_K,
) -> Callable:
    """Custom TPU Mosaic Pallas block-sparse VMEM-skip Fork Attention kernel.

    Shares K/V VMEM tiles across the entire GQA query-head group (`grid=(Hkv, NQ, NK)`)
    with large TPU-native tiles (`256x512`) and SMEM block-sparse DMA elision.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from torch_tpu._internal import pallas as tpallas

    groups = hq // hkv
    dp = ((head_dim + 127) // 128) * 128
    align_t = max(block_q, block_k)

    def _pallas_fork_attn_core(
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        ranges: jax.Array,
        *,
        _hq: int,
        _hkv: int,
        _groups: int,
        _head_dim: int,
        _dp: int,
        _scaling: float,
        _bq: int,
        _bk: int,
        _align_t: int,
    ) -> jax.Array:
        T = q.shape[0]
        pad_t = (_align_t - (T % _align_t)) % _align_t
        Tp = T + pad_t
        pad_d = _dp - _head_dim
        nq = Tp // _bq
        nk = Tp // _bk
        bk_reps = _bk // 128
        dp_reps = _dp // 128

        q_p = jnp.pad(q, ((0, pad_t), (0, 0), (0, pad_d))) if (pad_t or pad_d) else q
        k_p = jnp.pad(k, ((0, pad_t), (0, 0), (0, pad_d))) if (pad_t or pad_d) else k
        v_p = jnp.pad(v, ((0, pad_t), (0, 0), (0, pad_d))) if (pad_t or pad_d) else v

        # Layout: q_g [Hkv, groups, Tp, Dp], k_h/v_h [Hkv, Tp, Dp]
        q_g = jnp.transpose(q_p.reshape(Tp, _hkv, _groups, _dp), (1, 2, 0, 3))
        k_h = jnp.transpose(k_p, (1, 0, 2))
        v_h = jnp.transpose(v_p, (1, 0, 2))

        ranges_p = jnp.pad(ranges.astype(jnp.int32), ((0, 0), (0, pad_t))) if pad_t else ranges.astype(jnp.int32)
        blk_mask, k_idx = build_block_sparse_plan_jax(ranges_p, T, block_q=_bq, block_k=_bk)

        # Compact (Tp, 128) VMEM layout (DMA'd once per Q-block, expanded in VMEM only on partial blocks)
        lo1_2d = jnp.broadcast_to(ranges_p[0][:, None], (Tp, 128))
        hi1_2d = jnp.broadcast_to(ranges_p[1][:, None], (Tp, 128))
        lo2_2d = jnp.broadcast_to(ranges_p[2][:, None], (Tp, 128))
        hi2_2d = jnp.broadcast_to(ranges_p[3][:, None], (Tp, 128))

        def _kernel(
            blk_mask_ref,
            k_idx_ref,
            q_ref,
            k_ref,
            v_ref,
            lo1_ref,
            hi1_ref,
            lo2_ref,
            hi2_ref,
            o_ref,
            m_scratch,
            l_scratch,
            o_scratch,
        ):
            del k_idx_ref
            q_blk = pl.program_id(1)
            k_step = pl.program_id(2)

            @pl.when(k_step == 0)
            def _init():
                m_scratch[...] = jnp.full((_groups, _bq, 128), _NEG_INF, dtype=jnp.float32)
                l_scratch[...] = jnp.zeros((_groups, _bq, 128), dtype=jnp.float32)
                o_scratch[...] = jnp.zeros((_groups, _bq, _dp), dtype=jnp.float32)

            m_type = blk_mask_ref[q_blk, k_step]

            def _update_group(g_idx, k_tile, v_tile, vis_mask):
                scores = (
                    lax.dot_general(
                        q_ref[g_idx],
                        k_tile,
                        dimension_numbers=(((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    * _scaling
                )
                if vis_mask is not None:
                    scores = jnp.where(vis_mask, scores, _NEG_INF)

                m_prev = m_scratch[g_idx]
                l_prev = l_scratch[g_idx]
                o_prev = o_scratch[g_idx]

                blk_max = jnp.broadcast_to(jnp.max(scores, axis=1, keepdims=True), (_bq, 128))
                m_new = jnp.maximum(m_prev, blk_max)
                valid_m = m_new > (_NEG_INF * 0.5)
                alpha = jnp.where(valid_m, jnp.exp(m_prev - m_new), 0.0)
                m_new_k = m_new if bk_reps == 1 else jnp.concatenate([m_new] * bk_reps, axis=1)
                p = jnp.where(scores > (_NEG_INF * 0.5), jnp.exp(scores - m_new_k), 0.0)
                l_new = l_prev * alpha + jnp.broadcast_to(jnp.sum(p, axis=1, keepdims=True), (_bq, 128))

                alpha_d = alpha if dp_reps == 1 else jnp.concatenate([alpha] * dp_reps, axis=1)
                pv = lax.dot_general(
                    p.astype(v_tile.dtype),
                    v_tile,
                    dimension_numbers=(((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                o_scratch[g_idx] = o_prev * alpha_d + pv
                m_scratch[g_idx] = m_new
                l_scratch[g_idx] = l_new

            @pl.when(m_type == 2)
            def _full_block():
                k_tile = k_ref[...]
                v_tile = v_ref[...]
                for g_idx in range(_groups):
                    _update_group(g_idx, k_tile, v_tile, None)

            @pl.when(m_type == 1)
            def _partial_block():
                k_tile = k_ref[...]
                v_tile = v_ref[...]
                lo1_k = lo1_ref[...] if bk_reps == 1 else jnp.concatenate([lo1_ref[...]] * bk_reps, axis=1)
                hi1_k = hi1_ref[...] if bk_reps == 1 else jnp.concatenate([hi1_ref[...]] * bk_reps, axis=1)
                lo2_k = lo2_ref[...] if bk_reps == 1 else jnp.concatenate([lo2_ref[...]] * bk_reps, axis=1)
                hi2_k = hi2_ref[...] if bk_reps == 1 else jnp.concatenate([hi2_ref[...]] * bk_reps, axis=1)
                kb = k_step * _bk + lax.broadcasted_iota(jnp.int32, (_bq, _bk), 1)
                vis = (((kb >= lo1_k) & (kb < hi1_k)) | ((kb >= lo2_k) & (kb < hi2_k))) & (kb < T)
                for g_idx in range(_groups):
                    _update_group(g_idx, k_tile, v_tile, vis)

            @pl.when(k_step == nk - 1)
            def _finalize():
                for g_idx in range(_groups):
                    l_fin = l_scratch[g_idx]
                    l_safe = jnp.where(l_fin > 0.0, l_fin, 1.0)
                    l_d = l_safe if dp_reps == 1 else jnp.concatenate([l_safe] * dp_reps, axis=1)
                    o_ref[g_idx] = (o_scratch[g_idx] / l_d).astype(o_ref.dtype)

        def _q_map(hkv_i, qb, kb, bm, ki):
            del kb, bm, ki
            return (hkv_i, 0, qb, 0)

        def _kv_map(hkv_i, qb, kb, bm, ki):
            del bm
            return (hkv_i, ki[qb, kb], 0)

        def _r_map(hkv_i, qb, kb, bm, ki):
            del hkv_i, kb, bm, ki
            return (qb, 0)

        out_g = pl.pallas_call(
            _kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                grid=(_hkv, nq, nk),
                in_specs=[
                    pl.BlockSpec((None, _groups, _bq, _dp), _q_map),
                    pl.BlockSpec((None, _bk, _dp), _kv_map),
                    pl.BlockSpec((None, _bk, _dp), _kv_map),
                    pl.BlockSpec((_bq, 128), _r_map),
                    pl.BlockSpec((_bq, 128), _r_map),
                    pl.BlockSpec((_bq, 128), _r_map),
                    pl.BlockSpec((_bq, 128), _r_map),
                ],
                out_specs=pl.BlockSpec((None, _groups, _bq, _dp), _q_map),
                scratch_shapes=[
                    pltpu.VMEM((_groups, _bq, 128), jnp.float32),
                    pltpu.VMEM((_groups, _bq, 128), jnp.float32),
                    pltpu.VMEM((_groups, _bq, _dp), jnp.float32),
                ],
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel", "arbitrary"),
            ),
            out_shape=jax.ShapeDtypeStruct((_hkv, _groups, Tp, _dp), q.dtype),
            name=f"flide_pallas_fork_attn_{_hq}_{_hkv}_{_dp}_{_bq}x{_bk}",
        )(blk_mask, k_idx, q_g, k_h, v_h, lo1_2d, hi1_2d, lo2_2d, hi2_2d)

        # [Hkv, groups, Tp, Dp] -> [Tp, Hkv, groups, Dp] -> [T, Hq, head_dim]
        out_t = jnp.transpose(out_g, (2, 0, 1, 3)).reshape(Tp, _hq, _dp)
        return out_t[:T, :, :_head_dim]

    wrapped = functools.partial(
        _pallas_fork_attn_core,
        _hq=hq,
        _hkv=hkv,
        _groups=groups,
        _head_dim=head_dim,
        _dp=dp,
        _scaling=float(scaling),
        _bq=block_q,
        _bk=block_k,
        _align_t=align_t,
    )
    stag = _scaling_tag(scaling)
    op = tpallas.jax_op(f"pallas::flide_fork_attn_mosaic_{hq}_{hkv}_{head_dim}_{block_q}_{block_k}_{stag}", wrapped)

    def _fake(q, k, v, ranges):
        del k, v, ranges
        return torch.empty_like(q)

    op.register_fake(_fake)
    return op


def get_tpu_fork_attn_op(
    hq: int,
    hkv: int,
    head_dim: int,
    scaling: float,
    k_block: int = 256,
    *,
    backend: str | None = None,
    block_q: int | None = None,
    block_k: int | None = None,
) -> Callable:
    mode = (backend or os.environ.get("FLIDE_TPU_FORK_ATTN", "pallas")).strip().lower()
    bq, bk = _resolve_pallas_blocks(block_q, block_k)
    key = (mode, hq, hkv, head_dim, round(float(scaling), 8), bq if mode != "scan" else k_block, bk if mode != "scan" else None)
    if key in _ATTN_OPS:
        return _ATTN_OPS[key]
    with _ATTN_LOCK:
        if key in _ATTN_OPS:
            return _ATTN_OPS[key]
        if mode != "scan":
            try:
                op = _make_tpu_pallas_fork_attn_op(hq, hkv, head_dim, scaling, block_q=bq, block_k=bk)
                _ATTN_OPS[key] = op
                return op
            except Exception as exc:
                log.warning("Pallas fork attention unavailable (%s); falling back to lax.scan", exc)
        op = _make_tpu_scan_fork_attn_op(hq, hkv, head_dim, scaling, k_block)
        _ATTN_OPS[key] = op
        return op


def fork_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ranges: torch.Tensor,
    scaling: float,
    k_block: int = 256,
    *,
    tpu_op: Callable | None = None,
) -> torch.Tensor:
    """Range-masked fork attention on flat stream: `q [T, Hq, D]`, `k/v [T, Hkv, D]`, `ranges [4, T]`."""
    if is_tpu_device(q.device):
        op = tpu_op or get_tpu_fork_attn_op(int(q.shape[1]), int(k.shape[1]), int(q.shape[2]), scaling, k_block)
        return op(q, k, v, ranges)
    return _fork_attention_cpu_tiled(q, k, v, ranges, scaling, k_block=k_block)
