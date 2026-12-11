# SPDX-License-Identifier: Apache-2.0
"""3-Span Paged Mosaic Pallas + Exact Reference Fork Attention for TorchTPU.

Reads KV from static per-layer paged pools of shape `[H_kv, max_pages + 1, 128, D]`
via an `int32` `page_table` of shape `[max_logical_pages]` where **page index `0` is
the eagerly reserved dump page** (never contributes to attention weights).

Every query token `q_idx in [0, T)` carries `ranges[:, q_idx] = (lo0, hi0, lo1, hi1, lo2, hi2)`
defining 3 logical key spans:
  - Span 0: `[lo0, hi0)` (e.g. cached L0 trunk pages)
  - Span 1: `[lo1, hi1)` (e.g. L1 live shared document pages)
  - Span 2: `[lo2, hi2)` (e.g. L2 live branch/question tokens)

A logical key `k_idx` is visible iff:
  `((lo0 <= k_idx < hi0) or (lo1 <= k_idx < hi1) or (lo2 <= k_idx < hi2))`
  AND `0 <= k_idx < max_logical_pages * 128`
  AND `page_table[k_idx // 128] > 0`.

On TPU, `paged_3span_attention_pallas` gathers `pages_per_compute_block = 4`
(`block_k = 512`, falling back cleanly to `pages_per_compute_block = 1` / `block_k = 128`
when `max_pages` or `max_logical_pages` is small) into VMEM scratch via `pltpu.async_copy`.
All JAX / Pallas TPU imports are guarded lazily so CPU-only tests import cleanly.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Any, Callable

import numpy as np
import torch

from ..device import is_tpu_device

log = logging.getLogger("flide_torchtpu.fork_attention_paged")

TPU_PAGE: int = 128
DUMP_PAGE_IDX: int = 0
_NEG_INF: float = -1.0e30
_DEFAULT_BLOCK_Q: int = 256
_DEFAULT_PAGES_PER_BLOCK: int = 4  # 4 * 128 = 512 tokens per VMEM compute block

_PAGED_ATTN_OPS: dict = {}
_PAGED_ATTN_LOCK = threading.Lock()


def select_pages_per_compute_block(
    max_pages: int,
    max_logical_pages: int,
    requested: int | None = None,
) -> int:
    """Select `pages_per_compute_block`: 4 (`block_k=512`) when pools permit, else 1 (`block_k=128`)."""
    if requested is not None:
        val = int(requested)
        if val < 1:
            raise ValueError(f"pages_per_compute_block must be >= 1, got {val}")
        return val
    env_val = os.environ.get("FLIDE_TPU_PAGED_PAGES_PER_BLOCK", "").strip()
    if env_val:
        val = int(env_val)
        if val < 1:
            raise ValueError(f"FLIDE_TPU_PAGED_PAGES_PER_BLOCK must be >= 1, got {val}")
        return val
    if max_pages >= _DEFAULT_PAGES_PER_BLOCK and max_logical_pages >= _DEFAULT_PAGES_PER_BLOCK:
        return _DEFAULT_PAGES_PER_BLOCK
    return 1


def _scaling_tag(scaling: float) -> str:
    return f"{float(scaling):.8g}".replace(".", "p").replace("-", "m")


def _validate_paged_shapes(
    q_shape: tuple[int, ...],
    k_pool_shape: tuple[int, ...],
    v_pool_shape: tuple[int, ...],
    pt_shape: tuple[int, ...],
    ranges_shape: tuple[int, ...],
) -> tuple[int, int, int, int, int, int]:
    if len(q_shape) != 3:
        raise ValueError(f"q must have shape [T, H_q, D], got {q_shape}")
    if len(k_pool_shape) != 4 or k_pool_shape != v_pool_shape:
        raise ValueError(f"k_pool/v_pool must match shape [H_kv, max_pages+1, 128, D], got {k_pool_shape} vs {v_pool_shape}")
    T, hq, d = q_shape
    if T < 1:
        raise ValueError(f"q sequence length T must be >= 1, got {T}")
    hkv, pool_slots, page_sz, dk = k_pool_shape
    if page_sz != TPU_PAGE:
        raise ValueError(f"Expected TPU_PAGE={TPU_PAGE} in k_pool dim 2, got {page_sz}")
    if dk != d:
        raise ValueError(f"head_dim mismatch: q has {d}, k_pool has {dk}")
    if hq % hkv != 0:
        raise ValueError(f"H_q ({hq}) must be divisible by H_kv ({hkv})")
    if pool_slots < 2:
        raise ValueError(f"k_pool dim 1 must be max_pages + 1 >= 2 (index 0 is dump page), got {pool_slots}")
    if len(pt_shape) != 1 or pt_shape[0] < 1:
        raise ValueError(f"page_table must be 1D [max_logical_pages >= 1], got {pt_shape}")
    if ranges_shape != (6, T):
        raise ValueError(f"ranges must have shape (6, {T}), got {ranges_shape}")
    return T, hq, hkv, d, pool_slots - 1, pt_shape[0]


def build_paged_3span_plan_np(
    ranges: np.ndarray,
    page_table: np.ndarray,
    *,
    block_q: int = _DEFAULT_BLOCK_Q,
    pages_per_compute_block: int = _DEFAULT_PAGES_PER_BLOCK,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 3-span paged block-sparse metadata `(blk_mask, pt_2d)`.

    Returns:
      - `blk_mask`: `[NQ, NK]` int32 (`0` = empty/dump-only skip, `1` = partial mask, `2` = full live block)
      - `pt_2d`: `[NK, pages_per_compute_block]` int32 padded with `DUMP_PAGE_IDX = 0`
    """
    ranges_i = np.ascontiguousarray(ranges, dtype=np.int32)
    pt_i = np.ascontiguousarray(page_table, dtype=np.int32).ravel()
    T = int(ranges_i.shape[1])
    max_logical_pages = int(pt_i.size)
    total_kv = max_logical_pages * TPU_PAGE
    block_k = pages_per_compute_block * TPU_PAGE

    pad_q = (block_q - (T % block_q)) % block_q
    tp_q = T + pad_q
    nq = tp_q // block_q

    nk = (max_logical_pages + pages_per_compute_block - 1) // pages_per_compute_block
    pt_pad_len = nk * pages_per_compute_block
    pt_pad = np.full(pt_pad_len, DUMP_PAGE_IDX, dtype=np.int32)
    pt_pad[:max_logical_pages] = pt_i
    pt_2d = pt_pad.reshape(nk, pages_per_compute_block)

    any_live_page = np.any(pt_2d > DUMP_PAGE_IDX, axis=1)  # [nk]
    all_live_page = np.all(pt_2d > DUMP_PAGE_IDX, axis=1)  # [nk]

    r_pad = np.zeros((6, tp_q), dtype=np.int32)
    r_pad[:, :T] = ranges_i
    r_blk = r_pad.reshape(6, nq, block_q)
    lo0, hi0 = r_blk[0][:, :, None], r_blk[1][:, :, None]
    lo1, hi1 = r_blk[2][:, :, None], r_blk[3][:, :, None]
    lo2, hi2 = r_blk[4][:, :, None], r_blk[5][:, :, None]

    k0 = (np.arange(nk, dtype=np.int32) * block_k)[None, None, :]
    k1 = k0 + block_k

    has_any_span = (
        ((hi0 > lo0) & (lo0 < k1) & (hi0 > k0))
        | ((hi1 > lo1) & (lo1 < k1) & (hi1 > k0))
        | ((hi2 > lo2) & (lo2 < k1) & (hi2 > k0))
    )
    has_all_span = (k1 <= total_kv) & (
        ((lo0 <= k0) & (hi0 >= k1))
        | ((lo1 <= k0) & (hi1 >= k1))
        | ((lo2 <= k0) & (hi2 >= k1))
    )

    any_vis = np.any(has_any_span, axis=1) & any_live_page[None, :]
    all_vis = np.all(has_all_span, axis=1) & all_live_page[None, :]
    blk_mask = np.where(all_vis, 2, np.where(any_vis, 1, 0)).astype(np.int32)
    return blk_mask, pt_2d


def build_paged_3span_plan_jax(
    ranges_p,
    page_table,
    *,
    block_q: int = _DEFAULT_BLOCK_Q,
    pages_per_compute_block: int = _DEFAULT_PAGES_PER_BLOCK,
):
    """JAX equivalent of `build_paged_3span_plan_np` for on-device TPU Pallas dispatch."""
    import jax.numpy as jnp

    tp_q = int(ranges_p.shape[1])
    nq = tp_q // block_q
    max_logical_pages = int(page_table.shape[0])
    total_kv = max_logical_pages * TPU_PAGE
    block_k = pages_per_compute_block * TPU_PAGE

    nk = (max_logical_pages + pages_per_compute_block - 1) // pages_per_compute_block
    pad_p = nk * pages_per_compute_block - max_logical_pages
    pt_pad = jnp.pad(page_table.astype(jnp.int32), (0, pad_p), constant_values=DUMP_PAGE_IDX) if pad_p else page_table.astype(jnp.int32)
    pt_2d = pt_pad.reshape(nk, pages_per_compute_block)

    any_live = jnp.any(pt_2d > DUMP_PAGE_IDX, axis=1)
    all_live = jnp.all(pt_2d > DUMP_PAGE_IDX, axis=1)

    r_blk = ranges_p.reshape(6, nq, block_q)
    lo0, hi0 = r_blk[0][:, :, None], r_blk[1][:, :, None]
    lo1, hi1 = r_blk[2][:, :, None], r_blk[3][:, :, None]
    lo2, hi2 = r_blk[4][:, :, None], r_blk[5][:, :, None]

    k0 = (jnp.arange(nk, dtype=jnp.int32) * block_k)[None, None, :]
    k1 = k0 + block_k

    has_any_span = (
        ((hi0 > lo0) & (lo0 < k1) & (hi0 > k0))
        | ((hi1 > lo1) & (lo1 < k1) & (hi1 > k0))
        | ((hi2 > lo2) & (lo2 < k1) & (hi2 > k0))
    )
    has_all_span = (k1 <= total_kv) & (
        ((lo0 <= k0) & (hi0 >= k1))
        | ((lo1 <= k0) & (hi1 >= k1))
        | ((lo2 <= k0) & (hi2 >= k1))
    )

    any_vis = jnp.any(has_any_span, axis=1) & any_live[None, :]
    all_vis = jnp.all(has_all_span, axis=1) & all_live[None, :]
    blk_mask = jnp.where(all_vis, 2, jnp.where(any_vis, 1, 0)).astype(jnp.int32)
    return blk_mask, pt_2d


# ---------------------------------------------------------------------------
# Exact Reference Implementation (PyTorch + JAX + NumPy compatible)
# ---------------------------------------------------------------------------

def _paged_3span_ref_torch(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    page_table: torch.Tensor,
    ranges: torch.Tensor,
    scaling: float,
    *,
    pages_per_compute_block: int,
    use_block_sparse_plan: bool,
    block_q: int,
) -> torch.Tensor:
    T, hq, hkv, d, max_pages, max_logical_pages = _validate_paged_shapes(
        tuple(q.shape), tuple(k_pool.shape), tuple(v_pool.shape), tuple(page_table.shape), tuple(ranges.shape)
    )
    pt_long = page_table.long()
    if int(pt_long.min().item()) < 0 or int(pt_long.max().item()) > max_pages:
        raise IndexError(f"page_table contains out-of-bounds page index (max_pages={max_pages})")

    groups = hq // hkv
    total_kv = max_logical_pages * TPU_PAGE
    block_k = pages_per_compute_block * TPU_PAGE
    qf = q.float() * float(scaling)

    lo0, hi0 = ranges[0].long()[:, None], ranges[1].long()[:, None]
    lo1, hi1 = ranges[2].long()[:, None], ranges[3].long()[:, None]
    lo2, hi2 = ranges[4].long()[:, None], ranges[5].long()[:, None]

    nk = (max_logical_pages + pages_per_compute_block - 1) // pages_per_compute_block
    pad_p = nk * pages_per_compute_block - max_logical_pages
    if pad_p:
        pt_padded = torch.cat(
            [pt_long, torch.full((pad_p,), DUMP_PAGE_IDX, dtype=torch.long, device=pt_long.device)],
            dim=0,
        )
    else:
        pt_padded = pt_long
    pt_2d = pt_padded.view(nk, pages_per_compute_block)

    if use_block_sparse_plan:
        blk_mask, _ = build_paged_3span_plan_np(
            ranges.detach().cpu().numpy(),
            page_table.detach().cpu().numpy(),
            block_q=block_q,
            pages_per_compute_block=pages_per_compute_block,
        )
        out = torch.zeros((T, hq, d), dtype=torch.float32, device=q.device)
        nq = blk_mask.shape[0]
        for qb in range(nq):
            q0 = qb * block_q
            q1 = min(q0 + block_q, T)
            if q0 >= T:
                break
            m_i = torch.full((q1 - q0, hq), _NEG_INF, dtype=torch.float32, device=q.device)
            l_i = torch.zeros((q1 - q0, hq), dtype=torch.float32, device=q.device)
            acc = torch.zeros((q1 - q0, hq, d), dtype=torch.float32, device=q.device)
            q_sub = qf[q0:q1]
            for kb_idx in range(nk):
                m_type = int(blk_mask[qb, kb_idx])
                if m_type == 0:
                    continue
                phys_ids = pt_2d[kb_idx]  # [P]
                # Gather [Hkv, P, 128, D] -> [P*128, Hq, D]
                k_blk = k_pool[:, phys_ids].float().reshape(hkv, block_k, d).permute(1, 0, 2)
                v_blk = v_pool[:, phys_ids].float().reshape(hkv, block_k, d).permute(1, 0, 2)
                if groups > 1:
                    k_blk = k_blk.repeat_interleave(groups, dim=1)
                    v_blk = v_blk.repeat_interleave(groups, dim=1)
                scores = torch.einsum("thd,khd->thk", q_sub, k_blk)
                if m_type == 1:
                    k0 = kb_idx * block_k
                    kb = torch.arange(k0, k0 + block_k, device=q.device)[None, :]
                    live_tok = (phys_ids > DUMP_PAGE_IDX).repeat_interleave(TPU_PAGE)[None, :]
                    vis = (
                        ((kb >= lo0[q0:q1]) & (kb < hi0[q0:q1]))
                        | ((kb >= lo1[q0:q1]) & (kb < hi1[q0:q1]))
                        | ((kb >= lo2[q0:q1]) & (kb < hi2[q0:q1]))
                    ) & (kb < total_kv) & live_tok
                    scores = scores.masked_fill(~vis.unsqueeze(1), _NEG_INF)
                block_max = scores.max(dim=-1).values
                m_new = torch.maximum(m_i, block_max)
                alpha = torch.where(m_new > (_NEG_INF * 0.5), torch.exp(m_i - m_new), torch.zeros_like(m_i))
                p = torch.where(scores > (_NEG_INF * 0.5), torch.exp(scores - m_new.unsqueeze(-1)), torch.zeros_like(scores))
                l_i = l_i * alpha + p.sum(dim=-1)
                acc = acc * alpha.unsqueeze(-1) + torch.einsum("thk,khd->thd", p, v_blk)
                m_i = m_new
            out[q0:q1] = acc / torch.where(l_i > 0, l_i, torch.ones_like(l_i)).unsqueeze(-1)
        return out.to(q.dtype)

    m_i = torch.full((T, hq), _NEG_INF, dtype=torch.float32, device=q.device)
    l_i = torch.zeros((T, hq), dtype=torch.float32, device=q.device)
    acc = torch.zeros((T, hq, d), dtype=torch.float32, device=q.device)

    for kb_idx in range(nk):
        phys_ids = pt_2d[kb_idx]
        if not bool((phys_ids > DUMP_PAGE_IDX).any().item()):
            continue
        k_blk = k_pool[:, phys_ids].float().reshape(hkv, block_k, d).permute(1, 0, 2)
        v_blk = v_pool[:, phys_ids].float().reshape(hkv, block_k, d).permute(1, 0, 2)
        if groups > 1:
            k_blk = k_blk.repeat_interleave(groups, dim=1)
            v_blk = v_blk.repeat_interleave(groups, dim=1)

        k0 = kb_idx * block_k
        kb = torch.arange(k0, k0 + block_k, device=q.device)[None, :]
        live_tok = (phys_ids > DUMP_PAGE_IDX).repeat_interleave(TPU_PAGE)[None, :]
        vis = (
            ((kb >= lo0) & (kb < hi0))
            | ((kb >= lo1) & (kb < hi1))
            | ((kb >= lo2) & (kb < hi2))
        ) & (kb < total_kv) & live_tok

        scores = torch.einsum("thd,khd->thk", qf, k_blk)
        scores = scores.masked_fill(~vis.unsqueeze(1), _NEG_INF)
        block_max = scores.max(dim=-1).values
        m_new = torch.maximum(m_i, block_max)
        alpha = torch.where(m_new > (_NEG_INF * 0.5), torch.exp(m_i - m_new), torch.zeros_like(m_i))
        p = torch.where(vis.unsqueeze(1), torch.exp(scores - m_new.unsqueeze(-1)), torch.zeros_like(scores))
        l_i = l_i * alpha + p.sum(dim=-1)
        acc = acc * alpha.unsqueeze(-1) + torch.einsum("thk,khd->thd", p, v_blk)
        m_i = m_new

    out = acc / torch.where(l_i > 0, l_i, torch.ones_like(l_i)).unsqueeze(-1)
    return out.to(q.dtype)


def _sanitize_page_table_jax(page_table, max_pages: int):
    """Validate concrete JAX page_table bounds and clamp traced values into [0, max_pages] (OOB -> dump page 0)."""
    import jax
    import jax.numpy as jnp

    pt_i = page_table.astype(jnp.int32)
    if not isinstance(pt_i, jax.core.Tracer):
        lo = int(jnp.min(pt_i))
        hi = int(jnp.max(pt_i))
        if lo < 0 or hi > max_pages:
            raise IndexError(f"page_table contains out-of-bounds page index [{lo}, {hi}] (max_pages={max_pages})")
    return jnp.where((pt_i >= 0) & (pt_i <= max_pages), pt_i, jnp.int32(DUMP_PAGE_IDX))


def _paged_3span_ref_jax(
    q,
    k_pool,
    v_pool,
    page_table,
    ranges,
    scaling: float,
    *,
    pages_per_compute_block: int,
):
    import jax.numpy as jnp
    from jax import lax

    T, hq, hkv, d, max_pages, max_logical_pages = _validate_paged_shapes(
        tuple(q.shape), tuple(k_pool.shape), tuple(v_pool.shape), tuple(page_table.shape), tuple(ranges.shape)
    )
    groups = hq // hkv
    total_kv = max_logical_pages * TPU_PAGE
    block_k = pages_per_compute_block * TPU_PAGE
    nk = (max_logical_pages + pages_per_compute_block - 1) // pages_per_compute_block
    pad_p = nk * pages_per_compute_block - max_logical_pages
    pt_safe = _sanitize_page_table_jax(page_table, max_pages)
    pt_pad = jnp.pad(pt_safe, (0, pad_p), constant_values=DUMP_PAGE_IDX) if pad_p else pt_safe
    pt_2d = pt_pad.reshape(nk, pages_per_compute_block)

    q_f = (q.astype(jnp.float32) * float(scaling)).reshape(T, hkv, groups, d)
    lo0, hi0 = ranges[0][:, None], ranges[1][:, None]
    lo1, hi1 = ranges[2][:, None], ranges[3][:, None]
    lo2, hi2 = ranges[4][:, None], ranges[5][:, None]
    k_offsets = jnp.arange(block_k, dtype=jnp.int32)[None, :]

    def scan_step(carry, kb_idx):
        m_i, l_i, acc = carry
        phys_ids = pt_2d[kb_idx]  # [P]
        k_blk = k_pool[:, phys_ids].astype(jnp.float32).reshape(hkv, block_k, d)
        v_blk = v_pool[:, phys_ids].astype(jnp.float32).reshape(hkv, block_k, d)

        kb = kb_idx * block_k + k_offsets
        live_tok = jnp.repeat(phys_ids > DUMP_PAGE_IDX, TPU_PAGE)[None, :]
        vis = (
            ((kb >= lo0) & (kb < hi0))
            | ((kb >= lo1) & (kb < hi1))
            | ((kb >= lo2) & (kb < hi2))
        ) & (kb < total_kv) & live_tok

        scores = jnp.einsum("thgd,hkd->thgk", q_f, k_blk)
        scores = jnp.where(vis[:, None, None, :], scores, _NEG_INF)
        blk_max = jnp.max(scores, axis=-1)
        m_new = jnp.maximum(m_i, blk_max)
        valid_m = m_new > (_NEG_INF * 0.5)
        alpha = jnp.where(valid_m, jnp.exp(m_i - m_new), 0.0)
        p = jnp.where(vis[:, None, None, :], jnp.exp(scores - m_new[..., None]), 0.0)
        l_new = l_i * alpha + jnp.sum(p, axis=-1)
        acc_new = acc * alpha[..., None] + jnp.einsum("thgk,hkd->thgd", p, v_blk)
        return (m_new, l_new, acc_new), None

    init_m = jnp.full((T, hkv, groups), _NEG_INF, dtype=jnp.float32)
    init_l = jnp.zeros((T, hkv, groups), dtype=jnp.float32)
    init_acc = jnp.zeros((T, hkv, groups, d), dtype=jnp.float32)
    (_, l_fin, acc_fin), _ = lax.scan(scan_step, (init_m, init_l, init_acc), jnp.arange(nk, dtype=jnp.int32))
    out = acc_fin / jnp.where(l_fin > 0.0, l_fin, 1.0)[..., None]
    return out.reshape(T, hq, d).astype(q.dtype)


def _paged_3span_ref_numpy(
    q: np.ndarray,
    k_pool: np.ndarray,
    v_pool: np.ndarray,
    page_table: np.ndarray,
    ranges: np.ndarray,
    scaling: float,
    *,
    pages_per_compute_block: int,
) -> np.ndarray:
    T, hq, hkv, d, max_pages, max_logical_pages = _validate_paged_shapes(
        q.shape, k_pool.shape, v_pool.shape, page_table.shape, ranges.shape
    )
    pt = np.ascontiguousarray(page_table, dtype=np.int32)
    if int(pt.min()) < 0 or int(pt.max()) > max_pages:
        raise IndexError(f"page_table contains out-of-bounds page index (max_pages={max_pages})")

    groups = hq // hkv
    total_kv = max_logical_pages * TPU_PAGE
    block_k = pages_per_compute_block * TPU_PAGE
    nk = (max_logical_pages + pages_per_compute_block - 1) // pages_per_compute_block
    pt_pad = np.full(nk * pages_per_compute_block, DUMP_PAGE_IDX, dtype=np.int32)
    pt_pad[:max_logical_pages] = pt
    pt_2d = pt_pad.reshape(nk, pages_per_compute_block)

    qf = (q.astype(np.float32) * float(scaling)).reshape(T, hkv, groups, d)
    lo0, hi0 = ranges[0][:, None], ranges[1][:, None]
    lo1, hi1 = ranges[2][:, None], ranges[3][:, None]
    lo2, hi2 = ranges[4][:, None], ranges[5][:, None]

    m_i = np.full((T, hkv, groups), _NEG_INF, dtype=np.float32)
    l_i = np.zeros((T, hkv, groups), dtype=np.float32)
    acc = np.zeros((T, hkv, groups, d), dtype=np.float32)

    for kb_idx in range(nk):
        phys_ids = pt_2d[kb_idx]
        if not np.any(phys_ids > DUMP_PAGE_IDX):
            continue
        k_blk = k_pool[:, phys_ids].astype(np.float32).reshape(hkv, block_k, d)
        v_blk = v_pool[:, phys_ids].astype(np.float32).reshape(hkv, block_k, d)
        k0 = kb_idx * block_k
        kb = np.arange(k0, k0 + block_k, dtype=np.int32)[None, :]
        live_tok = np.repeat(phys_ids > DUMP_PAGE_IDX, TPU_PAGE)[None, :]
        vis = (
            ((kb >= lo0) & (kb < hi0))
            | ((kb >= lo1) & (kb < hi1))
            | ((kb >= lo2) & (kb < hi2))
        ) & (kb < total_kv) & live_tok

        scores = np.einsum("thgd,hkd->thgk", qf, k_blk)
        scores = np.where(vis[:, None, None, :], scores, _NEG_INF)
        blk_max = np.max(scores, axis=-1)
        m_new = np.maximum(m_i, blk_max)
        valid_m = m_new > (_NEG_INF * 0.5)
        alpha = np.where(valid_m, np.exp(m_i - m_new), 0.0)
        p = np.where(vis[:, None, None, :], np.exp(scores - m_new[..., None]), 0.0)
        l_i = l_i * alpha + np.sum(p, axis=-1)
        acc = acc * alpha[..., None] + np.einsum("thgk,hkd->thgd", p, v_blk)
        m_i = m_new

    out = acc / np.where(l_i > 0.0, l_i, 1.0)[..., None]
    return out.reshape(T, hq, d).astype(q.dtype)


def paged_3span_attention_ref(
    q: Any,
    k_pool: Any,
    v_pool: Any,
    page_table: Any,
    ranges: Any,
    scaling: float,
    *,
    pages_per_compute_block: int | None = None,
    use_block_sparse_plan: bool = False,
    block_q: int = _DEFAULT_BLOCK_Q,
) -> Any:
    """Exact 3-span paged attention reference (PyTorch, JAX, and NumPy compatible)."""
    max_pages = int(k_pool.shape[1]) - 1
    max_logical_pages = int(page_table.shape[0])
    ppb = select_pages_per_compute_block(max_pages, max_logical_pages, requested=pages_per_compute_block)
    if isinstance(q, torch.Tensor):
        return _paged_3span_ref_torch(
            q,
            k_pool,
            v_pool,
            page_table,
            ranges,
            scaling,
            pages_per_compute_block=ppb,
            use_block_sparse_plan=use_block_sparse_plan,
            block_q=block_q,
        )
    if type(q).__module__.startswith("jax"):
        return _paged_3span_ref_jax(
            q, k_pool, v_pool, page_table, ranges, scaling, pages_per_compute_block=ppb
        )
    return _paged_3span_ref_numpy(
        np.asarray(q),
        np.asarray(k_pool),
        np.asarray(v_pool),
        np.asarray(page_table),
        np.asarray(ranges),
        scaling,
        pages_per_compute_block=ppb,
    )


# ---------------------------------------------------------------------------
# Mosaic Pallas TPU Kernel (lazy JAX/Pallas imports for CPU-safe import)
# ---------------------------------------------------------------------------

def paged_3span_attention_pallas(
    q,
    k_pool,
    v_pool,
    page_table,
    ranges,
    scaling: float,
    *,
    block_q: int = _DEFAULT_BLOCK_Q,
    pages_per_compute_block: int | None = None,
    interpret: bool = False,
):
    """Mosaic Pallas TPU 3-span paged attention kernel using `pltpu.async_copy` gathers into VMEM.

    Uses `pages_per_compute_block = 4` (`block_k = 512`) by default and falls back cleanly
    to `pages_per_compute_block = 1` (`block_k = 128`) when `max_pages` or `max_logical_pages` < 4.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    T, hq, hkv, head_dim, max_pages, max_logical_pages = _validate_paged_shapes(
        tuple(q.shape), tuple(k_pool.shape), tuple(v_pool.shape), tuple(page_table.shape), tuple(ranges.shape)
    )
    if block_q < 128 or block_q % 128 != 0:
        raise ValueError(f"block_q must be a multiple of 128 >= 128, got {block_q}")

    ppb = select_pages_per_compute_block(max_pages, max_logical_pages, requested=pages_per_compute_block)
    block_k = ppb * TPU_PAGE
    groups = hq // hkv
    dp = ((head_dim + 127) // 128) * 128
    pad_d = dp - head_dim
    pad_q = (block_q - (T % block_q)) % block_q
    tp_q = T + pad_q
    nq = tp_q // block_q
    total_kv = max_logical_pages * TPU_PAGE
    bk_reps = block_k // 128
    dp_reps = dp // 128

    q_p = jnp.pad(q, ((0, pad_q), (0, 0), (0, pad_d))) if (pad_q or pad_d) else q
    k_p = jnp.pad(k_pool, ((0, 0), (0, 0), (0, 0), (0, pad_d))) if pad_d else k_pool
    v_p = jnp.pad(v_pool, ((0, 0), (0, 0), (0, 0), (0, pad_d))) if pad_d else v_pool

    # Layout: q_g [Hkv, groups, tp_q, dp]
    q_g = jnp.transpose(q_p.reshape(tp_q, hkv, groups, dp), (1, 2, 0, 3))
    ranges_p = jnp.pad(ranges.astype(jnp.int32), ((0, 0), (0, pad_q))) if pad_q else ranges.astype(jnp.int32)
    pt_safe = _sanitize_page_table_jax(page_table, max_pages)
    blk_mask, pt_2d = build_paged_3span_plan_jax(
        ranges_p, pt_safe, block_q=block_q, pages_per_compute_block=ppb
    )
    nk = int(pt_2d.shape[0])

    # Compact (tp_q, 128) VMEM layout for all 6 span bounds (DMA'd once per Q-block)
    lo0_2d = jnp.broadcast_to(ranges_p[0][:, None], (tp_q, 128))
    hi0_2d = jnp.broadcast_to(ranges_p[1][:, None], (tp_q, 128))
    lo1_2d = jnp.broadcast_to(ranges_p[2][:, None], (tp_q, 128))
    hi1_2d = jnp.broadcast_to(ranges_p[3][:, None], (tp_q, 128))
    lo2_2d = jnp.broadcast_to(ranges_p[4][:, None], (tp_q, 128))
    hi2_2d = jnp.broadcast_to(ranges_p[5][:, None], (tp_q, 128))

    def _kernel(
        blk_mask_ref,
        pt_ref,
        q_ref,
        k_pool_hbm,
        v_pool_hbm,
        lo0_ref,
        hi0_ref,
        lo1_ref,
        hi1_ref,
        lo2_ref,
        hi2_ref,
        o_ref,
        k_vmem,
        v_vmem,
        m_scratch,
        l_scratch,
        o_scratch,
        k_sem,
        v_sem,
    ):
        hkv_i = pl.program_id(0)
        q_blk = pl.program_id(1)
        k_step = pl.program_id(2)

        @pl.when(k_step == 0)
        def _init():
            m_scratch[...] = jnp.full((groups, block_q, 128), _NEG_INF, dtype=jnp.float32)
            l_scratch[...] = jnp.zeros((groups, block_q, 128), dtype=jnp.float32)
            o_scratch[...] = jnp.zeros((groups, block_q, dp), dtype=jnp.float32)

        m_type = blk_mask_ref[q_blk, k_step]

        def _gather_kv_pages():
            k_copies = []
            v_copies = []
            for p_idx in range(ppb):
                phys = pt_ref[k_step, p_idx]
                kc = pltpu.make_async_copy(
                    k_pool_hbm.at[hkv_i, phys, pl.ds(0, TPU_PAGE), pl.ds(0, dp)],
                    k_vmem.at[pl.ds(p_idx * TPU_PAGE, TPU_PAGE), pl.ds(0, dp)],
                    k_sem,
                )
                vc = pltpu.make_async_copy(
                    v_pool_hbm.at[hkv_i, phys, pl.ds(0, TPU_PAGE), pl.ds(0, dp)],
                    v_vmem.at[pl.ds(p_idx * TPU_PAGE, TPU_PAGE), pl.ds(0, dp)],
                    v_sem,
                )
                kc.start()
                vc.start()
                k_copies.append(kc)
                v_copies.append(vc)
            for kc, vc in zip(k_copies, v_copies):
                kc.wait()
                vc.wait()

        def _update_group(g_idx, k_tile, v_tile, vis_mask):
            # Mosaic TPU rejects fp32 contract_precision on bf16 operands even if a caller sets
            # jax_default_matmul_precision="highest"; pin DEFAULT precision for bf16 inputs.
            dot_prec = lax.Precision.DEFAULT if k_tile.dtype == jnp.bfloat16 else None
            scores = (
                lax.dot_general(
                    q_ref[g_idx],
                    k_tile,
                    dimension_numbers=(((1,), (1,)), ((), ())),
                    precision=dot_prec,
                    preferred_element_type=jnp.float32,
                )
                * float(scaling)
            )
            if vis_mask is not None:
                scores = jnp.where(vis_mask, scores, _NEG_INF)

            m_prev = m_scratch[g_idx]
            l_prev = l_scratch[g_idx]
            o_prev = o_scratch[g_idx]

            blk_max = jnp.broadcast_to(jnp.max(scores, axis=1, keepdims=True), (block_q, 128))
            m_new = jnp.maximum(m_prev, blk_max)
            valid_m = m_new > (_NEG_INF * 0.5)
            alpha = jnp.where(valid_m, jnp.exp(m_prev - m_new), 0.0)
            m_new_k = m_new if bk_reps == 1 else jnp.concatenate([m_new] * bk_reps, axis=1)
            p = jnp.where(scores > (_NEG_INF * 0.5), jnp.exp(scores - m_new_k), 0.0)
            l_new = l_prev * alpha + jnp.broadcast_to(jnp.sum(p, axis=1, keepdims=True), (block_q, 128))

            alpha_d = alpha if dp_reps == 1 else jnp.concatenate([alpha] * dp_reps, axis=1)
            pv = lax.dot_general(
                p.astype(v_tile.dtype),
                v_tile,
                dimension_numbers=(((1,), (0,)), ((), ())),
                precision=dot_prec,
                preferred_element_type=jnp.float32,
            )
            o_scratch[g_idx] = o_prev * alpha_d + pv
            m_scratch[g_idx] = m_new
            l_scratch[g_idx] = l_new

        @pl.when(m_type == 2)
        def _full_block():
            _gather_kv_pages()
            k_tile = k_vmem[...]
            v_tile = v_vmem[...]
            for g_idx in range(groups):
                _update_group(g_idx, k_tile, v_tile, None)

        @pl.when(m_type == 1)
        def _partial_block():
            _gather_kv_pages()
            k_tile = k_vmem[...]
            v_tile = v_vmem[...]
            kb = k_step * block_k + lax.broadcasted_iota(jnp.int32, (block_q, block_k), 1)
            # Accumulate vis one span at a time to keep live range VREG pressure 3x lower
            lo_k = lo0_ref[...] if bk_reps == 1 else jnp.concatenate([lo0_ref[...]] * bk_reps, axis=1)
            hi_k = hi0_ref[...] if bk_reps == 1 else jnp.concatenate([hi0_ref[...]] * bk_reps, axis=1)
            vis = (kb >= lo_k) & (kb < hi_k)
            lo_k = lo1_ref[...] if bk_reps == 1 else jnp.concatenate([lo1_ref[...]] * bk_reps, axis=1)
            hi_k = hi1_ref[...] if bk_reps == 1 else jnp.concatenate([hi1_ref[...]] * bk_reps, axis=1)
            vis = vis | ((kb >= lo_k) & (kb < hi_k))
            lo_k = lo2_ref[...] if bk_reps == 1 else jnp.concatenate([lo2_ref[...]] * bk_reps, axis=1)
            hi_k = hi2_ref[...] if bk_reps == 1 else jnp.concatenate([hi2_ref[...]] * bk_reps, axis=1)
            vis = vis | ((kb >= lo_k) & (kb < hi_k))

            # Broadcast/concat in int32 (never bool/i1) to avoid Mosaic TPU tpu.concatenate over xi1
            phys_parts = [
                jnp.broadcast_to(pt_ref[k_step, p_idx], (block_q, TPU_PAGE))
                for p_idx in range(ppb)
            ]
            phys_2d = phys_parts[0] if ppb == 1 else jnp.concatenate(phys_parts, axis=1)
            live_mask = phys_2d > DUMP_PAGE_IDX
            vis = vis & (kb < total_kv) & live_mask
            for g_idx in range(groups):
                _update_group(g_idx, k_tile, v_tile, vis)

        @pl.when(k_step == nk - 1)
        def _finalize():
            for g_idx in range(groups):
                l_fin = l_scratch[g_idx]
                l_safe = jnp.where(l_fin > 0.0, l_fin, 1.0)
                l_d = l_safe if dp_reps == 1 else jnp.concatenate([l_safe] * dp_reps, axis=1)
                o_ref[g_idx] = (o_scratch[g_idx] / l_d).astype(o_ref.dtype)

    def _q_map(hkv_i, qb, kb, bm, pt):
        del kb, bm, pt
        return (hkv_i, 0, qb, 0)

    def _r_map(hkv_i, qb, kb, bm, pt):
        del hkv_i, kb, bm, pt
        return (qb, 0)

    out_g = pl.pallas_call(
        _kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(hkv, nq, nk),
            in_specs=[
                pl.BlockSpec((None, groups, block_q, dp), _q_map),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec((block_q, 128), _r_map),
                pl.BlockSpec((block_q, 128), _r_map),
                pl.BlockSpec((block_q, 128), _r_map),
                pl.BlockSpec((block_q, 128), _r_map),
                pl.BlockSpec((block_q, 128), _r_map),
                pl.BlockSpec((block_q, 128), _r_map),
            ],
            out_specs=pl.BlockSpec((None, groups, block_q, dp), _q_map),
            scratch_shapes=[
                pltpu.VMEM((block_k, dp), k_p.dtype),
                pltpu.VMEM((block_k, dp), v_p.dtype),
                pltpu.VMEM((groups, block_q, 128), jnp.float32),
                pltpu.VMEM((groups, block_q, 128), jnp.float32),
                pltpu.VMEM((groups, block_q, dp), jnp.float32),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
        ),
        out_shape=jax.ShapeDtypeStruct((hkv, groups, tp_q, dp), q.dtype),
        interpret=interpret,
        name=f"flide_pallas_paged_3span_{hq}_{hkv}_{dp}_{block_q}x{block_k}",
    )(blk_mask, pt_2d, q_g, k_p, v_p, lo0_2d, hi0_2d, lo1_2d, hi1_2d, lo2_2d, hi2_2d)

    out_t = jnp.transpose(out_g, (2, 0, 1, 3)).reshape(tp_q, hq, dp)
    return out_t[:T, :, :head_dim]


def get_tpu_paged_3span_attn_op(
    hq: int,
    hkv: int,
    head_dim: int,
    scaling: float,
    *,
    block_q: int = _DEFAULT_BLOCK_Q,
    pages_per_compute_block: int | None = None,
) -> Callable:
    """Register and cache a TorchTPU `pallas.jax_op` for 3-span paged attention."""
    key = (hq, hkv, head_dim, round(float(scaling), 8), block_q, pages_per_compute_block)
    if key in _PAGED_ATTN_OPS:
        return _PAGED_ATTN_OPS[key]
    with _PAGED_ATTN_LOCK:
        if key in _PAGED_ATTN_OPS:
            return _PAGED_ATTN_OPS[key]

        import jax
        from torch_tpu._internal import pallas as tpallas

        _scaling = float(scaling)
        _bq = block_q
        _ppb = pages_per_compute_block

        def _core(q, k_pool, v_pool, page_table, ranges):
            return paged_3span_attention_pallas(
                q, k_pool, v_pool, page_table, ranges, _scaling,
                block_q=_bq, pages_per_compute_block=_ppb,
            )

        _core.__annotations__ = {
            "q": jax.Array,
            "k_pool": jax.Array,
            "v_pool": jax.Array,
            "page_table": jax.Array,
            "ranges": jax.Array,
            "return": jax.Array,
        }
        stag = _scaling_tag(scaling)
        ppb_tag = "auto" if pages_per_compute_block is None else str(pages_per_compute_block)
        op = tpallas.jax_op(
            f"pallas::flide_paged_3span_attn_{hq}_{hkv}_{head_dim}_{block_q}_{ppb_tag}_{stag}",
            _core,
        )

        def _fake(q, k_pool, v_pool, page_table, ranges):
            del k_pool, v_pool, page_table, ranges
            return torch.empty_like(q)

        op.register_fake(_fake)
        _PAGED_ATTN_OPS[key] = op
        return op


def paged_3span_attention(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    page_table: torch.Tensor,
    ranges: torch.Tensor,
    scaling: float,
    *,
    pages_per_compute_block: int | None = None,
    block_q: int = _DEFAULT_BLOCK_Q,
    tpu_op: Callable | None = None,
) -> torch.Tensor:
    """3-span paged attention: dispatches to Mosaic Pallas on TPU, exact reference on CPU."""
    if isinstance(q, torch.Tensor) and is_tpu_device(q.device):
        op = tpu_op or get_tpu_paged_3span_attn_op(
            int(q.shape[1]),
            int(k_pool.shape[0]),
            int(q.shape[2]),
            scaling,
            block_q=block_q,
            pages_per_compute_block=pages_per_compute_block,
        )
        return op(q, k_pool, v_pool, page_table, ranges)
    return paged_3span_attention_ref(
        q,
        k_pool,
        v_pool,
        page_table,
        ranges,
        scaling,
        pages_per_compute_block=pages_per_compute_block,
        block_q=block_q,
    )
