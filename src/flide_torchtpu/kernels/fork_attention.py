"""O(T)-memory tiled range-masked Fork Attention for TorchTPU.

Semantics match `flide/kernels/attention.py` exactly:
  Every query token `q_idx in [0, T)` carries `ranges[:, q_idx] = (lo1, hi1, lo2, hi2)`
  defining two visible key spans: `[lo1, hi1)` (shared prefix) and `[lo2, hi2)` (query's own branch).
  A key `k_idx` is visible iff `(lo1 <= k_idx < hi1) or (lo2 <= k_idx < hi2)`.

On TPU (`is_tpu_device`), executes via a `jax.lax.scan` over K-blocks (`K_BLOCK=256`) inside
`torch_tpu._internal.pallas.jax_op` with online float32 softmax — ZERO `[T, T]` HBM mask allocation
(0 MB instead of 420 MB at T=20480) and O(1) XLA compile time.
"""
from __future__ import annotations

import threading
from typing import Callable

import torch

from ..device import is_tpu_device

_ATTN_OPS: dict[tuple, Callable] = {}
_ATTN_LOCK = threading.Lock()
_NEG_INF = -1.0e30


def _fork_attention_cpu_tiled(
    q: torch.Tensor,         # [T, Hq, D]
    k: torch.Tensor,         # [T, Hkv, D]
    v: torch.Tensor,         # [T, Hkv, D]
    ranges: torch.Tensor,    # [4, T] int32 (lo1, hi1, lo2, hi2)
    scaling: float,
    k_block: int = 256,
) -> torch.Tensor:
    """Memory-efficient tiled range-masked online-softmax attention (CPU/PyTorch reference)."""
    T, Hq, D = q.shape
    Hkv = k.shape[1]
    groups = Hq // Hkv
    qf = q.float() * scaling                      # [T, Hq, D]
    kf = k.float().repeat_interleave(groups, dim=1)  # [T, Hq, D]
    vf = v.float().repeat_interleave(groups, dim=1)  # [T, Hq, D]

    lo1 = ranges[0].long()[:, None]  # [T, 1]
    hi1 = ranges[1].long()[:, None]
    lo2 = ranges[2].long()[:, None]
    hi2 = ranges[3].long()[:, None]

    m_i = torch.full((T, Hq), _NEG_INF, dtype=torch.float32, device=q.device)
    l_i = torch.zeros((T, Hq), dtype=torch.float32, device=q.device)
    acc = torch.zeros((T, Hq, D), dtype=torch.float32, device=q.device)

    for k0 in range(0, T, k_block):
        k1 = min(k0 + k_block, T)
        kb = torch.arange(k0, k1, device=q.device)[None, :]  # [1, Bk]
        vis = ((kb >= lo1) & (kb < hi1)) | ((kb >= lo2) & (kb < hi2))  # [T, Bk]
        # scores: [Hq, T, Bk] -> [T, Hq, Bk]
        scores = torch.einsum("thd,khd->thk", qf, kf[k0:k1])
        scores = scores.masked_fill(~vis.unsqueeze(1), _NEG_INF)
        block_max = scores.max(dim=-1).values  # [T, Hq]
        m_new = torch.maximum(m_i, block_max)
        # Guard queries with no visible keys yet (m_new == _NEG_INF)
        alpha = torch.where(m_new > (_NEG_INF * 0.5), torch.exp(m_i - m_new), torch.zeros_like(m_i))
        p = torch.where(vis.unsqueeze(1), torch.exp(scores - m_new.unsqueeze(-1)), torch.zeros_like(scores))
        l_i = l_i * alpha + p.sum(dim=-1)
        acc = acc * alpha.unsqueeze(-1) + torch.einsum("thk,khd->thd", p, vf[k0:k1])
        m_i = m_new

    out = acc / torch.where(l_i > 0, l_i, torch.ones_like(l_i)).unsqueeze(-1)
    return out.to(q.dtype)


def _get_tpu_fork_attn_op(hq: int, hkv: int, head_dim: int, scaling: float, k_block: int = 256) -> Callable:
    key = (hq, hkv, head_dim, round(float(scaling), 8), k_block)
    if key in _ATTN_OPS:
        return _ATTN_OPS[key]
    with _ATTN_LOCK:
        if key in _ATTN_OPS:
            return _ATTN_OPS[key]

        import jax
        import jax.numpy as jnp
        from jax import lax
        from torch_tpu._internal import pallas

        groups = hq // hkv

        def _fork_attn_jax(q, k, v, ranges):
            # q: [T, Hq, D], k: [T, Hkv, D], v: [T, Hkv, D], ranges: [4, T] int32
            T = q.shape[0]
            pad = (k_block - (T % k_block)) % k_block
            Tp = T + pad
            num_blocks = Tp // k_block

            q_f = (q.astype(jnp.float32) * scaling).reshape(T, hkv, groups, head_dim)
            k_p = jnp.pad(k, ((0, pad), (0, 0), (0, 0)))  # [Tp, Hkv, D]
            v_p = jnp.pad(v, ((0, pad), (0, 0), (0, 0)))

            lo1 = ranges[0][:, None]  # [T, 1]
            hi1 = ranges[1][:, None]
            lo2 = ranges[2][:, None]
            hi2 = ranges[3][:, None]

            k_blocks = k_p.reshape(num_blocks, k_block, hkv, head_dim)
            v_blocks = v_p.reshape(num_blocks, k_block, hkv, head_dim)
            k_offsets = jnp.arange(k_block, dtype=jnp.int32)[None, :]  # [1, Bk]

            def scan_step(carry, blk_idx):
                m_i, l_i, acc = carry
                k_base = blk_idx * k_block
                kb = k_base + k_offsets  # [1, Bk]
                vis = ((kb >= lo1) & (kb < hi1)) | ((kb >= lo2) & (kb < hi2))  # [T, Bk]
                # Skip padding keys past T
                vis = vis & (kb < T)

                kb_val = k_blocks[blk_idx]  # [Bk, Hkv, D]
                vb_val = v_blocks[blk_idx]  # [Bk, Hkv, D]

                # Compute [T, Hkv, G, Bk] in float32 using MXU bf16/fp32 dot_general
                scores = jnp.einsum("thgd,khd->thgk", q_f, kb_val.astype(jnp.float32))
                scores = jnp.where(vis[:, None, None, :], scores, _NEG_INF)

                blk_max = jnp.max(scores, axis=-1)  # [T, Hkv, G]
                m_new = jnp.maximum(m_i, blk_max)
                valid_m = m_new > (_NEG_INF * 0.5)
                alpha = jnp.where(valid_m, jnp.exp(m_i - m_new), 0.0)
                p = jnp.where(vis[:, None, None, :], jnp.exp(scores - m_new[..., None]), 0.0)
                l_new = l_i * alpha + jnp.sum(p, axis=-1)
                acc_new = acc * alpha[..., None] + jnp.einsum("thgk,khd->thgd", p, vb_val.astype(jnp.float32))
                return (m_new, l_new, acc_new), None

            init_m = jnp.full((T, hkv, groups), _NEG_INF, dtype=jnp.float32)
            init_l = jnp.zeros((T, hkv, groups), dtype=jnp.float32)
            init_acc = jnp.zeros((T, hkv, groups, head_dim), dtype=jnp.float32)
            (_, l_fin, acc_fin), _ = lax.scan(scan_step, (init_m, init_l, init_acc), jnp.arange(num_blocks))
            out = acc_fin / jnp.where(l_fin > 0.0, l_fin, 1.0)[..., None]
            return out.reshape(T, hq, head_dim).astype(q.dtype)

        _fork_attn_jax.__annotations__ = {
            "q": jax.Array,
            "k": jax.Array,
            "v": jax.Array,
            "ranges": jax.Array,
            "return": jax.Array,
        }
        op = pallas.jax_op(f"flide_tpu::fork_attn_{hq}_{hkv}_{head_dim}_{k_block}", _fork_attn_jax)

        def _fake(q, k, v, ranges):
            del k, v, ranges
            return torch.empty_like(q)

        op.register_fake(_fake)
        _ATTN_OPS[key] = op
        return op


def fork_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ranges: torch.Tensor,
    scaling: float,
    k_block: int = 256,
) -> torch.Tensor:
    """Range-masked fork attention on flat stream: `q [T, Hq, D]`, `k/v [T, Hkv, D]`, `ranges [4, T]`."""
    if is_tpu_device(q.device):
        op = _get_tpu_fork_attn_op(int(q.shape[1]), int(k.shape[1]), int(q.shape[2]), scaling, k_block)
        return op(q, k, v, ranges)
    return _fork_attention_cpu_tiled(q, k, v, ranges, scaling, k_block=k_block)
