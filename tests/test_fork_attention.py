"""Unit tests and negative controls for O(T) tiled range-masked Fork Attention."""
from __future__ import annotations

import numpy as np
import torch

from flide_torchtpu.kernels.fork_attention import (
    _fork_attention_cpu_tiled,
    build_block_sparse_plan_np,
    fork_attention,
)


def _dense_range_attention_ref(q, k, v, ranges, scaling):
    """Brute-force dense [T, T] FP32 reference."""
    T, Hq, D = q.shape
    Hkv = k.shape[1]
    groups = Hq // Hkv
    qf = q.float() * scaling
    kf = k.float().repeat_interleave(groups, dim=1)
    vf = v.float().repeat_interleave(groups, dim=1)

    kb = torch.arange(T)[None, :]
    vis = ((kb >= ranges[0][:, None]) & (kb < ranges[1][:, None])) | (
        (kb >= ranges[2][:, None]) & (kb < ranges[3][:, None])
    )
    scores = torch.einsum("thd,khd->thk", qf, kf)
    scores = scores.masked_fill(~vis.unsqueeze(1), -1e30)
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(vis.unsqueeze(1), probs, torch.zeros_like(probs))
    out = torch.einsum("thk,khd->thd", probs, vf)
    return out.to(q.dtype)


def _build_two_req_ranges(p0: int, p1: int, b0: int, b1: int, T: int, block_attn: bool = False) -> torch.Tensor:
    ranges = np.zeros((4, T), dtype=np.int32)
    # Prefix 0: [0, p0)
    ar0 = np.arange(p0, dtype=np.int32)
    ranges[0, :p0] = 0
    ranges[1, :p0] = p0 if block_attn else ar0 + 1
    # Prefix 1: [p0, p0 + p1)
    ar1 = np.arange(p1, dtype=np.int32)
    ranges[0, p0: p0 + p1] = p0
    ranges[1, p0: p0 + p1] = (p0 + p1) if block_attn else (p0 + ar1 + 1)
    # Branch 0 (parent 0): [p0+p1, p0+p1+b0)
    s0 = p0 + p1
    ab0 = np.arange(b0, dtype=np.int32)
    ranges[0, s0: s0 + b0] = 0
    ranges[1, s0: s0 + b0] = p0
    ranges[2, s0: s0 + b0] = s0
    ranges[3, s0: s0 + b0] = (s0 + b0) if block_attn else (s0 + ab0 + 1)
    # Branch 1 (parent 1): [s0+b0, s0+b0+b1)
    s1 = s0 + b0
    ab1 = np.arange(b1, dtype=np.int32)
    ranges[0, s1: s1 + b1] = p0
    ranges[1, s1: s1 + b1] = p0 + p1
    ranges[2, s1: s1 + b1] = s1
    ranges[3, s1: s1 + b1] = (s1 + b1) if block_attn else (s1 + ab1 + 1)
    # Padding attends to itself
    for t in range(s1 + b1, T):
        ranges[2, t] = t
        ranges[3, t] = t + 1
    return torch.from_numpy(ranges)


def test_tiled_fork_attention_matches_dense_causal_and_blocks():
    torch.manual_seed(11)
    T, Hq, Hkv, D = 140, 8, 2, 32
    scaling = D ** -0.5
    q = torch.randn(T, Hq, D)
    k = torch.randn(T, Hkv, D)
    v = torch.randn(T, Hkv, D)

    for block_attn in (False, True):
        ranges = _build_two_req_ranges(35, 42, 21, 19, T, block_attn=block_attn)
        ref = _dense_range_attention_ref(q, k, v, ranges, scaling)
        # Small k_block=32 forces multiple online-softmax tile transitions!
        got = fork_attention(q, k, v, ranges, scaling, k_block=32)
        assert (got - ref).abs().max().item() < 1e-5, f"mismatch block_attn={block_attn}"


def test_cross_request_isolation_and_negative_control_leak():
    """Negative Control B: perturbing Request 0's prefix must change Request 1 by 0.0,
    while relaxing Request 1's key range to include Request 0 MUST trigger divergence."""
    torch.manual_seed(99)
    p0, p1, b0, b1, T = 30, 35, 16, 18, 128
    Hq, Hkv, D = 4, 2, 16
    scaling = D ** -0.5

    q = torch.randn(T, Hq, D)
    k = torch.randn(T, Hkv, D)
    v = torch.randn(T, Hkv, D)
    ranges = _build_two_req_ranges(p0, p1, b0, b1, T)

    out_a = fork_attention(q, k, v, ranges, scaling, k_block=32)

    # Perturb Request 0's prefix strongly
    k2 = k.clone()
    v2 = v.clone()
    k2[:p0] += 5.0
    v2[:p0] -= 5.0
    out_b = fork_attention(q, k2, v2, ranges, scaling, k_block=32)

    # Request 1 (prefix 1 + branch 1) must be EXACTLY invariant (0.0 diff)
    s1 = p0 + p1 + b0
    assert (out_a[p0: p0 + p1] - out_b[p0: p0 + p1]).abs().max().item() == 0.0
    assert (out_a[s1: s1 + b1] - out_b[s1: s1 + b1]).abs().max().item() == 0.0

    # Negative Control B: leaky range allowing Branch 1 to see Prefix 0 MUST diverge
    leaky_ranges = ranges.clone()
    leaky_ranges[0, s1: s1 + b1] = 0
    out_leak_a = fork_attention(q, k, v, leaky_ranges, scaling, k_block=32)
    out_leak_b = fork_attention(q, k2, v2, leaky_ranges, scaling, k_block=32)
    leak_diff = (out_leak_a[s1: s1 + b1] - out_leak_b[s1: s1 + b1]).abs().max().item()
    assert leak_diff > 1e-2, f"Negative control failed: leak diff was only {leak_diff}"


def test_block_sparse_plan_parity_and_sparsity():
    """Verify Pallas block-sparse plan (0=skip, 1=partial, 2=full) matches dense ref and skips empty tiles."""
    torch.manual_seed(77)
    T, Hq, Hkv, D = 512, 8, 2, 32
    scaling = D ** -0.5
    q = torch.randn(T, Hq, D)
    k = torch.randn(T, Hkv, D)
    v = torch.randn(T, Hkv, D)

    for block_attn in (False, True):
        ranges = _build_two_req_ranges(140, 150, 80, 90, T, block_attn=block_attn)
        ref = _dense_range_attention_ref(q, k, v, ranges, scaling)
        got = _fork_attention_cpu_tiled(
            q, k, v, ranges, scaling, k_block=64, use_block_sparse_plan=True, block_q=64
        )
        assert (got - ref).abs().max().item() < 1e-5, f"block-sparse parity mismatch block_attn={block_attn}"

        blk_mask, k_idx = build_block_sparse_plan_np(ranges.numpy(), block_q=64, block_k=64)
        # Must skip cross-request / padding blocks (blk_mask == 0)
        skip_frac = float(np.mean(blk_mask == 0))
        assert skip_frac >= 0.35, f"Expected >=35% block skip on 2-request batch, got {skip_frac:.2%}"
        # Must classify interior prefix blocks seen by branches as full unmasked (blk_mask == 2)
        assert np.any(blk_mask == 2), "Expected full-unmasked blocks (blk_mask == 2) for branch->prefix spans"
        # Carry-forward k_idx must equal kb on every active tile
        active = blk_mask > 0
        expected_k = np.broadcast_to(np.arange(blk_mask.shape[1])[None, :], blk_mask.shape)
        assert np.array_equal(k_idx[active], expected_k[active])


def test_block_sparse_plan_high_sparsity_w2_multi_request():
    """Verify a 4-request W2-like stream skips >70% of K-blocks and preserves >90% full-block prefix hits."""
    # 4 independent requests: each 1024-token prefix + 4 branches of 128 tokens = 1536 tokens/req -> 6144 tokens in T=8192
    T = 8192
    ranges = np.zeros((4, T), dtype=np.int32)
    starts = []
    at = 0
    for _ in range(4):
        ar = np.arange(1024, dtype=np.int32)
        ranges[0, at: at + 1024] = at
        ranges[1, at: at + 1024] = at + ar + 1
        starts.append(at)
        at += 1024
    for j in range(4):
        p0 = starts[j]
        for _ in range(4):
            ab = np.arange(128, dtype=np.int32)
            ranges[0, at: at + 128] = p0
            ranges[1, at: at + 128] = p0 + 1024
            ranges[2, at: at + 128] = at
            ranges[3, at: at + 128] = at + ab + 1
            at += 128
    # Padding attends to itself
    ap = np.arange(at, T, dtype=np.int32)
    ranges[2, at:T] = ap
    ranges[3, at:T] = ap + 1

    blk_mask, _ = build_block_sparse_plan_np(ranges, block_q=128, block_k=128)
    skip_frac = float(np.mean(blk_mask == 0))
    assert skip_frac > 0.75, f"Expected >75% skipped K-blocks on 4-req W2 batch, got {skip_frac:.2%}"
    # Branch blocks [4096..6144) attend to their own 1024-token prefix (8 full blocks each -> 16 * 8 = 128 full blocks)
    branch_full = int(np.sum(blk_mask[32:48] == 2))
    assert branch_full == 128, f"Expected all 128 branch->prefix blocks marked full (2), got {branch_full}"


def test_jax_block_sparse_plan_matches_numpy_at_shipped_tiles():
    """Verify the shipped JAX block-sparse plan matches NumPy exactly at Pallas 256x512 tiles."""
    import pytest

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from flide_torchtpu.kernels.fork_attention import build_block_sparse_plan_jax

    T = 2048
    ranges = _build_two_req_ranges(520, 610, 310, 290, T, block_attn=False).numpy()
    np_mask, np_kidx = build_block_sparse_plan_np(ranges, block_q=256, block_k=512)
    j_mask, j_kidx = build_block_sparse_plan_jax(jnp.asarray(ranges), T, block_q=256, block_k=512)
    assert np.array_equal(np_mask, np.asarray(jax.device_get(j_mask)))
    assert np.array_equal(np_kidx, np.asarray(jax.device_get(j_kidx)))
