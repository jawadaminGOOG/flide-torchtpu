# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit tests for Workstreams A, B, and C:
  A: Self-contained `gdn_pallas` Mosaic Pallas kernel + central TPU kernel registry (zero `vllm_torchtpu` dep).
  B: Dense 128-aligned bucket ladder, dense `P_bucket`, `capture_tree` all-rung warmup, empty-level skip, VMEM batch splitting.
  C: Native `TpuVisionTower` parity, `VisionEmbeddingCache` hit/miss, mid-image tail slicing, M-RoPE `pos3`, W6 `media_keys` separation.
"""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from flide_torchtpu.backbones.qwen35 import Qwen35Tpu, _TREE_P_BUCKETS
from flide_torchtpu.backbones.qwen35_graphs import FLAT_LADDER, TREE_LADDER, TPU_FLAT_LADDER, TpuRequestGraphs
from flide_torchtpu.backbones.qwen35_vision import (
    TpuVisionTower,
    VisionEmbeddingCache,
    mrope_positions,
    patchify,
    safe_multimodal_resume_cut,
    slice_mrope_positions,
)
from flide_torchtpu.kernels import gdn as gdn_mod
from flide_torchtpu.kernels.gdn import (
    _causal_conv1d_single_seq_torch,
    _chunked_gdn_single_seq_torch,
    _l2_normalize_torch,
    get_tpu_gdn_tree_level_op,
    jax_gdn_tree_level_step_while,
)
from flide_torchtpu.kernels.gdn_pallas import (
    DEFAULT_VMEM_BUDGET_BYTES,
    GDNConfig,
    fused_tree_conv1d_gdn_pallas,
    select_head_group_size,
    vmem_bytes_for_head_group,
)
from flide_torchtpu.kernels.registry import (
    clear_kernel_registry,
    get_kernel_backend_info,
    list_registered_kernels,
    register_tpu_kernels,
)
from flide_torchtpu.loader import is_vision_enabled
from flide_torchtpu.radix_arena import DUMP_PAGE_IDX, TPU_PAGE, rebucket_media_keys_64_to_128

from .test_flat_graphs import _MiniLayer, _MiniQwen35CausalLM, _MiniRMSNorm


# ---------------------------------------------------------------------------
# Helpers: 3D M-RoPE-sensitive Mini Backbone + Reference Vision Math
# ---------------------------------------------------------------------------


class _Mini3DMRoPE(nn.Module):
    """3D M-RoPE rotary embedding sensitive to ALL 3 axes (t, h, w) so M-RoPE bugs are never masked."""

    def __init__(self, rot_dim: int = 8):
        super().__init__()
        inv = 1.0 / (10000.0 ** (torch.arange(0, rot_dim, 2).float() / rot_dim))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, h: torch.Tensor, pos3: torch.Tensor):
        del h
        # Mix all 3 M-RoPE sections across frequency channels (section layout [2, 1, 1] for rot_dim//2=4)
        p0 = pos3[0, 0].float()
        p1 = pos3[1, 0].float()
        p2 = pos3[2, 0].float()
        f0 = torch.outer(p0, self.inv_freq[:2])
        f1 = torch.outer(p1, self.inv_freq[2:3])
        f2 = torch.outer(p2, self.inv_freq[3:4])
        freqs = torch.cat((f0, f1, f2), dim=-1)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().unsqueeze(0), emb.sin().unsqueeze(0)


class _MiniMultimodalQwen35(nn.Module):
    def __init__(self, vocab: int = 512, hidden: int = 64, inter: int = 128, image_token_id: int = 500):
        super().__init__()
        layer_types = ["linear_attention", "full_attention"]
        self.model = nn.Module()
        self.model.config = types.SimpleNamespace(
            num_hidden_layers=len(layer_types),
            layer_types=layer_types,
            hidden_size=hidden,
            image_token_id=image_token_id,
            video_token_id=image_token_id + 1,
        )
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.rotary_emb = _Mini3DMRoPE(rot_dim=8)
        self.model.layers = nn.ModuleList([_MiniLayer(hidden, inter, lt) for lt in layer_types])
        self.model.norm = _MiniRMSNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def get_output_embeddings(self):
        return self.lm_head


def _build_mini_vision_tower(seed: int = 11, hidden: int = 32, out_hidden: int = 64) -> TpuVisionTower:
    torch.manual_seed(seed)
    tower = TpuVisionTower(
        hidden_size=hidden,
        num_heads=4,
        intermediate_size=64,
        depth=2,
        out_hidden_size=out_hidden,
        patch_size=4,
        temporal_patch_size=2,
        in_channels=3,
        spatial_merge_size=2,
        num_position_embeddings=16,  # 4x4 grid per side
        interpolation_mode="bilinear",
        interpolation_align_corners=True,
    ).eval()
    return tower


def _reference_flide_vision_forward(tower: TpuVisionTower, pixels_t: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
    """Independent reference implementation following `Flide/flide/backbones/qwen35/vision.py` step by step."""
    merge = tower.spatial_merge_size
    g_side = tower.num_grid_per_side
    n = pixels_t.shape[0]

    # 1. Patch embedding
    pe = tower.patch_embed.proj
    h = F.linear(pixels_t.reshape(n, -1).float(), pe.weight.reshape(pe.weight.shape[0], -1).float(), pe.bias.float())

    # 2. Interpolated 2D position embeddings via F.interpolate on [1, C, G, G]
    pos_grid = tower.pos_embed.weight.float().reshape(g_side, g_side, tower.hidden_size).permute(2, 0, 1).unsqueeze(0)
    pos_parts = []
    pos_id_parts = []
    seg_lens = []
    for t, gh, gw in grid_thw.tolist():
        t_i, h_i, w_i = int(t), int(gh), int(gw)
        interp = F.interpolate(
            pos_grid,
            size=(h_i, w_i),
            mode=tower.interpolation_mode,
            align_corners=tower.interpolation_align_corners,
        )[0].permute(1, 2, 0)
        re_pos = (
            interp.reshape(h_i // merge, merge, w_i // merge, merge, tower.hidden_size)
            .permute(0, 2, 1, 3, 4)
            .reshape(h_i * w_i, tower.hidden_size)
        )
        pos_parts.append(re_pos.repeat(t_i, 1))
        rr = torch.arange(h_i)[:, None].expand(h_i, w_i).reshape(h_i // merge, merge, w_i // merge, merge).permute(0, 2, 1, 3).reshape(-1)
        cc = torch.arange(w_i)[None, :].expand(h_i, w_i).reshape(h_i // merge, merge, w_i // merge, merge).permute(0, 2, 1, 3).reshape(-1)
        pos_id_parts.append(torch.stack([rr, cc], dim=-1).repeat(t_i, 1))
        seg_lens.extend([h_i * w_i] * t_i)
    pos = torch.cat(pos_parts, dim=0)
    pos_ids = torch.cat(pos_id_parts, dim=0)
    h = h + pos

    # 3. 2D Rotary cos/sin
    rot_dim = tower.head_dim // 2
    inv_freq = 1.0 / (tower.rope_theta ** (torch.arange(0, rot_dim, 2).float() / rot_dim))
    freqs = torch.cat([torch.outer(pos_ids[:, 0].float(), inv_freq), torch.outer(pos_ids[:, 1].float(), inv_freq)], dim=-1)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos, sin = emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)

    ends = np.cumsum(seg_lens).tolist()
    segs = list(zip([0] + ends[:-1], ends))

    def _rot_half(x):
        d2 = x.shape[-1] // 2
        return torch.cat([-x[..., d2:], x[..., :d2]], dim=-1)

    # 4. Blocks with per-segment full attention
    for blk in tower.blocks:
        x = F.layer_norm(h, (h.shape[-1],), blk.norm1.weight.float(), blk.norm1.bias.float(), blk.norm1.eps)
        a = blk.attn
        qkv = F.linear(x, a.qkv.weight.float(), a.qkv.bias.float()).view(n, 3, a.num_heads, a.head_dim)
        q = qkv[:, 0] * cos + _rot_half(qkv[:, 0]) * sin
        k = qkv[:, 1] * cos + _rot_half(qkv[:, 1]) * sin
        v = qkv[:, 2]
        o = torch.empty_like(q)
        for s0, s1 in segs:
            o[s0:s1] = F.scaled_dot_product_attention(
                q[s0:s1].transpose(0, 1).unsqueeze(0),
                k[s0:s1].transpose(0, 1).unsqueeze(0),
                v[s0:s1].transpose(0, 1).unsqueeze(0),
                scale=float(a.scaling),
            )[0].transpose(0, 1)
        h = h + F.linear(o.reshape(n, -1), a.proj.weight.float(), a.proj.bias.float())
        x2 = F.layer_norm(h, (h.shape[-1],), blk.norm2.weight.float(), blk.norm2.bias.float(), blk.norm2.eps)
        y = F.gelu(F.linear(x2, blk.mlp.linear_fc1.weight.float(), blk.mlp.linear_fc1.bias.float()), approximate="tanh")
        h = h + F.linear(y, blk.mlp.linear_fc2.weight.float(), blk.mlp.linear_fc2.bias.float())

    # 5. Merger
    m = tower.merger
    xm = F.layer_norm(h, (h.shape[-1],), m.norm.weight.float(), m.norm.bias.float(), m.norm.eps).reshape(-1, m.hidden_size)
    xm = m.act_fn(F.linear(xm, m.linear_fc1.weight.float(), m.linear_fc1.bias.float()))
    return F.linear(xm, m.linear_fc2.weight.float(), m.linear_fc2.bias.float())


# ---------------------------------------------------------------------------
# Workstream A Tests: `gdn_pallas` Parity, VMEM Tiling, Mosaic MLIR & Registry
# ---------------------------------------------------------------------------


def test_gdn_pallas_interpret_parity_single_tree_skip_empty_snapshots_bf16_and_correlated():
    """Verify `gdn_pallas` (`interpret=True`) exact parity vs torch & `lax_while` across all tree features."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    rng = np.random.default_rng(2026)
    n_kq, n_v, d_k, d_v, K = 2, 4, 8, 8, 4
    cd = 2 * n_kq * d_k + n_v * d_v
    T = 340

    qkv_np = rng.standard_normal((T, cd)).astype(np.float32) * 0.25
    b_np = rng.standard_normal((T, n_v)).astype(np.float32) * 0.5
    a_np = rng.standard_normal((T, n_v)).astype(np.float32) * 0.5
    cw_np = rng.standard_normal((cd, 1, K)).astype(np.float32) * 0.2
    alog_np = rng.standard_normal((n_v,)).astype(np.float32) * 0.2 - 1.0
    dtb_np = rng.standard_normal((n_v,)).astype(np.float32) * 0.1

    # 1. Single-sequence parity vs `_chunked_gdn_single_seq_torch` (L=150 spans 2 full 64-chunks + 22 tail)
    L_s = 150
    qkv_t = torch.from_numpy(qkv_np[:L_s])
    cw_t = torch.from_numpy(cw_np)
    conv_out_t, conv_st_t = _causal_conv1d_single_seq_torch(
        qkv_t, cw_t, None, torch.zeros(K - 1, cd, dtype=torch.float32)
    )
    kd = n_kq * d_k
    q_s = _l2_normalize_torch(conv_out_t[:, :kd].view(L_s, n_kq, d_k).repeat_interleave(n_v // n_kq, dim=1))
    k_s = _l2_normalize_torch(conv_out_t[:, kd : 2 * kd].view(L_s, n_kq, d_k).repeat_interleave(n_v // n_kq, dim=1))
    v_s = conv_out_t[:, 2 * kd :].view(L_s, n_v, d_v).float()
    beta_s = torch.sigmoid(torch.from_numpy(b_np[:L_s]))
    g_s = -torch.exp(torch.from_numpy(alog_np)).unsqueeze(0) * F.softplus(
        torch.from_numpy(a_np[:L_s]) + torch.from_numpy(dtb_np).unsqueeze(0)
    )
    o_torch, rec_torch = _chunked_gdn_single_seq_torch(
        q_s, k_s, v_s, g_s, beta_s, torch.zeros(n_v, d_k, d_v, dtype=torch.float32)
    )

    qkv_j, b_j, a_j = jnp.asarray(qkv_np), jnp.asarray(b_np), jnp.asarray(a_np)
    cw_j, alog_j, dtb_j = jnp.asarray(cw_np), jnp.asarray(alog_np), jnp.asarray(dtb_np)
    cp0 = jnp.zeros((8, K - 1, cd), dtype=jnp.float32)
    rp0 = jnp.zeros((8, n_v, d_k, d_v), dtype=jnp.float32)

    # Run L0 single seq (0..150) with snapshot at 128 -> slot 2, final -> slot 1
    seg_cu0 = jnp.array([0, 150, 150, 150], dtype=jnp.int32)
    seg_lens0 = jnp.array([150, 0, 0], dtype=jnp.int32)
    n_segs0 = jnp.array([1], dtype=jnp.int32)
    r_idx0 = jnp.array([0, 0, 0], dtype=jnp.int32)
    w_idx0 = jnp.array([1, 0, 0], dtype=jnp.int32)
    skip0 = jnp.array([False, True, True])
    snaps0 = jnp.array([[2, 0], [0, 0], [0, 0]], dtype=jnp.int32)

    with jax.default_matmul_precision("highest"):
        o_p0, cp_p0, rp_p0 = fused_tree_conv1d_gdn_pallas(
            qkv_j, b_j, a_j, cw_j, alog_j, dtb_j, cp0, rp0,
            seg_cu0, seg_lens0, n_segs0, r_idx0, w_idx0, skip0,
            n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, kernel_size=K,
            snapshot_every=128, snapshot_slots=snaps0, mark_dtype="fp32", interpret=True,
        )
        o_w0, cp_w0, rp_w0 = jax_gdn_tree_level_step_while(
            qkv_j, b_j, a_j, cw_j, alog_j, dtb_j, cp0, rp0,
            seg_cu0, seg_lens0, n_segs0, r_idx0, w_idx0, skip0,
            n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, kernel_size=K,
            snapshot_every=128, snapshot_slots=snaps0, mark_dtype="fp32",
        )

    assert np.max(np.abs(np.asarray(o_p0[:L_s]) - o_torch.numpy())) < 1e-5
    assert np.max(np.abs(np.asarray(cp_p0[1]) - conv_st_t.numpy())) < 1e-5
    assert np.max(np.abs(np.asarray(rp_p0[1]) - rec_torch.numpy())) < 1e-5
    assert float(jnp.max(jnp.abs(o_p0 - o_w0))) < 1e-5
    assert float(jnp.max(jnp.abs(cp_p0 - cp_w0))) < 1e-5
    assert float(jnp.max(jnp.abs(rp_p0 - rp_w0))) < 1e-5
    # Verify 128-aligned periodic snapshot in slot 2 is non-zero and exact!
    assert float(jnp.max(jnp.abs(rp_p0[2]))) > 0.0
    assert float(jnp.max(jnp.abs(rp_p0[2] - rp_w0[2]))) < 1e-5

    # 2. Multi-branch L1 sharing parent slot 1, skip_writeback=True leaves, preserving L0 outputs
    seg_cu1 = jnp.array([150, 230, 340, 340], dtype=jnp.int32)
    seg_lens1 = jnp.array([80, 110, 0], dtype=jnp.int32)
    n_segs1 = jnp.array([2], dtype=jnp.int32)
    r_idx1 = jnp.array([1, 1, 0], dtype=jnp.int32)
    w_idx1 = jnp.array([3, 4, 0], dtype=jnp.int32)
    skip1 = jnp.array([True, True, True])

    with jax.default_matmul_precision("highest"):
        o_p1, cp_p1, rp_p1 = fused_tree_conv1d_gdn_pallas(
            qkv_j, b_j, a_j, cw_j, alog_j, dtb_j, cp_p0, rp_p0,
            seg_cu1, seg_lens1, n_segs1, r_idx1, w_idx1, skip1,
            n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, kernel_size=K,
            out_init=o_p0, interpret=True,
        )
        o_w1, cp_w1, rp_w1 = jax_gdn_tree_level_step_while(
            qkv_j, b_j, a_j, cw_j, alog_j, dtb_j, cp_w0, rp_w0,
            seg_cu1, seg_lens1, n_segs1, r_idx1, w_idx1, skip1,
            n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, kernel_size=K,
            out_init=o_w0,
        )
    assert float(jnp.max(jnp.abs(o_p1 - o_w1))) < 1e-5
    # Leaves skipped writeback: pools must be bit-identical to pre-L1 state (slots 3 and 4 remain 0)
    assert jnp.array_equal(cp_p1, cp_p0)
    assert jnp.array_equal(rp_p1, rp_p0)
    assert float(jnp.max(jnp.abs(rp_p1[3]))) == 0.0
    assert float(jnp.max(jnp.abs(rp_p1[4]))) == 0.0

    # 3. Empty level (n_active=0) fast-path no-op: preserves out_init and pools bit-for-bit
    o_empty, cp_empty, rp_empty = fused_tree_conv1d_gdn_pallas(
        qkv_j, b_j, a_j, cw_j, alog_j, dtb_j, cp_p1, rp_p1,
        seg_cu1, seg_lens1, jnp.array([0], dtype=jnp.int32), r_idx1, w_idx1, jnp.array([False, False, False]),
        n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, kernel_size=K,
        out_init=o_p1, interpret=True,
    )
    assert jnp.array_equal(o_empty, o_p1)
    assert jnp.array_equal(cp_empty, cp_p1)
    assert jnp.array_equal(rp_empty, rp_p1)

    # 4. bf16 mark_dtype (strict HBM-boundary conversion) + fp32 pool guard
    rp0_bf16 = jnp.zeros((8, n_v, d_k, d_v), dtype=jnp.bfloat16)
    with pytest.raises(ValueError, match="mark_dtype='fp32' requires float32"):
        fused_tree_conv1d_gdn_pallas(
            qkv_j, b_j, a_j, cw_j, alog_j, dtb_j, cp0, rp0_bf16,
            seg_cu0, seg_lens0, n_segs0, r_idx0, w_idx0, skip0,
            n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, kernel_size=K, mark_dtype="fp32", interpret=True,
        )
    with jax.default_matmul_precision("highest"):
        o_pb, cp_pb, rp_pb = fused_tree_conv1d_gdn_pallas(
            qkv_j, b_j, a_j, cw_j, alog_j, dtb_j, cp0, rp0_bf16,
            seg_cu0, seg_lens0, n_segs0, r_idx0, w_idx0, skip0,
            n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, kernel_size=K, mark_dtype="bf16", interpret=True,
        )
        o_wb, cp_wb, rp_wb = jax_gdn_tree_level_step_while(
            qkv_j, b_j, a_j, cw_j, alog_j, dtb_j, cp0, rp0_bf16,
            seg_cu0, seg_lens0, n_segs0, r_idx0, w_idx0, skip0,
            n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, kernel_size=K, mark_dtype="bf16",
        )
    assert rp_pb.dtype == jnp.bfloat16
    assert float(jnp.max(jnp.abs(o_pb - o_wb))) < 1e-5
    assert float(jnp.max(jnp.abs(rp_pb.astype(jnp.float32) - rp_wb.astype(jnp.float32)))) < 1e-4

    # 5. Correlated / identical keys stability: 0 NaNs / 0 Infs and exact parity vs `lax_while`
    qkv_corr = jnp.tile(jnp.ones((1, cd), dtype=jnp.float32) * 0.7, (128, 1))
    b_corr = jnp.full((128, n_v), 2.5, dtype=jnp.float32)  # sigmoid(2.5) ~ 0.924
    a_corr = jnp.full((128, n_v), -4.0, dtype=jnp.float32)  # very small decay (high correlation!)
    with jax.default_matmul_precision("highest"):
        o_pc, _, rp_pc = fused_tree_conv1d_gdn_pallas(
            qkv_corr, b_corr, a_corr, cw_j, alog_j, dtb_j, cp0, rp0,
            jnp.array([0, 128], dtype=jnp.int32), jnp.array([128], dtype=jnp.int32), jnp.array([1], dtype=jnp.int32),
            jnp.array([0], dtype=jnp.int32), jnp.array([1], dtype=jnp.int32), jnp.array([False]),
            n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, kernel_size=K, interpret=True,
        )
        o_wc, _, rp_wc = jax_gdn_tree_level_step_while(
            qkv_corr, b_corr, a_corr, cw_j, alog_j, dtb_j, cp0, rp0,
            jnp.array([0, 128], dtype=jnp.int32), jnp.array([128], dtype=jnp.int32), jnp.array([1], dtype=jnp.int32),
            jnp.array([0], dtype=jnp.int32), jnp.array([1], dtype=jnp.int32), jnp.array([False]),
            n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, kernel_size=K,
        )
    assert bool(jnp.all(jnp.isfinite(o_pc))) and bool(jnp.all(jnp.isfinite(rp_pc)))
    assert float(jnp.max(jnp.abs(o_pc - o_wc))) < 1e-4
    assert float(jnp.max(jnp.abs(rp_pc - rp_wc))) < 1e-4


def test_gdn_pallas_48head_vmem_tiling_and_tpu_mosaic_mlir_lowering():
    """Verify 48-head (`kev-27b`) head-group VMEM budgeting (< 16 MiB) and TPU Mosaic MLIR lowering."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax import export
    from jax._src.pallas.mosaic import lowering as mosaic_lowering

    # 1. Head-group VMEM sizing across 4B/9B (32 heads), 27B TP=1 (48 heads), and 27B TP=2 (24 heads)
    hg_27b = select_head_group_size(16, 48, 128, 128, mark_dtype="fp32")
    assert hg_27b <= 16 and 48 % hg_27b == 0 and hg_27b % 3 == 0
    vmem_27b = vmem_bytes_for_head_group(
        num_kq_heads=16, num_v_heads=48, d_k=128, d_v=128, head_group=hg_27b, mark_dtype="fp32"
    )
    assert vmem_27b < DEFAULT_VMEM_BUDGET_BYTES, f"27B VMEM {vmem_27b} exceeded 16 MiB"

    # SF1: TP=2 kev-27b (n_kq=8, n_v=24) must cap head_group <= 16 (picking 12, not 24)
    cfg_27b_tp2 = GDNConfig(8, 24, 128, 128, mark_dtype="bf16")
    assert cfg_27b_tp2.head_group == 12
    assert cfg_27b_tp2.zero_copy_conv_pool is True
    assert cfg_27b_tp2.compiler_vmem_limit_bytes >= 32 * 1024 * 1024

    # Full un-tiled 48 heads WOULD exceed 16 MiB — proving partitioning is necessary
    vmem_untiled_48 = vmem_bytes_for_head_group(
        num_kq_heads=16, num_v_heads=48, d_k=128, d_v=128, head_group=48, mark_dtype="fp32"
    )
    assert vmem_untiled_48 > DEFAULT_VMEM_BUDGET_BYTES

    cfg_4b = GDNConfig(16, 32, 128, 128, mark_dtype="bf16")
    assert cfg_4b.head_group <= 16 and cfg_4b.estimated_vmem_bytes < DEFAULT_VMEM_BUDGET_BYTES

    # 2. TPU Mosaic MLIR export under jax_default_matmul_precision="highest":
    #    Assert ZERO `arith.select` over `bf16` vectors (B1), ZERO `xi1` `tpu.concatenate`,
    #    and ZERO oversized 128x64x128 temp (SF1).
    captured_mlir: list[str] = []
    orig_lower = mosaic_lowering.lower_jaxpr_to_pipelined_module

    def _spy(*a, **kw):
        res = orig_lower(*a, **kw)
        captured_mlir.append(str(res[0] if isinstance(res, tuple) else res))
        return res

    mosaic_lowering.lower_jaxpr_to_pipelined_module = _spy
    try:
        with jax.default_matmul_precision("highest"):
            nkq, nv, dk, dv = 16, 48, 128, 128
            cd = 2 * nkq * dk + nv * dv
            fn = jax.jit(
                lambda qkv_, b_, a_, cw_, al_, db_, cp_, rp_, cu_, sl_, ns_, ri_, wi_, sk_, sn_, oi_: (
                    fused_tree_conv1d_gdn_pallas(
                        qkv_, b_, a_, cw_, al_, db_, cp_, rp_, cu_, sl_, ns_, ri_, wi_, sk_,
                        n_kq=nkq, n_v=nv, d_k=dk, d_v=dv, kernel_size=4,
                        snapshot_every=128, snapshot_slots=sn_, mark_dtype="bf16", out_init=oi_,
                        interpret=False,
                    )
                )
            )
            exported = export.export(fn, platforms=("tpu",))(
                jax.ShapeDtypeStruct((256, cd), jnp.bfloat16),
                jax.ShapeDtypeStruct((256, nv), jnp.bfloat16),
                jax.ShapeDtypeStruct((256, nv), jnp.bfloat16),
                jax.ShapeDtypeStruct((cd, 1, 4), jnp.bfloat16),
                jax.ShapeDtypeStruct((nv,), jnp.float32),
                jax.ShapeDtypeStruct((nv,), jnp.float32),
                jax.ShapeDtypeStruct((8, 3, cd), jnp.float32),
                jax.ShapeDtypeStruct((8, nv, dk, dv), jnp.bfloat16),
                jax.ShapeDtypeStruct((17,), jnp.int32),
                jax.ShapeDtypeStruct((16,), jnp.int32),
                jax.ShapeDtypeStruct((1,), jnp.int32),
                jax.ShapeDtypeStruct((16,), jnp.int32),
                jax.ShapeDtypeStruct((16,), jnp.int32),
                jax.ShapeDtypeStruct((16,), jnp.bool_),
                jax.ShapeDtypeStruct((16, 4), jnp.int32),
                jax.ShapeDtypeStruct((256, nv, dv), jnp.bfloat16),
            )
            assert "tpu_custom_call" in exported.mlir_module()
    finally:
        mosaic_lowering.lower_jaxpr_to_pipelined_module = orig_lower

    assert len(captured_mlir) == 1
    for line in captured_mlir[0].splitlines():
        if "arith.select" in line:
            assert "bf16" not in line, f"Forbidden Mosaic bf16 arith.select found: {line}"
        if "tpu.concatenate" in line:
            assert "xi1" not in line, f"Forbidden Mosaic i1 concatenate found: {line}"
        assert "128x64x128" not in line, f"Oversized [128, 64, 128] temp found: {line}"

    # 3. SF5: Zero-copy 128-aligned conv_pool direct HBM slicing parity (2 head groups, d_k=d_v=128)
    rng = np.random.default_rng(19)
    nkq_z, nv_z, dk_z, dv_z, K_z = 2, 4, 128, 128, 4
    cd_z = 2 * nkq_z * dk_z + nv_z * dv_z
    T_z = 140
    qkv_z = jnp.asarray(rng.standard_normal((T_z, cd_z)).astype(np.float32) * 0.1)
    b_z = jnp.asarray(rng.standard_normal((T_z, nv_z)).astype(np.float32) * 0.3)
    a_z = jnp.asarray(rng.standard_normal((T_z, nv_z)).astype(np.float32) * 0.3)
    cw_z = jnp.asarray(rng.standard_normal((cd_z, 1, K_z)).astype(np.float32) * 0.1)
    al_z = jnp.asarray(rng.standard_normal((nv_z,)).astype(np.float32) * 0.2 - 1.0)
    db_z = jnp.asarray(rng.standard_normal((nv_z,)).astype(np.float32) * 0.1)
    cp_z = jnp.zeros((4, K_z - 1, cd_z), dtype=jnp.float32)
    rp_z = jnp.zeros((4, nv_z, dk_z, dv_z), dtype=jnp.float32)
    cu_z = jnp.array([0, 70, 140], dtype=jnp.int32)
    sl_z = jnp.array([70, 70], dtype=jnp.int32)
    ns_z = jnp.array([2], dtype=jnp.int32)
    ri_z = jnp.array([0, 0], dtype=jnp.int32)
    wi_z = jnp.array([1, 2], dtype=jnp.int32)
    sk_z = jnp.array([False, False])
    with jax.default_matmul_precision("highest"):
        o_pz, cp_pz, rp_pz = fused_tree_conv1d_gdn_pallas(
            qkv_z, b_z, a_z, cw_z, al_z, db_z, cp_z, rp_z, cu_z, sl_z, ns_z, ri_z, wi_z, sk_z,
            n_kq=nkq_z, n_v=nv_z, d_k=dk_z, d_v=dv_z, kernel_size=K_z, head_group=2, interpret=True,
        )
        o_wz, cp_wz, rp_wz = jax_gdn_tree_level_step_while(
            qkv_z, b_z, a_z, cw_z, al_z, db_z, cp_z, rp_z, cu_z, sl_z, ns_z, ri_z, wi_z, sk_z,
            n_kq=nkq_z, n_v=nv_z, d_k=dk_z, d_v=dv_z, kernel_size=K_z,
        )
    assert float(jnp.max(jnp.abs(o_pz - o_wz))) < 1e-5
    assert float(jnp.max(jnp.abs(cp_pz - cp_wz))) < 1e-5
    assert float(jnp.max(jnp.abs(rp_pz - rp_wz))) < 1e-5

    # 4. SF2: OOB r_base / read_slot / write_slot / snapshot_slot metadata sanitization
    from flide_torchtpu.kernels.gdn_pallas.metadata import build_tree_gdn_metadata

    meta_oob = build_tree_gdn_metadata(
        seg_cu=jnp.array([0, 500, -10, 500], dtype=jnp.int32),
        seg_lens=jnp.array([128, 64, 32], dtype=jnp.int32),
        n_segs=jnp.array([3], dtype=jnp.int32),
        read_state_indices=jnp.array([99, 1, 2], dtype=jnp.int32),
        write_state_indices=jnp.array([4, 5, 6], dtype=jnp.int32),
        skip_writeback=jnp.array([False, False, False]),
        num_tokens=140,
        pool_size=4,
        chunk_size=64,
        snapshot_every=128,
        snapshot_slots=jnp.array([[10], [20], [30]], dtype=jnp.int32),
    )
    assert int(jnp.max(meta_oob.read_state_idx)) < 4
    assert int(jnp.max(meta_oob.write_state_idx)) < 4
    assert int(jnp.max(meta_oob.ckpt_slots)) < 4
    assert int(jnp.min(meta_oob.r_base)) >= 0
    assert int(jnp.max(meta_oob.r_base + meta_oob.r_size)) <= 140
    # Running interpret with OOB indices must not crash or corrupt pool slots!
    o_oob, cp_oob, rp_oob = fused_tree_conv1d_gdn_pallas(
        qkv_z, b_z, a_z, cw_z, al_z, db_z, cp_z, rp_z,
        jnp.array([0, 500, 500], dtype=jnp.int32),
        jnp.array([64, 64], dtype=jnp.int32),
        jnp.array([2], dtype=jnp.int32),
        jnp.array([99, 88], dtype=jnp.int32),
        jnp.array([4, 7], dtype=jnp.int32),
        jnp.array([False, False]),
        n_kq=nkq_z, n_v=nv_z, d_k=dk_z, d_v=dv_z, kernel_size=K_z, head_group=2, interpret=True,
    )
    assert bool(jnp.all(jnp.isfinite(o_oob)))
    assert jnp.array_equal(cp_oob, cp_z) and jnp.array_equal(rp_oob, rp_z)


def test_registry_zero_vllm_torchtpu_dependency_and_backend_routing(monkeypatch):
    """Verify native tree GDN registers cleanly via `registry.py` with `vllm_torchtpu` blocked."""
    jax = pytest.importorskip("jax")

    captured_ops: dict[str, dict] = {}

    class _FakeOp:
        def __init__(self, fn):
            self.fn = fn
            self.fake_fn = None

        def register_fake(self, f):
            self.fake_fn = f

    def _fake_jax_op(name, fn, *, donate_argnums=()):
        captured_ops[name] = {"fn": fn, "donate_argnums": donate_argnums}
        return _FakeOp(fn)

    fake_pallas = types.ModuleType("torch_tpu._internal.pallas")
    fake_pallas.jax_op = _fake_jax_op  # type: ignore[attr-defined]
    fake_internal = types.ModuleType("torch_tpu._internal")
    fake_internal.pallas = fake_pallas  # type: ignore[attr-defined]
    fake_torch_tpu = types.ModuleType("torch_tpu")
    fake_torch_tpu._internal = fake_internal  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch_tpu", fake_torch_tpu)
    monkeypatch.setitem(sys.modules, "torch_tpu._internal", fake_internal)
    monkeypatch.setitem(sys.modules, "torch_tpu._internal.pallas", fake_pallas)
    # Explicitly block vllm_torchtpu import!
    monkeypatch.setitem(sys.modules, "vllm_torchtpu", None)
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.kernels", None)
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.kernels.gdn", None)
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.kernels.gdn.v3", None)
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.kernels.gdn.v3.wrapper", None)
    monkeypatch.setattr(gdn_mod, "_TREE_OP_CACHE", {})
    clear_kernel_registry()

    try:
        info = get_kernel_backend_info()
        assert info["vllm_torchtpu_required"] is False
        assert info["default_tree_gdn_backend"] == "pallas"

        # Default get_tpu_gdn_tree_level_op -> native gdn_pallas (zero vllm_torchtpu import!)
        op_eager = get_tpu_gdn_tree_level_op(16, 48, 128, 128, 4, mark_dtype="fp32", donate_pools=False)
        op_comp = get_tpu_gdn_tree_level_op(16, 48, 128, 128, 4, mark_dtype="fp32", donate_pools=True)
        assert op_eager is not op_comp
        # Caching returns exact same op on repeat call
        assert get_tpu_gdn_tree_level_op(16, 48, 128, 128, 4, mark_dtype="fp32", donate_pools=False) is op_eager

        regs = list_registered_kernels()
        assert len(regs) == 2
        eager_reg = next(r for r in regs if not r["donate_pools"])
        comp_reg = next(r for r in regs if r["donate_pools"])
        assert eager_reg["backend"] == "pallas"
        assert eager_reg["donate_argnums"] == ()
        assert comp_reg["donate_argnums"] == (6, 7)
        assert all(v is jax.Array for k, v in op_eager.fn.__annotations__.items() if k != "return")

        # `backend="while_ref"` routes cleanly to lax_while reference
        op_ref = get_tpu_gdn_tree_level_op(2, 4, 8, 8, 4, backend="while_ref", donate_pools=False)
        assert op_ref is not None
        assert any("tree_while" in k for k in captured_ops)

        # `register_tpu_kernels` batch helper
        summary = register_tpu_kernels(
            gdn_geometries=[{"n_kq": 16, "n_v": 32, "d_k": 128, "d_v": 128, "mark_dtype": "bf16"}]
        )
        assert summary["vllm_torchtpu_required"] is False
        assert any("16x32x128x128" in s for s in summary["newly_registered"])
    finally:
        clear_kernel_registry()


# ---------------------------------------------------------------------------
# Workstream B Tests: Dense Ladders, P_bucket Zero-Contamination, Warmup & Splitting
# ---------------------------------------------------------------------------


def test_dense_ladders_p_bucket_dump_zero_contamination_warmup_and_batch_split(monkeypatch):
    """Verify dense ladders, P_bucket dump-page isolation (+-1e4), all-rung capture_tree, and batch splitting."""
    expected_ladder = (256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 10240, 12288, 16384, 20480)
    assert TPU_FLAT_LADDER == expected_ladder
    assert FLAT_LADDER == expected_ladder
    assert TREE_LADDER == expected_ladder
    assert all(r % 128 == 0 for r in TPU_FLAT_LADDER)
    # Dense geometric ratios cap worst-case padding waste at <= 33.4% overall and <= 25% on upper rungs
    assert (10240 - 8193) / 10240 <= 0.25
    assert (12288 - 10241) / 12288 <= 0.25
    assert (20480 - 16385) / 20480 <= 0.25

    # Dense P_bucket rungs
    assert _TREE_P_BUCKETS == (16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
    assert Qwen35Tpu._select_tree_p_bucket(17) == 32
    assert Qwen35Tpu._select_tree_p_bucket(33) == 48
    assert Qwen35Tpu._select_tree_p_bucket(49) == 64
    assert Qwen35Tpu._select_tree_p_bucket(65) == 96
    assert Qwen35Tpu._select_tree_p_bucket(513) == 768
    assert Qwen35Tpu._select_tree_p_bucket(1025) == 2048

    # End-to-end forward_tree with dump page 0 poisoned with +-1e4 -> zero contamination + exact parity!
    torch.manual_seed(99)
    lm_ref = _MiniQwen35CausalLM().eval()
    torch.manual_seed(99)
    lm_tree = _MiniQwen35CausalLM().eval()
    bb_ref = Qwen35Tpu(lm_ref, device=torch.device("cpu"), dtype=torch.float32, experimental_prefix_tree=False)
    bb_tree = Qwen35Tpu(lm_tree, device=torch.device("cpu"), dtype=torch.float32, experimental_prefix_tree=True)
    g_ref = TpuRequestGraphs(bb_ref, flat_ladder=(256, 512, 768))
    g_tree = TpuRequestGraphs(bb_tree, flat_ladder=(256, 512, 768))

    # Poison dump page 0 in every attention pool with +-1e4!
    for kp, vp in zip(bb_tree.radix_arena.k_pools, bb_tree.radix_arena.v_pools):
        kp[:, DUMP_PAGE_IDX].fill_(1.0e4)
        vp[:, DUMP_PAGE_IDX].fill_(-1.0e4)

    rng = np.random.default_rng(314)
    pre = rng.integers(1, 200, size=150).tolist()
    s1 = rng.integers(1, 200, size=14).tolist()
    s2 = rng.integers(1, 200, size=18).tolist()
    y_ref = g_ref.run_flat([(pre, [s1, s2])])
    y_tree = g_tree.run_flat([(pre, [s1, s2])])
    assert y_ref is not None and y_tree is not None
    assert torch.isfinite(y_tree).all()
    assert (y_tree - y_ref).abs().max().item() < 1e-4
    # Bucket picked dense 256 rung (not 512!) and compacted empty L0 level
    assert bb_tree._last_tree_bucket[0] == 256
    assert bb_tree._last_tree_active_levels == 3  # L1, L2, L3 compacted (L0 empty skipped!)

    # Verify capture_tree pre-warms ALL configured rungs up to max_tokens with per-rung P_bucket (B2)!
    from flide_torchtpu.backbones import qwen35_graphs as qg_mod

    warmed_shapes: list[tuple[int, int]] = []
    dynamo_limits: list[int] = []
    monkeypatch.setattr(qg_mod, "is_tpu_device", lambda _d: True)
    monkeypatch.setattr(qg_mod, "synchronize", lambda _d: None)
    monkeypatch.setattr(qg_mod, "configure_dynamo_for_tpu", lambda cache_limit=64: dynamo_limits.append(cache_limit))
    monkeypatch.setattr(torch, "compile", lambda fn, **_kw: fn)
    g_tree_dyn = TpuRequestGraphs(bb_tree, flat_ladder=(256, 4096, 8192, 20480))
    assert dynamo_limits[-1] == 128
    monkeypatch.setattr(
        g_tree_dyn,
        "_tree_compiled_fn",
        lambda ids, pos, ranges, pt, *rest: (warmed_shapes.append((int(ids.shape[0]), int(pt.shape[0]))), torch.zeros((4, 64)))[1],
    )
    g_tree_dyn.capture_tree(max_tokens=8192)
    assert warmed_shapes == [(256, 16), (4096, 32), (8192, 64)]
    assert ("tree", 256) in g_tree_dyn.graphs and ("tree", 4096) in g_tree_dyn.graphs and ("tree", 8192) in g_tree_dyn.graphs
    # Explicit rungs override including 20480 -> p_bucket=192
    warmed_shapes.clear()
    g_tree_dyn.capture_tree(rungs=[20480])
    assert warmed_shapes == [(20480, 192)]
    monkeypatch.undo()

    # Verify VMEM-safe chunked batch splitting in run_flat, including SF4 singleton large req (> max_tokens but <= flat_max)
    reqs_multi = [
        (rng.integers(1, 200, size=80).tolist(), [rng.integers(1, 200, size=20).tolist()]),
        (rng.integers(1, 200, size=90).tolist(), [rng.integers(1, 200, size=20).tolist()]),
        (rng.integers(1, 200, size=85).tolist(), [rng.integers(1, 200, size=15).tolist()]),
    ]
    g_small_cap = TpuRequestGraphs(bb_ref, flat_ladder=(128, 256))
    y_full = g_ref.run_flat(reqs_multi)
    y_split = g_small_cap.run_flat(reqs_multi)  # total 310 > flat_max 256 -> auto-splits into 2 sub-rounds!
    assert y_full is not None and y_split is not None
    assert y_split.shape == y_full.shape
    assert (y_split - y_full).abs().max().item() < 1e-4

    # SF4: Single request with 180 tokens > max_safe_flat_tokens=150 (but <= flat_max=256) alongside 50-token request
    req_big = (rng.integers(1, 200, size=160).tolist(), [rng.integers(1, 200, size=20).tolist()])
    req_sml = (rng.integers(1, 200, size=40).tolist(), [rng.integers(1, 200, size=10).tolist()])
    monkeypatch.setattr(bb_ref, "max_safe_flat_tokens", lambda: 150)
    batches = g_small_cap._split_flat_batches([req_big, req_sml], max_tokens=150)
    assert batches is not None and len(batches) == 2 and len(batches[0]) == 1 and len(batches[1]) == 1
    y_sf4_ref = torch.cat([g_ref.run_flat([req_big]), g_ref.run_flat([req_sml])], dim=0)
    y_sf4 = g_small_cap.run_flat([req_big, req_sml])
    assert y_sf4 is not None and (y_sf4 - y_sf4_ref).abs().max().item() < 1e-4
    monkeypatch.undo()


# ---------------------------------------------------------------------------
# Workstream C Tests: `TpuVisionTower` Parity, Cache, Mid-Image Slicing, M-RoPE & W6
# ---------------------------------------------------------------------------


def test_tpu_vision_tower_parity_patchify_lru_cache_and_opt_out(monkeypatch):
    """Verify `TpuVisionTower` exact numerical parity (< 1e-3) vs Flide vision math + LRU cache + env opt-out."""
    tower = _build_mini_vision_tower(seed=7, hidden=32, out_hidden=64)

    # 1. Single image via patchify: [3, 16, 16] with patch=4, merge=2, temporal=2 -> grid (1, 4, 4), 16 patches -> 4 merged tokens
    torch.manual_seed(123)
    img1 = torch.randn(3, 16, 16)
    px1 = patchify(img1, patch=4, merge=2, temporal=2)
    grid1 = torch.tensor([[1, 4, 4]], dtype=torch.long)
    out1 = tower(px1, grid1)
    ref1 = _reference_flide_vision_forward(tower, px1, grid1)
    assert out1.shape == (4, 64)
    assert (out1 - ref1).abs().max().item() < 1e-5

    # 2. Multi-image / multi-frame block-diagonal segment attention: grid [(1, 4, 4), (2, 4, 6)]
    img2 = torch.randn(3, 16, 24)
    px2 = patchify(img2, patch=4, merge=2, temporal=2)
    px_multi = torch.cat([px1, px2, px2 * 0.5], dim=0)
    grid_multi = torch.tensor([[1, 4, 4], [2, 4, 6]], dtype=torch.long)
    out_m = tower(px_multi, grid_multi)
    ref_m = _reference_flide_vision_forward(tower, px_multi, grid_multi)
    assert out_m.shape == (4 + 2 * 6, 64)
    assert (out_m - ref_m).abs().max().item() < 1e-5

    # 3. Static-grid LRU cache hit on repeated screenshot size (zero extra _compute_grid_constants calls)
    grid_calls = 0
    orig_consts = tower._compute_grid_constants

    def _count_consts(*a, **kw):
        nonlocal grid_calls
        grid_calls += 1
        return orig_consts(*a, **kw)

    monkeypatch.setattr(tower, "_compute_grid_constants", _count_consts)
    _ = tower(px1 * 1.1, grid1)  # Already cached from step 1 -> 0 calls!
    assert grid_calls == 0

    # 4. VisionEmbeddingCache hit/miss + mid-image tail slicing
    fwd_calls = 0
    orig_fwd = tower.forward

    def _count_fwd(*a, **kw):
        nonlocal fwd_calls
        fwd_calls += 1
        return orig_fwd(*a, **kw)

    monkeypatch.setattr(tower, "forward", _count_fwd)
    digest_a = b"screen_a_digest_16"
    emb_miss = tower.encode_images_cached(px1, grid1, media_digests=[digest_a])
    assert fwd_calls == 1 and tower.embedding_cache.misses == 1 and tower.embedding_cache.hits == 0

    emb_hit = tower.encode_images_cached(px1, grid1, media_digests=[digest_a])
    assert fwd_calls == 1 and tower.embedding_cache.hits == 1
    assert torch.equal(emb_hit, emb_miss)

    # Mid-image tail slice [2:4] served directly from VisionEmbeddingCache (0 forward calls)
    tail_hit = tower.encode_images_cached(px1, grid1, media_digests=[digest_a], row_slices=[(2, 4)])
    assert fwd_calls == 1 and tail_hit.shape == (2, 64)
    assert torch.equal(tail_hit, emb_miss[2:4])

    # 5. Vision loading opt-out flags (`FLIDE_TPU_DISABLE_VISION=1` and `enable_vision=False`)
    fake_cfg = types.SimpleNamespace(vision_config={"hidden_size": 32})
    monkeypatch.delenv("FLIDE_TPU_DISABLE_VISION", raising=False)
    assert is_vision_enabled(None, config=fake_cfg) is True
    assert is_vision_enabled(False, config=fake_cfg) is False
    monkeypatch.setenv("FLIDE_TPU_DISABLE_VISION", "1")
    assert is_vision_enabled(None, config=fake_cfg) is False
    assert is_vision_enabled(True, config=fake_cfg) is True


def test_multimodal_tree_mrope_mid_image_resume_and_w6_media_key_collision_rejection(monkeypatch):
    """End-to-end TPU multimodal `forward_tree`: M-RoPE `pos3`, `VisionEmbeddingCache`, mid-image tail slicing, and W6 media_keys."""
    IMG_PAD = 500
    torch.manual_seed(55)
    lm_ref = _MiniMultimodalQwen35(image_token_id=IMG_PAD).eval()
    torch.manual_seed(55)
    lm_tree = _MiniMultimodalQwen35(image_token_id=IMG_PAD).eval()

    tower_ref = _build_mini_vision_tower(seed=21, hidden=32, out_hidden=64)
    tower_tree = _build_mini_vision_tower(seed=21, hidden=32, out_hidden=64)

    bb_ref = Qwen35Tpu(
        lm_ref, device=torch.device("cpu"), dtype=torch.float32,
        experimental_prefix_tree=False, vision_tower=tower_ref,
    )
    bb_tree = Qwen35Tpu(
        lm_tree, device=torch.device("cpu"), dtype=torch.float32,
        experimental_prefix_tree=True, vision_tower=tower_tree,
    )
    g_ref = TpuRequestGraphs(bb_ref, flat_ladder=(256, 512, 768))
    g_tree = TpuRequestGraphs(bb_tree, flat_ladder=(256, 512, 768))
    assert g_ref.media is True and g_tree.media is True

    # Construct W6-style GUI agent prefix where an image spans across the TPU_PAGE=128 boundary!
    # Text [0..120) + 16 image tokens [120..136) (grid 1x8x8, merge=2 -> 4x4=16 tokens) + Text [136..256)
    rng = np.random.default_rng(606)
    text_pre = rng.integers(1, 400, size=120).tolist()
    text_post = rng.integers(1, 400, size=120).tolist()
    prefix = text_pre + [IMG_PAD] * 16 + text_post  # 256 tokens = 2 pages of 128!
    q1 = rng.integers(1, 400, size=12).tolist()
    q2 = rng.integers(1, 400, size=14).tolist()

    # Two distinct screenshots (red vs blue) with 100% IDENTICAL `<|image_pad|>` token IDs!
    grid = torch.tensor([[1, 8, 8]], dtype=torch.long)  # 64 patches -> 16 merged tokens
    torch.manual_seed(1)
    px_red = torch.randn(64, 3 * 2 * 4 * 4) + 1.5
    torch.manual_seed(2)
    px_blue = torch.randn(64, 3 * 2 * 4 * 4) - 1.5

    d_red = b"screenshot_red_01"
    d_blue = b"screenshot_blue_2"
    vis_red = {"pixel_values": px_red, "image_grid_thw": grid, "media_digests": [d_red]}
    vis_blue = {"pixel_values": px_blue, "image_grid_thw": grid, "media_digests": [d_blue]}

    pos3, offset = bb_tree.vision_positions(prefix, vis_red)
    assert pos3.shape == (3, 256)
    # Verify M-RoPE actually differs across axes (h != w inside image span [120..136))
    assert not torch.equal(pos3[1, 120:136], pos3[2, 120:136])
    # Verify slice_mrope_positions matches exact slice
    assert torch.equal(slice_mrope_positions(pos3, 128, 256), pos3[:, 128:256])

    # Flide 64-token page media_keys: image [120..136) touches 64-token blocks 1 ([64..128)) and 2 ([128..192))
    mk64_red = {1: d_red, 2: d_red}
    mk64_blue = {1: d_blue, 2: d_blue}
    assert rebucket_media_keys_64_to_128(mk64_red, 2) != rebucket_media_keys_64_to_128(mk64_blue, 2)

    # 1. Cold run on screenshot RED via run_media / forward_tree vs flat reference (M-RoPE exact parity!)
    y_red_ref = g_ref.run_media(prefix, [q1], vis_red, pos3, offset)
    y_red_tree = g_tree.run_media(prefix, [q1], vis_red, pos3, offset, media_keys=mk64_red)
    assert y_red_ref is not None and y_red_tree is not None
    assert (y_red_tree - y_red_ref).abs().max().item() < 1e-4

    # 2. Second turn on SAME screenshot RED with new question q2 -> hits radix cache, ZERO ViT calls!
    vit_calls = 0
    orig_vit_fwd = tower_tree.forward

    def _spy_vit(*a, **kw):
        nonlocal vit_calls
        vit_calls += 1
        return orig_vit_fwd(*a, **kw)

    monkeypatch.setattr(tower_tree, "forward", _spy_vit)
    y_red2_ref = g_ref.run_media(prefix, [q2], vis_red, pos3, offset)
    y_red2_tree = g_tree.run_media(prefix, [q2], vis_red, pos3, offset, media_keys=mk64_red)
    assert y_red2_ref is not None and y_red2_tree is not None
    assert vit_calls == 0, "Expected 0 vision tower calls on cached screenshot prefix hit"
    assert (y_red2_tree - y_red2_ref).abs().max().item() < 1e-4

    # 3. Mid-image resume test: extend cached first 128 tokens (cuts right inside [120..136) at token 128!)
    #    with a DIFFERENT text tail after token 136 -> must resume at 128, slice image tail rows [8:16] from
    #    VisionEmbeddingCache with ZERO ViT re-execution, and match flat reference bit-for-bit!
    text_post_alt = rng.integers(1, 400, size=120).tolist()
    prefix_alt = text_pre + [IMG_PAD] * 16 + text_post_alt
    pos3_alt, offset_alt = bb_tree.vision_positions(prefix_alt, vis_red)
    # First warm the 128-token prefix [0..128) explicitly so the radix tree has a mark at token 128
    # (page 0 of prefix_red is [0..128), split inside image [120..136)!).
    bb_tree.radix_arena.reset()
    cut_chk, tail_chk = safe_multimodal_resume_cut(128, [(120, 136)], has_vit_cache=True, page_size=TPU_PAGE)
    assert cut_chk == 128 and tail_chk == (0, 8)
    # Warm 128-token prefix ending mid-image (token 128), then resume full 256-token prefix_alt!
    mk64_red_p0 = {1: d_red}
    y_w128_tree = g_tree.run_media(prefix[:128], [q1], vis_red, pos3[:, :128], offset, media_keys=mk64_red_p0)
    assert y_w128_tree is not None
    vit_calls_before_mid = vit_calls
    y_mid_ref = g_ref.run_media(prefix_alt, [q2], vis_red, pos3_alt, offset_alt)
    y_mid_tree = g_tree.run_media(prefix_alt, [q2], vis_red, pos3_alt, offset_alt, media_keys=mk64_red)
    assert y_mid_ref is not None and y_mid_tree is not None
    assert vit_calls == vit_calls_before_mid, "Mid-image resume must slice tail rows from VisionEmbeddingCache without re-running ViT"
    assert (y_mid_tree - y_mid_ref).abs().max().item() < 1e-4

    # 4. Forced media_keys collision rejection: identical `<|image_pad|>` tokens with BLUE screenshot!
    #    Must NOT reuse RED cached KV/GDN pages, MUST run ViT for BLUE, and MUST match BLUE flat ref!
    y_blue_ref = g_ref.run_media(prefix, [q1], vis_blue, pos3, offset)
    y_blue_tree = g_tree.run_media(prefix, [q1], vis_blue, pos3, offset, media_keys=mk64_blue)
    assert y_blue_ref is not None and y_blue_tree is not None
    assert vit_calls > vit_calls_before_mid, "Distinct BLUE screenshot must miss cache and invoke ViT"
    assert (y_blue_tree - y_blue_ref).abs().max().item() < 1e-4
    # Confirm RED and BLUE hidden states are genuinely distinct (not silently collided!)
    assert (y_blue_tree - y_red_tree).abs().max().item() > 1e-2

    # 5. SF3: Mid-image rollback when VisionEmbeddingCache is cleared/evicted!
    #    Warm 128-token prefix ending mid-image (token 128 inside [120, 136)), then clear embedding_cache:
    #    forward_tree must detect cache miss, roll back to pre-image boundary 0, re-run ViT, and match ref!
    bb_tree.radix_arena.reset()
    assert bb_tree.vision_embedding_cache() is tower_tree.embedding_cache  # N1 callable contract
    _ = g_tree.run_media(prefix[:128], [q1], vis_red, pos3[:, :128], offset, media_keys=mk64_red_p0)
    tower_tree.embedding_cache.clear()
    vit_calls_before_evict = vit_calls
    y_evict_tree = g_tree.run_media(prefix_alt, [q2], vis_red, pos3_alt, offset_alt, media_keys=mk64_red)
    assert y_evict_tree is not None
    assert vit_calls > vit_calls_before_evict, "Cleared VisionEmbeddingCache must trigger mid-image rollback & ViT re-run"
    assert (y_evict_tree - y_mid_ref).abs().max().item() < 1e-4

    # 6. B4: Multi-frame video (t=2 -> 2 per-frame <|video_pad|> runs) + combined image/video media_digests,
    #    plus single-branch `spots` inside `pre` with explicit `mm_token_type_ids`!
    VID_PAD = IMG_PAD + 1
    bb_tree.radix_arena.reset()
    # Prefix: 10 text + 4 image tokens (1x4x4) + 10 text + 4 video frame0 + 6 text + 4 video frame1 + 10 text = 48 tokens
    p_mm = (
        rng.integers(1, 400, size=10).tolist()
        + [IMG_PAD] * 4
        + rng.integers(1, 400, size=10).tolist()
        + [VID_PAD] * 4
        + rng.integers(1, 400, size=6).tolist()
        + [VID_PAD] * 4
        + rng.integers(1, 400, size=10).tolist()
    )
    mm_types = np.where(np.asarray(p_mm) == IMG_PAD, 1, np.where(np.asarray(p_mm) == VID_PAD, 2, 0))
    px_img_s = torch.randn(16, 3 * 2 * 4 * 4)
    px_vid_2f = torch.randn(32, 3 * 2 * 4 * 4)  # 2 frames x 16 patches
    vis_iv = {
        "pixel_values": px_img_s,
        "image_grid_thw": torch.tensor([[1, 4, 4]], dtype=torch.long),
        "pixel_values_videos": px_vid_2f,
        "video_grid_thw": torch.tensor([[2, 4, 4]], dtype=torch.long),
        "mm_token_type_ids": mm_types,
        "media_digests": [b"img_d0", b"vid_f0", b"vid_f1"],
    }
    # Single-branch request with spot INSIDE prefix (spot=15 < len(p_mm)=48) and suffix containing IMG_PAD (N2)!
    s_with_imgpad = [IMG_PAD, 42, 43, 44]
    req_b4 = [(p_mm, [s_with_imgpad], vis_iv, False, (15, 49))]
    y_b4_ref = g_ref.run_flat(req_b4)
    y_b4_tree = g_tree.run_flat(req_b4)
    assert y_b4_ref is not None and y_b4_tree is not None
    assert (y_b4_tree - y_b4_ref).abs().max().item() < 1e-4

    # 7. B3: TP mirror regression test for `run_media` in `MIRRORED_GRAPH_CALLS`
    import threading
    from flide_torchtpu.device import MIRRORED_GRAPH_CALLS, TpuTPBackbone

    assert "run_media" in MIRRORED_GRAPH_CALLS
    sent_rpcs: list[tuple] = []

    class _FakeLink:
        def __init__(self):
            self.lock = threading.Lock()

        def send(self, target, name, args, kwargs):
            sent_rpcs.append((target, name, args, kwargs))

        def close(self):
            pass

    tp_bb = TpuTPBackbone(bb_ref, _FakeLink())
    tp_g = tp_bb.request_graphs()
    assert tp_g is not None
    y_tp = tp_g.run_media(prefix, [q1], vis_red, pos3, offset)
    assert y_tp is not None
    assert any(t == "graphs" and n == "run_media" for t, n, _, _ in sent_rpcs)


def test_silicon_bugs_vision_rotary_reinit_and_gdn_v3_smem_threshold(monkeypatch):
    """Regression tests for v7x silicon bugs:
    1. loader._reinit_rotary_module with config-based Qwen3_5VisionRotaryEmbedding (no AttributeError) & dim-based rotary.
    2. gdn_flat_two_pass bypassing vllm_torchtpu pallas_v3 when T > 32768 (e.g. T=58289 kev-27b SMEM OOM guard).
    """
    from flide_torchtpu.loader import _reinit_rotary_module
    from flide_torchtpu.backbones.qwen35_vision import resolve_pixels_tensor

    # Bug 1a: config-based rotary (like transformers Qwen3_5VisionRotaryEmbedding(config))
    class _ConfigRotary(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.rope_type = config.rope_parameters["rope_type"]
            inv = 1.0 / (10000.0 ** (torch.arange(0, 8, 2).float() / 8))
            self.register_buffer("inv_freq", inv, persistent=False)

    vis_cfg = types.SimpleNamespace(rope_parameters={"rope_type": "default"})
    with torch.device("meta"):
        meta_cfg_rot = _ConfigRotary(vis_cfg)
    assert meta_cfg_rot.inv_freq.is_meta
    reinit_cfg = _reinit_rotary_module(meta_cfg_rot, vis_cfg, torch.device("cpu"))
    assert not reinit_cfg.inv_freq.is_meta and reinit_cfg.rope_type == "default"
    assert torch.allclose(reinit_cfg.inv_freq, _ConfigRotary(vis_cfg).inv_freq)

    # Bug 1b: dim-based rotary (older Qwen2.5-VL style VisionRotaryEmbedding(dim))
    class _DimRotary(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            inv = 1.0 / (10000.0 ** (torch.arange(0, dim, 2).float() / dim))
            self.register_buffer("inv_freq", inv, persistent=False)

    with torch.device("meta"):
        meta_dim_rot = _DimRotary(8)
    assert meta_dim_rot.inv_freq.is_meta
    reinit_dim = _reinit_rotary_module(meta_dim_rot, vis_cfg, torch.device("cpu"))
    assert not reinit_dim.inv_freq.is_meta and reinit_dim.inv_freq.shape == (4,)

    # Bug 1c: resolve_pixels_tensor with uint8 pixel_images_u8 + pixel_resize (CPU bicubic before device transfer)
    img_u8 = torch.randint(0, 256, (3, 20, 20), dtype=torch.uint8)
    vis_u8 = {
        "pixel_images_u8": [img_u8],
        "pixel_resize": [(16, 16)],
        "pixel_patch": (4, 2, 2),
        "pixel_scale": (torch.tensor(127.5), torch.tensor(127.5)),
    }
    px_res = resolve_pixels_tensor(vis_u8, "pixel_values", torch.device("cpu"))
    assert px_res.shape == (16, 3 * 2 * 4 * 4) and px_res.dtype == torch.float32

    # Bug 2: gdn_flat_two_pass SMEM guard at T > 32768 (e.g. T=58289 kev-27b)
    called: list[str] = []

    def _fake_v3_op(qkv, *args):
        del args
        called.append(f"v3:{qkv.shape[0]}")
        return torch.zeros(qkv.shape[0], 4, 8, dtype=qkv.dtype)

    def _fake_while_op(qkv, *args):
        del args
        called.append(f"while:{qkv.shape[0]}")
        return torch.ones(qkv.shape[0], 4, 8, dtype=qkv.dtype)

    monkeypatch.setattr(gdn_mod, "is_tpu_device", lambda _d: True)
    monkeypatch.setattr(gdn_mod, "has_vllm_torchtpu_gdn", lambda: True)
    monkeypatch.setattr(gdn_mod, "_VLLM_V3_OP_IDS", {id(_fake_v3_op)})
    monkeypatch.setattr(
        gdn_mod,
        "_get_tpu_gdn_op",
        lambda n_kq, n_v, d_k, d_v, k, use_pallas_v3: _fake_v3_op if use_pallas_v3 else _fake_while_op,
    )

    n_kq, n_v, d_k, d_v, K = 2, 4, 8, 8, 4
    cd = 2 * n_kq * d_k + n_v * d_v
    cw = torch.zeros(cd, 1, K)
    alog = torch.zeros(n_v)
    dtb = torch.zeros(n_v)
    z1 = torch.zeros(1, dtype=torch.int32)
    z2 = torch.zeros(2, dtype=torch.int32)

    # T = 20480 (<= 32768) keeps pre-bound v3 op unchanged
    y_small = gdn_mod.gdn_flat_two_pass(
        torch.empty(20480, cd), torch.empty(20480, n_v), torch.empty(20480, n_v),
        cw, None, alog, dtb, z2, z1, z1, z2, z1, z1, z1,
        n_kq, n_v, d_k, d_v, tpu_op=_fake_v3_op,
    )
    assert y_small.shape == (20480, n_v, d_v) and called[-1] == "v3:20480"

    # T = 58289 (> 32768) bypasses pre-bound v3 op -> routes to SMEM-safe while op!
    y_large = gdn_mod.gdn_flat_two_pass(
        torch.empty(58289, cd), torch.empty(58289, n_v), torch.empty(58289, n_v),
        cw, None, alog, dtb, z2, z1, z1, z2, z1, z1, z1,
        n_kq, n_v, d_k, d_v, tpu_op=_fake_v3_op,
    )
    assert y_large.shape == (58289, n_v, d_v) and called[-1] == "while:58289"

    # T = 58289 with tpu_op=None also bypasses v3 cleanly
    _ = gdn_mod.gdn_flat_two_pass(
        torch.empty(58289, cd), torch.empty(58289, n_v), torch.empty(58289, n_v),
        cw, None, alog, dtb, z2, z1, z1, z2, z1, z1, z1,
        n_kq, n_v, d_k, d_v, tpu_op=None,
    )
    assert called[-1] == "while:58289"


