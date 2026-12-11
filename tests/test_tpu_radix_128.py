# SPDX-License-Identifier: Apache-2.0
"""Comprehensive CPU unit tests for Workstreams 2A, 2B, and 2C (TPU 128-token prefix tree)."""
from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from flide_torchtpu.backbones.qwen35 import Qwen35Tpu
from flide_torchtpu.backbones.qwen35_graphs import TpuRequestGraphs
from flide_torchtpu.cli import (
    _extract_tpu_prefix_tree_flags,
    build_serve_dist_parser,
    resolve_prefix_tree_cli_options,
)
from flide_torchtpu.kernels import fork_attention_paged as fap_mod
from flide_torchtpu.kernels import gdn as gdn_mod
from flide_torchtpu.kernels.fork_attention_paged import (
    build_paged_3span_plan_jax,
    build_paged_3span_plan_np,
    get_tpu_paged_3span_attn_op,
    paged_3span_attention,
    paged_3span_attention_pallas,
    paged_3span_attention_ref,
    select_pages_per_compute_block,
)
from flide_torchtpu.kernels.gdn import (
    GdnTreeLevelSpec,
    _gdn_flat_two_pass_cpu,
    _get_tpu_gdn_tree_level_op,
    gdn_tree_forward,
    gdn_tree_level_step,
    has_vllm_torchtpu_gdn_state_indexed,
    jax_gdn_tree_level_step_while,
)
from flide_torchtpu.radix_arena import (
    DUMP_MARK_IDX,
    DUMP_PAGE_IDX,
    TPU_PAGE,
    StepPlan,
    TPURadixKVArena,
    hash_page_block,
    is_prefix_tree_enabled,
    rebucket_media_keys_64_to_128,
    resolve_session_mark_dtype,
)
from tests.test_flat_graphs import _MiniQwen35CausalLM, build_mini_backbone


# ---------------------------------------------------------------------------
# Workstream 2A: TPURadixKVArena & opt-in flag wiring
# ---------------------------------------------------------------------------


def _make_block(seed_val: int, length: int = TPU_PAGE) -> np.ndarray:
    return np.arange(seed_val * 1000, seed_val * 1000 + length, dtype=np.int32)


def test_arena_page128_alignment_remainders_and_dump_page_reservation():
    """TPU_PAGE=128 alignment, 0..127 remainders, static pool shapes, and index-0 dump reservation."""
    assert TPU_PAGE == 128
    arena = TPURadixKVArena(
        num_attn_layers=2,
        num_kv_heads=4,
        head_dim=16,
        max_pages=8,
        kv_dtype=torch.bfloat16,
        num_gdn_layers=2,
        gdn_num_v_heads=4,
        gdn_head_k_dim=8,
        gdn_head_v_dim=8,
        gdn_conv_dim=32,
        gdn_conv_kernel=4,
        max_marks=4,
        mark_dtype="fp32",
    )
    arena.debug_invariants()

    # Static pool shapes include index 0 as eagerly reserved dump slot
    assert len(arena.k_pools) == 2 and len(arena.v_pools) == 2
    for kp, vp in zip(arena.k_pools, arena.v_pools):
        assert kp.shape == (4, 9, 128, 16)
        assert vp.shape == (4, 9, 128, 16)
    assert len(arena.rec_pools) == 2 and arena.rec_pools[0].shape == (5, 4, 8, 8)
    assert arena.rec_pools[0].dtype == torch.float32
    assert arena.conv_pools[0].shape == (5, 3, 32)

    # Sub-page lengths (0..127) never enter the trie and return exact remainders
    for rem_len in (0, 1, 63, 127):
        toks = np.arange(10, 10 + rem_len, dtype=np.int32)
        ins = arena.insert(toks)
        assert ins.page_ids == ()
        assert ins.cached_tokens == 0
        assert np.array_equal(ins.subpage_remainder, toks)
        assert arena.used_pages == 0

    # 2 full pages + 73-token remainder -> only 2 full pages cached, 73 tokens returned as remainder
    full_2_plus_73 = np.concatenate([_make_block(1), _make_block(2), np.arange(900, 973, dtype=np.int32)])
    ins = arena.insert(full_2_plus_73, save_terminal_mark=True)
    assert ins.cached_tokens == 256
    assert len(ins.page_ids) == 2
    assert all(1 <= p <= 8 for p in ins.page_ids)
    assert DUMP_PAGE_IDX not in ins.page_ids
    assert len(ins.mark_slots) == 1 and 1 <= ins.mark_slots[0] <= 4
    assert DUMP_MARK_IDX not in ins.mark_slots
    assert len(ins.subpage_remainder) == 73
    assert np.array_equal(ins.subpage_remainder, np.arange(900, 973, dtype=np.int32))
    arena.debug_invariants()

    # Match with different 19-token tail hits all 256 aligned tokens and returns 19-token remainder
    query = np.concatenate([_make_block(1), _make_block(2), np.arange(500, 519, dtype=np.int32)])
    m = arena.match(query)
    assert m.matched_tokens == 256
    assert m.matched_pages == ins.page_ids
    assert m.mark_slot == ins.mark_slots[0]
    assert m.mark_token_pos == 256
    assert np.array_equal(m.unmatched_tokens, np.arange(500, 519, dtype=np.int32))
    assert np.array_equal(m.subpage_remainder, np.arange(500, 519, dtype=np.int32))

    # Dump page writes are safe no-ops; out-of-bounds indices raise IndexError
    dummy_kv = torch.ones(4, 128, 16, dtype=torch.bfloat16)
    arena.write_kv_page(0, DUMP_PAGE_IDX, dummy_kv, dummy_kv)
    assert float(arena.k_pools[0][:, DUMP_PAGE_IDX].abs().sum().item()) == 0.0
    with pytest.raises(IndexError):
        arena.write_kv_page(0, 9, dummy_kv, dummy_kv)
    with pytest.raises(IndexError):
        arena.read_kv_page(0, -1)


def test_arena_patricia_split_and_forced_128bit_hash_collision_fallback():
    """Patricia edge splitting preserves shared pages/pins, and np.array_equal rejects forced hash collisions."""
    # 1. Patricia split on a 3-page compressed edge [A, B, C] -> insert [A, D] splits at block 1
    arena = TPURadixKVArena(num_attn_layers=1, num_kv_heads=2, head_dim=8, max_pages=16)
    bA, bB, bC, bD = _make_block(1), _make_block(2), _make_block(3), _make_block(4)

    ins1 = arena.insert(np.concatenate([bA, bB, bC]))
    assert len(ins1.page_ids) == 3

    # Pin [A, B, C] before splitting to verify pin lease stays valid across edge split!
    pinned = arena.match_and_pin(np.concatenate([bA, bB, bC]), step_id=1)
    assert pinned.lease_id is not None and pinned.matched_pages == ins1.page_ids

    ins2 = arena.insert(np.concatenate([bA, bD]))
    assert ins2.page_ids[0] == ins1.page_ids[0]  # Page A shared!
    assert ins2.new_page_ids == (ins2.page_ids[1],)  # Only page D allocated
    assert arena.used_pages == 4
    arena.debug_invariants()

    # Both branches match cleanly; unpinning releases both split upper and lower nodes
    assert arena.match(np.concatenate([bA, bB, bC])).matched_pages == ins1.page_ids
    assert arena.match(np.concatenate([bA, bD])).matched_pages == ins2.page_ids
    assert arena.unpin(pinned) is True
    assert all(nd.pin_count == 0 for nd in arena._nodes.values())

    # 2. Forced 128-bit hash collision: constant digest MUST NOT produce false hits
    const_digest = b"\xAA" * 16
    arena_col = TPURadixKVArena(
        num_attn_layers=1,
        num_kv_heads=2,
        head_dim=8,
        max_pages=16,
        hash_fn=lambda _toks, _mk: const_digest,
    )
    ins_x = arena_col.insert(np.concatenate([bA, bB]))
    # Querying [bD, bB] has identical forced 128-bit hash -> MUST be rejected by np.array_equal!
    m_miss = arena_col.match(np.concatenate([bD, bB]))
    assert m_miss.matched_tokens == 0 and m_miss.matched_pages == ()
    assert arena_col.hash_collisions >= 1

    # Inserting colliding block [bD, bC] coexists in the same digest bucket without clobbering [bA, bB]
    ins_y = arena_col.insert(np.concatenate([bD, bC]))
    assert ins_y.page_ids[0] != ins_x.page_ids[0]
    assert arena_col.match(np.concatenate([bA, bB])).matched_pages == ins_x.page_ids
    assert arena_col.match(np.concatenate([bD, bC])).matched_pages == ins_y.page_ids
    # Collision on the 2nd block inside a compressed edge also rejected cleanly
    m_partial = arena_col.match(np.concatenate([bA, bC]))
    assert m_partial.matched_tokens == TPU_PAGE
    assert m_partial.matched_pages == (ins_x.page_ids[0],)
    arena_col.debug_invariants()


def test_arena_leaf_only_slru_eviction_pinning_and_unified_budget():
    """O(1) leaf-only SLRU protects ancestors & pinned leaves, promotes on hit, and enforces unified byte budget."""
    arena = TPURadixKVArena(
        num_attn_layers=1,
        num_kv_heads=2,
        head_dim=8,
        max_pages=4,
        kv_dtype=torch.bfloat16,
        num_gdn_layers=1,
        gdn_num_v_heads=2,
        gdn_head_k_dim=8,
        gdn_head_v_dim=8,
        gdn_conv_dim=16,
        gdn_conv_kernel=4,
        max_marks=4,
        mark_dtype="bf16",
    )
    assert arena.rec_pools[0].dtype == torch.bfloat16

    root = _make_block(10)
    leaf1 = _make_block(11)
    leaf2 = _make_block(12)
    leaf3 = _make_block(13)
    leaf4 = _make_block(14)

    # Insert [root, leaf1] (2 pages), then [root, leaf2] (+1 page = 3) and [root, leaf3] (+1 page = 4, full)
    arena.insert(np.concatenate([root, leaf1]), save_terminal_mark=True)
    arena.insert(np.concatenate([root, leaf2]), save_terminal_mark=True)
    arena.insert(np.concatenate([root, leaf3]), save_terminal_mark=True)
    assert arena.used_pages == 4 and arena.used_marks == 3
    arena.debug_invariants()

    # Promote leaf1 to protected by matching it, and pin leaf2 in step 5
    m1 = arena.match(np.concatenate([root, leaf1]))
    assert m1.matched_tokens == 256
    m2_pin = arena.match_and_pin(np.concatenate([root, leaf2]), step_id=5)
    assert m2_pin.lease_id is not None

    # Insert [root, leaf4] requires 1 page -> probation has leaf2 (pinned) and leaf3 (unpinned).
    # Must evict ONLY leaf3 (never ancestor `root`, never pinned `leaf2`, never protected `leaf1`)!
    ins4 = arena.insert(np.concatenate([root, leaf4]), save_terminal_mark=True)
    assert len(ins4.evicted_pages) == 1
    assert arena.match(np.concatenate([root, leaf3])).matched_tokens == TPU_PAGE  # root survived, leaf3 evicted
    assert arena.match(np.concatenate([root, leaf1])).matched_tokens == 256       # protected survived
    assert arena.match(np.concatenate([root, leaf2])).matched_tokens == 256       # pinned survived
    assert arena.match(np.concatenate([root, leaf4])).matched_tokens == 256
    arena.debug_invariants()

    # Step fence releases leaf2 pin; generation fence invalidates old leases on reset
    assert arena.release_step(4) == 0
    assert arena.release_step(5) == 1
    assert arena.active_lease_count == 0

    m_old = arena.match_and_pin(np.concatenate([root, leaf4]), step_id=6)
    old_gen = m_old.generation
    arena.reset()
    assert arena.generation == old_gen + 1
    assert arena.unpin(m_old) is False
    assert arena.used_pages == 0 and arena.used_marks == 0
    arena.debug_invariants()

    # Unified byte budget test: verify budget_bytes constrains combined KV + GDN mark usage
    kv_b = arena.kv_page_bytes
    mk_b = arena.mark_slot_bytes
    tight_budget = 3 * kv_b + 1 * mk_b
    tight = TPURadixKVArena(
        num_attn_layers=1,
        num_kv_heads=2,
        head_dim=8,
        max_pages=4,
        max_marks=4,
        budget_bytes=tight_budget,
        kv_dtype=torch.bfloat16,
        num_gdn_layers=1,
        gdn_num_v_heads=2,
        gdn_head_k_dim=8,
        gdn_head_v_dim=8,
        gdn_conv_dim=16,
        gdn_conv_kernel=4,
        mark_dtype="fp32",
    )
    tight.insert(np.concatenate([_make_block(1), _make_block(2)]), save_terminal_mark=True)
    assert tight.used_bytes <= tight_budget
    tight.insert(np.concatenate([_make_block(3)]), save_terminal_mark=True)
    assert tight.used_bytes <= tight_budget
    tight.debug_invariants()

    # Auto-sizing from unified budget_bytes (max_pages=None, max_marks=None)
    auto_arena = TPURadixKVArena(
        num_attn_layers=1,
        num_kv_heads=2,
        head_dim=8,
        budget_bytes=4 * kv_b + 2 * mk_b,
        kv_dtype=torch.bfloat16,
        num_gdn_layers=1,
        gdn_num_v_heads=2,
        gdn_head_k_dim=8,
        gdn_head_v_dim=8,
        gdn_conv_dim=16,
        gdn_conv_kernel=4,
        mark_dtype="fp32",
        allocate_buffers=False,
    )
    assert auto_arena.max_pages >= 2 and auto_arena.max_marks >= 1
    assert auto_arena.max_pages * kv_b + auto_arena.max_marks * mk_b <= auto_arena.budget_bytes

    # Ancestor becomes evictable once its last child leaf is evicted
    anc_arena = TPURadixKVArena(num_attn_layers=1, num_kv_heads=2, head_dim=8, max_pages=3, allocate_buffers=False)
    anc_arena.insert(np.concatenate([_make_block(20), _make_block(21)]))
    anc_arena.insert(np.concatenate([_make_block(20), _make_block(22)]))  # root 20 now internal ancestor
    assert anc_arena.used_pages == 3
    # Inserting a fresh 3-page disjoint sequence must evict leaves 21, 22, AND then newly-leaf ancestor 20
    anc_arena.insert(np.concatenate([_make_block(30), _make_block(31), _make_block(32)]))
    assert anc_arena.match(_make_block(20)).matched_tokens == 0
    assert anc_arena.match(np.concatenate([_make_block(30), _make_block(31), _make_block(32)])).matched_tokens == 384
    anc_arena.debug_invariants()


def test_arena_multimodal_media_key_separation():
    """Identical <|image_pad|> tokens with distinct media_keys must NEVER collide."""
    arena = TPURadixKVArena(num_attn_layers=1, num_kv_heads=2, head_dim=8, max_pages=16)
    img_pad_block = np.full(TPU_PAGE, 151655, dtype=np.int32)  # <|image_pad|> x 128
    text_block = _make_block(42)

    seq = np.concatenate([img_pad_block, text_block])
    ins_a = arena.insert(seq, media_keys=["sha256:screenshot_A", None])
    ins_b = arena.insert(seq, media_keys=["sha256:screenshot_B", None])

    assert ins_a.page_ids[0] != ins_b.page_ids[0]
    assert ins_a.page_ids[1] != ins_b.page_ids[1]

    # Exact match hits the right screenshot; unknown screenshot misses completely
    assert arena.match(seq, media_keys=["sha256:screenshot_A", None]).matched_pages == ins_a.page_ids
    assert arena.match(seq, media_keys=["sha256:screenshot_B", None]).matched_pages == ins_b.page_ids
    assert arena.match(seq, media_keys=["sha256:screenshot_C", None]).matched_tokens == 0
    assert arena.match(seq, media_keys=None).matched_tokens == 0
    arena.debug_invariants()


def test_arena_rank0_tp_lockstep_step_plan_broadcast():
    """Rank-0 export_step_plan -> flat int32 ICI round-trip -> worker apply_step_plan matches bit-for-bit."""
    kw = dict(
        num_attn_layers=1, num_kv_heads=2, head_dim=8, max_pages=6,
        num_gdn_layers=1, gdn_num_v_heads=2, gdn_head_k_dim=8, gdn_head_v_dim=8,
        gdn_conv_dim=16, gdn_conv_kernel=4, max_marks=4, allocate_buffers=False,
    )
    rank0 = TPURadixKVArena(**kw)
    worker1 = TPURadixKVArena(**kw)
    worker2 = TPURadixKVArena(**kw)

    # Step 1: insert 2 sequences on Rank 0
    ins1 = rank0.insert(np.concatenate([_make_block(1), _make_block(2)]), save_terminal_mark=True)
    ins2 = rank0.insert(np.concatenate([_make_block(3), _make_block(4)]), save_terminal_mark=True)
    plan1 = rank0.export_step_plan(
        page_table=list(ins1.page_ids) + list(ins2.page_ids),
        write_pages=list(ins1.new_page_ids) + list(ins2.new_page_ids),
        mark_slots=list(ins1.mark_slots) + list(ins2.mark_slots),
        max_logical_pages=8,
    )
    flat1 = plan1.to_flat_int32()
    assert flat1.dtype == np.int32
    unpacked1 = StepPlan.from_flat_int32(flat1)

    pt0, wp0, ms0 = plan1.as_arrays()
    assert pt0.shape == (8,) and pt0.dtype == np.int32
    assert list(pt0[4:]) == [DUMP_PAGE_IDX] * 4  # padded with dump page 0

    for w in (worker1, worker2):
        pt_w, wp_w, ms_w = w.apply_step_plan(unpacked1)
        assert np.array_equal(pt_w, pt0)
        assert np.array_equal(wp_w, wp0)
        assert np.array_equal(ms_w, ms0)
        assert w._allocated_pages == rank0._allocated_pages
        assert w._allocated_marks == rank0._allocated_marks
        assert w.step_id == rank0.step_id

    # Step 2: insert 3 pages forcing eviction on Rank 0 -> workers mirror exact evictions + new allocations
    ins3 = rank0.insert(np.concatenate([_make_block(5), _make_block(6), _make_block(7)]), save_terminal_mark=True)
    assert len(ins3.evicted_pages) >= 1
    plan2 = rank0.export_step_plan(
        page_table=ins3.page_ids,
        write_pages=ins3.new_page_ids,
        mark_slots=ins3.mark_slots,
        max_logical_pages=8,
    )
    unpacked2 = StepPlan.from_flat_int32(plan2.to_flat_int32())
    for w in (worker1, worker2):
        w.apply_step_plan(unpacked2)
        assert w._allocated_pages == rank0._allocated_pages
        assert w._allocated_marks == rank0._allocated_marks
        assert w.step_id == rank0.step_id


def test_opt_in_cli_flags_env_and_batch_invariant_bf16_refusal(monkeypatch):
    """Default OFF / fp32, FLIDE_TPU_PREFIX_TREE=1 & CLI flags, auto-refusal of bf16 + --batch-invariant."""
    monkeypatch.delenv("FLIDE_TPU_PREFIX_TREE", raising=False)
    monkeypatch.delenv("FLIDE_TPU_SESSION_MARK_DTYPE", raising=False)
    assert is_prefix_tree_enabled() is False
    assert resolve_session_mark_dtype() == "fp32"

    # Auto-refuse bf16 when batch_invariant=True
    with pytest.raises(ValueError, match="refused"):
        resolve_session_mark_dtype("bf16", batch_invariant=True)

    # CLI serve-dist parser defaults & opt-in flags
    ap = build_serve_dist_parser()
    args_def = ap.parse_args(["--model", "dummy"])
    opts_def = resolve_prefix_tree_cli_options(args_def)
    assert opts_def == {
        "experimental_prefix_tree": False,
        "session_mark_dtype": "fp32",
        "batch_invariant": False,
    }

    args_on = ap.parse_args(["--model", "dummy", "--experimental-prefix-tree", "--session-mark-dtype", "bf16"])
    opts_on = resolve_prefix_tree_cli_options(args_on)
    assert opts_on["experimental_prefix_tree"] is True
    assert opts_on["session_mark_dtype"] == "bf16"

    args_bad = ap.parse_args(["--model", "dummy", "--experimental-prefix-tree", "--session-mark-dtype", "bf16", "--batch-invariant"])
    with pytest.raises(ValueError, match="refused"):
        resolve_prefix_tree_cli_options(args_bad)

    # Reject --session-mark-dtype bf16 when --experimental-prefix-tree is OFF
    args_no_exp = ap.parse_args(["--model", "dummy", "--session-mark-dtype", "bf16"])
    with pytest.raises(ValueError, match="--experimental-prefix-tree"):
        resolve_prefix_tree_cli_options(args_no_exp)

    # main() helper rejects bf16 + --batch-invariant AND bf16 without --experimental-prefix-tree
    with pytest.raises(SystemExit, match="refused"):
        _extract_tpu_prefix_tree_flags(
            ["serve", "--model", "m", "--experimental-prefix-tree", "--session-mark-dtype", "bf16", "--batch-invariant"]
        )
    with pytest.raises(SystemExit, match="--experimental-prefix-tree"):
        _extract_tpu_prefix_tree_flags(["serve", "--model", "m", "--session-mark-dtype", "bf16"])

    # Preserves flags for `serve` when flide supports them; strips when keep_flide_flags=False or non-serve
    rem_keep, extracted = _extract_tpu_prefix_tree_flags(
        ["serve", "--model", "m", "--experimental-prefix-tree", "--session-mark-dtype=fp32", "--batch-invariant"],
        keep_flide_flags=True,
    )
    assert "--experimental-prefix-tree" in rem_keep
    assert "--session-mark-dtype=fp32" in rem_keep
    assert "--batch-invariant" in rem_keep
    assert extracted["experimental_prefix_tree"] is True and extracted["session_mark_dtype"] == "fp32"

    rem_strip, _ = _extract_tpu_prefix_tree_flags(
        ["run", "--model", "m", "--experimental-prefix-tree", "--session-mark-dtype=fp32", "--batch-invariant"],
    )
    assert "--experimental-prefix-tree" not in rem_strip
    assert "--batch-invariant" in rem_strip

    # Backbone wiring: env var FLIDE_TPU_PREFIX_TREE=1 opts in; default OFF keeps radix_arena=None
    bb_off = build_mini_backbone(seed=5)
    assert bb_off.experimental_prefix_tree is False
    assert bb_off.radix_arena is None
    assert TpuRequestGraphs(bb_off, flat_ladder=(64,)).radix_arena is None

    monkeypatch.setenv("FLIDE_TPU_PREFIX_TREE", "1")
    assert is_prefix_tree_enabled() is True
    lm_on = _MiniQwen35CausalLM().eval()
    bb_on = Qwen35Tpu(lm_on, device=torch.device("cpu"), dtype=torch.float32, session_mark_dtype="bf16")
    assert bb_on.experimental_prefix_tree is True
    arena = bb_on.init_radix_arena(max_pages=4, max_marks=2)
    assert arena.rec_pools[0].dtype == torch.bfloat16
    assert TpuRequestGraphs(bb_on, flat_ladder=(64,)).radix_arena is arena

    with pytest.raises(ValueError, match="refused"):
        Qwen35Tpu(_MiniQwen35CausalLM().eval(), device=torch.device("cpu"), dtype=torch.float32,
                   session_mark_dtype="bf16", batch_invariant=True)


# ---------------------------------------------------------------------------
# Workstream 2B: 3-Span Paged Attention Reference & Plan Parity
# ---------------------------------------------------------------------------


def _dense_3span_causal_tree_ref(
    q: torch.Tensor,          # [T, Hq, D]
    k_logical: torch.Tensor,  # [K_total, Hkv, D]
    v_logical: torch.Tensor,  # [K_total, Hkv, D]
    ranges: torch.Tensor,     # [6, T]
    scaling: float,
) -> torch.Tensor:
    T, hq, d = q.shape
    hkv = k_logical.shape[1]
    groups = hq // hkv
    K_total = k_logical.shape[0]
    qf = q.float() * scaling
    kf = k_logical.float().repeat_interleave(groups, dim=1)
    vf = v_logical.float().repeat_interleave(groups, dim=1)

    kb = torch.arange(K_total)[None, :]
    vis = (
        ((kb >= ranges[0][:, None]) & (kb < ranges[1][:, None]))
        | ((kb >= ranges[2][:, None]) & (kb < ranges[3][:, None]))
        | ((kb >= ranges[4][:, None]) & (kb < ranges[5][:, None]))
    )
    scores = torch.einsum("thd,khd->thk", qf, kf)
    scores = scores.masked_fill(~vis.unsqueeze(1), -1e30)
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(vis.unsqueeze(1), probs, torch.zeros_like(probs))
    out = torch.einsum("thk,khd->thd", probs, vf)
    return out.to(q.dtype)


def test_paged_3span_attention_exact_equivalence_3level_tree_gqa_and_dump_page():
    """Exact equivalence of paged_3span_attention_ref (PyTorch, NumPy, JAX, block-sparse) vs dense 3-level tree."""
    torch.manual_seed(314)
    # 3-level tree laid out across non-contiguous physical pages:
    #   L0 cached trunk: 2 pages = 256 tokens (logical [0, 256))
    #   L1 doc A: 160 tokens (logical [256, 416)), doc B: 140 tokens (logical [416, 556))
    #   L2 branch A1 (child of doc A): 45 tokens (logical [556, 601))
    #   L2 branch A2 (child of doc A): 35 tokens (logical [601, 636))
    #   L2 branch B1 (child of doc B): 50 tokens (logical [636, 686))
    # Total live logical KV = 686 tokens -> 6 logical pages (768 slots); plus 2 trailing dump pages (8 logical pages)
    n_l0 = 256
    n_dA, n_dB = 160, 140
    n_bA1, n_bA2, n_bB1 = 45, 35, 50
    live_kv = n_l0 + n_dA + n_dB + n_bA1 + n_bA2 + n_bB1  # 686
    live_pages = (live_kv + TPU_PAGE - 1) // TPU_PAGE      # 6
    max_logical_pages = 8
    max_pages = 10

    # Queries are the live L1 + L2 tokens (430 queries) + 18 zero-span padding queries = 448
    T_live = n_dA + n_dB + n_bA1 + n_bA2 + n_bB1  # 430
    T = 448
    Hq, Hkv, D = 8, 2, 32  # 4x GQA
    scaling = D ** -0.5

    q = torch.randn(T, Hq, D)
    k_logical = torch.randn(max_logical_pages * TPU_PAGE, Hkv, D)
    v_logical = torch.randn(max_logical_pages * TPU_PAGE, Hkv, D)

    # Scrambled non-contiguous physical page table; logical pages 6..7 map to dump page 0!
    phys_perm = [9, 3, 7, 1, 10, 4, DUMP_PAGE_IDX, DUMP_PAGE_IDX]
    page_table = torch.tensor(phys_perm, dtype=torch.int32)

    k_pool = torch.zeros(Hkv, max_pages + 1, TPU_PAGE, D)
    v_pool = torch.zeros(Hkv, max_pages + 1, TPU_PAGE, D)
    # Fill dump page 0 with extreme garbage to prove zero contamination!
    k_pool[:, DUMP_PAGE_IDX].fill_(1e6)
    v_pool[:, DUMP_PAGE_IDX].fill_(-1e6)

    for lp in range(live_pages):
        pp = phys_perm[lp]
        s0, s1 = lp * TPU_PAGE, (lp + 1) * TPU_PAGE
        k_pool[:, pp] = k_logical[s0:s1].permute(1, 0, 2)
        v_pool[:, pp] = v_logical[s0:s1].permute(1, 0, 2)

    # Build 3-span ranges [6, T] for all queries
    ranges = np.zeros((6, T), dtype=np.int32)
    at_q = 0
    # Doc A queries (logical keys [256, 416)): Span0=[0,256), Span1=[256, 256+i+1), Span2=[0,0)
    ar = np.arange(n_dA, dtype=np.int32)
    ranges[0, at_q : at_q + n_dA] = 0
    ranges[1, at_q : at_q + n_dA] = n_l0
    ranges[2, at_q : at_q + n_dA] = n_l0
    ranges[3, at_q : at_q + n_dA] = n_l0 + ar + 1
    at_q += n_dA

    # Doc B queries (logical keys [416, 556)): Span0=[0,256), Span1=[416, 416+i+1), Span2=[0,0)
    dB_start = n_l0 + n_dA
    ar = np.arange(n_dB, dtype=np.int32)
    ranges[0, at_q : at_q + n_dB] = 0
    ranges[1, at_q : at_q + n_dB] = n_l0
    ranges[2, at_q : at_q + n_dB] = dB_start
    ranges[3, at_q : at_q + n_dB] = dB_start + ar + 1
    at_q += n_dB

    # Branch A1 (logical [556, 601)): Span0=L0, Span1=Doc A, Span2=self causal
    bA1_start = dB_start + n_dB
    ar = np.arange(n_bA1, dtype=np.int32)
    ranges[0, at_q : at_q + n_bA1] = 0
    ranges[1, at_q : at_q + n_bA1] = n_l0
    ranges[2, at_q : at_q + n_bA1] = n_l0
    ranges[3, at_q : at_q + n_bA1] = n_l0 + n_dA
    ranges[4, at_q : at_q + n_bA1] = bA1_start
    ranges[5, at_q : at_q + n_bA1] = bA1_start + ar + 1
    at_q += n_bA1

    # Branch A2 (logical [601, 636)): Span0=L0, Span1=Doc A, Span2=self causal (isolated from A1!)
    bA2_start = bA1_start + n_bA1
    ar = np.arange(n_bA2, dtype=np.int32)
    ranges[0, at_q : at_q + n_bA2] = 0
    ranges[1, at_q : at_q + n_bA2] = n_l0
    ranges[2, at_q : at_q + n_bA2] = n_l0
    ranges[3, at_q : at_q + n_bA2] = n_l0 + n_dA
    ranges[4, at_q : at_q + n_bA2] = bA2_start
    ranges[5, at_q : at_q + n_bA2] = bA2_start + ar + 1
    at_q += n_bA2

    # Branch B1 (logical [636, 686)): Span0=L0, Span1=Doc B, Span2=self causal
    bB1_start = bA2_start + n_bA2
    ar = np.arange(n_bB1, dtype=np.int32)
    ranges[0, at_q : at_q + n_bB1] = 0
    ranges[1, at_q : at_q + n_bB1] = n_l0
    ranges[2, at_q : at_q + n_bB1] = dB_start
    ranges[3, at_q : at_q + n_bB1] = dB_start + n_dB
    ranges[4, at_q : at_q + n_bB1] = bB1_start
    ranges[5, at_q : at_q + n_bB1] = bB1_start + ar + 1
    at_q += n_bB1
    assert at_q == T_live

    # Remaining padding queries have zero-length spans + one query pointing solely at dump page 6 ([768, 896))
    ranges[0, T_live] = 6 * TPU_PAGE
    ranges[1, T_live] = 7 * TPU_PAGE
    ranges_t = torch.from_numpy(ranges)

    # Dense reference (masking out dump-page tokens >= live_pages * 128)
    ranges_dense = ranges_t.clone()
    ranges_dense[0, T_live] = 0
    ranges_dense[1, T_live] = 0
    dense_ref = _dense_3span_causal_tree_ref(q, k_logical, v_logical, ranges_dense, scaling)

    # Verify both ppb=4 (block_k=512) and ppb=1 (block_k=128) + block-sparse plan in PyTorch
    assert select_pages_per_compute_block(max_pages, max_logical_pages) == 4
    assert select_pages_per_compute_block(3, 8) == 1
    assert select_pages_per_compute_block(8, 2) == 1

    for ppb in (4, 1):
        got = paged_3span_attention(q, k_pool, v_pool, page_table, ranges_t, scaling, pages_per_compute_block=ppb)
        assert torch.isfinite(got).all()
        assert (got - dense_ref).abs().max().item() < 1e-5, f"Torch mismatch for ppb={ppb}"
        # Query pointing only at dump page 0 must produce exact zeros (no garbage leak!)
        assert float(got[T_live].abs().max().item()) == 0.0

        got_bs = paged_3span_attention_ref(
            q, k_pool, v_pool, page_table, ranges_t, scaling,
            pages_per_compute_block=ppb, use_block_sparse_plan=True, block_q=128,
        )
        assert (got_bs - dense_ref).abs().max().item() < 1e-5, f"Block-sparse mismatch for ppb={ppb}"

    # NumPy path parity
    got_np = paged_3span_attention_ref(
        q.numpy(), k_pool.numpy(), v_pool.numpy(), page_table.numpy(), ranges, scaling, pages_per_compute_block=4
    )
    assert np.max(np.abs(got_np - dense_ref.numpy())) < 1e-5

    # JAX path + JAX vs NumPy block-sparse plan parity
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    jax_tol = 5e-3 if jax.default_backend() == "tpu" else 1e-5
    with jax.default_matmul_precision("highest"):
        got_jax = paged_3span_attention_ref(
            jnp.asarray(q.numpy()),
            jnp.asarray(k_pool.numpy()),
            jnp.asarray(v_pool.numpy()),
            jnp.asarray(page_table.numpy()),
            jnp.asarray(ranges),
            scaling,
            pages_per_compute_block=4,
        )
        assert np.max(np.abs(np.asarray(jax.device_get(got_jax)) - dense_ref.numpy())) < jax_tol

    np_bm, np_pt = build_paged_3span_plan_np(ranges, page_table.numpy(), block_q=128, pages_per_compute_block=4)
    pad_q = (128 - (T % 128)) % 128
    ranges_p = jnp.pad(jnp.asarray(ranges), ((0, 0), (0, pad_q)))
    j_bm, j_pt = build_paged_3span_plan_jax(
        ranges_p, jnp.asarray(page_table.numpy()), block_q=128, pages_per_compute_block=4
    )
    assert np.array_equal(np_bm, np.asarray(jax.device_get(j_bm)))
    assert np.array_equal(np_pt, np.asarray(jax.device_get(j_pt)))


# ---------------------------------------------------------------------------
# Workstream 2C: Multi-level Tree GDN (parent-indexed, skip_writeback, snapshots)
# ---------------------------------------------------------------------------


def _isolated_single_seq_gdn(qkv, b, a, conv_w, a_log, dt_bias, n_kq, n_v, d_k, d_v):
    L = int(qkv.shape[0])
    return _gdn_flat_two_pass_cpu(
        qkv, b, a, conv_w, None, a_log, dt_bias,
        torch.tensor([0, L], dtype=torch.int32),
        torch.tensor([L], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([L, L], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        n_kq, n_v, d_k, d_v,
    )


def test_gdn_tree_forward_3level_parity_skip_writeback_and_snapshots():
    """Exact equivalence of gdn_tree_forward (fp32 & bf16, snapshots, leaf skip_writeback) vs isolated GDN."""
    torch.manual_seed(2026)
    n_kq, n_v, d_k, d_v, K = 2, 4, 8, 8, 4
    conv_dim = 2 * n_kq * d_k + n_v * d_v
    conv_w = torch.randn(conv_dim, 1, K) * 0.2
    a_log = torch.randn(n_v) * 0.3 - 1.0
    dt_bias = torch.randn(n_v) * 0.2

    # 3-level tree:
    #   L0 root: 256 tokens (snapshots at 128 -> slot 5, 256 -> slot 6; terminal write -> slot 1)
    #   L1 docA: 75 tokens (parent slot 1 -> write slot 2), docB: 135 tokens (parent slot 1 -> write slot 3, snap@128 -> slot 7)
    #   L2 branches (ALL leaves with skip_writeback=True!):
    #     bA1 (33 tok, parent 2), bA2 (41 tok, parent 2), bB1 (29 tok, parent 3), bMid (27 tok, parent 5 = mid-loop snap at L0[0:128]!)
    l0 = 256
    dA, dB = 75, 135
    bA1, bA2, bB1, bMid = 33, 41, 29, 27
    lens = [l0, dA, dB, bA1, bA2, bB1, bMid]
    offs = [0]
    for x in lens:
        offs.append(offs[-1] + x)
    T = offs[-1] + 16  # padded tail

    qkv = torch.randn(T, conv_dim)
    b_raw = torch.randn(T, n_v)
    a_raw = torch.randn(T, n_v)

    lvl0 = GdnTreeLevelSpec(
        seg_cu=torch.tensor([offs[0], offs[1]], dtype=torch.int32),
        seg_lens=torch.tensor([l0], dtype=torch.int32),
        n_segs=1,
        read_state_indices=torch.tensor([0], dtype=torch.int32),
        write_state_indices=torch.tensor([1], dtype=torch.int32),
        skip_writeback=torch.tensor([False]),
        snapshot_every=128,
        snapshot_slots=torch.tensor([[5, 6]], dtype=torch.int32),
    )
    lvl1 = GdnTreeLevelSpec(
        seg_cu=torch.tensor([offs[1], offs[2], offs[3]], dtype=torch.int32),
        seg_lens=torch.tensor([dA, dB], dtype=torch.int32),
        n_segs=2,
        read_state_indices=torch.tensor([1, 1], dtype=torch.int32),
        write_state_indices=torch.tensor([2, 3], dtype=torch.int32),
        skip_writeback=torch.tensor([False, False]),
        snapshot_every=128,
        snapshot_slots=torch.tensor([[0], [7]], dtype=torch.int32),
    )
    # Leaf level: intentionally pass non-zero write_state_indices [4, 4, 4, 4] WITH skip_writeback=True
    # to prove leaf writeback is completely skipped and slot 4 is NOT allocated or written!
    lvl2 = GdnTreeLevelSpec(
        seg_cu=torch.tensor([offs[3], offs[4], offs[5], offs[6], offs[7]], dtype=torch.int32),
        seg_lens=torch.tensor([bA1, bA2, bB1, bMid], dtype=torch.int32),
        n_segs=4,
        read_state_indices=torch.tensor([2, 2, 3, 5], dtype=torch.int32),
        write_state_indices=torch.tensor([4, 4, 4, 4], dtype=torch.int32),
        skip_writeback=torch.tensor([True, True, True, True]),
    )

    out_fp32, conv_pool, rec_pool = gdn_tree_forward(
        qkv, b_raw, a_raw, conv_w, None, a_log, dt_bias,
        [lvl0, lvl1, lvl2], n_kq, n_v, d_k, d_v, mark_dtype="fp32",
    )
    # Minimal pool allocation: highest referenced non-leaf/snapshot slot is 7 -> pool_size == 8 (never B_MAX=256!)
    assert conv_pool.shape[0] == 8 and rec_pool.shape[0] == 8
    assert rec_pool.dtype == torch.float32
    # Slot 4 (leaf write target with skip_writeback=True) and slot 0 (null) must remain exact zeros!
    assert float(conv_pool[4].abs().sum().item()) == 0.0
    assert float(rec_pool[4].abs().sum().item()) == 0.0
    assert float(conv_pool[0].abs().sum().item()) == 0.0
    assert float(rec_pool[0].abs().sum().item()) == 0.0
    # Snapshot at 256 (slot 6) must equal terminal L0 state (slot 1)
    assert (rec_pool[6] - rec_pool[1]).abs().max().item() == 0.0
    assert (conv_pool[6] - conv_pool[1]).abs().max().item() == 0.0

    # Compare every single leaf (including mid-loop snapshot child bMid!) against isolated sequential GDN
    paths = [
        ("bA1", [(offs[0], offs[1]), (offs[1], offs[2]), (offs[3], offs[4])]),
        ("bA2", [(offs[0], offs[1]), (offs[1], offs[2]), (offs[4], offs[5])]),
        ("bB1", [(offs[0], offs[1]), (offs[2], offs[3]), (offs[5], offs[6])]),
        ("bMid", [(offs[0], offs[0] + 128), (offs[6], offs[7])]),
    ]
    for name, segs in paths:
        qkv_iso = torch.cat([qkv[s:e] for s, e in segs], dim=0)
        b_iso = torch.cat([b_raw[s:e] for s, e in segs], dim=0)
        a_iso = torch.cat([a_raw[s:e] for s, e in segs], dim=0)
        out_iso = _isolated_single_seq_gdn(qkv_iso, b_iso, a_iso, conv_w, a_log, dt_bias, n_kq, n_v, d_k, d_v)
        leaf_s, leaf_e = segs[-1]
        leaf_len = leaf_e - leaf_s
        diff = (out_fp32[leaf_s:leaf_e] - out_iso[-leaf_len:]).abs().max().item()
        assert diff < 1e-4, f"{name} diverged from isolated ground truth: {diff}"

    # Verify bf16 mark_dtype path works and stays within expected bf16 state-quantization tolerance
    out_bf16, _, rec_bf16 = gdn_tree_forward(
        qkv, b_raw, a_raw, conv_w, None, a_log, dt_bias,
        [lvl0, lvl1, lvl2], n_kq, n_v, d_k, d_v, mark_dtype="bf16",
    )
    assert rec_bf16.dtype == torch.bfloat16
    assert (out_bf16[: offs[7]] - out_fp32[: offs[7]]).abs().max().item() < 5e-2

    # Verify JAX lax.while_loop tree level step matches CPU fp32 reference on all 3 levels!
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    gdn_jax_tol = 5e-3 if jax.default_backend() == "tpu" else 1e-4
    with jax.default_matmul_precision("highest"):
        cp_j = jnp.zeros((8, K - 1, conv_dim), dtype=jnp.float32)
        rp_j = jnp.zeros((8, n_v, d_k, d_v), dtype=jnp.float32)
        ob_j = jnp.zeros((T, n_v, d_v), dtype=jnp.float32)
        for lvl in (lvl0, lvl1, lvl2):
            ob_j, cp_j, rp_j = jax_gdn_tree_level_step_while(
                jnp.asarray(qkv.numpy()),
                jnp.asarray(b_raw.numpy()),
                jnp.asarray(a_raw.numpy()),
                jnp.asarray(conv_w.numpy()),
                jnp.asarray(a_log.numpy()),
                jnp.asarray(dt_bias.numpy()),
                cp_j,
                rp_j,
                jnp.asarray(lvl.seg_cu.numpy()),
                jnp.asarray(lvl.seg_lens.numpy()),
                jnp.asarray([int(lvl.n_segs)], dtype=jnp.int32),
                jnp.asarray(lvl.read_state_indices.numpy()),
                jnp.asarray(lvl.write_state_indices.numpy()),
                jnp.asarray(lvl.skip_writeback.numpy()),
                n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, kernel_size=K,
                snapshot_every=lvl.snapshot_every,
                snapshot_slots=jnp.asarray(lvl.snapshot_slots.numpy()) if lvl.snapshot_slots is not None else None,
                mark_dtype="fp32",
                out_init=ob_j,
            )
    got_j = torch.from_numpy(np.asarray(jax.device_get(ob_j)).copy())
    assert (got_j[: offs[7]] - out_fp32[: offs[7]]).abs().max().item() < gdn_jax_tol
    assert float(np.abs(np.asarray(jax.device_get(rp_j))[4]).sum()) == 0.0  # leaf writeback skipped in JAX too!

    # snapshot_every not a multiple of 128 must be rejected
    with pytest.raises(ValueError, match="multiple of 128"):
        gdn_tree_level_step(
            qkv, b_raw, a_raw, conv_w, None, a_log, dt_bias,
            conv_pool, rec_pool, lvl0.seg_cu, lvl0.seg_lens, lvl0.n_segs,
            lvl0.read_state_indices, lvl0.write_state_indices,
            n_kq, n_v, d_k, d_v, snapshot_every=64,
        )


def test_gdn_state_indexed_v3_hook_detection_and_dispatch():
    """has_vllm_torchtpu_gdn_state_indexed inspects signature accurately and dispatches when available."""
    def _legacy_v3(qkv, b, a, states, state_indices, query_start_loc, distribution):
        del qkv, b, a, states, state_indices, query_start_loc, distribution

    called: list[dict] = []

    def _state_indexed_v3(
        qkv, b, a, states, conv_weight, conv_bias, a_log, dt_bias,
        query_start_loc, seq_lens, read_state_indices, write_state_indices,
        skip_writeback, n_kq, n_v, d_k, d_v, kernel_size, n_segs,
    ):
        called.append({
            "read": read_state_indices.tolist(),
            "write": write_state_indices.tolist(),
            "skip": skip_writeback.tolist(),
        })
        return states, torch.zeros(qkv.shape[0], n_v, d_v, dtype=qkv.dtype)

    assert has_vllm_torchtpu_gdn_state_indexed(_legacy_v3) is False
    assert has_vllm_torchtpu_gdn_state_indexed(_state_indexed_v3) is True

    n_kq, n_v, d_k, d_v, K = 2, 4, 4, 4, 4
    conv_dim = 2 * n_kq * d_k + n_v * d_v
    y, _, _ = gdn_tree_level_step(
        torch.zeros(16, conv_dim),
        torch.zeros(16, n_v),
        torch.zeros(16, n_v),
        torch.zeros(conv_dim, 1, K),
        None,
        torch.zeros(n_v),
        torch.zeros(n_v),
        torch.zeros(4, K - 1, conv_dim),
        torch.zeros(4, n_v, d_k, d_v),
        torch.tensor([0, 8, 16], dtype=torch.int32),
        torch.tensor([8, 8], dtype=torch.int32),
        2,
        torch.tensor([1, 1], dtype=torch.int32),
        torch.tensor([2, 3], dtype=torch.int32),
        n_kq, n_v, d_k, d_v,
        skip_writeback=torch.tensor([False, True]),
        v3_fn=_state_indexed_v3,
    )
    assert y.shape == (16, n_v, d_v)
    assert called == [{"read": [1, 1], "write": [2, 0], "skip": [False, True]}]


# ---------------------------------------------------------------------------
# Review Gate A Regression Tests (All CRITICAL / HIGH / MEDIUM / LOW Fixes)
# ---------------------------------------------------------------------------


def test_jax_op_registrations_have_concrete_jax_array_annotations(monkeypatch):
    """Both paged_3span_attn and gdn_tree_level jax_op registrations carry concrete jax.Array __annotations__."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    registered: dict[str, object] = {}

    class _FakeOp:
        def __init__(self, fn):
            self.fn = fn
            self.fake = None

        def register_fake(self, fake_fn):
            self.fake = fake_fn

    def _fake_jax_op(name, fn):
        registered[name] = fn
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
    monkeypatch.setattr(fap_mod, "_PAGED_ATTN_OPS", {})
    monkeypatch.setattr(gdn_mod, "_TREE_OP_CACHE", {})

    # 1. Paged 3-span attention jax_op annotations
    op_attn = get_tpu_paged_3span_attn_op(hq=8, hkv=2, head_dim=128, scaling=0.125, block_q=128, pages_per_compute_block=1)
    attn_fn = op_attn.fn
    assert attn_fn.__annotations__ == {
        "q": jax.Array,
        "k_pool": jax.Array,
        "v_pool": jax.Array,
        "page_table": jax.Array,
        "ranges": jax.Array,
        "return": jax.Array,
    }

    # 2. GDN tree while-loop jax_op annotations (16 args + tuple return)
    expected_gdn_ann = {
        "qkv": jax.Array,
        "b": jax.Array,
        "a": jax.Array,
        "conv_weight": jax.Array,
        "a_log": jax.Array,
        "dt_bias": jax.Array,
        "conv_pool": jax.Array,
        "rec_pool": jax.Array,
        "seg_cu": jax.Array,
        "seg_lens": jax.Array,
        "n_segs": jax.Array,
        "read_state_indices": jax.Array,
        "write_state_indices": jax.Array,
        "skip_writeback": jax.Array,
        "snapshot_slots": jax.Array,
        "out_init": jax.Array,
        "return": tuple[jax.Array, jax.Array, jax.Array],
    }
    op_while = _get_tpu_gdn_tree_level_op(2, 4, 8, 8, 4, 0, "fp32", use_v3_state_indexed=False)
    assert op_while.fn.__annotations__ == expected_gdn_ann

    # 3. GDN tree v3 state-indexed jax_op annotations + multi-level preservation + n_segs==0 + seq_lens guard
    def _mock_fused_v3(
        qkv, b, a, conv_weight, conv_bias, a_log, dt_bias,
        query_start_loc, distribution, seq_lens, states,
        read_state_indices, write_state_indices, skip_writeback,
        n_kq, n_v, d_k, d_v, kernel_size, zero_initialize_out,
    ):
        del b, a, conv_weight, conv_bias, a_log, dt_bias, query_start_loc, distribution
        del read_state_indices, write_state_indices, skip_writeback, n_kq, kernel_size, zero_initialize_out
        # Simulate v3 zero-initialized output (zeros outside span, 7.0 inside, with seq_lens encoded in cp_out[0,0,:2])
        y = jnp.full((qkv.shape[0], n_v, d_v), 7.0, dtype=qkv.dtype)
        cp_in, rp_in = states
        cp_out = cp_in.at[0, 0, : seq_lens.shape[0]].set(seq_lens.astype(cp_in.dtype))
        return (cp_out, rp_in), y

    fake_wrapper = types.ModuleType("vllm_torchtpu.kernels.gdn.v3.wrapper")
    fake_wrapper.fused_conv1d_gdn = _mock_fused_v3  # type: ignore[attr-defined]
    fake_v3_pkg = types.ModuleType("vllm_torchtpu.kernels.gdn.v3")
    fake_v3_pkg.wrapper = fake_wrapper  # type: ignore[attr-defined]
    fake_gdn_pkg = types.ModuleType("vllm_torchtpu.kernels.gdn")
    fake_gdn_pkg.v3 = fake_v3_pkg  # type: ignore[attr-defined]
    fake_k_pkg = types.ModuleType("vllm_torchtpu.kernels")
    fake_k_pkg.gdn = fake_gdn_pkg  # type: ignore[attr-defined]
    fake_vt_pkg = types.ModuleType("vllm_torchtpu")
    fake_vt_pkg.kernels = fake_k_pkg  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "vllm_torchtpu", fake_vt_pkg)
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.kernels", fake_k_pkg)
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.kernels.gdn", fake_gdn_pkg)
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.kernels.gdn.v3", fake_v3_pkg)
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.kernels.gdn.v3.wrapper", fake_wrapper)

    op_v3 = _get_tpu_gdn_tree_level_op(2, 4, 8, 8, 4, 0, "fp32", use_v3_state_indexed=True)
    v3_core = op_v3.fn
    assert v3_core.__annotations__ == expected_gdn_ann

    T, conv_dim = 12, 64
    qkv_j = jnp.zeros((T, conv_dim), dtype=jnp.float32)
    b_j = jnp.zeros((T, 4), dtype=jnp.float32)
    a_j = jnp.zeros((T, 4), dtype=jnp.float32)
    cw_j = jnp.zeros((conv_dim, 1, 4), dtype=jnp.float32)
    alog_j = jnp.zeros((4,), dtype=jnp.float32)
    dtb_j = jnp.zeros((4,), dtype=jnp.float32)
    cp_j = jnp.ones((4, 3, conv_dim), dtype=jnp.float32)
    rp_j = jnp.ones((4, 4, 8, 8), dtype=jnp.float32)
    out_init = jnp.full((T, 4, 8), 3.0, dtype=jnp.float32)

    # Active span [4, 8): must preserve prior level outputs in [0, 4) and [8, 12) = 3.0, update [4, 8) = 7.0
    out_merged, cp_merged, _ = jax.jit(v3_core)(
        qkv_j, b_j, a_j, cw_j, alog_j, dtb_j, cp_j, rp_j,
        jnp.array([4, 8, 8], dtype=jnp.int32),
        jnp.array([4, 0], dtype=jnp.int32),
        jnp.array([1], dtype=jnp.int32),
        jnp.array([1, 2], dtype=jnp.int32),  # seg 1 has len 0 with read_idx=2 -> seq_lens must stay 0!
        jnp.array([2, 0], dtype=jnp.int32),
        jnp.array([False, True]),
        jnp.zeros((2, 1), dtype=jnp.int32),
        out_init,
    )
    out_np = np.asarray(jax.device_get(out_merged))
    cp_np = np.asarray(jax.device_get(cp_merged))
    assert np.all(out_np[:4] == 3.0)
    assert np.all(out_np[4:8] == 7.0)
    assert np.all(out_np[8:] == 3.0)
    # seq_lens[0] == 5 (4 + 1 since read_idx=1 & len>0), seq_lens[1] == 0 (len==0 even though read_idx=2!)
    assert cp_np[0, 0, :2].tolist() == [5.0, 0.0]

    # n_segs == 0 must skip v3 via lax.cond and preserve out_init untouched!
    out_zero, cp_zero, rp_zero = jax.jit(v3_core)(
        qkv_j, b_j, a_j, cw_j, alog_j, dtb_j, cp_j, rp_j,
        jnp.array([0, 0, 0], dtype=jnp.int32),
        jnp.array([0, 0], dtype=jnp.int32),
        jnp.array([0], dtype=jnp.int32),
        jnp.array([1, 2], dtype=jnp.int32),
        jnp.array([2, 3], dtype=jnp.int32),
        jnp.array([False, False]),
        jnp.zeros((2, 1), dtype=jnp.int32),
        out_init,
    )
    assert np.all(np.asarray(jax.device_get(out_zero)) == 3.0)
    assert np.array_equal(np.asarray(jax.device_get(cp_zero)), np.asarray(jax.device_get(cp_j)))
    assert np.array_equal(np.asarray(jax.device_get(rp_zero)), np.asarray(jax.device_get(rp_j)))


def test_gdn_tree_forward_v3_hook_preserves_prior_levels_and_guards_empty_segments():
    """Multi-level gdn_tree_forward with v3_fn preserves prior levels' outputs, guards n_segs==0, and fixes seq_lens."""
    n_kq, n_v, d_k, d_v, K = 2, 4, 4, 4, 4
    conv_dim = 2 * n_kq * d_k + n_v * d_v
    T = 20
    calls: list[dict] = []

    def _mock_v3(
        qkv, b, a, states, conv_weight, conv_bias, a_log, dt_bias,
        query_start_loc, seq_lens, read_state_indices, write_state_indices,
        skip_writeback, n_kq, n_v, d_k, d_v, kernel_size, n_segs,
    ):
        del b, a, conv_weight, conv_bias, a_log, dt_bias, kernel_size
        n_act = int(n_segs.item())
        lo, hi = int(query_start_loc[0].item()), int(query_start_loc[n_act].item())
        val = float(len(calls) + 1) * 10.0
        calls.append({
            "lo": lo,
            "hi": hi,
            "seq_lens": seq_lens.tolist(),
            "read": read_state_indices.tolist(),
            "write": write_state_indices.tolist(),
        })
        # Deliberately zero outside [lo, hi) just like v3 zero_initialize_out=True
        y = torch.zeros(qkv.shape[0], n_v, d_v, dtype=qkv.dtype)
        y[lo:hi] = val
        return states, y

    lvl0 = GdnTreeLevelSpec(
        seg_cu=torch.tensor([0, 6, 6], dtype=torch.int32),
        seg_lens=torch.tensor([6, 0], dtype=torch.int32),
        n_segs=1,
        read_state_indices=torch.tensor([0, 3], dtype=torch.int32),  # padded 0-len seg with read_idx=3
        write_state_indices=torch.tensor([1, 0], dtype=torch.int32),
        skip_writeback=torch.tensor([False, True]),
    )
    lvl1 = GdnTreeLevelSpec(
        seg_cu=torch.tensor([6, 11, 16, 16], dtype=torch.int32),
        seg_lens=torch.tensor([5, 5, 0], dtype=torch.int32),
        n_segs=2,
        read_state_indices=torch.tensor([1, 1, 2], dtype=torch.int32),  # padded 0-len seg with read_idx=2
        write_state_indices=torch.tensor([2, 3, 0], dtype=torch.int32),
        skip_writeback=torch.tensor([True, True, True]),
    )
    lvl_empty = GdnTreeLevelSpec(
        seg_cu=torch.tensor([16, 16], dtype=torch.int32),
        seg_lens=torch.tensor([0], dtype=torch.int32),
        n_segs=0,
        read_state_indices=torch.tensor([1], dtype=torch.int32),
        write_state_indices=torch.tensor([2], dtype=torch.int32),
        skip_writeback=torch.tensor([False]),
    )

    out, _, _ = gdn_tree_forward(
        torch.zeros(T, conv_dim),
        torch.zeros(T, n_v),
        torch.zeros(T, n_v),
        torch.zeros(conv_dim, 1, K),
        None,
        torch.zeros(n_v),
        torch.zeros(n_v),
        [lvl0, lvl1, lvl_empty],
        n_kq, n_v, d_k, d_v,
        v3_fn=_mock_v3,
    )
    # Only 2 calls (lvl_empty with n_segs==0 must NOT call v3!)
    assert len(calls) == 2
    # Zero-length segments with read_state_indices > 0 MUST keep seq_lens == 0 (never 1!)
    assert calls[0]["seq_lens"] == [6, 0]
    assert calls[1]["seq_lens"] == [6, 6, 0]
    # Level 0 outputs [0:6] == 10.0 preserved after Level 1 [6:16] == 20.0; padding [16:20] == 0.0
    assert torch.all(out[0:6] == 10.0)
    assert torch.all(out[6:16] == 20.0)
    assert torch.all(out[16:20] == 0.0)


def test_step_plan_interleaved_alloc_evict_lockstep_and_monotonic_step_id():
    """Interleaved allocs+evicts before export_step_plan mirror exact page/mark free-lists; duplicate step_id rejected."""
    kw = dict(
        num_attn_layers=1, num_kv_heads=2, head_dim=8, max_pages=4,
        num_gdn_layers=1, gdn_num_v_heads=2, gdn_head_k_dim=8, gdn_head_v_dim=8,
        gdn_conv_dim=16, gdn_conv_kernel=4, max_marks=3, allocate_buffers=False,
    )
    rank0 = TPURadixKVArena(**kw)
    worker = TPURadixKVArena(**kw)

    # Interleave multiple inserts & evictions BEFORE a single export_step_plan()!
    ins1 = rank0.insert(np.concatenate([_make_block(1), _make_block(2)]), save_terminal_mark=True)
    ins2 = rank0.insert(np.concatenate([_make_block(3), _make_block(4)]), save_terminal_mark=True)
    # Forces eviction of ins1 (pages 1,2 + mark 1) and reallocation of page 1!
    ins3 = rank0.insert(np.concatenate([_make_block(5), _make_block(6), _make_block(7)]), save_terminal_mark=True)
    # Manual extra eviction followed by another insert before export
    rank0.evict_one()
    ins4 = rank0.insert(np.concatenate([_make_block(8)]), save_terminal_mark=True)
    rank0.debug_invariants()

    plan1 = rank0.export_step_plan(
        page_table=ins4.page_ids,
        write_pages=list(ins1.new_page_ids) + list(ins2.new_page_ids) + list(ins3.new_page_ids) + list(ins4.new_page_ids),
        mark_slots=list(ins1.mark_slots) + list(ins4.mark_slots),
        max_logical_pages=6,
    )
    unpacked1 = StepPlan.from_flat_int32(plan1.to_flat_int32())
    worker.apply_step_plan(unpacked1)

    assert worker._allocated_pages == rank0._allocated_pages
    assert list(worker._free_pages) == list(rank0._free_pages)
    assert worker._allocated_marks == rank0._allocated_marks
    assert list(worker._free_marks) == list(rank0._free_marks)
    assert worker.step_id == rank0.step_id
    worker.debug_invariants()

    # Re-applying duplicate step_id in same generation must raise ValueError
    with pytest.raises(ValueError, match="Non-monotonic"):
        worker.apply_step_plan(unpacked1)

    # Advance to step 2, then verify out-of-order step 1 is also rejected
    ins5 = rank0.insert(np.concatenate([_make_block(9), _make_block(10)]), save_terminal_mark=True)
    plan2 = rank0.export_step_plan(page_table=ins5.page_ids, write_pages=ins5.new_page_ids, mark_slots=ins5.mark_slots)
    worker.apply_step_plan(StepPlan.from_flat_int32(plan2.to_flat_int32()))
    assert worker._allocated_pages == rank0._allocated_pages
    assert list(worker._free_pages) == list(rank0._free_pages)
    assert worker._allocated_marks == rank0._allocated_marks
    assert list(worker._free_marks) == list(rank0._free_marks)
    with pytest.raises(ValueError, match="Non-monotonic"):
        worker.apply_step_plan(unpacked1)


def test_radix_node_identity_equality_on_collision_bucket_eviction_and_split():
    """@dataclass(eq=False) prevents numpy array truth-value crashes on collision-bucket eviction & split."""
    const_digest = b"\x55" * 16
    arena = TPURadixKVArena(
        num_attn_layers=1, num_kv_heads=2, head_dim=8, max_pages=6,
        hash_fn=lambda _t, _m: const_digest, allocate_buffers=False,
    )
    b1, b2, b3, b4, b5 = (_make_block(i) for i in range(1, 6))
    arena.insert(np.concatenate([b1, b2]))
    arena.insert(np.concatenate([b3, b4]))
    # Split second node in collision bucket (calls bucket.index(node))
    arena.insert(np.concatenate([b3, b5]))
    arena.debug_invariants()
    # Evict leaves in collision bucket (calls bucket.remove(victim))
    assert arena.evict_one() is not None
    assert arena.evict_one() is not None
    arena.debug_invariants()


def test_batch_invariant_propagation_flide_settings_and_serve_dist(monkeypatch):
    """flide.settings propagates batch_invariant/experimental_prefix_tree/session_mark_dtype; _serve_dist wires Engine + RadixBatcher."""
    import flide
    import flide.settings as flide_settings
    from flide_torchtpu import cli as cli_mod

    monkeypatch.setattr(flide_settings, "batch_invariant", True, raising=False)
    monkeypatch.setattr(flide_settings, "experimental_prefix_tree", True, raising=False)
    monkeypatch.setenv("FLIDE_TPU_SESSION_MARK_DTYPE", "bf16")
    with pytest.raises(ValueError, match="refused"):
        Qwen35Tpu(_MiniQwen35CausalLM().eval(), device=torch.device("cpu"), dtype=torch.float32)

    # Programmatic flide.settings.experimental_prefix_tree + session_mark_dtype propagation
    monkeypatch.setattr(flide_settings, "batch_invariant", False, raising=False)
    monkeypatch.delenv("FLIDE_TPU_PREFIX_TREE", raising=False)
    monkeypatch.delenv("FLIDE_TPU_SESSION_MARK_DTYPE", raising=False)
    monkeypatch.setattr(flide_settings, "experimental_prefix_tree", True, raising=False)
    monkeypatch.setattr(flide_settings, "session_mark_dtype", "bf16", raising=False)
    bb_settings = Qwen35Tpu(_MiniQwen35CausalLM().eval(), device=torch.device("cpu"), dtype=torch.float32)
    assert bb_settings.experimental_prefix_tree is True
    assert bb_settings.session_mark_dtype == "bf16"
    assert bb_settings.radix_arena is not None and bb_settings.radix_arena.rec_pools[0].dtype == torch.bfloat16

    # Also verify _serve_dist passes batch_invariant / experimental_prefix_tree / session_cache_gb and picks RadixBatcher vs Batcher
    monkeypatch.setattr(flide_settings, "experimental_prefix_tree", False, raising=False)
    monkeypatch.setattr(flide_settings, "session_mark_dtype", "fp32", raising=False)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")

    captured_engine_kwargs: dict = {}
    used_batcher: list[str] = []

    class _FakeFamily:
        name = "fake"

    class _FakeEngine:
        def __init__(
            self,
            *a,
            batch_invariant=False,
            experimental_prefix_tree=False,
            session_mark_dtype="fp32",
            session_cache_gb=0.0,
            **kw,
        ):
            del a
            captured_engine_kwargs.clear()
            captured_engine_kwargs.update(
                batch_invariant=batch_invariant,
                experimental_prefix_tree=experimental_prefix_tree,
                session_mark_dtype=session_mark_dtype,
                session_cache_gb=session_cache_gb,
                **kw,
            )

    def _fake_batcher(*a, **kw):
        del a, kw
        used_batcher.append("Batcher")
        return object()

    def _fake_radix_batcher(*a, **kw):
        del a, kw
        used_batcher.append("RadixBatcher")
        return object()

    fake_uvicorn = types.ModuleType("uvicorn")
    fake_uvicorn.run = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_serve = types.ModuleType("flide.api.serve")
    fake_serve._family_options = lambda _f, _kv: {}  # type: ignore[attr-defined]
    fake_serve.default_name = lambda m: m  # type: ignore[attr-defined]
    fake_serve.freeze_heap = lambda: None  # type: ignore[attr-defined]
    fake_server = types.ModuleType("flide.api.server")
    fake_server.create_app = lambda *a, **kw: object()  # type: ignore[attr-defined]
    fake_engine_mod = types.ModuleType("flide.runtime.engine")
    fake_engine_mod.Engine = _FakeEngine  # type: ignore[attr-defined]
    fake_engine_mod.model_config = lambda _m: types.SimpleNamespace(model_type="qwen3_5")  # type: ignore[attr-defined]
    fake_engine_mod.resolve_model = lambda m: m  # type: ignore[attr-defined]
    fake_offline = types.ModuleType("flide.runtime.offline")
    fake_offline.parse_kv = lambda _x: {}  # type: ignore[attr-defined]
    fake_online = types.ModuleType("flide.runtime.online")
    fake_online.Batcher = _fake_batcher  # type: ignore[attr-defined]
    fake_online.RadixBatcher = _fake_radix_batcher  # type: ignore[attr-defined]
    fake_formats = types.ModuleType("flide.formats")
    fake_formats.detect = lambda _m, _c, _f: _FakeFamily()  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)
    monkeypatch.setitem(sys.modules, "flide.api.serve", fake_serve)
    monkeypatch.setitem(sys.modules, "flide.api.server", fake_server)
    monkeypatch.setitem(sys.modules, "flide.runtime.engine", fake_engine_mod)
    monkeypatch.setitem(sys.modules, "flide.runtime.offline", fake_offline)
    monkeypatch.setitem(sys.modules, "flide.runtime.online", fake_online)
    monkeypatch.setitem(sys.modules, "flide.formats", fake_formats)
    monkeypatch.setattr(flide, "formats", fake_formats, raising=False)
    if "flide.runtime" in sys.modules:
        monkeypatch.setattr(sys.modules["flide.runtime"], "online", fake_online, raising=False)
    monkeypatch.setattr(cli_mod, "resolve_device", lambda _d: torch.device("cpu"))
    monkeypatch.setattr(cli_mod, "import_flide_pack", lambda: (lambda x, _d: x))

    # 1. Default OFF + --batch-invariant -> plain Batcher, experimental_prefix_tree=False
    cli_mod._serve_dist(["--model", "dummy", "--device", "cpu", "--batch-invariant"])
    assert captured_engine_kwargs["batch_invariant"] is True
    assert captured_engine_kwargs["experimental_prefix_tree"] is False
    assert used_batcher == ["Batcher"]

    # 2. Experimental ON -> RadixBatcher + session_cache_gb="auto" + experimental_prefix_tree=True
    used_batcher.clear()
    cli_mod._serve_dist([
        "--model", "dummy", "--device", "cpu", "--experimental-prefix-tree", "--session-mark-dtype", "bf16",
    ])
    assert captured_engine_kwargs["experimental_prefix_tree"] is True
    assert captured_engine_kwargs["session_mark_dtype"] == "bf16"
    assert captured_engine_kwargs["session_cache_gb"] == "auto"
    assert used_batcher == ["RadixBatcher"]


def test_gdn_snapshot_slots_zero_width_clobber_hazards_and_fp32_pool_guard():
    """Verify (S, 0) snapshot_slots in JAX, shared-parent & snapshot clobber hazards, and fp32-vs-bf16 pool guard."""
    torch.manual_seed(77)
    n_kq, n_v, d_k, d_v, K = 2, 4, 4, 4, 4
    conv_dim = 2 * n_kq * d_k + n_v * d_v
    T = 128
    qkv = torch.randn(T, conv_dim)
    b = torch.randn(T, n_v)
    a = torch.randn(T, n_v)
    cw = torch.randn(conv_dim, 1, K) * 0.2
    alog = torch.randn(n_v) * 0.2 - 1.0
    dtb = torch.randn(n_v) * 0.1
    cp = torch.zeros(6, K - 1, conv_dim, dtype=torch.float32)
    rp_f32 = torch.zeros(6, n_v, d_k, d_v, dtype=torch.float32)
    rp_bf16 = torch.zeros(6, n_v, d_k, d_v, dtype=torch.bfloat16)

    # 1. Shared-parent self-clobber: both segs read slot 1, seg 0 writes slot 1 -> MUST raise!
    with pytest.raises(ValueError, match="write_state_indices"):
        gdn_tree_level_step(
            qkv, b, a, cw, None, alog, dtb, cp, rp_f32,
            torch.tensor([0, 64, 128], dtype=torch.int32),
            torch.tensor([64, 64], dtype=torch.int32),
            2,
            torch.tensor([1, 1], dtype=torch.int32),
            torch.tensor([1, 2], dtype=torch.int32),
            n_kq, n_v, d_k, d_v,
            skip_writeback=torch.tensor([False, False]),
        )

    # 2. Snapshot-slot clobber of shared parent & sibling parent -> MUST raise!
    with pytest.raises(ValueError, match="snapshot_slots"):
        gdn_tree_level_step(
            qkv, b, a, cw, None, alog, dtb, cp, rp_f32,
            torch.tensor([0, 64, 128], dtype=torch.int32),
            torch.tensor([64, 64], dtype=torch.int32),
            2,
            torch.tensor([1, 1], dtype=torch.int32),
            torch.tensor([2, 3], dtype=torch.int32),
            n_kq, n_v, d_k, d_v,
            snapshot_every=128,
            snapshot_slots=torch.tensor([[1], [4]], dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="snapshot_slots"):
        gdn_tree_level_step(
            qkv, b, a, cw, None, alog, dtb, cp, rp_f32,
            torch.tensor([0, 64, 128], dtype=torch.int32),
            torch.tensor([64, 64], dtype=torch.int32),
            2,
            torch.tensor([1, 2], dtype=torch.int32),
            torch.tensor([3, 4], dtype=torch.int32),
            n_kq, n_v, d_k, d_v,
            snapshot_every=128,
            snapshot_slots=torch.tensor([[2], [5]], dtype=torch.int32),
        )

    # Sole-reader in-place update (read=[1], write=[1]) remains valid
    y_sole, _, _ = gdn_tree_level_step(
        qkv, b, a, cw, None, alog, dtb, cp.clone(), rp_f32.clone(),
        torch.tensor([0, 128], dtype=torch.int32),
        torch.tensor([128], dtype=torch.int32),
        1,
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
        n_kq, n_v, d_k, d_v,
    )
    assert y_sole.shape == (128, n_v, d_v)

    # 3. fp32 mark_dtype vs bf16 rec_pool refused in gdn_tree_level_step, gdn_tree_forward, and JAX
    with pytest.raises(ValueError, match="float32 rec_pool"):
        gdn_tree_level_step(
            qkv, b, a, cw, None, alog, dtb, cp, rp_bf16,
            torch.tensor([0, 128], dtype=torch.int32),
            torch.tensor([128], dtype=torch.int32),
            1,
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([1], dtype=torch.int32),
            n_kq, n_v, d_k, d_v,
            mark_dtype="fp32",
        )
    with pytest.raises(ValueError, match="float32 rec_pool"):
        gdn_tree_forward(
            qkv, b, a, cw, None, alog, dtb, [],
            n_kq, n_v, d_k, d_v,
            conv_pool=cp, rec_pool=rp_bf16, mark_dtype="fp32",
        )

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    with pytest.raises(ValueError, match="float32 rec_pool"):
        jax_gdn_tree_level_step_while(
            jnp.asarray(qkv.numpy()), jnp.asarray(b.numpy()), jnp.asarray(a.numpy()),
            jnp.asarray(cw.numpy()), jnp.asarray(alog.numpy()), jnp.asarray(dtb.numpy()),
            jnp.asarray(cp.numpy()), jnp.zeros((6, n_v, d_k, d_v), dtype=jnp.bfloat16),
            jnp.array([0, 128], dtype=jnp.int32), jnp.array([128], dtype=jnp.int32),
            jnp.array([1], dtype=jnp.int32), jnp.array([0], dtype=jnp.int32),
            jnp.array([1], dtype=jnp.int32), jnp.array([False]),
            n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, kernel_size=K, mark_dtype="fp32",
        )

    # 4. snapshot_slots shape (S, 0) with snapshot_every=128 in JAX must NOT crash!
    out_j, _, _ = jax_gdn_tree_level_step_while(
        jnp.asarray(qkv.numpy()), jnp.asarray(b.numpy()), jnp.asarray(a.numpy()),
        jnp.asarray(cw.numpy()), jnp.asarray(alog.numpy()), jnp.asarray(dtb.numpy()),
        jnp.asarray(cp.numpy()), jnp.asarray(rp_f32.numpy()),
        jnp.array([0, 128], dtype=jnp.int32), jnp.array([128], dtype=jnp.int32),
        jnp.array([1], dtype=jnp.int32), jnp.array([0], dtype=jnp.int32),
        jnp.array([1], dtype=jnp.int32), jnp.array([False]),
        n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, kernel_size=K,
        snapshot_every=128,
        snapshot_slots=jnp.zeros((1, 0), dtype=jnp.int32),
        mark_dtype="fp32",
    )
    assert out_j.shape == (128, n_v, d_v)
    assert np.isfinite(np.asarray(jax.device_get(out_j))).all()


def test_paged_3span_attention_t0_rejection_and_jax_page_table_bounds():
    """T == 0 rejected cleanly; JAX page_table validates eagerly and clamps OOB -> dump page 0 under jit."""
    Hq, Hkv, D = 4, 2, 16
    k_pool = torch.zeros(Hkv, 3, TPU_PAGE, D)
    v_pool = torch.zeros(Hkv, 3, TPU_PAGE, D)
    pt = torch.tensor([1, 2], dtype=torch.int32)

    with pytest.raises(ValueError, match="T must be >= 1"):
        paged_3span_attention_ref(
            torch.zeros(0, Hq, D), k_pool, v_pool, pt, torch.zeros(6, 0, dtype=torch.int32), 0.25
        )
    with pytest.raises(ValueError, match="T must be >= 1"):
        paged_3span_attention_ref(
            np.zeros((0, Hq, D), dtype=np.float32),
            k_pool.numpy(), v_pool.numpy(), pt.numpy(), np.zeros((6, 0), dtype=np.int32), 0.25,
        )

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    with pytest.raises(ValueError, match="T must be >= 1"):
        paged_3span_attention_ref(
            jnp.zeros((0, Hq, D), dtype=jnp.float32),
            jnp.asarray(k_pool.numpy()), jnp.asarray(v_pool.numpy()),
            jnp.asarray(pt.numpy()), jnp.zeros((6, 0), dtype=jnp.int32), 0.25,
        )
    with pytest.raises(ValueError, match="T must be >= 1"):
        paged_3span_attention_pallas(
            jnp.zeros((0, Hq, D), dtype=jnp.float32),
            jnp.asarray(k_pool.numpy()), jnp.asarray(v_pool.numpy()),
            jnp.asarray(pt.numpy()), jnp.zeros((6, 0), dtype=jnp.int32), 0.25,
        )

    # Eager JAX rejects OOB page_table with IndexError
    q_j = jnp.ones((4, Hq, D), dtype=jnp.float32)
    r_j = jnp.zeros((6, 4), dtype=jnp.int32).at[1, :].set(128)
    with pytest.raises(IndexError, match="out-of-bounds"):
        paged_3span_attention_ref(
            q_j, jnp.asarray(k_pool.numpy()), jnp.asarray(v_pool.numpy()),
            jnp.array([99, 1], dtype=jnp.int32), r_j, 0.25,
        )
    # Under jit, OOB page_table entry clamps cleanly to DUMP_PAGE_IDX=0 (zero output, no OOB!)
    k_dirty = jnp.asarray(k_pool.numpy()).at[:, DUMP_PAGE_IDX].set(1e5)
    v_dirty = jnp.asarray(v_pool.numpy()).at[:, DUMP_PAGE_IDX].set(-1e5)
    jitted = jax.jit(lambda pt_in: paged_3span_attention_ref(q_j, k_dirty, v_dirty, pt_in, r_j, 0.25))
    out_clamped = np.asarray(jax.device_get(jitted(jnp.array([99, -5], dtype=jnp.int32))))
    assert np.isfinite(out_clamped).all()
    assert float(np.abs(out_clamped).max()) == 0.0


# ---------------------------------------------------------------------------
# Adversarial Review Regression Tests (Live E2E, Pallas Interpret/MLIR, Donation, Atomicity)
# ---------------------------------------------------------------------------


def test_live_e2e_prefix_tree_w4_shared_rubric_and_w5_multistep_session_parity(monkeypatch):
    """End-to-end Qwen35Tpu + TpuRequestGraphs prefix tree matches default flat path on W4 bursts & W5 multi-turn."""
    monkeypatch.delenv("FLIDE_TPU_PREFIX_TREE", raising=False)
    monkeypatch.delenv("FLIDE_TPU_SESSION_MARK_DTYPE", raising=False)
    torch.manual_seed(999)
    lm_ref = _MiniQwen35CausalLM().eval()
    torch.manual_seed(999)
    lm_tree = _MiniQwen35CausalLM().eval()

    bb_ref = Qwen35Tpu(lm_ref, device=torch.device("cpu"), dtype=torch.float32, experimental_prefix_tree=False)
    bb_tree = Qwen35Tpu(lm_tree, device=torch.device("cpu"), dtype=torch.float32, experimental_prefix_tree=True)
    assert bb_ref.radix_arena is None
    assert bb_tree.radix_arena is not None

    g_ref = TpuRequestGraphs(bb_ref, flat_ladder=(512, 1024, 2048))
    g_tree = TpuRequestGraphs(bb_tree, flat_ladder=(512, 1024, 2048))
    g_tree.capture_tree()

    vocab = int(bb_ref.lm.embed_tokens.num_embeddings)
    hidden = int(bb_ref.lm.embed_tokens.embedding_dim)
    rng = np.random.default_rng(42)
    rubric_256 = rng.integers(1, vocab, size=256).tolist()
    doc_a = rng.integers(1, vocab, size=140).tolist()
    doc_b = rng.integers(1, vocab, size=60).tolist()
    q1 = rng.integers(1, vocab, size=12).tolist()
    q2 = rng.integers(1, vocab, size=15).tolist()
    q3 = rng.integers(1, vocab, size=10).tolist()

    # 1. W4 shared-rubric burst (cold): 2 requests sharing 256-token rubric, distinct docs + 2 branches each
    w4_reqs = [
        (rubric_256 + doc_a, [q1, q2]),
        (rubric_256 + doc_b, [q2, q3]),
    ]
    y_ref_w4 = g_ref.run_flat(w4_reqs)
    y_tree_w4 = g_tree.run_flat(w4_reqs)
    assert y_ref_w4 is not None and y_tree_w4 is not None
    assert y_ref_w4.shape == y_tree_w4.shape == (4, hidden)
    assert (y_tree_w4 - y_ref_w4).abs().max().item() < 1e-4
    assert bb_tree.radix_arena.used_pages >= 3  # 2 rubric pages + 1 doc_a aligned page
    assert bb_tree.radix_arena.active_lease_count == 0
    bb_tree.radix_arena.debug_invariants()

    # 2. W5 multi-step agent session: Turn 2 extends Turn 1's cached rubric+doc_a (384 aligned tokens!) by 90 tokens
    turn2_ext = rng.integers(1, vocab, size=90).tolist()
    turn2_req = [(rubric_256 + doc_a + turn2_ext, [q1, q3])]
    hits_before = bb_tree.radix_arena.hits
    y_ref_t2 = g_ref.run_flat(turn2_req)
    y_tree_t2 = g_tree.run_flat(turn2_req)
    assert bb_tree.radix_arena.hits > hits_before  # Proves live cache hit on Turn 2!
    assert y_ref_t2 is not None and y_tree_t2 is not None
    assert (y_tree_t2 - y_ref_t2).abs().max().item() < 1e-4
    assert bb_tree.radix_arena.active_lease_count == 0
    bb_tree.radix_arena.debug_invariants()

    # 3. Verify TpuTPBackbone mirrors radix_apply_step_plan / init_radix_arena / forward_tree
    from flide_torchtpu.device import MIRRORED_BACKBONE_CALLS, MIRRORED_GRAPH_CALLS, TpuTPBackbone

    assert "radix_apply_step_plan" in MIRRORED_GRAPH_CALLS
    assert "radix_apply_step_plan" in MIRRORED_BACKBONE_CALLS
    assert "init_radix_arena" in MIRRORED_BACKBONE_CALLS
    assert hasattr(bb_tree, "radix_apply_step_plan")

    sent: list[tuple] = []

    class _FakeLink:
        lock = __import__("threading").RLock()

        def send(self, target, name, args, kwargs):
            sent.append((target, name))

    tp_bb = TpuTPBackbone(bb_tree, _FakeLink())  # type: ignore[arg-type]
    tp_bb.init_radix_arena(max_pages=8, max_marks=4)
    assert ("bb", "init_radix_arena") in sent


def test_pallas_3span_interpret_exact_parity_and_tpu_mlir_no_xi1_concat():
    """Real Pallas interpret=True parity (ppb=4, ppb=1, non-multiple lp=5, dump garbage) + Qwen3.5 TPU MLIR check."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax import export
    from jax._src.pallas.mosaic import lowering as mosaic_lowering

    rng = np.random.default_rng(123)
    T, Hq, Hkv, D = 140, 4, 2, 128
    max_pages, max_lp = 6, 5  # non-multiple of 4!
    q = jnp.asarray(rng.standard_normal((T, Hq, D), dtype=np.float32))
    k = jnp.asarray(rng.standard_normal((Hkv, max_pages + 1, TPU_PAGE, D), dtype=np.float32)).at[:, 0].set(1e5)
    v = jnp.asarray(rng.standard_normal((Hkv, max_pages + 1, TPU_PAGE, D), dtype=np.float32)).at[:, 0].set(-1e5)
    pt = jnp.array([3, 1, DUMP_PAGE_IDX, 5, 2], dtype=jnp.int32)
    r = np.zeros((6, T), dtype=np.int32)
    r[0, :] = 0
    r[1, :] = 256
    r[2, :] = 384
    r[3, :] = 384 + np.arange(T, dtype=np.int32) + 1
    # Query 0 attends additionally to dump page 2 [256, 384) -> must NOT leak +-1e5 garbage!
    r[4, 0] = 256
    r[5, 0] = 384
    r_j = jnp.asarray(r)

    pallas_tol = 5e-3 if jax.default_backend() == "tpu" else 1e-5
    with jax.default_matmul_precision("highest"):
        for ppb in (4, 1):
            out_p = paged_3span_attention_pallas(
                q, k, v, pt, r_j, D ** -0.5, block_q=128, pages_per_compute_block=ppb, interpret=True
            )
            out_r = paged_3span_attention_ref(q, k, v, pt, r_j, D ** -0.5, pages_per_compute_block=ppb)
            diff = float(jnp.max(jnp.abs(out_p - out_r)))
            assert diff < pallas_tol, f"Pallas interpret mismatch for ppb={ppb}: {diff}"

    # Export Qwen3.5 shapes (D=256, Hq=16, Hkv=4, bq=256, ppb=4) to TPU MLIR and verify zero xi1 tpu.concatenate
    captured_mlir: list[str] = []
    orig_lower = mosaic_lowering.lower_jaxpr_to_pipelined_module

    def _spy_lower(*a, **kw):
        res = orig_lower(*a, **kw)
        captured_mlir.append(str(res[0] if isinstance(res, tuple) else res))
        return res

    mosaic_lowering.lower_jaxpr_to_pipelined_module = _spy_lower
    try:
        fn = jax.jit(
            lambda q_, k_, v_, pt_, r_: paged_3span_attention_pallas(
                q_, k_, v_, pt_, r_, 256 ** -0.5, block_q=256, pages_per_compute_block=4
            )
        )
        exported = export.export(fn, platforms=("tpu",))(
            jax.ShapeDtypeStruct((256, 16, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((4, 9, 128, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((4, 9, 128, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((8,), jnp.int32),
            jax.ShapeDtypeStruct((6, 256), jnp.int32),
        )
        assert "tpu_custom_call" in exported.mlir_module()
    finally:
        mosaic_lowering.lower_jaxpr_to_pipelined_module = orig_lower

    assert len(captured_mlir) == 1
    for line in captured_mlir[0].splitlines():
        if "tpu.concatenate" in line:
            assert "xi1" not in line, f"Forbidden Mosaic i1 concatenate found: {line}"


def test_gdn_buffer_donation_v3_signature_gating_bf16_round_and_bounds(monkeypatch):
    """Verify donate_argnums forwarding, v3 signature gating, bf16 rounding, out_init cast, and CPU bounds/dup-write guards."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    captured_jax_op: dict[str, dict] = {}

    class _FakeOp:
        def __init__(self, fn):
            self.fn = fn

        def register_fake(self, _f):
            pass

    def _fake_jax_op_with_donate(name, fn, *, donate_argnums=()):
        captured_jax_op[name] = {"fn": fn, "donate_argnums": donate_argnums}
        return _FakeOp(fn)

    fake_pallas = types.ModuleType("torch_tpu._internal.pallas")
    fake_pallas.jax_op = _fake_jax_op_with_donate  # type: ignore[attr-defined]
    fake_internal = types.ModuleType("torch_tpu._internal")
    fake_internal.pallas = fake_pallas  # type: ignore[attr-defined]
    fake_torch_tpu = types.ModuleType("torch_tpu")
    fake_torch_tpu._internal = fake_internal  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch_tpu", fake_torch_tpu)
    monkeypatch.setitem(sys.modules, "torch_tpu._internal", fake_internal)
    monkeypatch.setitem(sys.modules, "torch_tpu._internal.pallas", fake_pallas)
    monkeypatch.setattr(gdn_mod, "_TREE_OP_CACHE", {})

    # 1. Eager default (donate_pools=False) must NOT donate pools; compiled (donate_pools=True) donates (6, 7)
    _get_tpu_gdn_tree_level_op(2, 4, 4, 4, 4, 0, "fp32", use_v3_state_indexed=False, donate_pools=False)
    eager_entry = next(v for k, v in captured_jax_op.items() if "tree_while" in k and not k.endswith("_donated"))
    assert eager_entry["donate_argnums"] == ()

    _get_tpu_gdn_tree_level_op(2, 4, 4, 4, 4, 0, "fp32", use_v3_state_indexed=False, donate_pools=True)
    donated_entry = next(v for k, v in captured_jax_op.items() if k.endswith("_donated"))
    assert donated_entry["donate_argnums"] == (6, 7)

    # 2. v3_fn without `n_segs` receives distribution/prefill_only/zero_initialize_out, copies in-place, and rounds bf16
    seen_kw: dict = {}

    def _upstream_style_v3(
        qkv, b, a, states, conv_weight, a_log, dt_bias,
        query_start_loc, distribution, seq_lens,
        read_state_indices, write_state_indices, prefill_only, zero_initialize_out,
    ):
        del b, a, conv_weight, a_log, dt_bias, query_start_loc, read_state_indices, write_state_indices
        seen_kw.update(
            distribution=distribution.tolist(),
            seq_lens=seq_lens.tolist(),
            prefill_only=prefill_only,
            zero_initialize_out=zero_initialize_out,
        )
        cp, rp = states
        # Return fresh non-aliased fp32 pool with fine value to verify in-place copy + bf16 rounding!
        cp_new = cp.clone()
        cp_new[1].fill_(2.5)
        rp_new = rp.clone()
        rp_new[1].fill_(1.0001234)
        return (cp_new, rp_new), torch.ones(qkv.shape[0], 4, 4, dtype=qkv.dtype)

    n_kq, n_v, d_k, d_v, K = 2, 4, 4, 4, 4
    cd = 2 * n_kq * d_k + n_v * d_v
    cp = torch.zeros(4, K - 1, cd, dtype=torch.float32)
    rp = torch.zeros(4, n_v, d_k, d_v, dtype=torch.float32)
    _, cp_ret, rp_ret = gdn_tree_level_step(
        torch.zeros(8, cd), torch.zeros(8, n_v), torch.zeros(8, n_v),
        torch.zeros(cd, 1, K), None, torch.zeros(n_v), torch.zeros(n_v),
        cp, rp,
        torch.tensor([0, 8], dtype=torch.int32), torch.tensor([8], dtype=torch.int32), 1,
        torch.tensor([0], dtype=torch.int32), torch.tensor([1], dtype=torch.int32),
        n_kq, n_v, d_k, d_v, mark_dtype="bf16", v3_fn=_upstream_style_v3,
    )
    assert seen_kw == {"distribution": [0, 0, 1], "seq_lens": [8], "prefill_only": True, "zero_initialize_out": True}
    assert cp_ret is cp and rp_ret is rp  # In-place semantics!
    assert float(cp[1, 0, 0].item()) == 2.5
    # Verify bf16 rounding occurred on fp32 rec_pool when mark_dtype='bf16'
    expected_bf16 = float(torch.tensor(1.0001234, dtype=torch.bfloat16).float().item())
    assert float(rp[1, 0, 0, 0].item()) == expected_bf16

    # 3. JAX while-loop casts fp32 out_init to bf16 qkv.dtype cleanly
    out_j, _, _ = jax_gdn_tree_level_step_while(
        jnp.zeros((8, cd), dtype=jnp.bfloat16),
        jnp.zeros((8, n_v), dtype=jnp.bfloat16),
        jnp.zeros((8, n_v), dtype=jnp.bfloat16),
        jnp.zeros((cd, 1, K), dtype=jnp.float32),
        jnp.zeros((n_v,), dtype=jnp.float32),
        jnp.zeros((n_v,), dtype=jnp.float32),
        jnp.zeros((4, K - 1, cd), dtype=jnp.float32),
        jnp.zeros((4, n_v, d_k, d_v), dtype=jnp.float32),
        jnp.array([0, 8], dtype=jnp.int32), jnp.array([8], dtype=jnp.int32),
        jnp.array([1], dtype=jnp.int32), jnp.array([0], dtype=jnp.int32),
        jnp.array([1], dtype=jnp.int32), jnp.array([False]),
        n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, kernel_size=K,
        out_init=jnp.ones((8, n_v, d_v), dtype=jnp.float32),
    )
    assert out_j.dtype == jnp.bfloat16

    # 4. CPU bounds checks (including negative read_state_indices) & duplicate non-zero write_state_indices rejection
    with pytest.raises(IndexError, match="read_state_indices"):
        gdn_tree_level_step(
            torch.zeros(8, cd), torch.zeros(8, n_v), torch.zeros(8, n_v),
            torch.zeros(cd, 1, K), None, torch.zeros(n_v), torch.zeros(n_v),
            cp, rp, torch.tensor([0, 8], dtype=torch.int32), torch.tensor([8], dtype=torch.int32), 1,
            torch.tensor([-1], dtype=torch.int32), torch.tensor([1], dtype=torch.int32),
            n_kq, n_v, d_k, d_v,
        )
    with pytest.raises(IndexError, match="read_state_indices"):
        gdn_tree_level_step(
            torch.zeros(8, cd), torch.zeros(8, n_v), torch.zeros(8, n_v),
            torch.zeros(cd, 1, K), None, torch.zeros(n_v), torch.zeros(n_v),
            cp, rp, torch.tensor([0, 8], dtype=torch.int32), torch.tensor([8], dtype=torch.int32), 1,
            torch.tensor([99], dtype=torch.int32), torch.tensor([1], dtype=torch.int32),
            n_kq, n_v, d_k, d_v,
        )
    with pytest.raises(IndexError, match="write_state_indices"):
        gdn_tree_level_step(
            torch.zeros(8, cd), torch.zeros(8, n_v), torch.zeros(8, n_v),
            torch.zeros(cd, 1, K), None, torch.zeros(n_v), torch.zeros(n_v),
            cp, rp, torch.tensor([0, 8], dtype=torch.int32), torch.tensor([8], dtype=torch.int32), 1,
            torch.tensor([0], dtype=torch.int32), torch.tensor([99], dtype=torch.int32),
            n_kq, n_v, d_k, d_v,
        )
    with pytest.raises(IndexError, match="snapshot_slots"):
        gdn_tree_level_step(
            torch.zeros(128, cd), torch.zeros(128, n_v), torch.zeros(128, n_v),
            torch.zeros(cd, 1, K), None, torch.zeros(n_v), torch.zeros(n_v),
            cp, rp, torch.tensor([0, 128], dtype=torch.int32), torch.tensor([128], dtype=torch.int32), 1,
            torch.tensor([0], dtype=torch.int32), torch.tensor([1], dtype=torch.int32),
            n_kq, n_v, d_k, d_v, snapshot_every=128, snapshot_slots=torch.tensor([[99]], dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="duplicate"):
        gdn_tree_level_step(
            torch.zeros(16, cd), torch.zeros(16, n_v), torch.zeros(16, n_v),
            torch.zeros(cd, 1, K), None, torch.zeros(n_v), torch.zeros(n_v),
            cp, rp, torch.tensor([0, 8, 16], dtype=torch.int32), torch.tensor([8, 8], dtype=torch.int32), 2,
            torch.tensor([0, 0], dtype=torch.int32), torch.tensor([2, 2], dtype=torch.int32),
            n_kq, n_v, d_k, d_v, skip_writeback=torch.tensor([False, False]),
        )


def test_arena_dump_budget_deduction_atomic_step_plan_and_media_key_rebucket(monkeypatch):
    """Dump-slot budget deduction, strictly atomic apply_step_plan, unified empty media keys, and 64->128 rebucket."""
    # 1. Dump-slot deduction guarantees physical pool_bytes <= budget_bytes when allocate_buffers=True
    probe = TPURadixKVArena(
        num_attn_layers=2, num_kv_heads=2, head_dim=16, max_pages=1, max_marks=1,
        num_gdn_layers=2, gdn_num_v_heads=2, gdn_head_k_dim=8, gdn_head_v_dim=8, gdn_conv_dim=16,
        allocate_buffers=False,
    )
    budget = 6 * probe.kv_page_bytes + 3 * probe.mark_slot_bytes
    sized = TPURadixKVArena(
        num_attn_layers=2, num_kv_heads=2, head_dim=16, budget_bytes=budget,
        num_gdn_layers=2, gdn_num_v_heads=2, gdn_head_k_dim=8, gdn_head_v_dim=8, gdn_conv_dim=16,
        allocate_buffers=True,
    )
    assert sized.pool_bytes <= budget
    sized.debug_invariants()

    # 2. Qwen35Tpu.init_radix_arena honors FLIDE_TPU_RADIX_BUDGET_GB instead of hardcoded max_pages=256
    monkeypatch.setenv("FLIDE_TPU_RADIX_BUDGET_GB", "0.001")  # ~1 MiB
    bb = Qwen35Tpu(_MiniQwen35CausalLM().eval(), device=torch.device("cpu"), dtype=torch.float32, experimental_prefix_tree=True)
    assert bb.radix_arena is not None
    assert bb.radix_arena.pool_bytes <= int(0.001 * (2 ** 30))
    assert bb.radix_arena.max_pages != 256

    # 3. apply_step_plan atomicity: failing mark_ops must leave generation/step_id/pages/marks untouched
    w = TPURadixKVArena(
        num_attn_layers=1, num_kv_heads=2, head_dim=8, max_pages=4,
        num_gdn_layers=1, gdn_num_v_heads=2, gdn_head_k_dim=8, gdn_head_v_dim=8,
        gdn_conv_dim=16, max_marks=2, allocate_buffers=False,
    )
    snap_before = (w.generation, w.step_id, set(w._allocated_pages), list(w._free_pages), set(w._allocated_marks), list(w._free_marks))
    bad_plan = StepPlan(
        step_id=5,
        generation=1,  # triggers generation bump if not atomic!
        page_table=np.array([1], dtype=np.int32),
        write_pages=np.array([1], dtype=np.int32),
        mark_slots=np.empty(0, dtype=np.int32),
        read_mark_slots=np.empty(0, dtype=np.int32),
        evicted_pages=np.empty(0, dtype=np.int32),
        evicted_marks=np.empty(0, dtype=np.int32),
        page_ops=np.array([1], dtype=np.int32),
        mark_ops=np.array([-1], dtype=np.int32),  # invalid: evicts unallocated mark 1!
    )
    with pytest.raises(ValueError, match="unallocated"):
        w.apply_step_plan(bad_plan)
    assert (w.generation, w.step_id, set(w._allocated_pages), list(w._free_pages), set(w._allocated_marks), list(w._free_marks)) == snap_before

    # 4. Unified empty media keys ("" == b"" == None) and 2-to-1 64->128 re-bucketing
    blk = _make_block(7)
    a_m = TPURadixKVArena(num_attn_layers=1, num_kv_heads=2, head_dim=8, max_pages=6, allocate_buffers=False)
    ins_none = a_m.insert(blk, media_keys=[None])
    assert a_m.match(blk, media_keys=[""]).matched_pages == ins_none.page_ids
    assert a_m.match(blk, media_keys=[b""]).matched_pages == ins_none.page_ids
    assert a_m.match(blk, media_keys="").matched_pages == ins_none.page_ids

    rb_none = rebucket_media_keys_64_to_128([None, "", b"", None], 2)
    assert rb_none == (None, None)
    rb_a0 = rebucket_media_keys_64_to_128(["imgA", None], 1)
    rb_0a = rebucket_media_keys_64_to_128([None, "imgA"], 1)
    rb_ab = rebucket_media_keys_64_to_128(["imgA", "imgB"], 1)
    assert rb_a0[0] is not None and rb_0a[0] is not None and rb_ab[0] is not None
    assert len({rb_a0[0], rb_0a[0], rb_ab[0]}) == 3


    # 5. Tight budget where max_marks shrinks to 0 refunds dump mark overhead
    probe_big_mk = TPURadixKVArena(
        num_attn_layers=1, num_kv_heads=1, head_dim=8, max_pages=1, max_marks=1,
        num_gdn_layers=4, gdn_num_v_heads=8, gdn_head_k_dim=32, gdn_head_v_dim=32, gdn_conv_dim=128,
        allocate_buffers=False,
    )
    # Budget fits 4 KV pages total (1 dump + 3 usable) but NOT 1 KV page + 2 marks (1 dump + 1 usable)
    tight_kv_only_budget = 4 * probe_big_mk.kv_page_bytes
    assert tight_kv_only_budget < probe_big_mk.mark_slot_bytes
    kv_only = TPURadixKVArena(
        num_attn_layers=1, num_kv_heads=1, head_dim=8, budget_bytes=tight_kv_only_budget,
        num_gdn_layers=4, gdn_num_v_heads=8, gdn_head_k_dim=32, gdn_head_v_dim=32, gdn_conv_dim=128,
        allocate_buffers=True,
    )
    assert kv_only.max_marks == 0
    assert kv_only.max_pages == 3  # 4 total pages - 1 dump page (no phantom dump mark deduction!)
    assert kv_only.pool_bytes <= tight_kv_only_budget
    kv_only.debug_invariants()


def test_forward_tree_static_buckets_pre_registered_ops_mixed_marks_cleanup_and_no_kv_overwrite(monkeypatch):
    """Verify static-bucket shape reuse, pre-registered gdn_tree_op, mixed cached/unresumed marks, exception cleanup, and zero cached-KV overwrite."""
    from flide_torchtpu.backbones import qwen35 as q35_mod

    monkeypatch.delenv("FLIDE_TPU_PREFIX_TREE", raising=False)
    monkeypatch.delenv("FLIDE_TPU_SESSION_MARK_DTYPE", raising=False)
    torch.manual_seed(2027)
    lm_ref = _MiniQwen35CausalLM().eval()
    torch.manual_seed(2027)
    lm_tree = _MiniQwen35CausalLM().eval()

    bb_ref = Qwen35Tpu(lm_ref, device=torch.device("cpu"), dtype=torch.float32, experimental_prefix_tree=False)
    bb_tree = Qwen35Tpu(lm_tree, device=torch.device("cpu"), dtype=torch.float32, experimental_prefix_tree=True)
    g_ref = TpuRequestGraphs(bb_ref, flat_ladder=(512, 1024, 2048))
    g_tree = TpuRequestGraphs(bb_tree, flat_ladder=(512, 1024, 2048))

    vocab = int(bb_ref.lm.embed_tokens.num_embeddings)
    rng = np.random.default_rng(777)

    # 1. Static bucket reuse: T_live=140 and T_live=173 map to identical (T_bucket, P_bucket, S_MAX, R_MAX)
    req_140 = [(rng.integers(1, vocab, size=130).tolist(), [rng.integers(1, vocab, size=10).tolist()])]
    req_173 = [(rng.integers(1, vocab, size=160).tolist(), [rng.integers(1, vocab, size=13).tolist()])]
    y1 = g_tree.run_flat(req_140)
    b1 = bb_tree._last_tree_bucket
    y2 = g_tree.run_flat(req_173)
    b2 = bb_tree._last_tree_bucket
    assert y1 is not None and y2 is not None
    assert b1 == b2 == (512, 16, 256, 512)
    # Uncached T_live > flat_max returns None from forward_tree (falls back cleanly, no unwritten entries leaked)
    req_fresh_140 = [(rng.integers(1, vocab, size=130).tolist(), [rng.integers(1, vocab, size=10).tolist()])]
    assert bb_tree.forward_tree(req_fresh_140, flat_ladder=(64, 128)) is None
    bb_tree.radix_arena.debug_invariants()

    # 2. Pre-registration of w["gdn_tree_op"], w["gdn_tree_op_compiled"], and w["paged_attn_op"] on TPU
    monkeypatch.setattr(q35_mod, "is_tpu_device", lambda _d: True)
    monkeypatch.setattr(q35_mod, "get_tpu_gdn_op", lambda *a, **kw: "fake_gdn_op")
    monkeypatch.setattr(q35_mod, "get_tpu_gdn_tree_level_op", lambda *a, donate_pools=False, **kw: f"fake_tree_{donate_pools}")
    monkeypatch.setattr(q35_mod, "get_tpu_fork_attn_op", lambda *a, **kw: "fake_fork_op")
    monkeypatch.setattr(q35_mod, "get_tpu_paged_3span_attn_op", lambda *a, **kw: "fake_paged_op")
    # Patch TPURadixKVArena init on fake TPU device to allocate on CPU
    orig_init_arena = Qwen35Tpu.init_radix_arena
    monkeypatch.setattr(Qwen35Tpu, "init_radix_arena", lambda self, **kw: orig_init_arena(self, max_pages=4, max_marks=2, allocate_buffers=False))
    bb_tpu_sim = Qwen35Tpu(_MiniQwen35CausalLM().eval(), device=torch.device("cpu"), dtype=torch.float32, experimental_prefix_tree=True)
    gdn_ws = [w for lt, w in zip(bb_tpu_sim.layer_types, bb_tpu_sim._w) if lt == "linear_attention"]
    attn_ws = [w for lt, w in zip(bb_tpu_sim.layer_types, bb_tpu_sim._w) if lt != "linear_attention"]
    assert all(w.get("gdn_tree_op") == "fake_tree_False" for w in gdn_ws)
    assert all(w.get("gdn_tree_op_compiled") == "fake_tree_True" for w in gdn_ws)
    assert all(w.get("paged_attn_op") == "fake_paged_op" for w in attn_ws)
    monkeypatch.undo()
    monkeypatch.delenv("FLIDE_TPU_PREFIX_TREE", raising=False)
    monkeypatch.delenv("FLIDE_TPU_SESSION_MARK_DTYPE", raising=False)

    # 3. Mixed cached/unresumed batch mark overlap + zero overwrite of already-cached KV pages
    bb_tree.radix_arena.reset()
    b0 = rng.integers(1, vocab, size=TPU_PAGE).tolist()
    b1 = rng.integers(1, vocab, size=TPU_PAGE).tolist()
    b2 = rng.integers(1, vocab, size=TPU_PAGE).tolist()
    b3 = rng.integers(1, vocab, size=TPU_PAGE).tolist()
    q1 = rng.integers(1, vocab, size=12).tolist()
    q2 = rng.integers(1, vocab, size=14).tolist()

    # Warm cache with [b0, b1]
    warm_req = [(b0 + b1, [q1])]
    y_warm_ref = g_ref.run_flat(warm_req)
    y_warm_tree = g_tree.run_flat(warm_req)
    assert (y_warm_tree - y_warm_ref).abs().max().item() < 1e-4
    cached_m = bb_tree.radix_arena.match(b0 + b1)
    cached_page_set = set(cached_m.matched_pages)
    assert len(cached_page_set) == 2

    # Batch A: Req 0 reads inside cached prefix (spot=10 -> r_pos=0), Req 1 resumes from cached [b0, b1] + b2
    batch_a = [
        (b0 + b1, [], None, False, (10,)),
        (b0 + b1 + b2, [q1]),
    ]
    ya_ref = g_ref.run_flat(batch_a)
    ya_tree = g_tree.run_flat(batch_a)
    assert ya_ref is not None and ya_tree is not None
    assert (ya_tree - ya_ref).abs().max().item() < 1e-4
    # Must NEVER emit KV scatter writes to pre-existing cached physical pages!
    assert cached_page_set.isdisjoint(bb_tree._last_tree_kv_written_pages)

    # Batch B: Req 0 has empty branch [] forcing r_pos=0 on cached [b0, b1], Req 1 resumes [b0, b1] + b3
    batch_b = [
        (b0 + b1, [q1, []]),
        (b0 + b1 + b3, [q2]),
    ]
    yb_ref = g_ref.run_flat(batch_b)
    yb_tree = g_tree.run_flat(batch_b)
    assert yb_ref is not None and yb_tree is not None
    assert (yb_tree - yb_ref).abs().max().item() < 1e-4
    assert cached_page_set.isdisjoint(bb_tree._last_tree_kv_written_pages)

    # 4. Unconditional finally cleanup on non-MemoryError RuntimeError mid-forward_tree
    bb_tree.radix_arena.reset()

    def _boom(*_a, **_kw):
        raise RuntimeError("simulated mid-layer failure")

    monkeypatch.setattr(q35_mod, "paged_3span_attention", _boom)
    with pytest.raises(RuntimeError, match="simulated mid-layer failure"):
        g_tree.run_flat([(b0 + b1, [q1])])
    assert bb_tree.radix_arena.used_pages == 0
    assert bb_tree.radix_arena.used_marks == 0
    assert bb_tree.radix_arena.active_lease_count == 0
    bb_tree.radix_arena.debug_invariants()

    # Restore paged_3span_attention and verify next request matches bb_ref cleanly
    monkeypatch.undo()
    y_after_ref = g_ref.run_flat([(b0 + b1, [q1])])
    y_after_tree = g_tree.run_flat([(b0 + b1, [q1])])
    assert (y_after_tree - y_after_ref).abs().max().item() < 1e-4


# ---------------------------------------------------------------------------
# Isolation & Zero-Touch Guarantees
# ---------------------------------------------------------------------------


def test_fork_attention_py_untouched_and_default_path_unchanged(monkeypatch):
    """Verify fork_attention.py has zero git diff (working tree & vs origin/main or main) and default path is unchanged."""
    repo_root = Path(__file__).resolve().parents[1]
    git_base = ["git", "-c", f"safe.directory={repo_root}"]
    base_ref = None
    for cand in ("origin/main", "main"):
        probe = subprocess.run(
            [*git_base, "rev-parse", "--verify", "--quiet", cand],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
        )
        if probe.returncode == 0:
            base_ref = cand
            break
    diff_cmds = [
        [*git_base, "diff", "--", "src/flide_torchtpu/kernels/fork_attention.py"],
    ]
    if base_ref is not None:
        diff_cmds.append([*git_base, "diff", base_ref, "--", "src/flide_torchtpu/kernels/fork_attention.py"])

    for diff_cmd in diff_cmds:
        proc = subprocess.run(
            diff_cmd,
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout == "", f"fork_attention.py must remain 100% untouched ({' '.join(diff_cmd)})! Diff:\n{proc.stdout}"

    monkeypatch.setenv("FLIDE_TPU_PREFIX_TREE", "0")
    bb1 = build_mini_backbone(seed=101)
    bb2 = build_mini_backbone(seed=101)
    assert bb1.experimental_prefix_tree is False and bb1.radix_arena is None
    g1 = TpuRequestGraphs(bb1, flat_ladder=(64, 128))
    g2 = TpuRequestGraphs(bb2, flat_ladder=(64, 128))
    req = [([1, 2, 3, 4, 5, 6], [[7, 8, 9], [10, 11, 12]])]
    y1 = g1.run_flat(req)
    y2 = g2.run_flat(req)
    assert y1 is not None and y2 is not None
    assert torch.equal(y1, y2)


def test_tp_launch_and_serve_dist_accept_prefix_tree_kwargs(monkeypatch):
    """Regression: TP > 1 launch_tpu_tp and _serve_dist._attach_prelaunched accept Flide#77 prefix-tree kwargs."""
    import flide
    from flide_torchtpu import cli as cli_mod
    from flide_torchtpu import device as dev_mod

    # 1. launch_tpu_tp accepts experimental_prefix_tree + session_mark_dtype and propagates them to rank 0 and workers
    worker_args: list[tuple] = []
    rank0_load_kw: dict = {}

    class _FakeConn:
        def recv(self):
            return "ready"
        def send(self, _m):
            pass

    class _FakeProc:
        def __init__(self, target, args, daemon=True):
            del target, daemon
            worker_args.append(args)
        def start(self):
            pass
        def join(self, timeout=None):
            del timeout

    class _FakeCtx:
        def Pipe(self):
            return _FakeConn(), _FakeConn()
        def Process(self, target, args, daemon=True):
            return _FakeProc(target, args, daemon=daemon)

    class _FakeBBLoader:
        @staticmethod
        def load(model_dir, **kw):
            del model_dir
            rank0_load_kw.clear()
            rank0_load_kw.update(kw)
            return types.SimpleNamespace(device=torch.device("cpu"))

    monkeypatch.setattr(torch.multiprocessing, "get_context", lambda _m: _FakeCtx())
    monkeypatch.setattr(dev_mod, "resolve_device", lambda _d: torch.device("cpu"))
    monkeypatch.setattr(dev_mod, "device_count", lambda: 0)
    monkeypatch.setattr(dev_mod, "init_tpu_dist", lambda *a, **kw: None)
    fake_backbones = types.SimpleNamespace(get=lambda _t: _FakeBBLoader)
    monkeypatch.setattr(flide, "backbones", fake_backbones, raising=False)

    # Default OFF kwargs (exactly as Flide#77 or older callers invoke it)
    dev_mod.launch_tpu_tp(
        "qwen3_5", "dummy", "tpu:0", "bfloat16", 2, {"cuda_graphs": True},
        experimental_prefix_tree=False, session_mark_dtype="fp32",
    )
    assert rank0_load_kw["experimental_prefix_tree"] is False
    assert rank0_load_kw["session_mark_dtype"] == "fp32"
    assert len(worker_args) == 1
    assert worker_args[0][7]["experimental_prefix_tree"] is False
    assert worker_args[0][7]["session_mark_dtype"] == "fp32"

    # Experimental ON + bf16 marks + direct caller "tp" key stripped + flide.settings.batch_invariant propagation
    import flide.settings as flide_settings
    worker_args.clear()
    monkeypatch.setattr(flide_settings, "batch_invariant", True, raising=False)
    dev_mod.launch_tpu_tp(
        "qwen3_5", "dummy", "tpu:0", "bfloat16", 2, {"cuda_graphs": True, "tp": 2},
        experimental_prefix_tree=True, session_mark_dtype="bf16",
    )
    assert rank0_load_kw["experimental_prefix_tree"] is True
    assert rank0_load_kw["session_mark_dtype"] == "bf16"
    assert rank0_load_kw["batch_invariant"] is True
    assert rank0_load_kw["tp"] == (0, 2)
    assert worker_args[0][7]["experimental_prefix_tree"] is True
    assert worker_args[0][7]["session_mark_dtype"] == "bf16"
    assert worker_args[0][7]["batch_invariant"] is True
    assert "tp" not in worker_args[0][7]
    monkeypatch.setattr(flide_settings, "batch_invariant", False, raising=False)

    # 2. _serve_dist._attach_prelaunched (TP=2) accepts experimental_prefix_tree + session_mark_dtype from Engine.__init__
    attach_load_kw: dict = {}

    class _FakeDistLink:
        def wait_ready(self):
            pass
        def close(self):
            pass

    class _FakeDistEngine:
        def __init__(self, model_dir, *a, experimental_prefix_tree=False, session_mark_dtype="fp32", **kw):
            del a
            from flide.runtime import tp as flide_tp_rt
            flide_tp_rt.launch(
                "qwen3_5", model_dir, "tpu:0", "bfloat16", 2, kw.get("backbone_options", {}),
                experimental_prefix_tree=experimental_prefix_tree,
                session_mark_dtype=session_mark_dtype,
            )

    class _FakeAttachLoader:
        @staticmethod
        def load(model_dir, **kw):
            del model_dir
            attach_load_kw.clear()
            attach_load_kw.update(kw)
            return types.SimpleNamespace(device=torch.device("cpu"))

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setenv("FLIDE_TPU_PREFIX_TREE", "0")

    fake_uvicorn = types.ModuleType("uvicorn")
    fake_uvicorn.run = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_serve = types.ModuleType("flide.api.serve")
    fake_serve._family_options = lambda _f, _kv: {}  # type: ignore[attr-defined]
    fake_serve.default_name = lambda m: m  # type: ignore[attr-defined]
    fake_serve.freeze_heap = lambda: None  # type: ignore[attr-defined]
    fake_server = types.ModuleType("flide.api.server")
    fake_server.create_app = lambda *a, **kw: object()  # type: ignore[attr-defined]
    fake_engine_mod = types.ModuleType("flide.runtime.engine")
    fake_engine_mod.Engine = _FakeDistEngine  # type: ignore[attr-defined]
    fake_engine_mod.model_config = lambda _m: types.SimpleNamespace(model_type="qwen3_5")  # type: ignore[attr-defined]
    fake_engine_mod.resolve_model = lambda m: m  # type: ignore[attr-defined]
    fake_offline = types.ModuleType("flide.runtime.offline")
    fake_offline.parse_kv = lambda _x: {}  # type: ignore[attr-defined]
    fake_online = types.ModuleType("flide.runtime.online")
    fake_online.Batcher = lambda *a, **kw: object()  # type: ignore[attr-defined]
    fake_online.RadixBatcher = lambda *a, **kw: object()  # type: ignore[attr-defined]
    fake_formats = types.ModuleType("flide.formats")
    fake_formats.detect = lambda _m, _c, _f: types.SimpleNamespace(name="fake")  # type: ignore[attr-defined]
    fake_tp_mod = types.ModuleType("flide.runtime.tp")
    fake_tp_mod.launch = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_dist = types.SimpleNamespace(
        init_process_group=lambda *a, **kw: None,
        is_initialized=lambda: False,
        new_group=lambda ranks: tuple(ranks),
    )

    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)
    monkeypatch.setitem(sys.modules, "flide.api.serve", fake_serve)
    monkeypatch.setitem(sys.modules, "flide.api.server", fake_server)
    monkeypatch.setitem(sys.modules, "flide.runtime.engine", fake_engine_mod)
    monkeypatch.setitem(sys.modules, "flide.runtime.offline", fake_offline)
    monkeypatch.setitem(sys.modules, "flide.runtime.online", fake_online)
    monkeypatch.setitem(sys.modules, "flide.runtime.tp", fake_tp_mod)
    monkeypatch.setitem(sys.modules, "flide.formats", fake_formats)
    monkeypatch.setattr(flide, "formats", fake_formats, raising=False)
    monkeypatch.setattr(flide, "backbones", types.SimpleNamespace(get=lambda _t: _FakeAttachLoader), raising=False)
    if "flide.runtime" in sys.modules:
        monkeypatch.setattr(sys.modules["flide.runtime"], "online", fake_online, raising=False)
        monkeypatch.setattr(sys.modules["flide.runtime"], "tp", fake_tp_mod, raising=False)
    monkeypatch.setattr(cli_mod, "resolve_device", lambda _d: torch.device("cpu"))
    monkeypatch.setattr(cli_mod, "import_flide_pack", lambda: (lambda x, _d: x))
    monkeypatch.setattr(cli_mod, "_TcpLink", lambda *a, **kw: _FakeDistLink())
    monkeypatch.setattr(torch, "distributed", fake_dist)

    # TP=2 with default experimental_prefix_tree=False
    cli_mod._serve_dist(["--model", "dummy", "--device", "tpu", "--tp", "2"])
    assert attach_load_kw["tp"] == (0, 2)
    assert attach_load_kw["experimental_prefix_tree"] is False
    assert attach_load_kw["session_mark_dtype"] == "fp32"

    # TP=2 with --experimental-prefix-tree --session-mark-dtype bf16
    cli_mod._serve_dist([
        "--model", "dummy", "--device", "tpu", "--tp", "2",
        "--experimental-prefix-tree", "--session-mark-dtype", "bf16",
    ])
    assert attach_load_kw["tp"] == (0, 2)
    assert attach_load_kw["experimental_prefix_tree"] is True
    assert attach_load_kw["session_mark_dtype"] == "bf16"


def test_r_max_capped_per_bucket_in_flat_and_tree(monkeypatch):
    """When FLIDE_TPU_R_MAX=20480 (e.g. Clef W3), small T buckets cap reads to min(r_max, T) with zero overflow."""
    monkeypatch.setenv("FLIDE_TPU_PREFIX_TREE", "1")
    bb = build_mini_backbone(seed=137)
    g = TpuRequestGraphs(bb, flat_ladder=(64, 256, 1024), r_max=20480)

    # 1. Flat staging: 10 tokens with 10 reads -> T=64, reads tensor capped to shape (64,) NOT (20480,)!
    req_small = [([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [], False, False, tuple(range(10)))]
    T_sel = g.flat_shape(req_small)
    assert T_sel == 64
    tensors, nread = g._stage_flat(req_small, T_sel)
    assert nread == 10
    assert tensors[-1].shape == (64,), f"Expected reads capped at T=64, got {tensors[-1].shape}"

    # 2. Edge case: repeated read spots > tokens (80 reads on 10 tokens) promotes T to 256 so reads never overflows!
    req_many_spots = [([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [], False, False, tuple([0] * 80))]
    T_promoted = g.flat_shape(req_many_spots)
    assert T_promoted == 256
    tensors2, nread2 = g._stage_flat(req_many_spots, T_promoted)
    assert nread2 == 80
    assert tensors2[-1].shape == (256,)

    # 3. Tree staging: forward_tree caps r_bucket to min(r_max, T_bucket) = 256 on small prefix-tree steps!
    out = g.run_tree([([10, 11, 12, 13, 14, 15], [[20, 21], [22, 23]])])
    assert out is not None and out.shape[0] == 2
    assert bb._last_tree_bucket is not None
    assert bb._last_tree_bucket[0] == 64 and bb._last_tree_bucket[3] == 64


def test_capture_tree_inference_mode_and_worker_thread_dynamo_limit(monkeypatch):
    """capture_tree runs under inference_mode and run_tree/run_flat apply Dynamo limits on worker threads.

    Prevents TP>1 rank-0 vs rank-1 Dynamo guard mismatch (GLOBAL_STATE changed: grad_mode) and
    worker-thread recompile_limit=8 eager fallback that deadlocks tpu_dist collectives.
    """
    import threading
    import torch._dynamo as dynamo
    from flide_torchtpu.backbones import qwen35_graphs as qg_mod

    monkeypatch.setenv("FLIDE_TPU_PREFIX_TREE", "1")
    bb = build_mini_backbone(seed=149)
    monkeypatch.setattr(qg_mod, "is_tpu_device", lambda _d: True)
    monkeypatch.setattr(qg_mod, "synchronize", lambda _d: None)
    monkeypatch.setattr(torch, "compile", lambda fn, **_kw: fn)

    g = TpuRequestGraphs(bb, flat_ladder=(64, 256))
    assert g._dynamo_cache_limit == 128

    # 1. capture_tree must invoke _tree_compiled_fn inside torch.inference_mode() even when caller has grad enabled.
    seen_modes: list[tuple[bool, bool]] = []

    def _probe_step(*args):
        seen_modes.append((torch.is_inference_mode_enabled(), torch.is_grad_enabled()))
        return g._forward_tree_step(*args)

    monkeypatch.setattr(g, "_tree_compiled_fn", _probe_step)
    with torch.enable_grad():
        assert torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
        g.capture_tree(rungs=[64])
    assert ("tree", 64) in g.graphs
    assert seen_modes == [(True, False)], f"Expected (inference_mode=True, grad=False), got {seen_modes}"

    # 2. Calling run_flat -> run_tree from a fresh Batcher-like worker thread raises per-thread Dynamo limits.
    worker_limits: dict[str, int] = {}
    worker_err: list[BaseException] = []

    def _worker():
        try:
            out = g.run_flat([([10, 11, 12, 13], [[20, 21], [22, 23]])])
            assert out is not None and out.shape[0] == 2
            worker_limits["cache_size_limit"] = int(dynamo.config.cache_size_limit)
            if hasattr(dynamo.config, "recompile_limit"):
                worker_limits["recompile_limit"] = int(dynamo.config.recompile_limit)
        except BaseException as exc:
            worker_err.append(exc)

    t = threading.Thread(target=_worker)
    t.start()
    t.join()
    assert not worker_err, worker_err
    assert seen_modes == [(True, False), (True, False)]
    assert worker_limits["cache_size_limit"] >= 128
    if "recompile_limit" in worker_limits:
        assert worker_limits["recompile_limit"] >= 128
