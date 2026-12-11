# SPDX-License-Identifier: Apache-2.0
"""VMEM staging and HBM<->VMEM async DMA helpers for `gdn_pallas`.

Strictly confines `mark_dtype` (`bf16 <-> fp32`) conversions to the HBM boundary
while keeping all Conv1D and GDN carry/recurrence state in `fp32` inside VMEM.
"""
from __future__ import annotations

from .config import GDNConfig


def dma_load_tile_inputs(
    qkv_hbm,
    b_hbm,
    a_hbm,
    out_hbm,
    qkv_vmem,
    b_vmem,
    a_vmem,
    out_vmem,
    *,
    hg,
    r_base,
    chunk_size: int,
    dma_sem,
) -> None:
    """Async-DMA one chunk tile of `(qkv, b, a, out_prev)` from HBM into VMEM."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    c_qkv = pltpu.make_async_copy(qkv_hbm.at[hg, pl.ds(r_base, chunk_size)], qkv_vmem, dma_sem)
    c_b = pltpu.make_async_copy(b_hbm.at[hg, pl.ds(r_base, chunk_size)], b_vmem, dma_sem)
    c_a = pltpu.make_async_copy(a_hbm.at[hg, pl.ds(r_base, chunk_size)], a_vmem, dma_sem)
    c_out = pltpu.make_async_copy(out_hbm.at[hg, pl.ds(r_base, chunk_size)], out_vmem, dma_sem)
    c_qkv.start()
    c_b.start()
    c_a.start()
    c_out.start()
    c_qkv.wait()
    c_b.wait()
    c_a.wait()
    c_out.wait()


def _dma_conv_slot_load(conv_pool_hbm, conv_io_vmem, slot, hg, cfg: GDNConfig, dma_sem) -> None:
    """DMA one head-group's `(K-1, 1, group_conv_dim)` conv state from HBM to VMEM."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if cfg.zero_copy_conv_pool:
        pk = cfg.prev_kernel_size
        gq = cfg.group_q_dim
        gv = cfg.group_v_dim
        kd = cfg.key_dim
        q_off = hg * gq
        k_off = kd + hg * gq
        v_off = 2 * kd + hg * gv
        cq = pltpu.make_async_copy(
            conv_pool_hbm.at[slot, pl.ds(0, pk), pl.ds(0, 1), pl.ds(q_off, gq)],
            conv_io_vmem.at[pl.ds(0, pk), pl.ds(0, 1), pl.ds(0, gq)],
            dma_sem,
        )
        ck = pltpu.make_async_copy(
            conv_pool_hbm.at[slot, pl.ds(0, pk), pl.ds(0, 1), pl.ds(k_off, gq)],
            conv_io_vmem.at[pl.ds(0, pk), pl.ds(0, 1), pl.ds(gq, gq)],
            dma_sem,
        )
        cv = pltpu.make_async_copy(
            conv_pool_hbm.at[slot, pl.ds(0, pk), pl.ds(0, 1), pl.ds(v_off, gv)],
            conv_io_vmem.at[pl.ds(0, pk), pl.ds(0, 1), pl.ds(2 * gq, gv)],
            dma_sem,
        )
        cq.start()
        ck.start()
        cv.start()
        cq.wait()
        ck.wait()
        cv.wait()
    else:
        c_c = pltpu.make_async_copy(conv_pool_hbm.at[slot, hg], conv_io_vmem, dma_sem)
        c_c.start()
        c_c.wait()


def _dma_conv_slot_store(conv_io_vmem, conv_pool_hbm, slot, hg, cfg: GDNConfig, dma_sem) -> None:
    """DMA one head-group's `(K-1, 1, group_conv_dim)` conv state from VMEM to HBM."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if cfg.zero_copy_conv_pool:
        pk = cfg.prev_kernel_size
        gq = cfg.group_q_dim
        gv = cfg.group_v_dim
        kd = cfg.key_dim
        q_off = hg * gq
        k_off = kd + hg * gq
        v_off = 2 * kd + hg * gv
        cq = pltpu.make_async_copy(
            conv_io_vmem.at[pl.ds(0, pk), pl.ds(0, 1), pl.ds(0, gq)],
            conv_pool_hbm.at[slot, pl.ds(0, pk), pl.ds(0, 1), pl.ds(q_off, gq)],
            dma_sem,
        )
        ck = pltpu.make_async_copy(
            conv_io_vmem.at[pl.ds(0, pk), pl.ds(0, 1), pl.ds(gq, gq)],
            conv_pool_hbm.at[slot, pl.ds(0, pk), pl.ds(0, 1), pl.ds(k_off, gq)],
            dma_sem,
        )
        cv = pltpu.make_async_copy(
            conv_io_vmem.at[pl.ds(0, pk), pl.ds(0, 1), pl.ds(2 * gq, gv)],
            conv_pool_hbm.at[slot, pl.ds(0, pk), pl.ds(0, 1), pl.ds(v_off, gv)],
            dma_sem,
        )
        cq.start()
        ck.start()
        cv.start()
        cq.wait()
        ck.wait()
        cv.wait()
    else:
        c_c = pltpu.make_async_copy(conv_io_vmem, conv_pool_hbm.at[slot, hg], dma_sem)
        c_c.start()
        c_c.wait()


def load_tile_states(
    conv_pool_hbm,
    rec_pool_hbm,
    conv_carry_vmem,
    conv_io_vmem,
    rec_carry_vmem,
    rec_io_vmem,
    *,
    hg,
    is_first,
    read_slot,
    cfg: GDNConfig,
    dma_sem,
):
    """Select or DMA initial `(conv_state, rec_state)` in `fp32` for the current tile.

    - If `is_first == 1` and `read_slot > 0`: DMAs parent slot from HBM (read-only) and upcasts to `fp32`.
    - If `is_first == 1` and `read_slot == 0`: zero-initializes `fp32` carry.
    - If `is_first == 0`: reuses `fp32` inter-tile carry directly from VMEM.
    """
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    @pl.when(is_first > 0)
    def _init_segment_state():
        @pl.when(read_slot > 0)
        def _dma_parent():
            _dma_conv_slot_load(conv_pool_hbm, conv_io_vmem, read_slot, hg, cfg, dma_sem)
            c_r = pltpu.make_async_copy(rec_pool_hbm.at[read_slot, hg], rec_io_vmem, dma_sem)
            c_r.start()
            c_r.wait()
            conv_carry_vmem[...] = conv_io_vmem[...].astype(jnp.float32)
            rec_carry_vmem[...] = rec_io_vmem[...].astype(jnp.float32)

        @pl.when(read_slot == 0)
        def _zero_state():
            conv_carry_vmem[...] = jnp.zeros(conv_carry_vmem.shape, dtype=jnp.float32)
            rec_carry_vmem[...] = jnp.zeros(rec_carry_vmem.shape, dtype=jnp.float32)

    return conv_carry_vmem[...], rec_carry_vmem[...]


def store_tile_output(
    out_vmem,
    out_hbm,
    o_chunk_fp32,
    *,
    hg,
    r_base,
    r_size,
    chunk_size: int,
    dma_sem,
) -> None:
    """Mask-merge valid `[0..r_size)` rows in `fp32` before downcasting (Mosaic-legal for `bf16`) and DMA to HBM."""
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    # Keep `jnp.where` strictly in fp32 so Mosaic TPU never emits `arith.select` over `vector<...xbf16>`.
    tok_idx = lax.broadcasted_iota(jnp.int32, out_vmem.shape, 0)
    merged_f32 = jnp.where(tok_idx < r_size, o_chunk_fp32, out_vmem[...].astype(jnp.float32))
    out_vmem[...] = merged_f32.astype(out_vmem.dtype)
    c_out = pltpu.make_async_copy(out_vmem, out_hbm.at[hg, pl.ds(r_base, chunk_size)], dma_sem)
    c_out.start()
    c_out.wait()


def store_tile_states(
    conv_state_fp32,
    rec_state_fp32,
    conv_carry_vmem,
    conv_io_vmem,
    rec_carry_vmem,
    rec_io_vmem,
    conv_pool_hbm,
    rec_pool_hbm,
    *,
    hg,
    write_slot,
    ckpt_slot,
    cfg: GDNConfig,
    mark_dtype: str,
    dma_sem,
) -> None:
    """Update VMEM `fp32` carry and conditionally DMA HBM-converted state to checkpoint / final slot."""
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    conv_carry_vmem[...] = conv_state_fp32
    rec_carry_vmem[...] = rec_state_fp32

    mark_jnp = jnp.bfloat16 if mark_dtype == "bf16" else jnp.float32
    need_hbm = (ckpt_slot > 0) | (write_slot > 0)

    @pl.when(need_hbm)
    def _stage_and_write():
        conv_io_vmem[...] = conv_state_fp32.astype(conv_io_vmem.dtype)
        rec_io_vmem[...] = rec_state_fp32.astype(mark_jnp).astype(rec_io_vmem.dtype)

        @pl.when(ckpt_slot > 0)
        def _write_ckpt():
            _dma_conv_slot_store(conv_io_vmem, conv_pool_hbm, ckpt_slot, hg, cfg, dma_sem)
            c_r = pltpu.make_async_copy(rec_io_vmem, rec_pool_hbm.at[ckpt_slot, hg], dma_sem)
            c_r.start()
            c_r.wait()

        @pl.when(write_slot > 0)
        def _write_final():
            _dma_conv_slot_store(conv_io_vmem, conv_pool_hbm, write_slot, hg, cfg, dma_sem)
            c_r = pltpu.make_async_copy(rec_io_vmem, rec_pool_hbm.at[write_slot, hg], dma_sem)
            c_r.start()
            c_r.wait()


def load_strided_heads_from_vmem(
    vmem_ref,
    num_heads: int,
    head_dim_pad: int,
    *,
    lane_offset: int = 0,
    num_lanes: int = 128,
):
    """Split `[C, 1, group_conv_dim]` VMEM ref into `[num_heads, C, head_dim_pad]` via strided loads."""
    import jax.numpy as jnp

    lanes_per_col = vmem_ref.shape[-1] // num_lanes
    lanes_per_head = head_dim_pad // num_lanes
    flat_ref = vmem_ref.reshape(-1, num_lanes)
    head_list = []
    for h in range(num_heads):
        head_lanes = [
            flat_ref[lane_offset + h * lanes_per_head + lane :: lanes_per_col]
            for lane in range(lanes_per_head)
        ]
        head_list.append(head_lanes[0] if lanes_per_head == 1 else jnp.concatenate(head_lanes, axis=-1))
    return jnp.stack(head_list, axis=0)


def load_compact_2d_from_vmem(vmem_ref, num_lanes: int = 128):
    """Convert `[C, 1, cols]` float32 VMEM ref -> `[C, cols]` without illegal Mosaic shape casts."""
    import jax.numpy as jnp

    c_len = vmem_ref.shape[0]
    cols = vmem_ref.shape[-1]
    flat = vmem_ref.reshape(c_len, cols)
    if cols <= num_lanes:
        return flat[...]
    parts = [flat[:, s : min(s + num_lanes, cols)] for s in range(0, cols, num_lanes)]
    return jnp.concatenate(parts, axis=-1)


def extract_group_activations(
    qkv_silu_fp32,
    qkv_vmem,
    b_vmem,
    a_vmem,
    cfg: GDNConfig,
):
    """Stage SiLU'd Conv1D output through VMEM and extract head-major `(q, k, v, b, a)` tiles."""
    qkv_vmem[...] = qkv_silu_fp32.astype(qkv_vmem.dtype)
    kq_lanes = cfg.kq_per_group * (cfg.d_k_pad // cfg.num_lanes)
    q = load_strided_heads_from_vmem(
        qkv_vmem, cfg.kq_per_group, cfg.d_k_pad, lane_offset=0, num_lanes=cfg.num_lanes
    )
    k = load_strided_heads_from_vmem(
        qkv_vmem, cfg.kq_per_group, cfg.d_k_pad, lane_offset=kq_lanes, num_lanes=cfg.num_lanes
    )
    v = load_strided_heads_from_vmem(
        qkv_vmem, int(cfg.head_group), cfg.d_v_pad, lane_offset=2 * kq_lanes, num_lanes=cfg.num_lanes
    )
    b = load_compact_2d_from_vmem(b_vmem, num_lanes=cfg.num_lanes)  # [C, hg_pad]
    a = load_compact_2d_from_vmem(a_vmem, num_lanes=cfg.num_lanes)  # [C, hg_pad]
    return q, k, v, b, a


__all__ = [
    "dma_load_tile_inputs",
    "extract_group_activations",
    "load_compact_2d_from_vmem",
    "load_strided_heads_from_vmem",
    "load_tile_states",
    "store_tile_output",
    "store_tile_states",
]
