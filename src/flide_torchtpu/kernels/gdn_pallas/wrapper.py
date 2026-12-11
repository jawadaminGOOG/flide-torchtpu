# SPDX-License-Identifier: Apache-2.0
"""Mosaic Pallas TPU wrapper and TorchTPU custom-op registration for `gdn_pallas`."""
from __future__ import annotations

from typing import Callable

from ..registry import register_tpu_kernel
from .compute_conv1d import causal_conv1d_tile
from .compute_gdn import chunked_gdn_tile
from .config import DEFAULT_CHUNK_SIZE, GDNConfig
from .memory_ref import (
    build_scratch_shapes,
    pack_conv_pool_for_groups,
    pack_conv_weight_for_groups,
    pack_gates_for_groups,
    pack_head_vec_for_groups,
    pack_out_for_groups,
    pack_qkv_for_groups,
    pack_rec_pool_for_groups,
    unpack_conv_pool_from_groups,
    unpack_out_from_groups,
    unpack_rec_pool_from_groups,
)
from .metadata import (
    META_ROW_CKPT_SLOT,
    META_ROW_IS_FIRST,
    META_ROW_R_BASE,
    META_ROW_R_SIZE,
    META_ROW_READ_SLOT,
    META_ROW_WRITE_SLOT,
    build_tree_gdn_metadata,
)
from .vmem_ldst import (
    dma_load_tile_inputs,
    extract_group_activations,
    load_tile_states,
    store_tile_output,
    store_tile_states,
)


def fused_tree_conv1d_gdn_pallas(
    qkv,                  # [T, conv_dim]
    b,                    # [T, n_v]
    a,                    # [T, n_v]
    conv_weight,          # [conv_dim, 1, K]
    a_log,                # [n_v]
    dt_bias,              # [n_v]
    conv_pool,            # [pool_size, K - 1, conv_dim] fp32
    rec_pool,             # [pool_size, n_v, d_k, d_v] fp32 or bf16
    seg_cu,               # [S_MAX + 1] int32
    seg_lens,             # [S_MAX] int32
    n_segs,               # scalar or [1] int32
    read_state_indices,   # [S_MAX] int32
    write_state_indices,  # [S_MAX] int32
    skip_writeback,       # [S_MAX] bool
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int = 4,
    snapshot_every: int = 0,
    snapshot_slots=None,
    mark_dtype: str = "fp32",
    out_init=None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    head_group: int | None = None,
    interpret: bool = False,
):
    """Self-contained Mosaic Pallas TPU fused Conv1D + WY chunk-64 tree-level GDN kernel.

    Features:
      - Automatic head-group VMEM partitioning (`GDNConfig`, `< 16 MiB` even on 48-head 27B models).
      - Separate read-only parent `read_state_indices` and `write_state_indices` with `skip_writeback`.
      - 128-aligned periodic mid-segment checkpoint writes (`snapshot_every`, `snapshot_slots`).
      - Zero-tile fast path (`n_active == 0` or `num_tiles == 0`) skipping DMA & kernel launch.
      - Strict HBM-boundary `mark_dtype` (`bf16 <-> fp32`) conversion with `fp32` recurrence math.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    cfg = GDNConfig(
        num_kq_heads=n_kq,
        num_v_heads=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        chunk_size=chunk_size,
        head_group=head_group,
        snapshot_every=snapshot_every,
        mark_dtype=mark_dtype,
    )
    if cfg.mark_dtype == "fp32" and rec_pool.dtype != jnp.float32:
        raise ValueError(f"mark_dtype='fp32' requires float32 rec_pool, got {rec_pool.dtype}")

    T = int(qkv.shape[0])
    out_dtype = qkv.dtype
    out_base = (
        jnp.zeros((T, n_v, d_v), dtype=out_dtype)
        if out_init is None
        else out_init.astype(out_dtype)
    )

    n_active = n_segs[0] if getattr(n_segs, "ndim", 0) > 0 else jnp.int32(n_segs)
    pool_size = min(int(conv_pool.shape[0]), int(rec_pool.shape[0]))
    meta = build_tree_gdn_metadata(
        seg_cu,
        seg_lens,
        n_segs,
        read_state_indices,
        write_state_indices,
        skip_writeback,
        num_tokens=T,
        pool_size=pool_size,
        chunk_size=cfg.chunk_size,
        snapshot_every=cfg.snapshot_every,
        snapshot_slots=snapshot_slots if cfg.snapshot_every > 0 else None,
    )
    num_tiles_1d, meta_table = meta.pack_smem_table()
    has_work = (n_active > 0) & (num_tiles_1d[0] > 0)

    def _run_pallas(operands):
        cp_in, rp_in, o_in = operands
        qkv_hg = pack_qkv_for_groups(qkv, cfg)
        b_hg = pack_gates_for_groups(b, cfg)
        a_hg = pack_gates_for_groups(a, cfg)
        conv_w_hg = pack_conv_weight_for_groups(conv_weight, cfg)
        a_log_hg = pack_head_vec_for_groups(a_log, cfg)
        dt_bias_hg = pack_head_vec_for_groups(dt_bias, cfg)
        conv_pool_hg = pack_conv_pool_for_groups(cp_in, cfg)
        rec_pool_hg = pack_rec_pool_for_groups(rp_in, cfg)
        out_hg = pack_out_for_groups(o_in, T, cfg, out_dtype)

        def _kernel(
            # Prefetched SMEM refs (num_scalar_prefetch=2)
            num_tiles_ref,
            meta_table_ref,
            # HBM inputs (non-aliased)
            qkv_hbm,
            b_hbm,
            a_hbm,
            # VMEM per-head-group weight refs
            conv_w_vmem,
            a_log_vmem,
            dt_bias_vmem,
            # HBM in/out aliased inputs
            out_in_hbm,
            conv_pool_in_hbm,
            rec_pool_in_hbm,
            # HBM outputs (aliased with *_in_hbm)
            out_out_hbm,
            conv_pool_out_hbm,
            rec_pool_out_hbm,
            # VMEM scratches + DMA semaphore
            qkv_vmem,
            b_vmem,
            a_vmem,
            conv_carry_vmem,
            conv_io_vmem,
            rec_carry_vmem,
            rec_io_vmem,
            out_vmem,
            dma_sem,
        ):
            hg_i = pl.program_id(0)
            n_tiles = num_tiles_ref[0]
            conv_w_val = conv_w_vmem[...]
            a_log_val = a_log_vmem[...]
            dt_bias_val = dt_bias_vmem[...]

            def _tile_step(p_id, _):
                r_base = meta_table_ref[META_ROW_R_BASE, p_id]
                r_size = meta_table_ref[META_ROW_R_SIZE, p_id]
                is_first = meta_table_ref[META_ROW_IS_FIRST, p_id]
                read_slot = meta_table_ref[META_ROW_READ_SLOT, p_id]
                write_slot = meta_table_ref[META_ROW_WRITE_SLOT, p_id]
                ckpt_slot = meta_table_ref[META_ROW_CKPT_SLOT, p_id]

                dma_load_tile_inputs(
                    qkv_hbm,
                    b_hbm,
                    a_hbm,
                    out_in_hbm,
                    qkv_vmem,
                    b_vmem,
                    a_vmem,
                    out_vmem,
                    hg=hg_i,
                    r_base=r_base,
                    chunk_size=cfg.chunk_size,
                    dma_sem=dma_sem,
                )
                prev_conv, prev_rec = load_tile_states(
                    conv_pool_in_hbm,
                    rec_pool_in_hbm,
                    conv_carry_vmem,
                    conv_io_vmem,
                    rec_carry_vmem,
                    rec_io_vmem,
                    hg=hg_i,
                    is_first=is_first,
                    read_slot=read_slot,
                    cfg=cfg,
                    dma_sem=dma_sem,
                )

                qkv_silu, new_conv = causal_conv1d_tile(
                    qkv_vmem[...],
                    prev_conv,
                    conv_w_val,
                    r_size,
                    cfg,
                )
                q_t, k_t, v_t, b_2d, a_2d = extract_group_activations(
                    qkv_silu,
                    qkv_vmem,
                    b_vmem,
                    a_vmem,
                    cfg,
                )
                o_chunk, new_rec = chunked_gdn_tile(
                    q_t,
                    k_t,
                    v_t,
                    b_2d,
                    a_2d,
                    a_log_val,
                    dt_bias_val,
                    prev_rec,
                    r_size,
                    cfg,
                )

                store_tile_output(
                    out_vmem,
                    out_out_hbm,
                    o_chunk,
                    hg=hg_i,
                    r_base=r_base,
                    r_size=r_size,
                    chunk_size=cfg.chunk_size,
                    dma_sem=dma_sem,
                )
                store_tile_states(
                    new_conv,
                    new_rec,
                    conv_carry_vmem,
                    conv_io_vmem,
                    rec_carry_vmem,
                    rec_io_vmem,
                    conv_pool_out_hbm,
                    rec_pool_out_hbm,
                    hg=hg_i,
                    write_slot=write_slot,
                    ckpt_slot=ckpt_slot,
                    cfg=cfg,
                    mark_dtype=cfg.mark_dtype,
                    dma_sem=dma_sem,
                )
                return None

            lax.fori_loop(0, n_tiles, _tile_step, None)

        def _conv_w_map(hg_i, _nt, _mt):
            return (hg_i, 0, 0, 0)

        def _vec_map(hg_i, _nt, _mt):
            return (hg_i, 0, 0)

        hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
        scratch_shapes = build_scratch_shapes(cfg, rec_pool_hg.dtype, out_hg.dtype)

        # Input positional indices to pallas_call (including 2 scalar prefetches):
        # 0: num_tiles_1d, 1: meta_table,
        # 2: qkv_hg, 3: b_hg, 4: a_hg,
        # 5: conv_w_hg, 6: a_log_hg, 7: dt_bias_hg,
        # 8: out_hg (aliased -> out 0),
        # 9: conv_pool_hg (aliased -> out 1),
        # 10: rec_pool_hg (aliased -> out 2).
        out_hg_res, conv_hg_res, rec_hg_res = pl.pallas_call(
            _kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                grid=(cfg.num_head_groups,),
                in_specs=[
                    hbm_spec,
                    hbm_spec,
                    hbm_spec,
                    pl.BlockSpec((None, cfg.kernel_size, 1, cfg.group_conv_dim), _conv_w_map),
                    pl.BlockSpec((None, 1, cfg.head_group_pad), _vec_map),
                    pl.BlockSpec((None, 1, cfg.head_group_pad), _vec_map),
                    hbm_spec,
                    hbm_spec,
                    hbm_spec,
                ],
                out_specs=[hbm_spec, hbm_spec, hbm_spec],
                scratch_shapes=scratch_shapes,
            ),
            out_shape=(
                jax.ShapeDtypeStruct(out_hg.shape, out_hg.dtype),
                jax.ShapeDtypeStruct(conv_pool_hg.shape, conv_pool_hg.dtype),
                jax.ShapeDtypeStruct(rec_pool_hg.shape, rec_pool_hg.dtype),
            ),
            input_output_aliases={8: 0, 9: 1, 10: 2},
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",),
                vmem_limit_bytes=cfg.compiler_vmem_limit_bytes,
            ),
            interpret=interpret,
            name=cfg.kernel_name(),
        )(
            num_tiles_1d,
            meta_table,
            qkv_hg,
            b_hg,
            a_hg,
            conv_w_hg,
            a_log_hg,
            dt_bias_hg,
            out_hg,
            conv_pool_hg,
            rec_pool_hg,
        )

        out_final = unpack_out_from_groups(out_hg_res, T, cfg)
        cp_final = unpack_conv_pool_from_groups(conv_hg_res, cfg, cp_in.dtype)
        rp_final = unpack_rec_pool_from_groups(rec_hg_res, cfg)
        return out_final, cp_final, rp_final

    def _noop(operands):
        cp_in, rp_in, o_in = operands
        return o_in, cp_in, rp_in

    return lax.cond(has_work, _run_pallas, _noop, (conv_pool, rec_pool, out_base))


def get_tpu_gdn_pallas_op(
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int = 4,
    *,
    snapshot_every: int = 0,
    mark_dtype: str = "fp32",
    donate_pools: bool = False,
    head_group: int | None = None,
) -> Callable:
    """Register and cache the native `gdn_pallas` TorchTPU `pallas.jax_op` via `registry.py`."""
    import jax
    import torch

    cfg = GDNConfig(
        num_kq_heads=n_kq,
        num_v_heads=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        snapshot_every=snapshot_every,
        mark_dtype=mark_dtype,
        head_group=head_group,
    )

    def _jax_tree_pallas(
        qkv, b, a, conv_weight, a_log, dt_bias,
        conv_pool, rec_pool, seg_cu, seg_lens, n_segs,
        read_state_indices, write_state_indices, skip_writeback,
        snapshot_slots, out_init,
    ):
        return fused_tree_conv1d_gdn_pallas(
            qkv, b, a, conv_weight, a_log, dt_bias,
            conv_pool, rec_pool, seg_cu, seg_lens, n_segs,
            read_state_indices, write_state_indices, skip_writeback,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            snapshot_every=cfg.snapshot_every,
            snapshot_slots=snapshot_slots if cfg.snapshot_every > 0 else None,
            mark_dtype=cfg.mark_dtype,
            out_init=out_init,
            head_group=cfg.head_group,
            interpret=False,
        )

    _jax_tree_pallas.__annotations__ = {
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

    def _fake(qkv, b, a, conv_weight, a_log, dt_bias, conv_pool, rec_pool, *rest):
        del b, a, conv_weight, a_log, dt_bias, rest
        return (
            torch.empty(qkv.shape[0], n_v, d_v, dtype=qkv.dtype, device=qkv.device),
            torch.empty_like(conv_pool),
            torch.empty_like(rec_pool),
        )

    op_name = (
        f"pallas::flide_gdn_tree_pallas_{n_kq}_{n_v}_{d_k}_{d_v}_{kernel_size}"
        f"_hg{cfg.head_group}_{cfg.snapshot_every}_{cfg.mark_dtype}"
    )
    geometry = (n_kq, n_v, d_k, d_v, kernel_size, cfg.head_group, cfg.snapshot_every)
    return register_tpu_kernel(
        "gdn_tree_pallas",
        geometry,
        op_name=op_name,
        fn=_jax_tree_pallas,
        fake_fn=_fake,
        mark_dtype=cfg.mark_dtype,
        donate_pools=donate_pools,
        donate_argnums=(6, 7),
        backend="pallas",
    )


__all__ = [
    "fused_tree_conv1d_gdn_pallas",
    "get_tpu_gdn_pallas_op",
]
