# SPDX-License-Identifier: Apache-2.0
"""Tile-level metadata builder for `flide_torchtpu.kernels.gdn_pallas`.

Maps tile index `p_id -> (seg_idx, r_base, r_size, is_first, is_last,
read_state_idx, write_state_idx, skip_writeback, ckpt_offset, ckpt_slot)`
with separate read-only parent slots, leaf `skip_writeback`, 128-aligned
periodic checkpoint slots, and a zero-tile fast path (`n_active == 0`).
"""
from __future__ import annotations

import dataclasses
from typing import Any

# Row indices into the packed SMEM metadata table `[META_ROWS, max_tiles]`.
META_ROW_SEG_IDX: int = 0
META_ROW_R_BASE: int = 1
META_ROW_R_SIZE: int = 2
META_ROW_IS_FIRST: int = 3
META_ROW_IS_LAST: int = 4
META_ROW_READ_SLOT: int = 5
META_ROW_WRITE_SLOT: int = 6
META_ROW_CKPT_SLOT: int = 7
META_ROW_CKPT_OFFSET: int = 8
META_ROWS: int = 9


@dataclasses.dataclass(frozen=True)
class TreeGDNMetadata:
    """Per-tile metadata for a tree-level GDN invocation."""

    num_tiles: Any         # [1] int32
    seg_idx: Any           # [max_tiles] int32
    r_base: Any            # [max_tiles] int32
    r_size: Any            # [max_tiles] int32
    is_first: Any          # [max_tiles] int32 (0 or 1)
    is_last: Any           # [max_tiles] int32 (0 or 1)
    read_state_idx: Any    # [max_tiles] int32 (0 = fresh zero or non-first tile)
    write_state_idx: Any   # [max_tiles] int32 (0 = skip_writeback or non-last tile)
    skip_writeback: Any    # [max_tiles] int32 (1 if segment skips writeback else 0)
    ckpt_offsets: Any      # [max_tiles] int32 (token offset within segment if ckpt else 0)
    ckpt_slots: Any        # [max_tiles] int32 (0 = no checkpoint on this tile)

    def pack_smem_table(self):
        """Pack metadata into `(num_tiles [1], table [META_ROWS, max_tiles])` int32 for SMEM prefetch."""
        import jax.numpy as jnp

        table = jnp.stack(
            [
                self.seg_idx,
                self.r_base,
                self.r_size,
                self.is_first,
                self.is_last,
                self.read_state_idx,
                self.write_state_idx,
                self.ckpt_slots,
                self.ckpt_offsets,
            ],
            axis=0,
        ).astype(jnp.int32)
        return self.num_tiles.astype(jnp.int32).reshape(1), table


def build_tree_gdn_metadata(
    seg_cu,
    seg_lens,
    n_segs,
    read_state_indices,
    write_state_indices,
    skip_writeback,
    *,
    num_tokens: int,
    pool_size: int,
    chunk_size: int = 64,
    snapshot_every: int = 0,
    snapshot_slots=None,
) -> TreeGDNMetadata:
    """Build static-shape JAX `TreeGDNMetadata` mapping tile `p_id` to sanitized segment/DMA fields."""
    import jax.numpy as jnp

    s_max = int(seg_lens.shape[0])
    max_tiles = max(1, (int(num_tokens) + chunk_size - 1) // chunk_size + s_max)
    max_tok = int(num_tokens)
    p_size = int(pool_size)

    n_active = n_segs[0] if getattr(n_segs, "ndim", 0) > 0 else jnp.int32(n_segs)
    n_active = jnp.maximum(n_active.astype(jnp.int32), jnp.int32(0))

    all_segs = jnp.arange(s_max, dtype=jnp.int32)
    all_tiles = jnp.arange(max_tiles, dtype=jnp.int32)

    active_lens = jnp.where(all_segs < n_active, jnp.maximum(seg_lens.astype(jnp.int32), 0), 0)
    seg_num_tiles = (active_lens + chunk_size - 1) // chunk_size
    total_tiles = jnp.sum(seg_num_tiles).astype(jnp.int32)

    seg_start_p_id = jnp.concatenate(
        [jnp.zeros((1,), dtype=jnp.int32), jnp.cumsum(seg_num_tiles, dtype=jnp.int32)[:-1]],
        axis=0,
    )
    p_id_to_seg_idx = jnp.repeat(all_segs, seg_num_tiles, total_repeat_length=max_tiles).astype(jnp.int32)
    p_id_to_local_tile = (all_tiles - seg_start_p_id[p_id_to_seg_idx]).astype(jnp.int32)

    seg_starts = seg_cu[:s_max].astype(jnp.int32)
    raw_r_base = seg_starts[p_id_to_seg_idx] + p_id_to_local_tile * chunk_size
    seg_end = jnp.minimum(seg_starts[p_id_to_seg_idx] + active_lens[p_id_to_seg_idx], max_tok)
    base_in_bounds = (raw_r_base >= 0) & (raw_r_base < max_tok)
    raw_r_size = jnp.where(
        base_in_bounds,
        jnp.maximum(jnp.minimum(seg_end - raw_r_base, chunk_size), 0),
        0,
    )

    valid_tile = (all_tiles < total_tiles) & base_in_bounds & (raw_r_size > 0)
    r_base = jnp.where(valid_tile, jnp.clip(raw_r_base, 0, max(max_tok - 1, 0)), 0).astype(jnp.int32)
    r_size = jnp.where(valid_tile, raw_r_size, 0).astype(jnp.int32)

    is_first_b = valid_tile & (p_id_to_local_tile == 0)
    is_last_b = valid_tile & (p_id_to_local_tile == (seg_num_tiles[p_id_to_seg_idx] - 1))

    read_arr = read_state_indices.astype(jnp.int32)
    write_arr = write_state_indices.astype(jnp.int32)
    skip_arr = skip_writeback.astype(jnp.bool_)

    raw_read = read_arr[p_id_to_seg_idx]
    read_slot = jnp.where(
        is_first_b & (raw_read > 0) & (raw_read < p_size),
        raw_read,
        0,
    ).astype(jnp.int32)
    tile_skip = skip_arr[p_id_to_seg_idx]
    raw_write = write_arr[p_id_to_seg_idx]
    write_slot = jnp.where(
        is_last_b & (~tile_skip) & (r_size > 0) & (raw_write > 0) & (raw_write < p_size),
        raw_write,
        0,
    ).astype(jnp.int32)

    has_snaps = (
        snapshot_every > 0
        and snapshot_slots is not None
        and int(snapshot_slots.shape[1]) > 0
    )
    if has_snaps:
        max_snaps = int(snapshot_slots.shape[1])
        tile_end_off = (p_id_to_local_tile * chunk_size + r_size).astype(jnp.int32)
        is_ckpt_boundary = valid_tile & (r_size == chunk_size) & ((tile_end_off % snapshot_every) == 0)
        snap_k = (tile_end_off // snapshot_every) - 1
        safe_snap_k = jnp.clip(snap_k, 0, max_snaps - 1)
        cand_slot = snapshot_slots.astype(jnp.int32)[p_id_to_seg_idx, safe_snap_k]
        valid_ckpt = (
            is_ckpt_boundary
            & (snap_k >= 0)
            & (snap_k < max_snaps)
            & (cand_slot > 0)
            & (cand_slot < p_size)
        )
        ckpt_slots = jnp.where(valid_ckpt, cand_slot, 0).astype(jnp.int32)
        ckpt_offsets = jnp.where(valid_ckpt, tile_end_off, 0).astype(jnp.int32)
    else:
        ckpt_slots = jnp.zeros((max_tiles,), dtype=jnp.int32)
        ckpt_offsets = jnp.zeros((max_tiles,), dtype=jnp.int32)

    return TreeGDNMetadata(
        num_tiles=total_tiles.reshape(1),
        seg_idx=jnp.where(valid_tile, p_id_to_seg_idx, 0).astype(jnp.int32),
        r_base=r_base,
        r_size=r_size,
        is_first=is_first_b.astype(jnp.int32),
        is_last=is_last_b.astype(jnp.int32),
        read_state_idx=read_slot,
        write_state_idx=write_slot,
        skip_writeback=jnp.where(valid_tile, tile_skip.astype(jnp.int32), 1).astype(jnp.int32),
        ckpt_offsets=ckpt_offsets,
        ckpt_slots=ckpt_slots,
    )


__all__ = [
    "META_ROWS",
    "META_ROW_CKPT_OFFSET",
    "META_ROW_CKPT_SLOT",
    "META_ROW_IS_FIRST",
    "META_ROW_IS_LAST",
    "META_ROW_READ_SLOT",
    "META_ROW_R_BASE",
    "META_ROW_R_SIZE",
    "META_ROW_SEG_IDX",
    "META_ROW_WRITE_SLOT",
    "TreeGDNMetadata",
    "build_tree_gdn_metadata",
]
