# SPDX-License-Identifier: Apache-2.0
"""Configuration and VMEM budget calculator for `flide_torchtpu.kernels.gdn_pallas`.

Partitions `num_v_heads` into VMEM-safe head groups so even 48-head 27B models
(`kev-27b`) stay comfortably under 16 MiB of VMEM per tile at 20k+ tokens.
"""
from __future__ import annotations

import dataclasses

DEFAULT_CHUNK_SIZE: int = 64
DEFAULT_TPU_LANES: int = 128
DEFAULT_VMEM_BUDGET_BYTES: int = 16 * 1024 * 1024  # 16 MiB conservative VMEM target
MAX_HEAD_GROUP_LARGE_MODEL: int = 16


def ceil_align(val: int, align: int) -> int:
    return ((int(val) + int(align) - 1) // int(align)) * int(align)


def vmem_bytes_for_head_group(
    *,
    num_kq_heads: int,
    num_v_heads: int,
    d_k: int,
    d_v: int,
    head_group: int,
    kernel_size: int = 4,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    mark_dtype: str = "fp32",
    num_lanes: int = DEFAULT_TPU_LANES,
) -> int:
    """Estimate peak VMEM bytes (scratch refs + working intermediates) for one head group."""
    if head_group <= 0 or num_v_heads % head_group != 0:
        raise ValueError(f"head_group ({head_group}) must divide num_v_heads ({num_v_heads})")
    v_per_kq = num_v_heads // num_kq_heads
    if head_group % v_per_kq != 0:
        raise ValueError(
            f"head_group ({head_group}) must be a multiple of v_per_kq ({v_per_kq})"
        )
    kq_group = head_group // v_per_kq
    dk_pad = ceil_align(d_k, num_lanes)
    dv_pad = ceil_align(d_v, num_lanes)
    hg_pad = ceil_align(head_group, num_lanes)
    group_conv_dim = 2 * kq_group * dk_pad + head_group * dv_pad
    prev_k = max(kernel_size - 1, 1)
    mark_elem = 2 if str(mark_dtype).lower() == "bf16" else 4

    # Explicit VMEM scratch refs:
    qkv_bytes = chunk_size * group_conv_dim * 4
    gate_io_bytes = 2 * chunk_size * hg_pad * 4  # b_vmem + a_vmem
    conv_state_bytes = 2 * prev_k * group_conv_dim * 4  # carry + staging
    rec_carry_bytes = head_group * dk_pad * dv_pad * 4  # fp32 carry
    rec_io_bytes = head_group * dk_pad * dv_pad * mark_elem  # HBM DMA staging
    out_bytes = chunk_size * head_group * dv_pad * 4  # fp32 / act staging
    weight_bytes = kernel_size * group_conv_dim * 4 + 2 * hg_pad * 4

    # Working VREG/VMEM intermediates during WY chunk-64 solve:
    # A, A_inv, qk_attn (3x [hg, C, C]), plus q/k/v & v_diff/u_ws tiles
    wy_mat_bytes = 3 * head_group * chunk_size * chunk_size * 4
    act_work_bytes = (
        (2 * kq_group * dk_pad + head_group * dv_pad) * chunk_size * 4
        + 2 * head_group * chunk_size * dv_pad * 4
    )
    return int(
        qkv_bytes
        + gate_io_bytes
        + conv_state_bytes
        + rec_carry_bytes
        + rec_io_bytes
        + out_bytes
        + weight_bytes
        + wy_mat_bytes
        + act_work_bytes
    )


def select_head_group_size(
    num_kq_heads: int,
    num_v_heads: int,
    d_k: int,
    d_v: int,
    *,
    kernel_size: int = 4,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    mark_dtype: str = "fp32",
    vmem_budget_bytes: int = DEFAULT_VMEM_BUDGET_BYTES,
    requested_head_group: int | None = None,
    num_lanes: int = DEFAULT_TPU_LANES,
) -> int:
    """Choose the largest VMEM-safe head group dividing `num_v_heads` and divisible by `v_per_kq`.

    For large models (`num_v_heads >= 32`, e.g., 4B/9B 32-head or 27B 48-head),
    caps `head_group <= 16` so VMEM stays comfortably below `vmem_budget_bytes` (16 MiB).
    """
    if num_kq_heads <= 0 or num_v_heads <= 0 or num_v_heads % num_kq_heads != 0:
        raise ValueError(
            f"Invalid GDN head counts: num_kq_heads={num_kq_heads}, num_v_heads={num_v_heads}"
        )
    v_per_kq = num_v_heads // num_kq_heads

    if requested_head_group is not None:
        hg = int(requested_head_group)
        if hg <= 0 or num_v_heads % hg != 0 or hg % v_per_kq != 0:
            raise ValueError(
                f"requested_head_group={hg} must divide num_v_heads={num_v_heads} "
                f"and be a multiple of v_per_kq={v_per_kq}"
            )
        return hg

    max_hg = min(MAX_HEAD_GROUP_LARGE_MODEL, num_v_heads) if num_v_heads > MAX_HEAD_GROUP_LARGE_MODEL else num_v_heads
    candidates = [
        hg
        for hg in range(min(max_hg, num_v_heads), v_per_kq - 1, -1)
        if num_v_heads % hg == 0 and hg % v_per_kq == 0
    ]
    for hg in candidates:
        est = vmem_bytes_for_head_group(
            num_kq_heads=num_kq_heads,
            num_v_heads=num_v_heads,
            d_k=d_k,
            d_v=d_v,
            head_group=hg,
            kernel_size=kernel_size,
            chunk_size=chunk_size,
            mark_dtype=mark_dtype,
            num_lanes=num_lanes,
        )
        if est <= vmem_budget_bytes:
            return hg
    return v_per_kq


@dataclasses.dataclass(frozen=True)
class GDNConfig:
    """Static geometry and tiling configuration for one `gdn_pallas` kernel specialization."""

    num_kq_heads: int
    num_v_heads: int
    d_k: int
    d_v: int
    kernel_size: int = 4
    chunk_size: int = DEFAULT_CHUNK_SIZE
    head_group: int | None = None
    snapshot_every: int = 0
    mark_dtype: str = "fp32"
    num_lanes: int = DEFAULT_TPU_LANES
    vmem_budget_bytes: int = DEFAULT_VMEM_BUDGET_BYTES

    def __post_init__(self) -> None:
        if self.num_kq_heads <= 0 or self.num_v_heads <= 0:
            raise ValueError("Head counts must be positive")
        if self.num_v_heads % self.num_kq_heads != 0:
            raise ValueError("num_v_heads must be divisible by num_kq_heads")
        if self.chunk_size <= 0 or self.chunk_size % 16 != 0:
            raise ValueError(f"chunk_size must be a positive multiple of 16, got {self.chunk_size}")
        if self.kernel_size < 2:
            raise ValueError(f"kernel_size must be >= 2, got {self.kernel_size}")
        if self.snapshot_every < 0 or (self.snapshot_every > 0 and self.snapshot_every % 128 != 0):
            raise ValueError(
                f"snapshot_every must be 0 or a positive multiple of 128, got {self.snapshot_every}"
            )
        md = str(self.mark_dtype).strip().lower()
        if md not in ("fp32", "bf16"):
            raise ValueError(f"mark_dtype must be 'fp32' or 'bf16', got {self.mark_dtype!r}")
        object.__setattr__(self, "mark_dtype", md)
        eff_hg = select_head_group_size(
            self.num_kq_heads,
            self.num_v_heads,
            self.d_k,
            self.d_v,
            kernel_size=self.kernel_size,
            chunk_size=self.chunk_size,
            mark_dtype=md,
            vmem_budget_bytes=self.vmem_budget_bytes,
            requested_head_group=self.head_group,
            num_lanes=self.num_lanes,
        )
        object.__setattr__(self, "head_group", eff_hg)

    @property
    def v_per_kq(self) -> int:
        return self.num_v_heads // self.num_kq_heads

    @property
    def num_head_groups(self) -> int:
        assert self.head_group is not None
        return self.num_v_heads // self.head_group

    @property
    def kq_per_group(self) -> int:
        assert self.head_group is not None
        return self.head_group // self.v_per_kq

    @property
    def prev_kernel_size(self) -> int:
        return self.kernel_size - 1

    @property
    def d_k_pad(self) -> int:
        return ceil_align(self.d_k, self.num_lanes)

    @property
    def d_v_pad(self) -> int:
        return ceil_align(self.d_v, self.num_lanes)

    @property
    def head_group_pad(self) -> int:
        assert self.head_group is not None
        return ceil_align(self.head_group, self.num_lanes)

    @property
    def key_dim(self) -> int:
        return self.num_kq_heads * self.d_k

    @property
    def value_dim(self) -> int:
        return self.num_v_heads * self.d_v

    @property
    def conv_dim(self) -> int:
        return 2 * self.key_dim + self.value_dim

    @property
    def group_q_dim(self) -> int:
        return self.kq_per_group * self.d_k_pad

    @property
    def group_v_dim(self) -> int:
        assert self.head_group is not None
        return self.head_group * self.d_v_pad

    @property
    def group_conv_dim(self) -> int:
        return 2 * self.group_q_dim + self.group_v_dim

    @property
    def triangular_block_size(self) -> int:
        """Sub-block size dividing `chunk_size` for exact blocked forward substitution."""
        assert self.head_group is not None
        for b in (16, 8, 4):
            if self.chunk_size % b == 0 and (self.head_group <= 8 or b <= 8):
                return b
        return 4

    @property
    def estimated_vmem_bytes(self) -> int:
        assert self.head_group is not None
        return vmem_bytes_for_head_group(
            num_kq_heads=self.num_kq_heads,
            num_v_heads=self.num_v_heads,
            d_k=self.d_k,
            d_v=self.d_v,
            head_group=self.head_group,
            kernel_size=self.kernel_size,
            chunk_size=self.chunk_size,
            mark_dtype=self.mark_dtype,
            num_lanes=self.num_lanes,
        )

    @property
    def compiler_vmem_limit_bytes(self) -> int:
        """Explicit VMEM limit passed to Mosaic `CompilerParams` (headroom above estimated usage)."""
        return max(int(self.vmem_budget_bytes), 32 * 1024 * 1024)

    @property
    def zero_copy_conv_pool(self) -> bool:
        """True when `d_k` and `d_v` are exact lane multiples so `conv_pool` slices zero-copy in HBM."""
        return self.d_k == self.d_k_pad and self.d_v == self.d_v_pad

    def kernel_name(self) -> str:
        return (
            f"flide_gdn_pallas_kq{self.num_kq_heads}_v{self.num_v_heads}"
            f"_dk{self.d_k}_dv{self.d_v}_k{self.kernel_size}"
            f"_hg{self.head_group}_c{self.chunk_size}"
            f"_s{self.snapshot_every}_{self.mark_dtype}"
        )


__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_TPU_LANES",
    "DEFAULT_VMEM_BUDGET_BYTES",
    "GDNConfig",
    "ceil_align",
    "select_head_group_size",
    "vmem_bytes_for_head_group",
]
