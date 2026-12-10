# SPDX-License-Identifier: Apache-2.0
"""Self-contained Mosaic Pallas TPU Gated DeltaNet + Conv1D kernel package for `flide_torchtpu`."""
from __future__ import annotations

from .config import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TPU_LANES,
    DEFAULT_VMEM_BUDGET_BYTES,
    GDNConfig,
    select_head_group_size,
    vmem_bytes_for_head_group,
)
from .metadata import TreeGDNMetadata, build_tree_gdn_metadata
from .wrapper import fused_tree_conv1d_gdn_pallas, get_tpu_gdn_pallas_op

__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_TPU_LANES",
    "DEFAULT_VMEM_BUDGET_BYTES",
    "GDNConfig",
    "TreeGDNMetadata",
    "build_tree_gdn_metadata",
    "fused_tree_conv1d_gdn_pallas",
    "get_tpu_gdn_pallas_op",
    "select_head_group_size",
    "vmem_bytes_for_head_group",
]
