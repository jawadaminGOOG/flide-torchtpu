"""TorchTPU / JAX / Pallas kernels for Flide backbones."""
from __future__ import annotations

from .fork_attention import fork_attention
from .fork_attention_paged import (
    paged_3span_attention,
    paged_3span_attention_pallas,
    paged_3span_attention_ref,
)
from .fp8 import TpuFp8Weight, mm, quantize_rows
from .gdn import (
    GdnTreeLevelSpec,
    gdn_flat_two_pass,
    gdn_tree_forward,
    gdn_tree_level_step,
    get_tpu_gdn_tree_level_op,
    has_vllm_torchtpu_gdn_state_indexed,
)
from .gdn_pallas import (
    GDNConfig,
    TreeGDNMetadata,
    fused_tree_conv1d_gdn_pallas,
    get_tpu_gdn_pallas_op,
    select_head_group_size,
    vmem_bytes_for_head_group,
)
from .pointwise import add_rms, gate_out, gated_rms, norm_rope, qk_norm_rope, rms_norm, swiglu
from .registry import (
    KernelRegistration,
    get_kernel_backend_info,
    list_registered_kernels,
    register_tpu_kernel,
    register_tpu_kernels,
)

__all__ = [
    "GDNConfig",
    "GdnTreeLevelSpec",
    "KernelRegistration",
    "TpuFp8Weight",
    "TreeGDNMetadata",
    "add_rms",
    "fork_attention",
    "fused_tree_conv1d_gdn_pallas",
    "gate_out",
    "gated_rms",
    "gdn_flat_two_pass",
    "gdn_tree_forward",
    "gdn_tree_level_step",
    "get_kernel_backend_info",
    "get_tpu_gdn_pallas_op",
    "get_tpu_gdn_tree_level_op",
    "has_vllm_torchtpu_gdn_state_indexed",
    "list_registered_kernels",
    "mm",
    "norm_rope",
    "paged_3span_attention",
    "paged_3span_attention_pallas",
    "paged_3span_attention_ref",
    "qk_norm_rope",
    "quantize_rows",
    "register_tpu_kernel",
    "register_tpu_kernels",
    "rms_norm",
    "select_head_group_size",
    "swiglu",
    "vmem_bytes_for_head_group",
]
