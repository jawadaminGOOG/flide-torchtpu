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
    has_vllm_torchtpu_gdn_state_indexed,
)
from .pointwise import add_rms, gate_out, gated_rms, norm_rope, qk_norm_rope, rms_norm, swiglu

__all__ = [
    "GdnTreeLevelSpec",
    "TpuFp8Weight",
    "add_rms",
    "fork_attention",
    "gate_out",
    "gated_rms",
    "gdn_flat_two_pass",
    "gdn_tree_forward",
    "gdn_tree_level_step",
    "has_vllm_torchtpu_gdn_state_indexed",
    "mm",
    "norm_rope",
    "paged_3span_attention",
    "paged_3span_attention_pallas",
    "paged_3span_attention_ref",
    "qk_norm_rope",
    "quantize_rows",
    "rms_norm",
    "swiglu",
]
