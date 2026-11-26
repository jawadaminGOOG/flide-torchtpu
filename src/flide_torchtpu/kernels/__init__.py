"""TorchTPU / JAX / Pallas kernels for Flide backbones."""
from __future__ import annotations

from .fork_attention import fork_attention
from .fp8 import TpuFp8Weight, mm, quantize_rows
from .gdn import gdn_flat_two_pass
from .pointwise import add_rms, gate_out, gated_rms, norm_rope, qk_norm_rope, rms_norm, swiglu

__all__ = [
    "TpuFp8Weight",
    "add_rms",
    "fork_attention",
    "gate_out",
    "gated_rms",
    "gdn_flat_two_pass",
    "mm",
    "norm_rope",
    "qk_norm_rope",
    "quantize_rows",
    "rms_norm",
    "swiglu",
]
