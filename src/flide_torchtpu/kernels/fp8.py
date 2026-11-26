"""Row-wise float8_e4m3fn weights and matmul for TorchTPU (W8A8).

Matches `flide/kernels/fp8.py` exactly:
  - Decoder projections quantized per output row (`amax / 448.0`) to `float8_e4m3fn`.
  - Small GDN gate projections (`in_proj_b`, `in_proj_a`) stay in 16-bit `tail` rows.
  - On TPU v7x, auto-dispatches to `vllm_torchtpu.layers.vllm.linear_common.quantized_matmul`
    when installed, else standalone XLA FP8 dot_general via `pallas.jax_op`, else CPU reference.
"""
from __future__ import annotations

import logging
import threading
from typing import Any, Callable

import torch

from .. import has_vllm_torchtpu_fp8
from ..device import is_tpu_device

log = logging.getLogger("flide_torchtpu.fp8")

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0

_XLA_FP8_OP: Callable | None = None
_XLA_FP8_LOCK = threading.Lock()


def quantize_rows(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(N, K) weight -> (N, K) float8_e4m3fn and (N,) float32 per-row scale."""
    wf = w.float()
    scale = wf.abs().amax(dim=1).clamp(min=1e-12) * (1.0 / FP8_MAX)
    q = (wf / scale.unsqueeze(1)).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    return q.contiguous(), scale.contiguous()


def _get_xla_fp8_op() -> Callable:
    global _XLA_FP8_OP
    if _XLA_FP8_OP is not None:
        return _XLA_FP8_OP
    with _XLA_FP8_LOCK:
        if _XLA_FP8_OP is not None:
            return _XLA_FP8_OP
        import jax
        import jax.numpy as jnp
        from torch_tpu._internal import pallas

        def _fp8_mm_jax(x: jax.Array, w_q: jax.Array, w_s: jax.Array) -> jax.Array:
            # Dynamic per-token activation quantization + row-wise FP8 weight matmul on TPU MXU.
            xf = x.astype(jnp.float32)
            x_scale = jnp.maximum(jnp.max(jnp.abs(xf), axis=-1, keepdims=True), 1e-12) * (1.0 / FP8_MAX)
            x_q = jnp.clip(xf / x_scale, -FP8_MAX, FP8_MAX).astype(jnp.float8_e4m3fn)
            y = jax.lax.dot_general(
                x_q,
                w_q,
                dimension_numbers=(((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            y = y * x_scale * w_s[None, :]
            return y.astype(x.dtype)

        _fp8_mm_jax.__annotations__ = {
            "x": jax.Array,
            "w_q": jax.Array,
            "w_s": jax.Array,
            "return": jax.Array,
        }
        op = pallas.jax_op("flide_tpu::fp8_rowwise_mm", _fp8_mm_jax)

        def _fake(x: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
            del w_s
            return torch.empty(x.shape[0], w_q.shape[0], dtype=x.dtype, device=x.device)

        op.register_fake(_fake)
        _XLA_FP8_OP = op
        return op


def _cpu_fp8_mm(x: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Exact simulated W8A8 row-wise matmul for CPU verification."""
    xf = x.float()
    x_scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) * (1.0 / FP8_MAX)
    x_q = (xf / x_scale).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    y = (x_q.float() @ w_q.float().T) * x_scale * w_s.float().view(1, -1)
    return y.to(out_dtype)


class TpuFp8Weight:
    """Float8 weight [N, K] with per-row float32 scales [N] and optional 16-bit tail rows."""

    def __init__(
        self,
        q: torch.Tensor,
        scale: torch.Tensor,
        tail: torch.Tensor | None,
        out_dtype: torch.dtype,
    ):
        self.q = q.contiguous()
        self.scale = scale.reshape(-1).float().contiguous()
        self.tail = None if tail is None else tail.contiguous()
        self.out_dtype = out_dtype
        self.shape = (self.q.shape[0] + (0 if self.tail is None else self.tail.shape[0]), self.q.shape[1])

    @classmethod
    def from_weight(cls, w: torch.Tensor, tail_rows: int = 0) -> "TpuFp8Weight":
        n = w.shape[0] - tail_rows
        q, s = quantize_rows(w[:n])
        tail = w[n:].clone() if tail_rows else None
        return cls(q, s, tail, w.dtype)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x_2d = x.reshape(-1, x.shape[-1])
        if is_tpu_device(x.device):
            if has_vllm_torchtpu_fp8():
                from vllm_torchtpu.layers.vllm.linear_common import quantized_matmul
                y = quantized_matmul(x_2d, self.q, self.scale)
            else:
                y = _get_xla_fp8_op()(x_2d, self.q, self.scale)
        else:
            y = _cpu_fp8_mm(x_2d, self.q, self.scale, self.out_dtype)
        if self.tail is not None:
            y_tail = x_2d @ self.tail.T
            y = torch.cat((y, y_tail), dim=-1)
        return y.reshape(*x.shape[:-1], self.shape[0])


def mm(x: torch.Tensor, w: Any) -> torch.Tensor:
    """Matrix product x @ w.T for BF16 tensors, TpuFp8Weight, or TpuRowParallel."""
    if isinstance(w, torch.Tensor):
        return x @ w.T
    return w(x)
