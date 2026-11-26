"""Qwen3.5 pointwise math primitives in pure XLA-friendly PyTorch (float32 accumulators).

Matches `flide/kernels/pointwise.py` arithmetic exactly:
  - `rms_norm(..., offset=True)` uses Qwen3.5's zero-centered `(1 + weight)` scaling.
  - `gated_rms` uses raw `weight` (NO +1 offset) times `silu(z)`, matching Qwen3.5 GDN norm.
  - `qk_norm_rope` applies per-head `(1 + weight)` RMSNorm then partial RoPE on the first `R = cos.shape[-1]` dims.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def rms_norm(
    x: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
    offset: bool = True,
    dtype: torch.dtype | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """RMSNorm(x [+ residual]) with weight (1 + w) when `offset=True`."""
    out_dtype = x.dtype if dtype is None else dtype
    if residual is not None:
        h = (x.float() + residual.float()).to(x.dtype)
        xf = h.float()
    else:
        h = x
        xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    wf = (1.0 + w.float()) if offset else w.float()
    y = (xf * inv * wf).to(out_dtype)
    return (h, y) if residual is not None else y


def add_rms(
    h: torch.Tensor,
    d: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return rms_norm(h, w, eps, residual=d, offset=True, dtype=dtype)  # type: ignore[return-value]


def swiglu(gu: torch.Tensor, n: int) -> torch.Tensor:
    """silu(gu[:, :n]) * gu[:, n:] in float32, rounded once to gu.dtype."""
    a = gu[..., :n].float()
    b = gu[..., n:].float()
    return (F.silu(a) * b).to(gu.dtype)


def gated_rms(o: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """GDN output o [T, H, DV] and gate z [T, H * DV] -> [T, H * DV].

    RMSNorm over DV with raw weight w (no +1 offset), multiplied by silu(z).
    """
    T, H, DV = o.shape
    of = o.float()
    inv = torch.rsqrt(of.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = of * inv * w.float().view(1, 1, DV)
    zf = z.float().view(T, H, DV)
    return (y * F.silu(zf)).reshape(T, H * DV).to(o.dtype)


def norm_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    w: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Per-head RMSNorm (weight 1 + w) on x [T, H, HD], then partial RoPE on first R = cos.shape[-1] dims."""
    T, H, HD = x.shape
    R = cos.shape[-1]
    half = R // 2
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * inv * (1.0 + w.float()).view(1, 1, HD)

    c = cos.float().unsqueeze(1)  # [T, 1, R]
    s = sin.float().unsqueeze(1)  # [T, 1, R]
    y_rot = y[..., :R]
    y_pass = y[..., R:]
    y1 = y_rot[..., :half]
    y2 = y_rot[..., half:]
    rotated = torch.cat((-y2, y1), dim=-1)
    y_rot_out = y_rot * c + rotated * s
    if R < HD:
        out = torch.cat((y_rot_out, y_pass), dim=-1)
    else:
        out = y_rot_out
    return out.to(x.dtype)


def qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return norm_rope(q, cos, sin, wq, eps), norm_rope(k, cos, sin, wk, eps)


def gate_out(o: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """o [T, H, HD] * sigmoid(g [T, H, HD]) -> [T, H * HD]."""
    T, H, HD = o.shape
    return (o.float() * torch.sigmoid(g.float())).reshape(T, H * HD).to(g.dtype)
