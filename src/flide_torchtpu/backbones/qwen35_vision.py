# SPDX-License-Identifier: Apache-2.0
"""Native Qwen3.5 Vision Tower, M-RoPE, and VisionEmbeddingCache for TorchTPU.

Implements the exact Qwen3.5 Vision Transformer math (patchify, bilinear/bicubic
`pos_embed` interpolation, 2D rotary embeddings, block-diagonal segment attention
via `F.scaled_dot_product_attention`, and spatial merger) directly in PyTorch
with a static-grid LRU-compiled TPU wrapper (`torch.compile(backend="tpu")`),
plus `VisionEmbeddingCache` and mid-image tail slicing for `W6` multimodal resume.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import math
import threading
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..device import is_tpu_device

try:
    from flide.backbones.qwen35.vision import (
        VisionEmbeddingCache,
        mrope_positions,
        patchify,
        safe_multimodal_resume_cut,
        slice_mrope_positions,
    )
except Exception:
    def patchify(img: torch.Tensor, patch: int, merge: int, temporal: int) -> torch.Tensor:
        """[3, H, W] -> [H * W / patch^2, 3 * temporal * patch^2] matching Qwen3.5 image processor."""
        C, H, W = img.shape
        gh, gw = H // patch, W // patch
        x = img.reshape(1, C, gh // merge, merge, patch, gw // merge, merge, patch).permute(0, 2, 5, 3, 6, 1, 4, 7)
        return x.unsqueeze(6).expand(-1, -1, -1, -1, -1, -1, temporal, -1, -1).reshape(
            gh * gw, C * temporal * patch * patch
        )

    def mrope_positions(types, image_grid, video_grid, merge: int):
        """Vectorized Qwen3.5 M-RoPE `[3, P]` positions and post-prefix offset."""
        types = np.asarray(types)
        n = len(types)
        frames = []
        if video_grid is not None:
            frames = [(1, int(h), int(w)) for t, h, w in video_grid.tolist() for _ in range(int(t))]
        grids = {1: iter(image_grid.tolist() if image_grid is not None else []), 2: iter(frames)}
        cuts = np.flatnonzero(np.diff(types)) + 1
        starts, ends = np.concatenate([[0], cuts]), np.concatenate([cuts, [n]])
        pos = np.empty((3, n), np.int64)
        cur = 0
        for a, e in zip(starts.tolist(), ends.tolist()):
            kind = int(types[a])
            if kind == 0:
                pos[:, a:e] = np.arange(cur, cur + e - a)
                cur += e - a
                continue
            t, h, w = next(grids[kind])
            gh, gw = h // merge, w // merge
            if e - a != t * gh * gw:
                raise ValueError(f"{e - a} vision tokens for a grid of {t * gh * gw}")
            tt, hh, ww = np.meshgrid(np.arange(t), np.arange(gh), np.arange(gw), indexing="ij")
            pos[:, a:e] = np.stack([tt.ravel(), hh.ravel(), ww.ravel()]) + cur
            cur += max(h, w) // merge
        return torch.from_numpy(pos), int(pos.max()) + 1 - n if n else 0

    def slice_mrope_positions(pos3: torch.Tensor, start: int, end: int | None = None) -> torch.Tensor:
        """Slice `[3, P]` M-RoPE positions for a multimodal prefix resuming at `[start, end)`."""
        if pos3.ndim != 2 or pos3.shape[0] != 3:
            raise ValueError(f"expected [3, P] M-RoPE positions, got shape {tuple(pos3.shape)}")
        stop = pos3.shape[1] if end is None else int(end)
        if start < 0 or stop > pos3.shape[1] or start > stop:
            raise ValueError(f"M-RoPE slice [{start}, {stop}) outside prefix length {pos3.shape[1]}")
        return pos3[:, start:stop].contiguous()

    def safe_multimodal_resume_cut(
        matched_tokens: int,
        media_spans: Sequence[tuple[int, int]],
        has_vit_cache: bool,
        page_size: int = 128,
    ) -> tuple[int, tuple[int, int] | None]:
        """Resolve a radix match position when it lands inside a `(img_lo, img_hi)` span."""
        cut = int(matched_tokens)
        while True:
            hit = None
            for idx, (lo, hi) in enumerate(media_spans):
                if lo < cut < hi:
                    hit = (idx, lo, hi)
                    break
            if hit is None:
                return cut, None
            idx, lo, _ = hit
            if has_vit_cache:
                return cut, (idx, cut - lo)
            cut = (lo // page_size) * page_size

    class VisionEmbeddingCache:  # type: ignore[no-redef]
        """Bounded LRU cache of merged vision tower embeddings keyed by `(media_digest, grid_thw)`."""

        def __init__(self, max_bytes: int = 256 * 2**20):
            self.max_bytes = max(0, int(max_bytes))
            self.used_bytes = 0
            self._lock = threading.Lock()
            self._entries: OrderedDict[tuple[bytes, tuple], torch.Tensor] = OrderedDict()
            self.hits = 0
            self.misses = 0

        @staticmethod
        def _nbytes(t: torch.Tensor) -> int:
            return int(t.numel() * t.element_size())

        def get(self, media_digest: bytes, grid_thw: tuple) -> torch.Tensor | None:
            key = (bytes(media_digest), tuple(grid_thw))
            with self._lock:
                val = self._entries.get(key)
                if val is None:
                    self.misses += 1
                    return None
                self._entries.move_to_end(key)
                self.hits += 1
                return val

        def get_slice(
            self,
            media_digest: bytes,
            grid_thw: tuple,
            start_row: int,
            end_row: int | None = None,
        ) -> torch.Tensor | None:
            emb = self.get(media_digest, grid_thw)
            if emb is None:
                return None
            stop = emb.shape[0] if end_row is None else int(end_row)
            if start_row < 0 or stop > emb.shape[0] or start_row > stop:
                raise ValueError(f"mid-image slice [{start_row}, {stop}) outside embedding of {emb.shape[0]} rows")
            return emb[start_row:stop]

        def put(self, media_digest: bytes, grid_thw: tuple, embedding: torch.Tensor) -> None:
            if self.max_bytes <= 0:
                return
            nb = self._nbytes(embedding)
            if nb > self.max_bytes:
                return
            key = (bytes(media_digest), tuple(grid_thw))
            stored = embedding.detach().clone()
            with self._lock:
                old = self._entries.pop(key, None)
                if old is not None:
                    self.used_bytes -= self._nbytes(old)
                while self.used_bytes + nb > self.max_bytes and self._entries:
                    _, victim = self._entries.popitem(last=False)
                    self.used_bytes -= self._nbytes(victim)
                self._entries[key] = stored
                self.used_bytes += nb

        def clear(self) -> None:
            with self._lock:
                self._entries.clear()
                self.used_bytes = 0


def vision_interpolation_indices_and_weights(
    grid_thw: torch.Tensor,
    *,
    num_grid_per_side: int,
    spatial_merge_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact 4-corner bilinear interpolation indices `[N, 4]` and weights `[N, 4]` in merged patch order.

    Matches `transformers.models.qwen3_5.modeling_qwen3_5.get_vision_interpolation_indices_and_weights`
    (mode="bilinear", align_corners=True).
    """
    dev = grid_thw.device
    idx_list: list[torch.Tensor] = []
    w_list: list[torch.Tensor] = []
    g_side = int(num_grid_per_side)
    merge = int(spatial_merge_size)

    for t, h, w in grid_thw.tolist():
        t_i, h_i, w_i = int(t), int(h), int(w)
        h_idxs = torch.linspace(0.0, g_side - 1, h_i, dtype=torch.float32, device=dev)
        w_idxs = torch.linspace(0.0, g_side - 1, w_i, dtype=torch.float32, device=dev)
        h_floor = h_idxs.long()
        w_floor = w_idxs.long()
        h_ceil = (h_floor + 1).clamp(max=g_side - 1)
        w_ceil = (w_floor + 1).clamp(max=g_side - 1)

        dh = h_idxs - h_floor.float()
        dw = w_idxs - w_floor.float()

        base_hf = h_floor * g_side
        base_hc = h_ceil * g_side
        i00 = (base_hf[:, None] + w_floor[None, :]).reshape(h_i, w_i)
        i01 = (base_hf[:, None] + w_ceil[None, :]).reshape(h_i, w_i)
        i10 = (base_hc[:, None] + w_floor[None, :]).reshape(h_i, w_i)
        i11 = (base_hc[:, None] + w_ceil[None, :]).reshape(h_i, w_i)

        w00 = ((1.0 - dh)[:, None] * (1.0 - dw)[None, :]).reshape(h_i, w_i)
        w01 = ((1.0 - dh)[:, None] * dw[None, :]).reshape(h_i, w_i)
        w10 = (dh[:, None] * (1.0 - dw)[None, :]).reshape(h_i, w_i)
        w11 = (dh[:, None] * dw[None, :]).reshape(h_i, w_i)

        def _reorder(mat: torch.Tensor) -> torch.Tensor:
            re = mat.reshape(h_i // merge, merge, w_i // merge, merge).permute(0, 2, 1, 3).reshape(-1)
            return re.repeat(t_i) if t_i > 1 else re

        idx_list.append(torch.stack([_reorder(i00), _reorder(i01), _reorder(i10), _reorder(i11)], dim=-1))
        w_list.append(torch.stack([_reorder(w00), _reorder(w01), _reorder(w10), _reorder(w11)], dim=-1))

    return torch.cat(idx_list, dim=0), torch.cat(w_list, dim=0)


def interpolate_vision_pos_embed(
    pos_embed: nn.Embedding,
    grid_thw: torch.Tensor,
    *,
    num_grid_per_side: int,
    spatial_merge_size: int,
    mode: str = "bilinear",
    align_corners: bool = True,
) -> torch.Tensor:
    """Interpolate 2D vision `pos_embed` for all `(t, h, w)` grids in merged patch order."""
    if mode == "bilinear" and align_corners:
        idx, w = vision_interpolation_indices_and_weights(
            grid_thw.to(pos_embed.weight.device),
            num_grid_per_side=num_grid_per_side,
            spatial_merge_size=spatial_merge_size,
        )
        return (pos_embed(idx).float() * w[:, :, None]).sum(dim=1).to(pos_embed.weight.dtype)

    # Bicubic or align_corners=False path via exact F.interpolate on [1, C, G, G]
    g_side = int(num_grid_per_side)
    merge = int(spatial_merge_size)
    hidden = int(pos_embed.weight.shape[1])
    grid_2d = pos_embed.weight.float().reshape(g_side, g_side, hidden).permute(2, 0, 1).unsqueeze(0)
    parts: list[torch.Tensor] = []
    for t, h, w in grid_thw.tolist():
        t_i, h_i, w_i = int(t), int(h), int(w)
        interp = F.interpolate(grid_2d, size=(h_i, w_i), mode=mode, align_corners=align_corners)
        # [1, C, h, w] -> [h, w, C] -> merged order [h*w, C]
        hwc = interp[0].permute(1, 2, 0)
        re = (
            hwc.reshape(h_i // merge, merge, w_i // merge, merge, hidden)
            .permute(0, 2, 1, 3, 4)
            .reshape(h_i * w_i, hidden)
        )
        parts.append(re.repeat(t_i, 1) if t_i > 1 else re)
    return torch.cat(parts, dim=0).to(pos_embed.weight.dtype)


def vision_position_ids(grid_thw: torch.Tensor, spatial_merge_size: int) -> torch.Tensor:
    """Compute `[N, 2]` `(row, col)` patch coordinates in merged block order."""
    dev = grid_thw.device
    merge = int(spatial_merge_size)
    parts: list[torch.Tensor] = []
    for t, h, w in grid_thw.tolist():
        t_i, h_i, w_i = int(t), int(h), int(w)
        hpos = (
            torch.arange(h_i, device=dev, dtype=torch.long)[:, None]
            .expand(h_i, w_i)
            .reshape(h_i // merge, merge, w_i // merge, merge)
            .permute(0, 2, 1, 3)
            .flatten()
        )
        wpos = (
            torch.arange(w_i, device=dev, dtype=torch.long)[None, :]
            .expand(h_i, w_i)
            .reshape(h_i // merge, merge, w_i // merge, merge)
            .permute(0, 2, 1, 3)
            .flatten()
        )
        hw = torch.stack([hpos, wpos], dim=-1)
        parts.append(hw.repeat(t_i, 1) if t_i > 1 else hw)
    return torch.cat(parts, dim=0)


def vision_rotary_cos_sin(
    grid_thw: torch.Tensor,
    *,
    head_dim: int,
    spatial_merge_size: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 2D vision RoPE `(cos, sin)` of shape `[N, head_dim]` in float32."""
    dev = device or grid_thw.device
    pos_ids = vision_position_ids(grid_thw.to(dev), spatial_merge_size)
    rot_dim = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, rot_dim, 2, dtype=torch.float32, device=dev) / rot_dim))
    freqs_h = torch.outer(pos_ids[:, 0].float(), inv_freq)
    freqs_w = torch.outer(pos_ids[:, 1].float(), inv_freq)
    freqs = torch.cat([freqs_h, freqs_w], dim=-1)  # [N, head_dim // 2]
    emb = torch.cat([freqs, freqs], dim=-1)        # [N, head_dim]
    return emb.cos().contiguous(), emb.sin().contiguous()


def apply_vision_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 2D rotary embeddings to `[N, H, D]` Q and K in float32, returning input dtype."""
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    qf = q.float()
    kf = k.float()
    q_out = (qf * c + _rotate_half(qf) * s).to(q.dtype)
    k_out = (kf * c + _rotate_half(kf) * s).to(k.dtype)
    return q_out, k_out


def build_segment_attention_mask(
    grid_thw: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor | None, list[tuple[int, int]]]:
    """Build block-diagonal segment attention mask `[1, 1, N, N]` (bool) and `(start, end)` spans."""
    seg_lens: list[int] = []
    for t, h, w in grid_thw.tolist():
        frame_tokens = int(h) * int(w)
        for _ in range(int(t)):
            seg_lens.append(frame_tokens)
    ends = np.cumsum(seg_lens).tolist()
    starts = [0] + ends[:-1]
    segs = list(zip(starts, ends))
    if len(segs) <= 1:
        return None, segs
    seg_ids = torch.repeat_interleave(
        torch.arange(len(seg_lens), device=device, dtype=torch.int32),
        torch.tensor(seg_lens, device=device, dtype=torch.long),
    )
    mask = (seg_ids[:, None] == seg_ids[None, :]).unsqueeze(0).unsqueeze(0)  # [1, 1, N, N] bool
    return mask, segs


def _make_media_digest(pixels_t: torch.Tensor, grid_t: torch.Tensor) -> bytes:
    """Fallback deterministic content digest when caller did not supply compressed-byte digests."""
    h = hashlib.blake2b(digest_size=16)
    h.update(str(tuple(grid_t.tolist())).encode("ascii"))
    arr = pixels_t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    h.update(arr.tobytes())
    return h.digest()


class _TpuVisionBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int, eps: float = 1e-6):
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(hidden_size) // int(num_heads)
        self.scaling = self.head_dim ** -0.5
        self.norm1 = nn.LayerNorm(hidden_size, eps=eps)
        self.norm2 = nn.LayerNorm(hidden_size, eps=eps)
        self.attn = nn.Module()
        self.attn.num_heads = self.num_heads
        self.attn.head_dim = self.head_dim
        self.attn.scaling = self.scaling
        self.attn.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=True)
        self.attn.proj = nn.Linear(hidden_size, hidden_size, bias=True)
        self.mlp = nn.Module()
        self.mlp.linear_fc1 = nn.Linear(hidden_size, intermediate_size, bias=True)
        self.mlp.linear_fc2 = nn.Linear(intermediate_size, hidden_size, bias=True)


class TpuVisionTower(nn.Module):
    """Native Qwen3.5 Vision Tower for TorchTPU with static-grid compiled cache and `VisionEmbeddingCache`.

    Can wrap an already-loaded HuggingFace `vlm.visual` module (`from_hf_visual`) OR be
    constructed directly from `vision_config` and loaded via `load_state_dict`.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        intermediate_size: int,
        depth: int,
        out_hidden_size: int,
        patch_size: int = 16,
        temporal_patch_size: int = 2,
        in_channels: int = 3,
        spatial_merge_size: int = 2,
        num_position_embeddings: int = 2304,
        interpolation_mode: str = "bilinear",
        interpolation_align_corners: bool = True,
        use_postshuffle_norm: bool = False,
        rope_theta: float = 10000.0,
        eps: float = 1e-6,
        max_compiled_grids: int = 8,
        embedding_cache_bytes: int = 256 * 2**20,
        visual_module: nn.Module | None = None,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.intermediate_size = int(intermediate_size)
        self.depth = int(depth)
        self.out_hidden_size = int(out_hidden_size)
        self.patch_size = int(patch_size)
        self.temporal_patch_size = int(temporal_patch_size)
        self.in_channels = int(in_channels)
        self.spatial_merge_size = int(spatial_merge_size)
        self.num_position_embeddings = int(num_position_embeddings)
        self.num_grid_per_side = int(round(math.sqrt(self.num_position_embeddings)))
        self.interpolation_mode = str(interpolation_mode)
        self.interpolation_align_corners = bool(interpolation_align_corners)
        self.use_postshuffle_norm = bool(use_postshuffle_norm)
        self.rope_theta = float(rope_theta)
        self.eps = float(eps)
        self.max_compiled_grids = max(1, int(max_compiled_grids))

        if visual_module is not None:
            self.patch_embed = visual_module.patch_embed
            self.pos_embed = visual_module.pos_embed
            self.blocks = visual_module.blocks
            self.merger = visual_module.merger
            self._hf_rotary = getattr(visual_module, "rotary_emb", None) or getattr(
                visual_module, "rotary_pos_emb", None
            )
            self.use_postshuffle_norm = bool(getattr(self.merger, "use_postshuffle_norm", self.use_postshuffle_norm))
        else:
            self._hf_rotary = None
            patch_dim = self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
            self.patch_embed = nn.Module()
            self.patch_embed.proj = nn.Linear(patch_dim, self.hidden_size, bias=True)
            self.pos_embed = nn.Embedding(self.num_position_embeddings, self.hidden_size)
            self.blocks = nn.ModuleList(
                [_TpuVisionBlock(self.hidden_size, self.num_heads, self.intermediate_size, eps=eps) for _ in range(self.depth)]
            )
            merged_hidden = self.hidden_size * (self.spatial_merge_size ** 2)
            self.merger = nn.Module()
            self.merger.hidden_size = merged_hidden
            self.merger.use_postshuffle_norm = self.use_postshuffle_norm
            self.merger.norm = nn.LayerNorm(merged_hidden if self.use_postshuffle_norm else self.hidden_size, eps=eps)
            self.merger.linear_fc1 = nn.Linear(merged_hidden, merged_hidden, bias=True)
            self.merger.act_fn = nn.GELU()
            self.merger.linear_fc2 = nn.Linear(merged_hidden, self.out_hidden_size, bias=True)

        self._grid_cache: OrderedDict[tuple, tuple[Any, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]]] = OrderedDict()
        self._cache_lock = threading.Lock()
        self.embedding_cache = VisionEmbeddingCache(max_bytes=embedding_cache_bytes)

    @classmethod
    def from_hf_visual(
        cls,
        visual: nn.Module,
        *,
        max_compiled_grids: int = 8,
        embedding_cache_bytes: int = 256 * 2**20,
    ) -> "TpuVisionTower":
        """Wrap an already-loaded Qwen3.5 `vlm.visual` module into a `TpuVisionTower`."""
        cfg = visual.config
        hidden_size = int(getattr(cfg, "hidden_size", visual.pos_embed.weight.shape[1]))
        num_heads = int(getattr(cfg, "num_heads", visual.blocks[0].attn.num_heads))
        inter = int(getattr(cfg, "intermediate_size", visual.blocks[0].mlp.linear_fc1.weight.shape[0]))
        depth = len(visual.blocks)
        out_hidden = int(getattr(cfg, "out_hidden_size", visual.merger.linear_fc2.weight.shape[0]))
        return cls(
            hidden_size=hidden_size,
            num_heads=num_heads,
            intermediate_size=inter,
            depth=depth,
            out_hidden_size=out_hidden,
            patch_size=int(getattr(cfg, "patch_size", 16)),
            temporal_patch_size=int(getattr(cfg, "temporal_patch_size", 2)),
            in_channels=int(getattr(cfg, "in_channels", 3)),
            spatial_merge_size=int(getattr(cfg, "spatial_merge_size", getattr(visual, "spatial_merge_size", 2))),
            num_position_embeddings=int(visual.pos_embed.weight.shape[0]),
            interpolation_mode=str(getattr(visual, "interpolation_mode", "bilinear")),
            interpolation_align_corners=bool(getattr(visual, "interpolation_align_corners", True)),
            use_postshuffle_norm=bool(getattr(visual.merger, "use_postshuffle_norm", False)),
            max_compiled_grids=max_compiled_grids,
            embedding_cache_bytes=embedding_cache_bytes,
            visual_module=visual,
        )

    @property
    def device(self) -> torch.device:
        return self.pos_embed.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embed.proj.weight.dtype

    def _compute_grid_constants(
        self,
        grid_thw: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        pos = interpolate_vision_pos_embed(
            self.pos_embed,
            grid_thw,
            num_grid_per_side=self.num_grid_per_side,
            spatial_merge_size=self.spatial_merge_size,
            mode=self.interpolation_mode,
            align_corners=self.interpolation_align_corners,
        ).to(device=device)
        cos = sin = None
        if self._hf_rotary is not None:
            pos_ids = vision_position_ids(grid_thw.to(device), self.spatial_merge_size)
            dummy = torch.zeros(1, device=device, dtype=self.dtype)
            try:
                res = self._hf_rotary(dummy, pos_ids)
                if isinstance(res, tuple) and len(res) == 2 and res[0].shape == (pos_ids.shape[0], self.head_dim):
                    cos = res[0].float().contiguous()
                    sin = res[1].float().contiguous()
            except (TypeError, ValueError, RuntimeError):
                pass
        if cos is None or sin is None:
            inv_freq_buf = getattr(self._hf_rotary, "inv_freq", None) if self._hf_rotary is not None else None
            if inv_freq_buf is not None and not inv_freq_buf.is_meta and inv_freq_buf.ndim == 1:
                pos_ids = vision_position_ids(grid_thw.to(device), self.spatial_merge_size)
                inv_f = inv_freq_buf.to(device=device, dtype=torch.float32)
                freqs = torch.cat(
                    [torch.outer(pos_ids[:, 0].float(), inv_f), torch.outer(pos_ids[:, 1].float(), inv_f)], dim=-1
                )
                emb = torch.cat([freqs, freqs], dim=-1)
                cos = emb.cos().contiguous()
                sin = emb.sin().contiguous()
            else:
                cos, sin = vision_rotary_cos_sin(
                    grid_thw,
                    head_dim=self.head_dim,
                    spatial_merge_size=self.spatial_merge_size,
                    theta=self.rope_theta,
                    device=device,
                )
        seg_mask, _ = build_segment_attention_mask(grid_thw, device)
        return pos, cos, sin, seg_mask

    def _forward_body(
        self,
        pixels_t: torch.Tensor,
        pos: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        seg_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        pe = self.patch_embed.proj
        n = pixels_t.shape[0]
        w_pe = pe.weight.reshape(pe.weight.shape[0], -1)
        h = F.linear(pixels_t.reshape(n, -1).to(w_pe.dtype), w_pe, pe.bias)
        h = h + pos.to(h.dtype)

        for blk in self.blocks:
            x = F.layer_norm(h, (h.shape[-1],), blk.norm1.weight, blk.norm1.bias, blk.norm1.eps)
            attn = blk.attn
            hd = int(getattr(attn, "head_dim", self.head_dim))
            qkv = F.linear(x, attn.qkv.weight, attn.qkv.bias).view(n, 3, attn.num_heads, hd)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            q, k = apply_vision_rope(q, k, cos, sin)
            q_h = q.transpose(0, 1).unsqueeze(0)  # [1, H, N, D]
            k_h = k.transpose(0, 1).unsqueeze(0)
            v_h = v.transpose(0, 1).unsqueeze(0)
            o_h = F.scaled_dot_product_attention(
                q_h,
                k_h,
                v_h,
                attn_mask=seg_mask,
                scale=float(getattr(attn, "scaling", hd ** -0.5)),
            )
            o = o_h[0].transpose(0, 1).reshape(n, -1)
            d = F.linear(o, attn.proj.weight, attn.proj.bias)
            h = h + d

            x_mlp = F.layer_norm(h, (h.shape[-1],), blk.norm2.weight, blk.norm2.bias, blk.norm2.eps)
            mlp = blk.mlp
            y = F.gelu(F.linear(x_mlp, mlp.linear_fc1.weight, mlp.linear_fc1.bias), approximate="tanh")
            d_mlp = F.linear(y, mlp.linear_fc2.weight, mlp.linear_fc2.bias)
            h = h + d_mlp

        m = self.merger
        merged_hidden = int(getattr(m, "hidden_size", self.hidden_size * (self.spatial_merge_size ** 2)))
        if self.use_postshuffle_norm:
            x_m = F.layer_norm(
                h.reshape(-1, merged_hidden),
                (merged_hidden,),
                m.norm.weight,
                m.norm.bias,
                m.norm.eps,
            )
        else:
            x_m = F.layer_norm(h, (h.shape[-1],), m.norm.weight, m.norm.bias, m.norm.eps).reshape(-1, merged_hidden)
        x_m = F.linear(x_m, m.linear_fc1.weight, m.linear_fc1.bias)
        act_fn = getattr(m, "act_fn", F.gelu)
        x_m = act_fn(x_m)
        return F.linear(x_m, m.linear_fc2.weight, m.linear_fc2.bias)

    @torch.inference_mode()
    def forward(
        self,
        pixels_t: torch.Tensor,
        grid_thw: torch.Tensor,
        *,
        compile_on_tpu: bool = True,
    ) -> torch.Tensor:
        """Run vision tower with LRU static-grid compiled cache (zero recompilation on repeated screen sizes)."""
        dev = self.device
        pix_dev = pixels_t.to(device=dev)
        grid_key = (tuple(map(tuple, grid_thw.tolist())), tuple(pix_dev.shape), pix_dev.dtype)

        with self._cache_lock:
            entry = self._grid_cache.get(grid_key)
            if entry is not None:
                self._grid_cache.move_to_end(grid_key)

        if entry is None:
            consts = self._compute_grid_constants(grid_thw, dev)
            pos, cos, sin, seg_mask = consts

            def _step(px: torch.Tensor) -> torch.Tensor:
                return self._forward_body(px, pos, cos, sin, seg_mask)

            if compile_on_tpu and is_tpu_device(dev):
                runner = torch.compile(_step, backend="tpu", dynamic=False)
            else:
                runner = _step
            entry = (runner, consts)
            with self._cache_lock:
                self._grid_cache[grid_key] = entry
                while len(self._grid_cache) > self.max_compiled_grids:
                    self._grid_cache.popitem(last=False)

        runner, _ = entry
        return runner(pix_dev)

    def has_cached_embedding(self, media_digest: bytes, grid_thw: tuple[int, ...]) -> bool:
        """Read-only residency check in `self.embedding_cache` (does not alter hit/miss counters)."""
        key = (bytes(media_digest), tuple(int(v) for v in grid_thw))
        cache = self.embedding_cache
        lock = getattr(cache, "_lock", None)
        entries = getattr(cache, "_entries", None)
        if entries is None:
            return False
        if lock is not None:
            with lock:
                return key in entries
        return key in entries

    @torch.inference_mode()
    def encode_images_cached(
        self,
        pixels_t: torch.Tensor,
        grid_thw: torch.Tensor,
        *,
        media_digests: Sequence[bytes | None] | None = None,
        row_slices: Sequence[tuple[int, int] | None] | None = None,
    ) -> torch.Tensor:
        """Encode one or more images using `VisionEmbeddingCache`, supporting mid-image tail slicing.

        For each image `i` in `grid_thw`:
          - If `media_digests[i]` is cached in `self.embedding_cache`, reuses the cached merged
            embeddings (or slices `[start_row:end_row]` when `row_slices[i]` is specified) with
            ZERO vision-tower execution.
          - On cache miss, executes `self.forward` for that image, caches the full merged embedding,
            and slices if requested.
        """
        n_imgs = int(grid_thw.shape[0])
        merge_sq = self.spatial_merge_size ** 2
        patch_counts = [int(t) * int(h) * int(w) for t, h, w in grid_thw.tolist()]
        out_parts: list[torch.Tensor] = []
        p_off = 0
        for i in range(n_imgs):
            pc = patch_counts[i]
            g_row = grid_thw[i : i + 1]
            g_tup = tuple(int(v) for v in grid_thw[i].tolist())
            px_i = pixels_t[p_off : p_off + pc]
            p_off += pc

            digest = (
                media_digests[i]
                if (media_digests is not None and i < len(media_digests) and media_digests[i] is not None)
                else _make_media_digest(px_i, g_row)
            )
            r_slice = row_slices[i] if (row_slices is not None and i < len(row_slices)) else None
            if r_slice is not None:
                s0, s1 = int(r_slice[0]), int(r_slice[1])
                cached = self.embedding_cache.get_slice(digest, g_tup, s0, s1)
            else:
                cached = self.embedding_cache.get(digest, g_tup)

            if cached is not None:
                out_parts.append(cached.to(device=self.device))
                continue

            emb = self.forward(px_i, g_row)
            expected_rows = pc // merge_sq
            if emb.shape[0] != expected_rows:
                raise ValueError(f"Vision tower produced {emb.shape[0]} rows, expected {expected_rows}")
            self.embedding_cache.put(digest, g_tup, emb)
            if r_slice is not None:
                out_parts.append(emb[int(r_slice[0]) : int(r_slice[1])])
            else:
                out_parts.append(emb)

        return torch.cat(out_parts, dim=0) if out_parts else torch.empty(
            (0, self.out_hidden_size), dtype=self.dtype, device=self.device
        )


def resolve_pixels_tensor(v: dict[str, Any], pix: str, device: torch.device) -> torch.Tensor:
    """Resolve a request's vision pixel patches onto `device`, matching `Flide`'s `vision.pixels`.

    Performs antialiased bicubic `uint8` resize on CPU before transferring to TPU so it matches
    PyTorch's exact CPU resize bits and avoids unsupported `uint8` bicubic ops on TPU.
    """
    imgs = v.get("pixel_images_u8") if pix == "pixel_values" else None
    if imgs is not None:
        sizes = v.get("pixel_resize") or [None] * len(imgs)
        parts = []
        for x, s in zip(imgs, sizes):
            xt = x
            if s is not None and tuple(s) != tuple(xt.shape[-2:]):
                xt = xt.to(device="cpu")
                xt = F.interpolate(xt[None], size=tuple(s), mode="bicubic", align_corners=False, antialias=True)[0]
            parts.append(patchify(xt.to(device), *v["pixel_patch"]))
        u8 = torch.cat(parts, dim=0)
    else:
        u8 = v.get(pix + "_u8")
        if u8 is None:
            return v[pix].to(device)
        u8 = u8.to(device)
    mean, std = (t.to(device) for t in v["pixel_scale"])
    return (u8.float() - mean) / std


__all__ = [
    "TpuVisionTower",
    "VisionEmbeddingCache",
    "apply_vision_rope",
    "build_segment_attention_mask",
    "interpolate_vision_pos_embed",
    "mrope_positions",
    "patchify",
    "resolve_pixels_tensor",
    "safe_multimodal_resume_cut",
    "slice_mrope_positions",
    "vision_interpolation_indices_and_weights",
    "vision_position_ids",
    "vision_rotary_cos_sin",
]
