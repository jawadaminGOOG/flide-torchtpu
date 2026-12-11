"""Qwen3.5 Backbone for TorchTPU (`flide.backbones` plugin).

Supports both `jaredpalmer/kev-27b` (`qwen3_5_text` / `qwen3_5`) and `OmniJev/OneJev1.6-4B`
(`qwen3_5`), plus every other Qwen3.5 System-One family in Flide (Drex, JevAny, OpenJev, etc.).
"""
from __future__ import annotations

import gc
import logging
import os
from typing import Any, ClassVar

import numpy as np
import torch

from .. import has_vllm_torchtpu_gdn
from ..device import configure_dynamo_for_tpu, dist_all_reduce, is_tpu_device, resolve_device
from ..kernels.fork_attention import fork_attention, get_tpu_fork_attn_op
from ..kernels.fork_attention_paged import get_tpu_paged_3span_attn_op, paged_3span_attention
from ..kernels.fp8 import TpuFp8Weight, mm
from ..kernels.gdn import (
    gdn_flat_two_pass,
    gdn_tree_level_step,
    get_tpu_gdn_op,
    get_tpu_gdn_tree_level_op,
)
from ..kernels.pointwise import add_rms, gate_out, gated_rms, qk_norm_rope, rms_norm, swiglu
from ..loader import is_vision_enabled, load_qwen35_weights
from ..radix_arena import (
    DUMP_MARK_IDX,
    DUMP_PAGE_IDX,
    TPU_PAGE,
    StepPlan,
    TPURadixKVArena,
    is_prefix_tree_enabled,
    rebucket_media_keys_64_to_128,
    resolve_session_mark_dtype,
)
from .qwen35_vision import (
    TpuVisionTower,
    VisionEmbeddingCache,
    _make_media_digest,
    mrope_positions,
    resolve_pixels_tensor,
    safe_multimodal_resume_cut,
    slice_mrope_positions,
)

log = logging.getLogger("flide_torchtpu.qwen35")

_TREE_P_BUCKETS: tuple[int, ...] = (16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
_DEFAULT_FLAT_LADDER: tuple[int, ...] = (
    256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 10240, 12288, 16384, 20480
)


try:
    from flide.backbones.base import Backbone as _FlideBackbone
    from flide.formats.base import FINAL as _FINAL
except Exception:  # Allows standalone unit tests when flide is not installed
    class _FlideBackbone:  # type: ignore[no-redef]
        model_types: ClassVar[tuple[str, ...]] = ()
        block_attention: ClassVar[bool] = False
        prefix_attention: ClassVar[bool] = False
        session_states: ClassVar[bool] = True

    _FINAL = None


class TpuRowParallel:
    """Column-sharded linear projection followed by sum `all_reduce` across TP ranks."""

    def __init__(self, w: Any, tp_group: Any = None):
        self.w = w
        self.shape = w.shape
        self.tp_group = tp_group

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        y = mm(x, self.w)
        return dist_all_reduce(y, group=self.tp_group)


class TpuVocabParallelEmbedding(torch.nn.Module):
    """Vocab-sharded embedding for headless/untied checkpoints (all-reduce across TP)."""

    def __init__(
        self,
        weight: torch.Tensor,
        vocab_start: int,
        vocab_end: int,
        tp_group: Any = None,
    ):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.vocab_start = int(vocab_start)
        self.vocab_end = int(vocab_end)
        self.tp_group = tp_group

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        mask = (ids >= self.vocab_start) & (ids < self.vocab_end)
        local_ids = torch.where(mask, ids - self.vocab_start, torch.zeros_like(ids))
        out = torch.nn.functional.embedding(local_ids, self.weight)
        out = torch.where(mask.unsqueeze(-1), out, torch.zeros_like(out))
        return dist_all_reduce(out, group=self.tp_group)


class _Headless(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def get_output_embeddings(self):
        return None


def _release_linear_weights(mods: list[torch.nn.Linear]) -> None:
    """Replace source linear weights with zero-byte meta placeholders preserving shape and dtype."""
    for m in mods:
        if not m.weight.is_meta:
            m.weight = torch.nn.Parameter(
                torch.empty(m.weight.shape, dtype=m.weight.dtype, device="meta"),
                requires_grad=False,
            )


def _merge_linears(mods: list[torch.nn.Linear], *, release: bool = True) -> torch.Tensor:
    if any(m.weight.is_meta for m in mods):
        raise ValueError("Cannot merge already-released meta linear weights")
    merged = torch.cat([m.weight.data for m in mods], dim=0).contiguous()
    if release:
        _release_linear_weights(mods)
    return merged


def _normalize_tp(
    tp: tuple[int, int] | None,
    tp_rank: int | None,
    tp_size: int | None,
) -> tuple[int, int] | None:
    if tp is None and tp_size is None:
        if tp_rank is not None:
            raise ValueError(f"tp_rank={tp_rank} provided without tp_size or tp")
        return None
    if tp is None:
        assert tp_size is not None
        if tp_size < 1:
            raise ValueError(f"tp_size must be >= 1, got {tp_size}")
        if tp_size > 1 and tp_rank is None:
            raise ValueError(f"tp_rank is required when tp_size={tp_size} > 1")
        tp = (0 if tp_rank is None else tp_rank, tp_size)
    rank, size = int(tp[0]), int(tp[1])
    if size < 1:
        raise ValueError(f"tp_size must be >= 1, got {size}")
    if not (0 <= rank < size):
        raise ValueError(f"tp_rank ({rank}) must satisfy 0 <= tp_rank < tp_size ({size})")
    return (rank, size) if size > 1 else None


class Qwen35Tpu(_FlideBackbone):
    """TorchTPU implementation of Flide's Qwen3.5 backbone."""

    model_types: ClassVar[tuple[str, ...]] = ("qwen3_5", "qwen3_5_text")
    block_attention: ClassVar[bool] = True
    prefix_attention: ClassVar[bool] = True
    session_states: ClassVar[bool] = False
    midloop = None

    @classmethod
    def load(
        cls,
        model_dir: str,
        device: str = "tpu:0",
        dtype: str = "bfloat16",
        vision: bool | None = None,
        enable_vision: bool | None = None,
        quantize: str | None = None,
        tp: tuple[int, int] | None = None,
        tp_rank: int | None = None,
        tp_size: int | None = None,
        tp_group: Any = None,
        cuda_graphs: bool = True,
        **options,
    ) -> "Qwen35Tpu":
        import transformers
        from transformers.initialization import no_init_weights

        tp = _normalize_tp(tp, tp_rank, tp_size)

        dev = resolve_device(device)
        torch_dtype = getattr(torch, dtype)
        if is_tpu_device(dev):
            configure_dynamo_for_tpu(cache_limit=64)

        config = transformers.AutoConfig.from_pretrained(model_dir, local_files_only=True)
        archs = getattr(config, "architectures", None) or []
        headless = "Qwen3_5Model" in archs or "Qwen3_5TextModel" in archs
        vis_req = enable_vision if enable_vision is not None else vision
        use_vision = is_vision_enabled(vis_req, config=config)

        if headless:
            arch = getattr(transformers, "Qwen3_5Model" if "Qwen3_5Model" in archs else "Qwen3_5TextModel")
            cfg = config
            key_map = []
            skip = ("mtp.",) if use_vision else ("mtp.", "visual.", "model.visual.")
        elif use_vision and hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
            arch = getattr(transformers, "Qwen3_5ForConditionalGeneration")
            cfg = config
            key_map = []
            skip = ("mtp.",)
        else:
            arch = getattr(transformers, "Qwen3_5ForCausalLM")
            cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
            key_map = [(r"^model\.language_model\.", "model.")]
            skip = ("model.visual.", "visual.", "mtp.")

        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch_dtype)
        try:
            with no_init_weights(), torch.device("meta"):
                model = arch(cfg)
        finally:
            torch.set_default_dtype(prev_dtype)

        text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        layer_types = list(text_cfg.layer_types)

        if quantize not in (None, "fp8"):
            raise ValueError(f"flide-torchtpu supports quantize=None or 'fp8', got {quantize!r}")

        # Shard embed_tokens across TP strictly on headless checkpoints (e.g. kev-27b);
        # never shard tied lm_head/embed_tokens (e.g. OneJev1.6-4B) where output_head() reads full vocab.
        shard_embed = bool(headless and tp is not None and tp[1] > 1)
        fp8_store, _ = load_qwen35_weights(
            model,
            model_dir,
            dev,
            torch_dtype,
            key_map=key_map,
            skip=skip,
            tp=tp,
            layer_types=layer_types,
            quantize_fp8=(quantize == "fp8"),
            shard_embed=shard_embed,
        )
        if headless:
            model = _Headless(model)
        model.eval()
        names = {id(m): n for n, m in model.named_modules()}
        return cls(
            model,
            device=dev,
            dtype=torch_dtype,
            compile_graphs=bool(cuda_graphs),
            quantize=quantize,
            fp8_store=(fp8_store, names) if fp8_store else None,
            tp=tp,
            tp_group=tp_group,
            sharded_embed=shard_embed,
            enable_vision=use_vision,
            **options,
        )

    def __init__(
        self,
        causal_lm: torch.nn.Module,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        compile_graphs: bool = True,
        quantize: str | None = None,
        fp8_store: tuple[dict, dict] | None = None,
        tp: tuple[int, int] | None = None,
        tp_rank: int | None = None,
        tp_size: int | None = None,
        tp_group: Any = None,
        sharded_embed: bool = False,
        experimental_prefix_tree: bool | None = None,
        session_mark_dtype: str | None = None,
        batch_invariant: bool = False,
        radix_budget_bytes: int | None = None,
        radix_max_pages: int | None = None,
        vision_tower: TpuVisionTower | None = None,
        enable_vision: bool | None = None,
        **_,
    ):
        self.causal_lm = causal_lm
        inner = causal_lm.model
        self.vlm = inner if hasattr(inner, "visual") else None
        self.lm = inner.language_model if self.vlm is not None else inner
        self.config = self.lm.config
        self.layers = self.lm.layers[: self.config.num_hidden_layers]
        self.num_layers = len(self.layers)
        self.layer_types = list(self.config.layer_types)

        p0 = next(p for p in causal_lm.parameters() if not p.is_meta)
        self.device = device or p0.device
        self.dtype = dtype or p0.dtype
        self.compile_graphs = compile_graphs
        self.tp = _normalize_tp(tp, tp_rank, tp_size)
        self.tp_group = tp_group if self.tp is not None else None
        self.sharded_embed = bool(sharded_embed and self.tp is not None)
        if self.sharded_embed:
            out_emb = causal_lm.get_output_embeddings() if hasattr(causal_lm, "get_output_embeddings") else None
            if out_emb is not None and getattr(self.config, "tie_word_embeddings", True):
                raise ValueError("sharded_embed is only supported for headless or untied checkpoints")
            rank, _ = self.tp
            local_vocab = int(self.lm.embed_tokens.weight.shape[0])
            self.lm.embed_tokens = TpuVocabParallelEmbedding(
                self.lm.embed_tokens.weight.data,
                vocab_start=rank * local_vocab,
                vocab_end=(rank + 1) * local_vocab,
                tp_group=self.tp_group,
            )
        self.fp8 = False
        self._graphs = None
        if vision_tower is not None:
            self.vision_tower: TpuVisionTower | None = vision_tower
        elif self.vlm is not None and is_vision_enabled(enable_vision):
            self.vision_tower = TpuVisionTower.from_hf_visual(self.vlm.visual)
        else:
            self.vision_tower = None
        self._vision_embedding_cache: VisionEmbeddingCache = (
            self.vision_tower.embedding_cache if self.vision_tower is not None else VisionEmbeddingCache()
        )
        flide_batch_inv = False
        flide_exp_tree = False
        flide_mark_dtype: str | None = None
        try:
            from flide import settings as flide_settings
            flide_batch_inv = bool(getattr(flide_settings, "batch_invariant", False))
            flide_exp_tree = bool(getattr(flide_settings, "experimental_prefix_tree", False))
            flide_mark_dtype = getattr(flide_settings, "session_mark_dtype", None)
        except ImportError:
            pass
        self.batch_invariant = bool(batch_invariant) or flide_batch_inv
        self.experimental_prefix_tree = (
            bool(experimental_prefix_tree)
            if experimental_prefix_tree is not None
            else (is_prefix_tree_enabled() or flide_exp_tree)
        )
        eff_mark_dtype = session_mark_dtype
        if eff_mark_dtype is None and "FLIDE_TPU_SESSION_MARK_DTYPE" not in os.environ and flide_mark_dtype is not None:
            eff_mark_dtype = flide_mark_dtype
        self.session_mark_dtype = resolve_session_mark_dtype(
            eff_mark_dtype,
            batch_invariant=self.batch_invariant,
            experimental_prefix_tree=self.experimental_prefix_tree,
        )
        self._radix_budget_bytes = radix_budget_bytes
        self._radix_max_pages = radix_max_pages
        self.radix_arena: TPURadixKVArena | None = None

        self._prepare_weights(fp8_store=fp8_store, quantize=quantize)
        if self.experimental_prefix_tree:
            self.init_radix_arena()

    def _prepare_weights(
        self,
        *,
        fp8_store: tuple[dict, dict] | None,
        quantize: str | None,
    ) -> None:
        self._w: list[dict[str, Any]] = []
        store, names = fp8_store if fp8_store is not None else ({}, {})

        def _get_fp8(mods: list[torch.nn.Linear], tail_mods: list[torch.nn.Linear] | None = None) -> TpuFp8Weight:
            qs, ss = zip(*(store.pop(names[id(m)] + ".weight") for m in mods))
            _release_linear_weights(mods)
            tail = torch.cat([m.weight.data for m in tail_mods], dim=0) if tail_mods else None
            if tail_mods:
                _release_linear_weights(tail_mods)
            return TpuFp8Weight(torch.cat(qs, dim=0), torch.cat(ss, dim=0), tail, self.dtype)

        for i, layer in enumerate(self.layers):
            mlp = layer.mlp
            inter = mlp.gate_proj.weight.shape[0]
            if fp8_store is not None:
                w: dict[str, Any] = {
                    "gate_up": _get_fp8([mlp.gate_proj, mlp.up_proj]),
                    "inter": inter,
                    "down": _get_fp8([mlp.down_proj]),
                }
            else:
                w = {
                    "gate_up": _merge_linears([mlp.gate_proj, mlp.up_proj]),
                    "inter": inter,
                    "down": mlp.down_proj.weight.data,
                }

            if self.layer_types[i] == "linear_attention":
                m = layer.linear_attn
                if fp8_store is not None:
                    w["in"] = _get_fp8([m.in_proj_qkv, m.in_proj_z], tail_mods=[m.in_proj_b, m.in_proj_a])
                    w["out"] = _get_fp8([m.out_proj])
                else:
                    w["in"] = _merge_linears([m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a])
                    w["out"] = m.out_proj.weight.data
                w["conv_w"] = m.conv1d.weight.data.contiguous()  # [conv_dim, 1, K]
                w["conv_b"] = m.conv1d.bias.data.contiguous() if m.conv1d.bias is not None else None
                w["A_log"] = m.A_log.data.float().contiguous()
                w["dt_bias"] = m.dt_bias.data.float().contiguous()
                w["gdn_dims"] = (m.num_k_heads, m.num_v_heads, m.head_k_dim, m.head_v_dim, m.key_dim, m.value_dim)
                if is_tpu_device(self.device):
                    use_pallas = has_vllm_torchtpu_gdn() and w["conv_b"] is None
                    w["gdn_op"] = get_tpu_gdn_op(
                        m.num_k_heads, m.num_v_heads, m.head_k_dim, m.head_v_dim,
                        int(w["conv_w"].shape[-1]), use_pallas,
                    )
                    if self.experimental_prefix_tree and w["conv_b"] is None:
                        w["gdn_tree_op"] = get_tpu_gdn_tree_level_op(
                            m.num_k_heads, m.num_v_heads, m.head_k_dim, m.head_v_dim,
                            int(w["conv_w"].shape[-1]),
                            mark_dtype=self.session_mark_dtype,
                            donate_pools=False,
                        )
                        w["gdn_tree_op_compiled"] = get_tpu_gdn_tree_level_op(
                            m.num_k_heads, m.num_v_heads, m.head_k_dim, m.head_v_dim,
                            int(w["conv_w"].shape[-1]),
                            mark_dtype=self.session_mark_dtype,
                            donate_pools=True,
                        )
            else:
                m = layer.self_attn
                hd = m.head_dim
                heads = (m.q_proj.weight.shape[0] // (2 * hd), m.k_proj.weight.shape[0] // hd, hd)
                if fp8_store is not None:
                    w["qkv"] = _get_fp8([m.q_proj, m.k_proj, m.v_proj])
                    w["o"] = _get_fp8([m.o_proj])
                else:
                    w["qkv"] = _merge_linears([m.q_proj, m.k_proj, m.v_proj])
                    w["o"] = m.o_proj.weight.data
                w["heads"] = heads
                w["scaling"] = float(getattr(m, "scaling", hd ** -0.5))
                if is_tpu_device(self.device):
                    nh, nkv, hd = w["heads"]
                    w["attn_op"] = get_tpu_fork_attn_op(nh, nkv, hd, w["scaling"])
                    if self.experimental_prefix_tree:
                        w["paged_attn_op"] = get_tpu_paged_3span_attn_op(nh, nkv, hd, w["scaling"])

            if quantize == "fp8" and fp8_store is None:
                for key in ("gate_up", "down", "in", "out", "qkv", "o"):
                    if key in w and isinstance(w[key], torch.Tensor):
                        tail = 2 * layer.linear_attn.num_v_heads if key == "in" else 0
                        w[key] = TpuFp8Weight.from_weight(w[key], tail_rows=tail)
                _release_linear_weights([mlp.down_proj])
                if self.layer_types[i] == "linear_attention":
                    _release_linear_weights([layer.linear_attn.out_proj])
                else:
                    _release_linear_weights([layer.self_attn.o_proj])

            if self.tp is not None:
                for key in ("down", "out", "o"):
                    if key in w:
                        w[key] = TpuRowParallel(w[key], tp_group=self.tp_group)

            self._w.append(w)

        if quantize == "fp8" or fp8_store is not None:
            self.fp8 = True
        gc.collect()

    def output_head(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        head = self.causal_lm.get_output_embeddings()
        if head is None:
            raise ValueError("this checkpoint has no output head")
        return head.weight, getattr(head, "bias", None)

    def _vision_kinds(self) -> tuple[tuple[str, str, int], ...]:
        cfg = self.vlm.config if self.vlm is not None else self.config
        img_tok = int(getattr(cfg, "image_token_id", 151655))
        vid_tok = int(getattr(cfg, "video_token_id", 151656))
        return (
            ("pixel_values", "image_grid_thw", img_tok),
            ("pixel_values_videos", "video_grid_thw", vid_tok),
        )

    def vision_token_ids(self) -> set[int]:
        """Placeholder token IDs replaced by vision tower embeddings."""
        return {tok for _, _, tok in self._vision_kinds()}

    @staticmethod
    def _carries_vision(v: dict[str, Any], pix: str) -> bool:
        return (
            v.get(pix) is not None
            or v.get(pix + "_u8") is not None
            or (pix == "pixel_values" and v.get("pixel_images_u8") is not None)
        )

    def vision_positions(self, ids: list[int], vision: dict[str, Any]) -> tuple[torch.Tensor, int]:
        """Compute `[3, P]` M-RoPE positions and post-prefix offset for a multimodal prefix."""
        merge = (
            self.vision_tower.spatial_merge_size
            if self.vision_tower is not None
            else int(getattr(getattr(self.vlm, "config", None), "vision_config", None).spatial_merge_size)
            if (self.vlm is not None and getattr(getattr(self.vlm, "config", None), "vision_config", None) is not None)
            else 2
        )
        types = vision.get("mm_token_type_ids")
        if types is not None:
            types_arr = np.asarray(types).reshape(-1)
        else:
            img_tok, vid_tok = self._vision_kinds()[0][2], self._vision_kinds()[1][2]
            ids_arr = np.asarray(ids, dtype=np.int64)
            types_arr = np.where(ids_arr == img_tok, 1, np.where(ids_arr == vid_tok, 2, 0))
        return mrope_positions(types_arr, vision.get("image_grid_thw"), vision.get("video_grid_thw"), merge)

    def vision_embedding_cache(self) -> VisionEmbeddingCache:
        """Return the backbone's bounded `VisionEmbeddingCache` (matches `Flide`'s callable contract)."""
        return self._vision_embedding_cache

    @staticmethod
    def _expand_grid_for_spans(grid: torch.Tensor, n_spans: int, *, is_video: bool) -> torch.Tensor:
        """Expand `(T, H, W)` video grid rows into `T` single-frame `(1, H, W)` rows when spans are per-frame."""
        if not is_video or grid.shape[0] == 0:
            return grid
        total_frames = sum(int(row[0]) for row in grid.tolist())
        if n_spans == total_frames and n_spans != int(grid.shape[0]):
            rows = [[1, int(h), int(w)] for t, h, w in grid.tolist() for _ in range(int(t))]
            return torch.tensor(rows, dtype=torch.long, device=grid.device)
        return grid

    @torch.inference_mode()
    def encode_vision(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        visions: list[dict[str, Any]],
        *,
        host_ids: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Replace image/video placeholder embeddings in `h` using `self.vision_tower` + `VisionEmbeddingCache`."""
        if self.vision_tower is None:
            raise ValueError("this Qwen35Tpu backbone was loaded without a vision tower")
        out_h = h
        kind_digest_offsets = [0 for _ in visions]
        for pix, grid_key, token_id in self._vision_kinds():
            is_video = pix == "pixel_values_videos"
            feat_parts: list[torch.Tensor] = []
            for vi, v in enumerate(visions):
                if not self._carries_vision(v, pix):
                    continue
                pv = resolve_pixels_tensor(v, pix, self.vision_tower.device)
                gr = torch.as_tensor(v[grid_key], dtype=torch.long)
                digests_all = v.get("media_digests")
                d_off = kind_digest_offsets[vi]
                if is_video and digests_all is not None:
                    total_frames = sum(int(row[0]) for row in gr.tolist())
                    if len(digests_all) - d_off >= total_frames and total_frames != int(gr.shape[0]):
                        gr = self._expand_grid_for_spans(gr, total_frames, is_video=True)
                n_items = int(gr.shape[0])
                digests = digests_all[d_off : d_off + n_items] if digests_all is not None else None
                kind_digest_offsets[vi] = d_off + n_items
                emb = self.vision_tower.encode_images_cached(pv, gr, media_digests=digests)
                feat_parts.append(emb.to(device=out_h.device, dtype=out_h.dtype))
            if not feat_parts:
                continue
            feats = torch.cat(feat_parts, dim=0)
            if host_ids is not None:
                ph_pos = [idx for idx, tok in enumerate(host_ids) if tok == token_id]
                if len(ph_pos) != feats.shape[0]:
                    raise ValueError(f"{len(ph_pos)} placeholder tokens for {feats.shape[0]} vision features")
                ph_idx = torch.tensor(ph_pos, dtype=torch.long, device=out_h.device)
            else:
                ph_idx = torch.nonzero(ids == token_id, as_tuple=False).squeeze(-1).long()
                if int(ph_idx.shape[0]) != feats.shape[0]:
                    raise ValueError(f"{int(ph_idx.shape[0])} placeholder tokens for {feats.shape[0]} vision features")
            out_h = out_h.clone()
            out_h.index_copy_(0, ph_idx, feats)
        return out_h

    def max_safe_flat_tokens(self) -> int | None:
        """Return a VMEM-safe per-round flat token cap for high-head-count models (e.g. 48-head 27B)."""
        env_cap = os.environ.get("FLIDE_TPU_MAX_FLAT_TOKENS", "").strip()
        if env_cap:
            val = int(env_cap)
            if val < 1:
                raise ValueError(f"FLIDE_TPU_MAX_FLAT_TOKENS must be >= 1, got {val}")
            return val
        if not is_tpu_device(self.device):
            return None
        gdn_layers = [w for lt, w in zip(self.layer_types, self._w) if lt == "linear_attention"]
        if gdn_layers:
            _, n_v, _, _, _, _ = gdn_layers[0]["gdn_dims"]
            if int(n_v) >= 48:
                return 8192
        return None

    def init_radix_arena(
        self,
        *,
        max_pages: int | None = None,
        budget_bytes: int | None = None,
        max_marks: int | None = None,
        allocate_buffers: bool = True,
    ) -> TPURadixKVArena:
        """Create and attach an opt-in `TPURadixKVArena` sized for this backbone's layers."""
        if not self.experimental_prefix_tree:
            raise RuntimeError(
                "Experimental prefix tree is disabled; set FLIDE_TPU_PREFIX_TREE=1 or "
                "pass experimental_prefix_tree=True"
            )
        attn_layers = [w for lt, w in zip(self.layer_types, self._w) if lt != "linear_attention"]
        gdn_layers = [w for lt, w in zip(self.layer_types, self._w) if lt == "linear_attention"]
        if not attn_layers:
            raise ValueError("Cannot initialize TPURadixKVArena: backbone has no full-attention layers")
        _, nkv, hd = attn_layers[0]["heads"]
        gdn_kw: dict[str, Any] = {}
        if gdn_layers:
            n_kq, n_v, d_k, d_v, kd, vd = gdn_layers[0]["gdn_dims"]
            del n_kq
            gdn_kw = {
                "num_gdn_layers": len(gdn_layers),
                "gdn_num_v_heads": n_v,
                "gdn_head_k_dim": d_k,
                "gdn_head_v_dim": d_v,
                "gdn_conv_dim": 2 * kd + vd,
                "gdn_conv_kernel": int(gdn_layers[0]["conv_w"].shape[-1]),
            }
        eff_max_pages = max_pages if max_pages is not None else self._radix_max_pages
        eff_budget = budget_bytes if budget_bytes is not None else self._radix_budget_bytes
        if eff_max_pages is None and eff_budget is None:
            env_gb = os.environ.get("FLIDE_TPU_RADIX_BUDGET_GB", "").strip()
            if env_gb:
                gb = float(env_gb)
                if gb <= 0:
                    raise ValueError(f"FLIDE_TPU_RADIX_BUDGET_GB must be > 0, got {env_gb!r}")
                eff_budget = int(gb * (2 ** 30))
            elif is_tpu_device(self.device):
                eff_budget = int(4.0 * (2 ** 30))  # 4 GiB default on TPU (safe for 27B)
            else:
                # Safe compact default on CPU (16 MiB, or >= 4 pages + 2 marks + dump slots)
                kv_elem = torch.tensor([], dtype=self.dtype).element_size()
                kv_pb = len(attn_layers) * 2 * nkv * TPU_PAGE * hd * kv_elem
                mk_b = 0
                if gdn_kw:
                    rec_elem = 4 if self.session_mark_dtype == "fp32" else 2
                    mk_b = gdn_kw["num_gdn_layers"] * (
                        gdn_kw["gdn_num_v_heads"] * gdn_kw["gdn_head_k_dim"] * gdn_kw["gdn_head_v_dim"] * rec_elem
                        + max(gdn_kw["gdn_conv_kernel"] - 1, 0) * gdn_kw["gdn_conv_dim"] * 4
                    )
                min_cpu_budget = 5 * kv_pb + 3 * mk_b
                eff_budget = max(16 * (2 ** 20), min_cpu_budget)
        self.radix_arena = TPURadixKVArena(
            num_attn_layers=len(attn_layers),
            num_kv_heads=nkv,
            head_dim=hd,
            max_pages=eff_max_pages,
            budget_bytes=eff_budget,
            kv_dtype=self.dtype,
            max_marks=max_marks,
            mark_dtype=self.session_mark_dtype,
            batch_invariant=self.batch_invariant,
            device=self.device,
            allocate_buffers=allocate_buffers,
            **gdn_kw,
        )
        return self.radix_arena

    def radix_apply_step_plan(self, plan_or_flat: StepPlan | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Worker-rank lockstep hook: apply Rank-0's broadcast `StepPlan` to `self.radix_arena`."""
        if not self.experimental_prefix_tree:
            raise RuntimeError("Experimental prefix tree is disabled")
        if self.radix_arena is None:
            self.init_radix_arena()
        assert self.radix_arena is not None
        plan = StepPlan.from_flat_int32(plan_or_flat) if isinstance(plan_or_flat, np.ndarray) else plan_or_flat
        return self.radix_arena.apply_step_plan(plan)

    @staticmethod
    def _select_tree_p_bucket(n_pages: int) -> int:
        for p in _TREE_P_BUCKETS:
            if p >= n_pages:
                return p
        p = _TREE_P_BUCKETS[-1]
        while p < n_pages:
            p *= 2
        return p

    def forward_tree_tensors(
        self,
        ids: torch.Tensor,            # [T_bucket] int32
        pos: torch.Tensor,            # [T_bucket] int32
        ranges: torch.Tensor,         # [6, T_bucket] int32
        page_table: torch.Tensor,     # [P_bucket] int32
        kv_write_idx: torch.Tensor,   # [T_bucket] int32 (0 = dump slot 0; >=128 = phys_page*128 + slot)
        lvl_seg_cu: torch.Tensor,     # [4, S_MAX + 1] int32
        lvl_seg_lens: torch.Tensor,   # [4, S_MAX] int32
        lvl_n_segs: torch.Tensor,     # [4, 1] int32
        lvl_read_idx: torch.Tensor,   # [4, S_MAX] int32
        lvl_write_idx: torch.Tensor,  # [4, S_MAX] int32
        lvl_skip_wb: torch.Tensor,    # [4, S_MAX] bool
        reads: torch.Tensor,          # [R_MAX] int32
        *,
        inputs_embeds: torch.Tensor | None = None,
        pos3: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pure-tensor static-bucket compiled body for 3-level prefix-tree execution over `self.radix_arena`."""
        arena = self.radix_arena
        assert arena is not None
        T_bucket = inputs_embeds.shape[0] if inputs_embeds is not None else ids.shape[0]
        kv_write_long = kv_write_idx.long()
        is_compiling = bool(getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)())

        h = inputs_embeds if inputs_embeds is not None else self.lm.embed_tokens(ids.long())
        if pos3 is not None:
            rope_pos3 = pos3.long().view(3, 1, T_bucket)
        else:
            rope_pos3 = pos.long().view(1, 1, T_bucket).expand(3, 1, T_bucket)
        cos, sin = self.lm.rotary_emb(h.unsqueeze(0), rope_pos3)
        cos, sin = cos[0], sin[0]

        x = rms_norm(h, self.layers[0].input_layernorm.weight, self.layers[0].input_layernorm.eps)
        attn_idx = 0
        gdn_idx = 0
        active_levels = (
            range(4)
            if is_compiling
            else [lv for lv in range(4) if int(lvl_n_segs[lv].item()) > 0]
        )
        for i in range(self.num_layers):
            layer = self.layers[i]
            w = self._w[i]
            if self.layer_types[i] == "linear_attention":
                m = layer.linear_attn
                n_kq, n_v, d_k, d_v, kd, vd = w["gdn_dims"]
                cd = 2 * kd + vd
                p = mm(x, w["in"])
                qkv = p[:, :cd]
                z = p[:, cd : cd + vd]
                b = p[:, cd + vd : cd + vd + n_v]
                a = p[:, cd + vd + n_v :]
                cp = arena.conv_pools[gdn_idx]
                rp = arena.rec_pools[gdn_idx]
                gdn_op = w.get("gdn_tree_op_compiled") if is_compiling else w.get("gdn_tree_op")
                o = torch.zeros(T_bucket, n_v, d_v, dtype=qkv.dtype, device=qkv.device)
                for lv in active_levels:
                    o, cp, rp = gdn_tree_level_step(
                        qkv, b, a, w["conv_w"], w["conv_b"], w["A_log"], w["dt_bias"],
                        cp, rp,
                        lvl_seg_cu[lv], lvl_seg_lens[lv], lvl_n_segs[lv],
                        lvl_read_idx[lv], lvl_write_idx[lv],
                        n_kq, n_v, d_k, d_v,
                        skip_writeback=lvl_skip_wb[lv],
                        mark_dtype=self.session_mark_dtype,
                        out=o,
                        tpu_op=gdn_op,
                    )
                y = gated_rms(o, z, m.norm.weight, m.norm.variance_epsilon)
                d = mm(y, w["out"])
                gdn_idx += 1
            else:
                m = layer.self_attn
                nh, nkv, hd = w["heads"]
                p = mm(x, w["qkv"])
                qg = p[:, : nh * 2 * hd].view(T_bucket, nh, 2 * hd)
                q, gate = qg[..., :hd], qg[..., hd:]
                k = p[:, nh * 2 * hd : nh * 2 * hd + nkv * hd].view(T_bucket, nkv, hd)
                v = p[:, nh * 2 * hd + nkv * hd :].view(T_bucket, nkv, hd)
                q, k = qk_norm_rope(q, k, cos, sin, m.q_norm.weight, m.k_norm.weight, m.q_norm.eps)
                k_pool = arena.k_pools[attn_idx]
                v_pool = arena.v_pools[attn_idx]
                k_pool.view(nkv, -1, hd).index_copy_(1, kv_write_long, k.to(k_pool.dtype).permute(1, 0, 2))
                v_pool.view(nkv, -1, hd).index_copy_(1, kv_write_long, v.to(v_pool.dtype).permute(1, 0, 2))
                o = paged_3span_attention(
                    q,
                    k_pool,
                    v_pool,
                    page_table,
                    ranges,
                    w["scaling"],
                    tpu_op=w.get("paged_attn_op"),
                )
                d = mm(gate_out(o, gate), w["o"])
                attn_idx += 1

            h, x_mlp = add_rms(h, d, layer.post_attention_layernorm.weight, layer.post_attention_layernorm.eps)
            d_mlp = mm(swiglu(mm(x_mlp, w["gate_up"]), w["inter"]), w["down"])
            if i + 1 < self.num_layers:
                n_next = self.layers[i + 1].input_layernorm
                h, x = add_rms(h, d_mlp, n_next.weight, n_next.eps)
            else:
                h = (h.float() + d_mlp.float()).to(h.dtype)

        h_reads = h.index_select(0, reads.long())
        return rms_norm(h_reads, self.lm.norm.weight, self.lm.norm.eps)

    @staticmethod
    def _find_contiguous_spans(tokens: Sequence[int], target_id: int) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        in_span = False
        start = 0
        for idx, tok in enumerate(tokens):
            if tok == target_id:
                if not in_span:
                    start = idx
                    in_span = True
            elif in_span:
                spans.append((start, idx))
                in_span = False
        if in_span:
            spans.append((start, len(tokens)))
        return spans

    def _iter_vision_span_items(
        self,
        prefix: Sequence[int],
        vision_dict: dict[str, Any],
    ):
        """Yield `(pix, lo, hi, p_off, pc, grid_row_1x3, digest_or_None)` across image & video kinds."""
        digests_all = vision_dict.get("media_digests")
        digest_offset = 0
        for pix, grid_key, tok_id in self._vision_kinds():
            if not self._carries_vision(vision_dict, pix):
                continue
            is_video = pix == "pixel_values_videos"
            spans = self._find_contiguous_spans(prefix, tok_id)
            raw_grid = torch.as_tensor(vision_dict[grid_key], dtype=torch.long)
            grid = self._expand_grid_for_spans(raw_grid, len(spans), is_video=is_video)
            p_off = 0
            for idx, (lo, hi) in enumerate(spans):
                if idx >= int(grid.shape[0]):
                    break
                t_i, h_i, w_i = (int(v) for v in grid[idx].tolist())
                pc = t_i * h_i * w_i
                d_idx = digest_offset + idx
                d_i = digests_all[d_idx] if (digests_all is not None and d_idx < len(digests_all)) else None
                yield pix, lo, hi, p_off, pc, grid[idx : idx + 1], d_i
                p_off += pc
            digest_offset += int(grid.shape[0])

    def _has_cached_vision_for_pos(
        self,
        prefix: Sequence[int],
        vision_dict: dict[str, Any],
        cut_pos: int,
    ) -> bool:
        """True iff the vision item straddling `cut_pos` is currently resident in `VisionEmbeddingCache`."""
        if self.vision_tower is None:
            return False
        px_cache: dict[str, torch.Tensor] = {}
        for pix, lo, hi, p_off, pc, grid_row, d_i in self._iter_vision_span_items(prefix, vision_dict):
            if lo < cut_pos < hi:
                if d_i is not None:
                    d_bytes = bytes(d_i)
                else:
                    if pix not in px_cache:
                        px_cache[pix] = resolve_pixels_tensor(vision_dict, pix, torch.device("cpu"))
                    d_bytes = _make_media_digest(px_cache[pix][p_off : p_off + pc], grid_row)
                g_tup = tuple(int(v) for v in grid_row[0].tolist())
                return self.vision_tower.has_cached_embedding(d_bytes, g_tup)
        return True

    def _derive_auto_media_keys_128(
        self,
        prefix: Sequence[int],
        vision_dict: dict[str, Any],
    ) -> tuple[bytes | None, ...]:
        """Derive per-128-token block salts from vision spans + image/video digests when caller omitted `media_keys`."""
        import hashlib

        n_pages = len(prefix) // TPU_PAGE
        if n_pages == 0:
            return ()
        per_page: list[list[bytes]] = [[] for _ in range(n_pages)]
        px_cache: dict[str, torch.Tensor] = {}
        for pix, lo, hi, p_off, pc, grid_row, d_i in self._iter_vision_span_items(prefix, vision_dict):
            if d_i is not None:
                d_bytes = bytes(d_i)
            else:
                if pix not in px_cache:
                    px_cache[pix] = resolve_pixels_tensor(vision_dict, pix, torch.device("cpu"))
                d_bytes = _make_media_digest(px_cache[pix][p_off : p_off + pc], grid_row)
            b0 = lo // TPU_PAGE
            b1 = min((hi - 1) // TPU_PAGE + 1, n_pages)
            for b in range(b0, b1):
                per_page[b].append(d_bytes)

        out: list[bytes | None] = []
        for items in per_page:
            if not items:
                out.append(None)
            elif len(items) == 1:
                out.append(items[0])
            else:
                h = hashlib.blake2b(digest_size=16)
                for it in items:
                    h.update(it)
                out.append(h.digest())
        return tuple(out)

    def _scatter_segment_vision_embeds(
        self,
        h_emb: torch.Tensor,
        tok_start: int,
        seg_pos_start: int,
        seg_len: int,
        prefix: Sequence[int],
        vision_dict: dict[str, Any],
    ) -> None:
        """Write cached or freshly computed vision embeddings (with mid-image tail slicing) into `h_emb`."""
        if self.vision_tower is None or seg_len <= 0:
            return
        seg_pos_end = seg_pos_start + seg_len
        px_cache: dict[str, torch.Tensor] = {}
        for pix, lo, hi, p_off, pc, grid_row, d_i in self._iter_vision_span_items(prefix, vision_dict):
            ov_lo = max(seg_pos_start, lo)
            ov_hi = min(seg_pos_end, hi)
            if ov_lo < ov_hi:
                if pix not in px_cache:
                    px_cache[pix] = resolve_pixels_tensor(vision_dict, pix, self.vision_tower.device)
                emb_slice = self.vision_tower.encode_images_cached(
                    px_cache[pix][p_off : p_off + pc],
                    grid_row,
                    media_digests=[d_i],
                    row_slices=[(ov_lo - lo, ov_hi - lo)],
                )
                dst_s = tok_start + (ov_lo - seg_pos_start)
                dst_e = tok_start + (ov_hi - seg_pos_start)
                h_emb[dst_s:dst_e].copy_(emb_slice.to(device=h_emb.device, dtype=h_emb.dtype))

    @torch.inference_mode()
    def forward_tree(
        self,
        reqs: list,
        *,
        flat_ladder: tuple[int, ...] = _DEFAULT_FLAT_LADDER,
        s_max: int = 256,
        r_max: int = 1024,
        step_fn: Any = None,
        media_step_fn: Any = None,
        vision: Sequence[dict[str, Any] | None] | None = None,
        positions: Sequence[Any] | None = None,
        media_keys: Sequence[Any] | None = None,
        media_key_page_size: int = 64,
    ) -> torch.Tensor | None:
        """Live 3-level prefix-tree execution using `TPURadixKVArena`, `paged_3span_attention`, and `gdn_tree_level_step`.

        Supports both pure text requests and multimodal requests (`vision` + M-RoPE `pos3` +
        `media_keys` re-bucketed from Flide's 64-token pages to `TPU_PAGE=128` + `VisionEmbeddingCache`
        with mid-image tail slicing).
        Pads all device tensors to static `(T_bucket, P_bucket, S_MAX, R_MAX)` buckets so TPU
        execution runs through a compiled XLA graph without per-request recompilation.
        Returns `None` to fall back cleanly to flat graphs when requests are non-causal,
        exceed bucket limits, or cannot fit in the arena.
        """
        if not self.experimental_prefix_tree or not reqs:
            return None
        if self.radix_arena is None:
            self.init_radix_arena()
        arena = self.radix_arena
        if arena is None or not arena.k_pools or (arena.num_gdn_layers > 0 and not arena.rec_pools):
            return None

        # Normalize request tuples and extract optional multimodal metadata (vision, pos3, offset, media_keys)
        norm_items: list[tuple[list[int], list[list[int]], list[tuple[int, ...]] | None, tuple[int, ...] | None]] = []
        req_vision_list: list[dict[str, Any] | None] = []
        req_pos3_list: list[torch.Tensor | None] = []
        req_offset_list: list[int] = []
        req_mk128_list: list[tuple[bytes | None, ...] | None] = []
        req_img_spans_list: list[list[tuple[int, int]]] = []
        vis_tok_ids = self.vision_token_ids()

        for j, req in enumerate(reqs):
            if len(req) > 3 and req[3]:  # Non-causal block / prefix bidirectional attention
                return None
            pre = list(req[0])
            sufs = [list(s) for s in req[1]]
            spots = req[4] if len(req) > 4 else None

            # Parse req[2] vision payload: None | dict | (vision_dict, pos3, offset[, media_keys])
            v_dict: dict[str, Any] | None = None
            v_pos3: Any = None
            v_off: int = 0
            v_mk: Any = None
            raw_m = req[2] if len(req) > 2 else None
            if isinstance(raw_m, tuple) and len(raw_m) >= 3:
                v_dict, v_pos3, v_off = raw_m[0], raw_m[1], int(raw_m[2] or 0)
                if len(raw_m) >= 4:
                    v_mk = raw_m[3]
            elif isinstance(raw_m, dict):
                v_dict = raw_m
                v_pos3 = raw_m.get("positions")
                v_off = int(raw_m.get("offset", 0) or 0)
                v_mk = raw_m.get("media_keys")

            if vision is not None and j < len(vision) and vision[j] is not None:
                v_dict = vision[j]
            if positions is not None and j < len(positions) and positions[j] is not None:
                p_arg = positions[j]
                if isinstance(p_arg, tuple) and len(p_arg) == 2:
                    v_pos3, v_off = p_arg[0], int(p_arg[1] or 0)
                else:
                    v_pos3 = p_arg
            if media_keys is not None and j < len(media_keys) and media_keys[j] is not None:
                v_mk = media_keys[j]
            elif v_mk is None and isinstance(v_dict, dict) and v_dict.get("media_keys") is not None:
                v_mk = v_dict.get("media_keys")

            if v_dict is not None and self.vision_tower is None:
                return None

            # Compute prefix M-RoPE positions BEFORE any single-branch merge so `mm_token_type_ids` matches `len(pre)`
            if v_dict is not None and v_pos3 is None:
                v_pos3, v_off = self.vision_positions(pre, v_dict)

            if len(sufs) == 0:
                if len(pre) == 0:
                    return None
                p_spots = tuple(int(a) for a in spots) if spots else (len(pre) - 1,)
                norm_items.append((pre, [], None, p_spots))
            elif len(sufs) == 1:
                if spots is None:
                    if len(sufs[0]) > 0:
                        norm_items.append((pre, sufs, [(len(sufs[0]) - 1,)], None))
                    elif len(pre) > 0:
                        norm_items.append((pre, [], None, (len(pre) - 1,)))
                    else:
                        return None
                else:
                    flat_spots = [int(a) for a in spots]
                    if len(sufs[0]) > 0 and all(a >= len(pre) for a in flat_spots):
                        norm_items.append((pre, sufs, [tuple(a - len(pre) for a in flat_spots)], None))
                    else:
                        comb = pre + sufs[0]
                        if len(comb) == 0:
                            return None
                        if v_pos3 is not None:
                            p_t = torch.as_tensor(v_pos3, dtype=torch.long).reshape(3, len(pre))
                            tail_p = torch.arange(
                                len(pre) + v_off, len(pre) + v_off + len(sufs[0]), dtype=torch.long
                            ).expand(3, -1)
                            v_pos3 = torch.cat([p_t, tail_p], dim=1)
                        pre = comb
                        norm_items.append((comb, [], None, tuple(flat_spots)))
            else:
                if spots is not None:
                    b_spots = [tuple(int(a) for a in spots[k]) for k in range(len(sufs))]
                else:
                    b_spots = [((len(s) - 1,) if len(s) > 0 else (0,)) for s in sufs]
                norm_items.append((pre, sufs, b_spots, None))

            eff_pre = norm_items[-1][0]
            pos3_t = (
                torch.as_tensor(v_pos3, dtype=torch.long).reshape(3, len(eff_pre))
                if v_pos3 is not None
                else None
            )
            n_full_128 = len(eff_pre) // TPU_PAGE
            if v_mk is not None:
                if media_key_page_size == 64:
                    mk_128: tuple[bytes | None, ...] | None = rebucket_media_keys_64_to_128(v_mk, n_full_128)
                elif isinstance(v_mk, dict):
                    mk_128 = tuple(v_mk.get(p) for p in range(n_full_128))
                else:
                    mk_seq = list(v_mk)
                    mk_128 = tuple(mk_seq[p] if p < len(mk_seq) else None for p in range(n_full_128))
            elif v_dict is not None:
                mk_128 = self._derive_auto_media_keys_128(eff_pre, v_dict)
            else:
                mk_128 = None

            spans_all: list[tuple[int, int]] = []
            if v_dict is not None:
                for tok_id in sorted(vis_tok_ids):
                    spans_all.extend(self._find_contiguous_spans(eff_pre, tok_id))
                spans_all.sort()

            req_vision_list.append(v_dict)
            req_pos3_list.append(pos3_t)
            req_offset_list.append(int(v_off))
            req_mk128_list.append(mk_128)
            req_img_spans_list.append(spans_all)

        has_multimodal = any(v is not None or p is not None for v, p in zip(req_vision_list, req_pos3_list))

        step_id = arena.step_id + 1
        trans_pages: list[int] = []
        trans_marks: list[int] = []
        has_gdn = arena.num_gdn_layers > 0
        did_insert_unwritten = False
        try:
            # Phase A: Match & pin cached prefixes for every request
            n_req = len(norm_items)
            resume_pos_list: list[int] = []
            resume_pages_list: list[tuple[int, ...]] = []
            resume_mark_list: list[int] = []
            align_end_list: list[int] = []
            pinned_nids: set[int] = set()

            for j, (pre, sufs, _, p_spots) in enumerate(norm_items):
                mk_j = req_mk128_list[j]
                m = arena.match_and_pin(pre, media_keys=mk_j, step_id=step_id)
                pinned_nids.update(m.node_ids)
                if has_gdn:
                    if m.mark_slot > 0 and m.mark_token_pos > 0:
                        r_pos = m.mark_token_pos
                        r_pages = m.matched_pages[: r_pos // TPU_PAGE]
                        r_mark = m.mark_slot
                    else:
                        r_pos, r_pages, r_mark = 0, (), DUMP_MARK_IDX
                else:
                    r_pos, r_pages, r_mark = m.matched_tokens, m.matched_pages, DUMP_MARK_IDX

                # Resolve mid-image resume cuts safely: check ACTUAL residency in VisionEmbeddingCache!
                if req_vision_list[j] is not None and r_pos > 0 and req_img_spans_list[j]:
                    vit_resident = self._has_cached_vision_for_pos(pre, req_vision_list[j], r_pos)
                    cut_pos, _ = safe_multimodal_resume_cut(
                        r_pos,
                        req_img_spans_list[j],
                        has_vit_cache=vit_resident,
                        page_size=TPU_PAGE,
                    )
                    if cut_pos < r_pos:
                        r_pos = cut_pos
                        r_pages = r_pages[: r_pos // TPU_PAGE]
                        if has_gdn:
                            if r_pos == 0:
                                r_mark = DUMP_MARK_IDX
                            else:
                                mk_sub = None if mk_j is None else mk_j[: r_pos // TPU_PAGE]
                                m_sub = arena.match(pre[:r_pos], media_keys=mk_sub)
                                if m_sub.mark_slot > 0 and m_sub.mark_token_pos > 0:
                                    r_pos = m_sub.mark_token_pos
                                    r_pages = m_sub.matched_pages[: r_pos // TPU_PAGE]
                                    r_mark = m_sub.mark_slot
                                else:
                                    r_pos, r_pages, r_mark = 0, (), DUMP_MARK_IDX

                # Ensure every requested read position stays in the live stream
                if not sufs and p_spots is not None:
                    min_r = min(p_spots)
                    if r_pos > min_r:
                        r_pos, r_pages, r_mark = 0, (), DUMP_MARK_IDX
                elif any(len(s) == 0 for s in sufs) and r_pos >= len(pre):
                    r_pos, r_pages, r_mark = 0, (), DUMP_MARK_IDX

                resume_pos_list.append(r_pos)
                resume_pages_list.append(r_pages)
                resume_mark_list.append(r_mark)
                align_end_list.append((len(pre) // TPU_PAGE) * TPU_PAGE)

            # Phase B: In-batch shared aligned root grouping (Level 0) + Level 1 aligned tail dedup
            l0_buckets: dict[tuple, list[int]] = {}
            for j, (pre, _, _, _) in enumerate(norm_items):
                r_pos = resume_pos_list[j]
                a_end = align_end_list[j]
                if a_end > r_pos:
                    first_blk = tuple(pre[r_pos : r_pos + TPU_PAGE])
                    mk_j = req_mk128_list[j]
                    first_mk = None if mk_j is None else mk_j[r_pos // TPU_PAGE]
                    bkey = (resume_pages_list[j], resume_mark_list[j], first_blk, first_mk)
                    l0_buckets.setdefault(bkey, []).append(j)

            # Level 0 segments: shared aligned roots across >=2 requests in the same batch
            l0_segs: list[dict[str, Any]] = []
            req_l0_idx: list[int | None] = [None] * n_req
            req_l1_start: list[int] = list(resume_pos_list)
            req_l1_parent_pages: list[tuple[int, ...]] = list(resume_pages_list)
            req_l1_parent_mark: list[int] = list(resume_mark_list)

            for members in l0_buckets.values():
                if len(members) < 2:
                    continue
                rep = members[0]
                r_pos = resume_pos_list[rep]
                min_blks = min((align_end_list[j] - r_pos) // TPU_PAGE for j in members)
                lcp_blks = 1
                ref_pre = norm_items[rep][0]
                ref_mk = req_mk128_list[rep]
                while lcp_blks < min_blks:
                    blk_idx = r_pos // TPU_PAGE + lcp_blks
                    s0 = r_pos + lcp_blks * TPU_PAGE
                    s1 = s0 + TPU_PAGE
                    blk = ref_pre[s0:s1]
                    ref_blk_mk = None if ref_mk is None else ref_mk[blk_idx]
                    if all(
                        norm_items[j][0][s0:s1] == blk
                        and ((None if req_mk128_list[j] is None else req_mk128_list[j][blk_idx]) == ref_blk_mk)
                        for j in members[1:]
                    ):
                        lcp_blks += 1
                    else:
                        break
                root_end = r_pos + lcp_blks * TPU_PAGE
                root_full = ref_pre[:root_end]
                mk_root = None if ref_mk is None else ref_mk[: root_end // TPU_PAGE]
                ins = arena.insert(root_full, media_keys=mk_root, save_terminal_mark=has_gdn)
                if ins.new_page_ids or ins.mark_slots:
                    did_insert_unwritten = True
                m_pin = arena.match_and_pin(root_full, media_keys=mk_root, step_id=step_id)
                pinned_nids.update(m_pin.node_ids)
                root_pages = ins.page_ids[r_pos // TPU_PAGE :]
                eff_mark = (ins.mark_slots[-1] if ins.mark_slots else m_pin.mark_slot) if has_gdn else DUMP_MARK_IDX
                # Only write back GDN mark when newly allocated (never overwrite a pre-existing mark!)
                write_mark = ins.mark_slots[-1] if (has_gdn and ins.mark_slots) else DUMP_MARK_IDX
                seg_idx = len(l0_segs)
                l0_segs.append({
                    "req_idx": rep,
                    "tokens": ref_pre[r_pos:root_end],
                    "pos_start": r_pos,
                    "cached_pages": resume_pages_list[rep],
                    "pages": root_pages,
                    "new_pages": set(ins.new_page_ids),
                    "read_mark": resume_mark_list[rep],
                    "write_mark": write_mark,
                    "eff_mark": eff_mark,
                })
                for j in members:
                    req_l0_idx[j] = seg_idx
                    req_l1_start[j] = root_end
                    req_l1_parent_pages[j] = resume_pages_list[j] + root_pages
                    req_l1_parent_mark[j] = eff_mark

            # Level 1 segments: per-request remaining aligned prefix blocks (deduplicated)
            l1_segs: list[dict[str, Any]] = []
            l1_dedup: dict[tuple, int] = {}
            req_l1_idx: list[int | None] = [None] * n_req
            req_post_aligned_pages: list[tuple[int, ...]] = list(req_l1_parent_pages)
            req_post_aligned_mark: list[int] = list(req_l1_parent_mark)

            for j, (pre, _, _, _) in enumerate(norm_items):
                s_pos = req_l1_start[j]
                a_end = align_end_list[j]
                if a_end <= s_pos:
                    continue
                tail_toks = tuple(pre[s_pos:a_end])
                mk_j = req_mk128_list[j]
                tail_mk = None if mk_j is None else mk_j[s_pos // TPU_PAGE : a_end // TPU_PAGE]
                dkey = (req_l1_parent_pages[j], req_l1_parent_mark[j], tail_toks, tail_mk)
                if dkey in l1_dedup:
                    seg_idx = l1_dedup[dkey]
                    req_l1_idx[j] = seg_idx
                    seg = l1_segs[seg_idx]
                    req_post_aligned_pages[j] = req_l1_parent_pages[j] + seg["pages"]
                    req_post_aligned_mark[j] = seg["eff_mark"]
                    continue
                full_aligned = pre[:a_end]
                mk_aligned = None if mk_j is None else mk_j[: a_end // TPU_PAGE]
                ins = arena.insert(full_aligned, media_keys=mk_aligned, save_terminal_mark=has_gdn)
                if ins.new_page_ids or ins.mark_slots:
                    did_insert_unwritten = True
                m_pin = arena.match_and_pin(full_aligned, media_keys=mk_aligned, step_id=step_id)
                pinned_nids.update(m_pin.node_ids)
                l1_pages = ins.page_ids[s_pos // TPU_PAGE :]
                eff_mark = (ins.mark_slots[-1] if ins.mark_slots else m_pin.mark_slot) if has_gdn else DUMP_MARK_IDX
                write_mark = ins.mark_slots[-1] if (has_gdn and ins.mark_slots) else DUMP_MARK_IDX
                seg_idx = len(l1_segs)
                l1_dedup[dkey] = seg_idx
                l1_segs.append({
                    "req_idx": j,
                    "tokens": pre[s_pos:a_end],
                    "pos_start": s_pos,
                    "l0_idx": req_l0_idx[j],
                    "cached_pages": req_l1_parent_pages[j],
                    "pages": l1_pages,
                    "new_pages": set(ins.new_page_ids),
                    "read_mark": req_l1_parent_mark[j],
                    "write_mark": write_mark,
                    "eff_mark": eff_mark,
                })
                req_l1_idx[j] = seg_idx
                req_post_aligned_pages[j] = req_l1_parent_pages[j] + l1_pages
                req_post_aligned_mark[j] = eff_mark

            # Phase C: Sub-page remainders (Level 2) & Leaf branches (Level 3)
            page_table_list: list[int] = []
            l0_span0: list[tuple[int, int]] = []
            for seg in l0_segs:
                c_start = len(page_table_list) * TPU_PAGE
                page_table_list.extend(seg["cached_pages"])
                r_start = len(page_table_list) * TPU_PAGE
                page_table_list.extend(seg["pages"])
                r_end = len(page_table_list) * TPU_PAGE
                seg["kv_c_start"] = c_start
                seg["kv_r_start"] = r_start
                seg["kv_r_end"] = r_end
                l0_span0.append((c_start, r_end))

            cached_span_map: dict[tuple[int, ...], tuple[int, int]] = {}
            req_span0: list[tuple[int, int]] = []
            for j in range(n_req):
                if req_l0_idx[j] is not None:
                    req_span0.append(l0_span0[req_l0_idx[j]])
                else:
                    cp = resume_pages_list[j]
                    if not cp:
                        req_span0.append((0, 0))
                    else:
                        if cp not in cached_span_map:
                            s0 = len(page_table_list) * TPU_PAGE
                            page_table_list.extend(cp)
                            s1 = len(page_table_list) * TPU_PAGE
                            cached_span_map[cp] = (s0, s1)
                        req_span0.append(cached_span_map[cp])

            l1_kv_base: dict[int, tuple[int, int]] = {}
            l2_segs: list[dict[str, Any]] = []
            req_span1: list[tuple[int, int]] = [(0, 0)] * n_req
            req_pre_end_mark: list[int] = list(req_post_aligned_mark)
            req_l2_idx: list[int | None] = [None] * n_req

            for j, (pre, sufs, _, _) in enumerate(norm_items):
                a_end = align_end_list[j]
                rem_toks = pre[a_end:]
                l1_i = req_l1_idx[j]
                if l1_i is not None:
                    seg1 = l1_segs[l1_i]
                    if len(rem_toks) == 0:
                        if l1_i not in l1_kv_base:
                            s0 = len(page_table_list) * TPU_PAGE
                            page_table_list.extend(seg1["pages"])
                            s1 = len(page_table_list) * TPU_PAGE
                            l1_kv_base[l1_i] = (s0, s1)
                            seg1["kv_start"] = s0
                        req_span1[j] = l1_kv_base[l1_i]
                    else:
                        s0 = len(page_table_list) * TPU_PAGE
                        page_table_list.extend(seg1["pages"])
                        rem_kv_start = len(page_table_list) * TPU_PAGE
                        if l1_i not in l1_kv_base:
                            l1_kv_base[l1_i] = (s0, rem_kv_start)
                            seg1["kv_start"] = s0
                        tp = arena.alloc_transient_pages(1, protected_nids=pinned_nids)[0]
                        trans_pages.append(tp)
                        page_table_list.append(tp)
                        tm = DUMP_MARK_IDX
                        if has_gdn and len(sufs) > 0:
                            tm = arena.alloc_transient_marks(1, protected_nids=pinned_nids)[0]
                            trans_marks.append(tm)
                        req_l2_idx[j] = len(l2_segs)
                        l2_segs.append({
                            "req_idx": j,
                            "tokens": rem_toks,
                            "pos_start": a_end,
                            "span0": req_span0[j],
                            "span1_lo": s0,
                            "kv_start": rem_kv_start,
                            "phys_pages": [tp],
                            "slot_off": 0,
                            "read_mark": req_post_aligned_mark[j],
                            "write_mark": tm,
                            "skip_wb": (tm == DUMP_MARK_IDX),
                        })
                        req_span1[j] = (s0, rem_kv_start + len(rem_toks))
                        req_pre_end_mark[j] = tm if (has_gdn and len(sufs) > 0) else req_post_aligned_mark[j]
                elif len(rem_toks) > 0:
                    tp = arena.alloc_transient_pages(1, protected_nids=pinned_nids)[0]
                    trans_pages.append(tp)
                    rem_kv_start = len(page_table_list) * TPU_PAGE
                    page_table_list.append(tp)
                    tm = DUMP_MARK_IDX
                    if has_gdn and len(sufs) > 0:
                        tm = arena.alloc_transient_marks(1, protected_nids=pinned_nids)[0]
                        trans_marks.append(tm)
                    req_l2_idx[j] = len(l2_segs)
                    l2_segs.append({
                        "req_idx": j,
                        "tokens": rem_toks,
                        "pos_start": a_end,
                        "span0": req_span0[j],
                        "span1_lo": rem_kv_start,
                        "kv_start": rem_kv_start,
                        "phys_pages": [tp],
                        "slot_off": 0,
                        "read_mark": req_post_aligned_mark[j],
                        "write_mark": tm,
                        "skip_wb": (tm == DUMP_MARK_IDX),
                    })
                    req_span1[j] = (rem_kv_start, rem_kv_start + len(rem_toks))
                    req_pre_end_mark[j] = tm if (has_gdn and len(sufs) > 0) else req_post_aligned_mark[j]

            total_br_toks = sum(len(s) for _, sufs, _, _ in norm_items for s in sufs)
            n_br_pages = (total_br_toks + TPU_PAGE - 1) // TPU_PAGE
            br_pages: list[int] = []
            br_kv_base = len(page_table_list) * TPU_PAGE
            if n_br_pages > 0:
                br_pages = arena.alloc_transient_pages(n_br_pages, protected_nids=pinned_nids)
                trans_pages.extend(br_pages)
                page_table_list.extend(br_pages)

            l3_segs: list[dict[str, Any]] = []
            br_cursor = 0
            for j, (pre, sufs, b_spots, _) in enumerate(norm_items):
                for k, sfx in enumerate(sufs):
                    m_len = len(sfx)
                    if m_len == 0:
                        continue
                    kv_s = br_kv_base + br_cursor
                    p_start = br_cursor // TPU_PAGE
                    p_end = (br_cursor + m_len - 1) // TPU_PAGE + 1
                    l3_segs.append({
                        "req_idx": j,
                        "branch_idx": k,
                        "tokens": sfx,
                        "pos_start": len(pre),
                        "span0": req_span0[j],
                        "span1": req_span1[j],
                        "kv_start": kv_s,
                        "phys_pages": br_pages[p_start:p_end],
                        "slot_off": br_cursor % TPU_PAGE,
                        "read_mark": req_pre_end_mark[j],
                        "spots": b_spots[k] if b_spots is not None else (m_len - 1,),
                    })
                    br_cursor += m_len

            # Phase D: Select static buckets (T_bucket, P_bucket, S_MAX, R_MAX) & stage padded tensors
            T_live = (
                sum(len(s["tokens"]) for s in l0_segs)
                + sum(len(s["tokens"]) for s in l1_segs)
                + sum(len(s["tokens"]) for s in l2_segs)
                + sum(len(s["tokens"]) for s in l3_segs)
            )
            if T_live == 0 or len(page_table_list) == 0:
                return None

            n_reads_est = 0
            for _, sufs, b_spots, p_spots in norm_items:
                if not sufs:
                    n_reads_est += len(p_spots) if p_spots is not None else 1
                else:
                    for k in range(len(sufs)):
                        n_reads_est += len(b_spots[k]) if b_spots is not None else 1
            if n_reads_est > r_max:
                return None

            T_bucket = next((t for t in flat_ladder if t >= max(T_live, n_reads_est)), None)
            if T_bucket is None:
                return None
            r_bucket = min(r_max, int(T_bucket))
            if max(len(l0_segs), len(l1_segs), len(l2_segs), len(l3_segs)) > s_max:
                return None
            P_bucket = self._select_tree_p_bucket(len(page_table_list))

            ids_np = np.zeros(T_bucket, dtype=np.int32)
            pos_np = np.zeros(T_bucket, dtype=np.int32)
            ranges_np = np.zeros((6, T_bucket), dtype=np.int32)
            kv_write_np = np.zeros(T_bucket, dtype=np.int32)  # 0 = dump slot 0 (no-op for padded/cached tokens)
            pt_np = np.full(P_bucket, DUMP_PAGE_IDX, dtype=np.int32)
            pt_np[: len(page_table_list)] = page_table_list

            lvl_cu_np = np.zeros((4, s_max + 1), dtype=np.int32)
            lvl_lens_np = np.zeros((4, s_max), dtype=np.int32)
            lvl_n_np = np.zeros((4, 1), dtype=np.int32)
            lvl_r_np = np.zeros((4, s_max), dtype=np.int32)
            lvl_w_np = np.zeros((4, s_max), dtype=np.int32)
            lvl_skip_np = np.ones((4, s_max), dtype=np.bool_)

            def _fill_aligned_kv_idx(tok_s: int, pages: tuple[int, ...], new_pages: set[int]) -> None:
                # Only emit KV scatter writes for newly allocated pages (never overwrite cached pages!)
                for bi, pid in enumerate(pages):
                    if pid in new_pages:
                        s_i = tok_s + bi * TPU_PAGE
                        kv_write_np[s_i : s_i + TPU_PAGE] = pid * TPU_PAGE + np.arange(TPU_PAGE, dtype=np.int32)

            def _fill_transient_kv_idx(tok_s: int, tok_e: int, phys_list: list[int], slot_off: int) -> None:
                cur = tok_s
                off = slot_off
                p_i = 0
                while cur < tok_e:
                    take = min(TPU_PAGE - off, tok_e - cur)
                    pid = phys_list[p_i]
                    kv_write_np[cur : cur + take] = pid * TPU_PAGE + np.arange(off, off + take, dtype=np.int32)
                    cur += take
                    off = 0
                    p_i += 1

            at = 0
            pos3_np = np.zeros((3, T_bucket), dtype=np.int32) if has_multimodal else None
            prefix_vis_tasks: list[tuple[int, int, int, int]] = []  # (tok_s, pos_s, seg_len, rep_req)

            def _fill_pos3_prefix(tok_s: int, pos_s: int, n_tok: int, rep_req: int) -> None:
                if pos3_np is None:
                    return
                rp3 = req_pos3_list[rep_req]
                if rp3 is not None:
                    pos3_np[:, tok_s : tok_s + n_tok] = (
                        slice_mrope_positions(rp3, pos_s, pos_s + n_tok).cpu().numpy().astype(np.int32)
                    )
                else:
                    pos3_np[:, tok_s : tok_s + n_tok] = pos_s + np.arange(n_tok, dtype=np.int32)[None, :]
                if req_vision_list[rep_req] is not None:
                    prefix_vis_tasks.append((tok_s, pos_s, n_tok, rep_req))

            l0_tok_ranges: list[tuple[int, int]] = []
            if l0_segs:
                lvl_cu_np[0, 0] = at
                for si, seg in enumerate(l0_segs):
                    toks = seg["tokens"]
                    n = len(toks)
                    ar = np.arange(n, dtype=np.int32)
                    ids_np[at : at + n] = toks
                    pos_np[at : at + n] = seg["pos_start"] + ar
                    _fill_pos3_prefix(at, seg["pos_start"], n, seg["req_idx"])
                    ranges_np[0, at : at + n] = seg["kv_c_start"]
                    ranges_np[1, at : at + n] = seg["kv_r_start"] + ar + 1
                    _fill_aligned_kv_idx(at, seg["pages"], seg["new_pages"])
                    l0_tok_ranges.append((at, at + n))
                    at += n
                    lvl_cu_np[0, si + 1] = at
                    lvl_lens_np[0, si] = n
                    lvl_r_np[0, si] = seg["read_mark"]
                    lvl_w_np[0, si] = seg["write_mark"]
                    lvl_skip_np[0, si] = seg["write_mark"] == DUMP_MARK_IDX
                lvl_cu_np[0, len(l0_segs) + 1 :] = at
                lvl_n_np[0, 0] = len(l0_segs)

            l1_tok_ranges: list[tuple[int, int]] = []
            if l1_segs:
                lvl_cu_np[1, 0] = at
                for si, seg in enumerate(l1_segs):
                    toks = seg["tokens"]
                    n = len(toks)
                    ar = np.arange(n, dtype=np.int32)
                    ids_np[at : at + n] = toks
                    pos_np[at : at + n] = seg["pos_start"] + ar
                    _fill_pos3_prefix(at, seg["pos_start"], n, seg["req_idx"])
                    if seg["l0_idx"] is not None:
                        s0_lo, s0_hi = l0_span0[seg["l0_idx"]]
                    elif seg["cached_pages"]:
                        s0_lo, s0_hi = cached_span_map[seg["cached_pages"]]
                    else:
                        s0_lo, s0_hi = 0, 0
                    ranges_np[0, at : at + n] = s0_lo
                    ranges_np[1, at : at + n] = s0_hi
                    ranges_np[2, at : at + n] = seg["kv_start"]
                    ranges_np[3, at : at + n] = seg["kv_start"] + ar + 1
                    _fill_aligned_kv_idx(at, seg["pages"], seg["new_pages"])
                    l1_tok_ranges.append((at, at + n))
                    at += n
                    lvl_cu_np[1, si + 1] = at
                    lvl_lens_np[1, si] = n
                    lvl_r_np[1, si] = seg["read_mark"]
                    lvl_w_np[1, si] = seg["write_mark"]
                    lvl_skip_np[1, si] = seg["write_mark"] == DUMP_MARK_IDX
                lvl_cu_np[1, len(l1_segs) + 1 :] = at
                lvl_n_np[1, 0] = len(l1_segs)

            l2_tok_ranges: list[tuple[int, int]] = []
            if l2_segs:
                lvl_cu_np[2, 0] = at
                for si, seg in enumerate(l2_segs):
                    toks = seg["tokens"]
                    n = len(toks)
                    ar = np.arange(n, dtype=np.int32)
                    ids_np[at : at + n] = toks
                    pos_np[at : at + n] = seg["pos_start"] + ar
                    _fill_pos3_prefix(at, seg["pos_start"], n, seg["req_idx"])
                    s0_lo, s0_hi = seg["span0"]
                    ranges_np[0, at : at + n] = s0_lo
                    ranges_np[1, at : at + n] = s0_hi
                    ranges_np[2, at : at + n] = seg["span1_lo"]
                    ranges_np[3, at : at + n] = seg["kv_start"] + ar + 1
                    _fill_transient_kv_idx(at, at + n, seg["phys_pages"], seg["slot_off"])
                    l2_tok_ranges.append((at, at + n))
                    at += n
                    lvl_cu_np[2, si + 1] = at
                    lvl_lens_np[2, si] = n
                    lvl_r_np[2, si] = seg["read_mark"]
                    lvl_w_np[2, si] = seg["write_mark"]
                    lvl_skip_np[2, si] = seg["skip_wb"]
                lvl_cu_np[2, len(l2_segs) + 1 :] = at
                lvl_n_np[2, 0] = len(l2_segs)

            br_tok_map: dict[tuple[int, int], int] = {}
            if l3_segs:
                lvl_cu_np[3, 0] = at
                for si, seg in enumerate(l3_segs):
                    toks = seg["tokens"]
                    n = len(toks)
                    ar = np.arange(n, dtype=np.int32)
                    ids_np[at : at + n] = toks
                    pos_np[at : at + n] = seg["pos_start"] + ar
                    if pos3_np is not None:
                        b_off = req_offset_list[seg["req_idx"]]
                        pos3_np[:, at : at + n] = (seg["pos_start"] + b_off + ar)[None, :]
                    s0_lo, s0_hi = seg["span0"]
                    s1_lo, s1_hi = seg["span1"]
                    ranges_np[0, at : at + n] = s0_lo
                    ranges_np[1, at : at + n] = s0_hi
                    ranges_np[2, at : at + n] = s1_lo
                    ranges_np[3, at : at + n] = s1_hi
                    ranges_np[4, at : at + n] = seg["kv_start"]
                    ranges_np[5, at : at + n] = seg["kv_start"] + ar + 1
                    _fill_transient_kv_idx(at, at + n, seg["phys_pages"], seg["slot_off"])
                    br_tok_map[(seg["req_idx"], seg["branch_idx"])] = at
                    at += n
                    lvl_cu_np[3, si + 1] = at
                    lvl_lens_np[3, si] = n
                    lvl_r_np[3, si] = seg["read_mark"]
                    lvl_w_np[3, si] = DUMP_MARK_IDX
                    lvl_skip_np[3, si] = True
                lvl_cu_np[3, len(l3_segs) + 1 :] = at
                lvl_n_np[3, 0] = len(l3_segs)

            assert at == T_live

            # Compact non-empty tree levels into leading rows 0..n_active_lvls-1 (preserves topological order)
            active_lv_ids = [lv for lv in range(4) if lvl_n_np[lv, 0] > 0]
            if len(active_lv_ids) < 4 and active_lv_ids != list(range(len(active_lv_ids))):
                c_cu = np.zeros_like(lvl_cu_np)
                c_lens = np.zeros_like(lvl_lens_np)
                c_n = np.zeros_like(lvl_n_np)
                c_r = np.zeros_like(lvl_r_np)
                c_w = np.zeros_like(lvl_w_np)
                c_skip = np.ones_like(lvl_skip_np)
                for dst_lv, src_lv in enumerate(active_lv_ids):
                    c_cu[dst_lv] = lvl_cu_np[src_lv]
                    c_lens[dst_lv] = lvl_lens_np[src_lv]
                    c_n[dst_lv] = lvl_n_np[src_lv]
                    c_r[dst_lv] = lvl_r_np[src_lv]
                    c_w[dst_lv] = lvl_w_np[src_lv]
                    c_skip[dst_lv] = lvl_skip_np[src_lv]
                lvl_cu_np, lvl_lens_np, lvl_n_np, lvl_r_np, lvl_w_np, lvl_skip_np = (
                    c_cu, c_lens, c_n, c_r, c_w, c_skip,
                )

            def _pre_pos_to_live_tok(req_j: int, p_pos: int) -> int:
                a_end = align_end_list[req_j]
                if p_pos >= a_end:
                    l2_i = req_l2_idx[req_j]
                    assert l2_i is not None
                    return l2_tok_ranges[l2_i][0] + (p_pos - a_end)
                l1_s = req_l1_start[req_j]
                if p_pos >= l1_s:
                    l1_i = req_l1_idx[req_j]
                    assert l1_i is not None
                    return l1_tok_ranges[l1_i][0] + (p_pos - l1_s)
                l0_i = req_l0_idx[req_j]
                assert l0_i is not None
                return l0_tok_ranges[l0_i][0] + (p_pos - resume_pos_list[req_j])

            reads_list: list[int] = []
            for j, (pre, sufs, b_spots, p_spots) in enumerate(norm_items):
                if not sufs:
                    assert p_spots is not None
                    for a in p_spots:
                        reads_list.append(_pre_pos_to_live_tok(j, a))
                else:
                    for k, sfx in enumerate(sufs):
                        if len(sfx) == 0:
                            fb = _pre_pos_to_live_tok(j, max(len(pre) - 1, 0))
                            for _ in (b_spots[k] if b_spots is not None else (0,)):
                                reads_list.append(fb)
                        else:
                            b_start = br_tok_map[(j, k)]
                            for a in (b_spots[k] if b_spots is not None else (len(sfx) - 1,)):
                                reads_list.append(b_start + a)

            n_reads = len(reads_list)
            if n_reads > r_bucket:
                return None
            reads_np = np.zeros(r_bucket, dtype=np.int32)
            reads_np[:n_reads] = reads_list

            self._last_tree_bucket = (T_bucket, P_bucket, s_max, r_bucket)
            self._last_tree_kv_written_pages = {int(v // TPU_PAGE) for v in kv_write_np.tolist() if v >= TPU_PAGE}
            self._last_tree_active_levels = len(active_lv_ids)

            dev = self.device
            ids_t = torch.from_numpy(ids_np).to(dev)
            pos_t = torch.from_numpy(pos_np).to(dev)
            ranges_t = torch.from_numpy(ranges_np).to(dev)
            pt_t = torch.from_numpy(pt_np).to(dev)
            kv_write_t = torch.from_numpy(kv_write_np).to(dev)
            lvl_cu_t = torch.from_numpy(lvl_cu_np).to(dev)
            lvl_lens_t = torch.from_numpy(lvl_lens_np).to(dev)
            lvl_n_t = torch.from_numpy(lvl_n_np).to(dev)
            lvl_r_t = torch.from_numpy(lvl_r_np).to(dev)
            lvl_w_t = torch.from_numpy(lvl_w_np).to(dev)
            lvl_skip_t = torch.from_numpy(lvl_skip_np).to(dev)
            reads_t = torch.from_numpy(reads_np).to(dev)

            if has_multimodal:
                assert pos3_np is not None
                h_emb = self.lm.embed_tokens(ids_t.long()).clone()
                for tok_s, pos_s, seg_len, rep_req in prefix_vis_tasks:
                    v_d = req_vision_list[rep_req]
                    if v_d is not None:
                        self._scatter_segment_vision_embeds(
                            h_emb, tok_s, pos_s, seg_len, norm_items[rep_req][0], v_d
                        )
                pos3_t = torch.from_numpy(pos3_np).to(dev)
                if media_step_fn is not None:
                    out_all = media_step_fn(
                        h_emb, pos3_t, ranges_t, pt_t, kv_write_t,
                        lvl_cu_t, lvl_lens_t, lvl_n_t, lvl_r_t, lvl_w_t, lvl_skip_t, reads_t,
                    )
                else:
                    out_all = self.forward_tree_tensors(
                        ids_t, pos_t, ranges_t, pt_t, kv_write_t,
                        lvl_cu_t, lvl_lens_t, lvl_n_t, lvl_r_t, lvl_w_t, lvl_skip_t, reads_t,
                        inputs_embeds=h_emb, pos3=pos3_t,
                    )
            else:
                exec_fn = step_fn if step_fn is not None else self.forward_tree_tensors
                out_all = exec_fn(
                    ids_t, pos_t, ranges_t, pt_t, kv_write_t,
                    lvl_cu_t, lvl_lens_t, lvl_n_t, lvl_r_t, lvl_w_t, lvl_skip_t, reads_t,
                )
            did_insert_unwritten = False
            return out_all[:n_reads]
        except MemoryError:
            log.warning("TPURadixKVArena insufficient capacity for step; falling back to flat graphs")
            return None
        finally:
            if did_insert_unwritten:
                arena.reset()
            else:
                arena.free_transient_pages(trans_pages)
                arena.free_transient_marks(trans_marks)
                arena.release_step(step_id)

    def request_graphs(self):
        if not self.compile_graphs:
            return None
        if self._graphs is None:
            from .qwen35_graphs import TpuRequestGraphs
            self._graphs = TpuRequestGraphs(self)
        return self._graphs

    def forward_flat_tensors(
        self,
        ids: torch.Tensor,          # [T] int32/int64
        pos: torch.Tensor,          # [T] int32/int64
        ranges: torch.Tensor,       # [4, T] int32
        prefix_cu: torch.Tensor,    # [P_MAX + 1] int32
        prefix_lens: torch.Tensor,  # [P_MAX] int32
        n_prefixes: torch.Tensor,   # [1] int32
        branch_cu: torch.Tensor,    # [B_MAX + 1] int32
        branch_lens: torch.Tensor,  # [B_MAX] int32
        branch_h0: torch.Tensor,    # [B_MAX] int32
        n_branches: torch.Tensor,   # [1] int32
        reads: torch.Tensor,        # [R_MAX] int32
        *,
        inputs_embeds: torch.Tensor | None = None,
        pos3: torch.Tensor | None = None,
        stop_layer: int | None = None,
        return_all_layers: dict[int | None, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Pure-tensor compiled body for a flat multi-request stream of static length T."""
        T = inputs_embeds.shape[0] if inputs_embeds is not None else ids.shape[0]
        h = inputs_embeds if inputs_embeds is not None else self.lm.embed_tokens(ids.long())
        if pos3 is not None:
            rope_pos3 = pos3.long().view(3, 1, T)
        else:
            rope_pos3 = pos.long().view(1, 1, T).expand(3, 1, T)
        cos, sin = self.lm.rotary_emb(h.unsqueeze(0), rope_pos3)
        cos = cos[0]
        sin = sin[0]

        n_layers = self.num_layers if stop_layer is None else stop_layer
        x = rms_norm(h, self.layers[0].input_layernorm.weight, self.layers[0].input_layernorm.eps)
        for i in range(n_layers):
            layer = self.layers[i]
            w = self._w[i]
            if self.layer_types[i] == "linear_attention":
                m = layer.linear_attn
                n_kq, n_v, d_k, d_v, kd, vd = w["gdn_dims"]
                cd = 2 * kd + vd
                p = mm(x, w["in"])
                qkv = p[:, :cd]
                z = p[:, cd: cd + vd]
                b = p[:, cd + vd: cd + vd + n_v]
                a = p[:, cd + vd + n_v:]
                o = gdn_flat_two_pass(
                    qkv, b, a, w["conv_w"], w["conv_b"], w["A_log"], w["dt_bias"],
                    prefix_cu, prefix_lens, n_prefixes,
                    branch_cu, branch_lens, branch_h0, n_branches,
                    n_kq, n_v, d_k, d_v,
                    tpu_op=w.get("gdn_op"),
                )
                y = gated_rms(o, z, m.norm.weight, m.norm.variance_epsilon)
                d = mm(y, w["out"])
            else:
                m = layer.self_attn
                nh, nkv, hd = w["heads"]
                p = mm(x, w["qkv"])
                qg = p[:, : nh * 2 * hd].view(T, nh, 2 * hd)
                q, gate = qg[..., :hd], qg[..., hd:]
                k = p[:, nh * 2 * hd: nh * 2 * hd + nkv * hd].view(T, nkv, hd)
                v = p[:, nh * 2 * hd + nkv * hd:].view(T, nkv, hd)
                q, k = qk_norm_rope(q, k, cos, sin, m.q_norm.weight, m.k_norm.weight, m.q_norm.eps)
                o = fork_attention(q, k, v, ranges, w["scaling"], tpu_op=w.get("attn_op"))
                d = mm(gate_out(o, gate), w["o"])

            h, x_mlp = add_rms(h, d, layer.post_attention_layernorm.weight, layer.post_attention_layernorm.eps)
            d_mlp = mm(swiglu(mm(x_mlp, w["gate_up"]), w["inter"]), w["down"])
            if i + 1 < n_layers:
                n_next = self.layers[i + 1].input_layernorm
                h, x = add_rms(h, d_mlp, n_next.weight, n_next.eps)
            else:
                h = (h.float() + d_mlp.float()).to(h.dtype)

            if return_all_layers is not None and (i + 1) in return_all_layers:
                return_all_layers[i + 1] = h.index_select(0, return_all_layers[i + 1].long())

        h_reads = h.index_select(0, reads.long())
        return rms_norm(h_reads, self.lm.norm.weight, self.lm.norm.eps)

    @torch.inference_mode()
    def forward(self, b: Any, pad_to: int | None = None) -> dict:
        """Flide `Backbone.forward(PackedBatch)` fallback for packed eager execution (e.g. Engine.warmup)."""
        T = int(b.n_tokens)
        ranges = b.key_ranges.T.to(device=self.device, dtype=torch.int32).contiguous()

        cu_p = b.cu_prefix_cpu.numpy().astype(np.int32)
        n_p = len(cu_p) - 1
        p_lens = np.diff(cu_p).astype(np.int32)

        cu_s_rel = b.cu_suffix_cpu.numpy().astype(np.int32)
        n_b = len(cu_s_rel) - 1
        b_lens = np.diff(cu_s_rel).astype(np.int32)
        cu_s = (cu_s_rel + int(b.n_prefix_tokens)).astype(np.int32)
        b_h0 = b.branch_job.cpu().numpy().astype(np.int32) if n_b > 0 else np.zeros(0, dtype=np.int32)

        p_max = max(n_p, 1)
        b_max = max(n_b, 1)
        p_cu_t = torch.zeros(p_max + 1, dtype=torch.int32, device=self.device)
        p_cu_t[: n_p + 1] = torch.from_numpy(cu_p).to(self.device)
        p_cu_t[n_p + 1:] = int(cu_p[-1])
        p_lens_t = torch.zeros(p_max, dtype=torch.int32, device=self.device)
        p_lens_t[:n_p] = torch.from_numpy(p_lens).to(self.device)

        b_cu_t = torch.zeros(b_max + 1, dtype=torch.int32, device=self.device)
        b_cu_t[: n_b + 1] = torch.from_numpy(cu_s).to(self.device)
        b_cu_t[n_b + 1:] = int(cu_s[-1]) if n_b > 0 else int(b.n_prefix_tokens)
        b_lens_t = torch.zeros(b_max, dtype=torch.int32, device=self.device)
        if n_b > 0:
            b_lens_t[:n_b] = torch.from_numpy(b_lens).to(self.device)
        b_h0_t = torch.zeros(b_max, dtype=torch.int32, device=self.device)
        if n_b > 0:
            b_h0_t[:n_b] = torch.from_numpy(b_h0).to(self.device)

        final_reads = b.reads.get(_FINAL)
        if final_reads is None:
            final_reads = torch.zeros(1, dtype=torch.int32, device=self.device)
        else:
            final_reads = final_reads.to(device=self.device, dtype=torch.int32)

        ids_dev = b.input_ids.to(self.device)
        b_embeds = getattr(b, "embeds", None)
        b_vision = getattr(b, "vision", None)
        b_pos3 = getattr(b, "pos3", None)
        inputs_embeds = None
        if b_embeds is not None:
            inputs_embeds = b_embeds.to(self.device)
        elif b_vision:
            h_init = self.lm.embed_tokens(ids_dev.long())
            inputs_embeds = self.encode_vision(ids_dev, h_init, list(b_vision))
        pos3_dev = b_pos3.to(self.device) if b_pos3 is not None else None

        layer_reads = {k: v.to(self.device) for k, v in b.reads.items() if k is not _FINAL and k != 0}
        out = {}
        if 0 in b.reads:
            emb = inputs_embeds if inputs_embeds is not None else self.lm.embed_tokens(ids_dev.long())
            out[0] = emb.index_select(0, b.reads[0].to(self.device).long())

        h_final = self.forward_flat_tensors(
            ids_dev,
            b.positions.to(self.device),
            ranges,
            p_cu_t,
            p_lens_t,
            torch.tensor([n_p], dtype=torch.int32, device=self.device),
            b_cu_t,
            b_lens_t,
            b_h0_t,
            torch.tensor([n_b], dtype=torch.int32, device=self.device),
            final_reads,
            inputs_embeds=inputs_embeds,
            pos3=pos3_dev,
            return_all_layers=layer_reads if layer_reads else None,
        )
        out.update(layer_reads)
        if _FINAL in b.reads:
            out[_FINAL] = h_final
        return out
