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
from ..loader import load_qwen35_weights
from ..radix_arena import (
    DUMP_MARK_IDX,
    DUMP_PAGE_IDX,
    TPU_PAGE,
    StepPlan,
    TPURadixKVArena,
    is_prefix_tree_enabled,
    resolve_session_mark_dtype,
)

log = logging.getLogger("flide_torchtpu.qwen35")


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
        if headless:
            arch = getattr(transformers, "Qwen3_5Model" if "Qwen3_5Model" in archs else "Qwen3_5TextModel")
            cfg = config
            key_map, skip = [], ("mtp.", "visual.", "model.visual.")
        else:
            # Load text decoder only (skip vision tower to save HBM on TPU)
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
        p = 16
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
    ) -> torch.Tensor:
        """Pure-tensor static-bucket compiled body for 3-level prefix-tree execution over `self.radix_arena`."""
        arena = self.radix_arena
        assert arena is not None
        T_bucket = ids.shape[0]
        kv_write_long = kv_write_idx.long()
        is_compiling = bool(getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)())

        h = self.lm.embed_tokens(ids.long())
        pos3 = pos.long().view(1, 1, T_bucket).expand(3, 1, T_bucket)
        cos, sin = self.lm.rotary_emb(h.unsqueeze(0), pos3)
        cos, sin = cos[0], sin[0]

        x = rms_norm(h, self.layers[0].input_layernorm.weight, self.layers[0].input_layernorm.eps)
        attn_idx = 0
        gdn_idx = 0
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
                for lv in range(4):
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

    @torch.inference_mode()
    def forward_tree(
        self,
        reqs: list,
        *,
        flat_ladder: tuple[int, ...] = (512, 1024, 2048, 4096, 8192, 16384, 20480),
        s_max: int = 256,
        r_max: int = 1024,
        step_fn: Any = None,
    ) -> torch.Tensor | None:
        """Live 3-level prefix-tree execution using `TPURadixKVArena`, `paged_3span_attention`, and `gdn_tree_level_step`.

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

        # Normalize request tuples (matching TpuRequestGraphs._stage_flat read semantics)
        norm_items: list[tuple[list[int], list[list[int]], list[tuple[int, ...]] | None, tuple[int, ...] | None]] = []
        for req in reqs:
            if len(req) > 3 and req[3]:  # Non-causal block / prefix bidirectional attention
                return None
            pre = list(req[0])
            sufs = [list(s) for s in req[1]]
            spots = req[4] if len(req) > 4 else None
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
                        norm_items.append((comb, [], None, tuple(flat_spots)))
            else:
                if spots is not None:
                    b_spots = [tuple(int(a) for a in spots[k]) for k in range(len(sufs))]
                else:
                    b_spots = [((len(s) - 1,) if len(s) > 0 else (0,)) for s in sufs]
                norm_items.append((pre, sufs, b_spots, None))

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

            for pre, sufs, _, p_spots in norm_items:
                m = arena.match_and_pin(pre, step_id=step_id)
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
                    bkey = (resume_pages_list[j], resume_mark_list[j], first_blk)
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
                r_pos = resume_pos_list[members[0]]
                min_blks = min((align_end_list[j] - r_pos) // TPU_PAGE for j in members)
                lcp_blks = 1
                ref_pre = norm_items[members[0]][0]
                while lcp_blks < min_blks:
                    s0 = r_pos + lcp_blks * TPU_PAGE
                    s1 = s0 + TPU_PAGE
                    blk = ref_pre[s0:s1]
                    if all(norm_items[j][0][s0:s1] == blk for j in members[1:]):
                        lcp_blks += 1
                    else:
                        break
                root_end = r_pos + lcp_blks * TPU_PAGE
                root_full = ref_pre[:root_end]
                ins = arena.insert(root_full, save_terminal_mark=has_gdn)
                if ins.new_page_ids or ins.mark_slots:
                    did_insert_unwritten = True
                m_pin = arena.match_and_pin(root_full, step_id=step_id)
                pinned_nids.update(m_pin.node_ids)
                root_pages = ins.page_ids[r_pos // TPU_PAGE :]
                eff_mark = (ins.mark_slots[-1] if ins.mark_slots else m_pin.mark_slot) if has_gdn else DUMP_MARK_IDX
                # Only write back GDN mark when newly allocated (never overwrite a pre-existing mark!)
                write_mark = ins.mark_slots[-1] if (has_gdn and ins.mark_slots) else DUMP_MARK_IDX
                seg_idx = len(l0_segs)
                l0_segs.append({
                    "tokens": ref_pre[r_pos:root_end],
                    "pos_start": r_pos,
                    "cached_pages": resume_pages_list[members[0]],
                    "pages": root_pages,
                    "new_pages": set(ins.new_page_ids),
                    "read_mark": resume_mark_list[members[0]],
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
                dkey = (req_l1_parent_pages[j], req_l1_parent_mark[j], tail_toks)
                if dkey in l1_dedup:
                    seg_idx = l1_dedup[dkey]
                    req_l1_idx[j] = seg_idx
                    seg = l1_segs[seg_idx]
                    req_post_aligned_pages[j] = req_l1_parent_pages[j] + seg["pages"]
                    req_post_aligned_mark[j] = seg["eff_mark"]
                    continue
                full_aligned = pre[:a_end]
                ins = arena.insert(full_aligned, save_terminal_mark=has_gdn)
                if ins.new_page_ids or ins.mark_slots:
                    did_insert_unwritten = True
                m_pin = arena.match_and_pin(full_aligned, step_id=step_id)
                pinned_nids.update(m_pin.node_ids)
                l1_pages = ins.page_ids[s_pos // TPU_PAGE :]
                eff_mark = (ins.mark_slots[-1] if ins.mark_slots else m_pin.mark_slot) if has_gdn else DUMP_MARK_IDX
                write_mark = ins.mark_slots[-1] if (has_gdn and ins.mark_slots) else DUMP_MARK_IDX
                seg_idx = len(l1_segs)
                l1_dedup[dkey] = seg_idx
                l1_segs.append({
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

            T_bucket = next((t for t in flat_ladder if t >= T_live), None)
            if T_bucket is None:
                return None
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
            l0_tok_ranges: list[tuple[int, int]] = []
            if l0_segs:
                lvl_cu_np[0, 0] = at
                for si, seg in enumerate(l0_segs):
                    toks = seg["tokens"]
                    n = len(toks)
                    ar = np.arange(n, dtype=np.int32)
                    ids_np[at : at + n] = toks
                    pos_np[at : at + n] = seg["pos_start"] + ar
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
            if n_reads > r_max:
                return None
            reads_np = np.zeros(r_max, dtype=np.int32)
            reads_np[:n_reads] = reads_list

            self._last_tree_bucket = (T_bucket, P_bucket, s_max, r_max)
            self._last_tree_kv_written_pages = {int(v // TPU_PAGE) for v in kv_write_np.tolist() if v >= TPU_PAGE}

            dev = self.device
            exec_fn = step_fn if step_fn is not None else self.forward_tree_tensors
            out_all = exec_fn(
                torch.from_numpy(ids_np).to(dev),
                torch.from_numpy(pos_np).to(dev),
                torch.from_numpy(ranges_np).to(dev),
                torch.from_numpy(pt_np).to(dev),
                torch.from_numpy(kv_write_np).to(dev),
                torch.from_numpy(lvl_cu_np).to(dev),
                torch.from_numpy(lvl_lens_np).to(dev),
                torch.from_numpy(lvl_n_np).to(dev),
                torch.from_numpy(lvl_r_np).to(dev),
                torch.from_numpy(lvl_w_np).to(dev),
                torch.from_numpy(lvl_skip_np).to(dev),
                torch.from_numpy(reads_np).to(dev),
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
        stop_layer: int | None = None,
        return_all_layers: dict[int | None, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Pure-tensor compiled body for a flat multi-request stream of static length T."""
        T = ids.shape[0]
        h = self.lm.embed_tokens(ids.long())
        pos3 = pos.long().view(1, 1, T).expand(3, 1, T)
        cos, sin = self.lm.rotary_emb(h.unsqueeze(0), pos3)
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

        layer_reads = {k: v.to(self.device) for k, v in b.reads.items() if k is not _FINAL and k != 0}
        out = {}
        if 0 in b.reads:
            emb = self.lm.embed_tokens(b.input_ids.to(self.device).long())
            out[0] = emb.index_select(0, b.reads[0].to(self.device).long())

        h_final = self.forward_flat_tensors(
            b.input_ids.to(self.device),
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
            return_all_layers=layer_reads if layer_reads else None,
        )
        out.update(layer_reads)
        if _FINAL in b.reads:
            out[_FINAL] = h_final
        return out
