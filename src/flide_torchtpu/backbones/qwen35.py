"""Qwen3.5 Backbone for TorchTPU (`flide.backbones` plugin).

Supports both `jaredpalmer/kev-27b` (`qwen3_5_text` / `qwen3_5`) and `OmniJev/OneJev1.6-4B`
(`qwen3_5`), plus every other Qwen3.5 System-One family in Flide (Drex, JevAny, OpenJev, etc.).
"""
from __future__ import annotations

import gc
import logging
from typing import Any, ClassVar

import numpy as np
import torch

from .. import has_vllm_torchtpu_gdn
from ..device import configure_dynamo_for_tpu, dist_all_reduce, is_tpu_device, resolve_device
from ..kernels.fork_attention import fork_attention, get_tpu_fork_attn_op
from ..kernels.fp8 import TpuFp8Weight, mm
from ..kernels.gdn import gdn_flat_two_pass, get_tpu_gdn_op
from ..kernels.pointwise import add_rms, gate_out, gated_rms, qk_norm_rope, rms_norm, swiglu
from ..loader import load_qwen35_weights
from ..radix_arena import TPURadixKVArena, is_prefix_tree_enabled, resolve_session_mark_dtype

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
        try:
            from flide import settings as flide_settings
            flide_batch_inv = bool(getattr(flide_settings, "batch_invariant", False))
        except ImportError:
            pass
        self.batch_invariant = bool(batch_invariant) or flide_batch_inv
        self.experimental_prefix_tree = (
            is_prefix_tree_enabled() if experimental_prefix_tree is None else bool(experimental_prefix_tree)
        )
        self.session_mark_dtype = resolve_session_mark_dtype(
            session_mark_dtype, batch_invariant=self.batch_invariant
        )
        self._radix_budget_bytes = radix_budget_bytes
        self._radix_max_pages = radix_max_pages
        self.radix_arena: TPURadixKVArena | None = None

        self._prepare_weights(fp8_store=fp8_store, quantize=quantize)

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
            eff_max_pages = 256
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
