"""Multi-request flat compiled graphs for TorchTPU (`TpuRequestGraphs`).

Implements Flide's exact `RequestGraphs` flat-graph contract so `flide.runtime.online.Batcher`
and `flide.runtime.engine.Engine._run_flat()` automatically batch multiple concurrent HTTP
requests into one static-bucket XLA compiled step:
  - `FLAT_LADDER = (512, 1024, 2048, 4096, 8192, 16384, 20480)` (7 default shapes covering W1 1k/5Q
    through W3 16k/20Q; configurable via `FLIDE_TPU_FLAT_LADDER`, e.g., 5 buckets `1024..20480`).
  - Supports `n=1`, `n>1`, `OneJev` slot reads, `Kev`/`Drex` multi-position pointer reads
    (`read_spots = True`), `block_attention = True`, and `prefix_attention = True`.
"""
from __future__ import annotations

from contextvars import ContextVar
import logging
import os
import time
from typing import Any

import numpy as np
import torch

from ..device import configure_dynamo_for_tpu, is_tpu_device, synchronize
from ..radix_arena import TPU_PAGE, is_prefix_tree_enabled

log = logging.getLogger("flide_torchtpu.graphs")
_DYNAMO_LIMIT_CTX: ContextVar[int] = ContextVar("flide_tpu_dynamo_limit", default=0)

TPU_FLAT_LADDER: tuple[int, ...] = (
    256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 10240, 12288, 16384, 20480
)
FLAT_LADDER: tuple[int, ...] = TPU_FLAT_LADDER
TREE_LADDER: tuple[int, ...] = TPU_FLAT_LADDER
P_MAX = 64
B_MAX = 256
R_MAX = 1024
CHUNK = 64


def _parse_ladder_env() -> tuple[int, ...]:
    raw = os.environ.get("FLIDE_TPU_FLAT_LADDER", "").strip()
    if not raw:
        return TPU_FLAT_LADDER
    vals = sorted({int(x.strip()) for x in raw.split(",") if x.strip()})
    if not vals or vals[0] <= 0:
        raise ValueError(f"FLIDE_TPU_FLAT_LADDER must contain positive integers, got {raw!r}")
    return tuple(vals)


def _parse_pos_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    val = int(raw)
    if val < 1:
        raise ValueError(f"{name} must be >= 1, got {val}")
    return val


class TpuRequestGraphs:
    """Static-bucket compiled flat graphs for `Qwen35Tpu`."""

    block_attention = True
    prefix_attention = True
    read_spots = True
    media = False

    def __init__(
        self,
        bb: Any,
        flat_ladder: tuple[int, ...] | None = None,
        *,
        p_max: int | None = None,
        b_max: int | None = None,
        r_max: int | None = None,
        experimental_prefix_tree: bool | None = None,
    ):
        self.bb = bb
        self.device = bb.device
        self.flat_ladder = flat_ladder or _parse_ladder_env()
        self.flat_max = int(self.flat_ladder[-1])
        self.p_max = p_max if p_max is not None else _parse_pos_int_env("FLIDE_TPU_P_MAX", P_MAX)
        self.b_max = b_max if b_max is not None else _parse_pos_int_env("FLIDE_TPU_B_MAX", B_MAX)
        self.r_max = r_max if r_max is not None else _parse_pos_int_env("FLIDE_TPU_R_MAX", R_MAX)
        if experimental_prefix_tree is not None:
            self.experimental_prefix_tree = bool(experimental_prefix_tree)
        elif hasattr(bb, "experimental_prefix_tree"):
            self.experimental_prefix_tree = bool(bb.experimental_prefix_tree)
        else:
            self.experimental_prefix_tree = is_prefix_tree_enabled()
        self.graphs: dict[tuple[str, int], Any] = {}
        self.failed: set[tuple[str, int]] = set()
        self.media = bool(getattr(bb, "vision_tower", None) is not None)
        self._compiled_fn = None
        self._media_compiled_fn = None
        self._tree_compiled_fn = None
        self._tree_media_compiled_fn = None

        self._dynamo_cache_limit = 0

        if is_tpu_device(self.device):
            self._dynamo_cache_limit = 128 if self.experimental_prefix_tree else 64
            configure_dynamo_for_tpu(cache_limit=self._dynamo_cache_limit)
            _DYNAMO_LIMIT_CTX.set(max(_DYNAMO_LIMIT_CTX.get(), self._dynamo_cache_limit))
            self._compiled_fn = torch.compile(self._forward_step, backend="tpu", dynamic=False)
            self._media_compiled_fn = torch.compile(self._forward_media_step, backend="tpu", dynamic=False)
            self._tree_compiled_fn = torch.compile(self._forward_tree_step, backend="tpu", dynamic=False)
            self._tree_media_compiled_fn = torch.compile(self._forward_tree_media_step, backend="tpu", dynamic=False)
        else:
            self._compiled_fn = self._forward_step
            self._media_compiled_fn = self._forward_media_step
            self._tree_compiled_fn = self._forward_tree_step
            self._tree_media_compiled_fn = self._forward_tree_media_step

    def _ensure_dynamo_limit(self) -> None:
        """Apply Dynamo cache/recompile limits in the active thread/context.

        PyTorch 2.13+ stores `torch._dynamo.config` in `ContextVar`s, so limits set on
        the main thread during `__init__` do not carry into `Batcher._loop` worker threads.
        """
        if self._dynamo_cache_limit and _DYNAMO_LIMIT_CTX.get() < self._dynamo_cache_limit:
            configure_dynamo_for_tpu(cache_limit=self._dynamo_cache_limit)
            _DYNAMO_LIMIT_CTX.set(self._dynamo_cache_limit)

    @property
    def radix_arena(self):
        """Return attached `TPURadixKVArena` when opt-in prefix tree mode is active, else `None`."""
        if not self.experimental_prefix_tree:
            return None
        return getattr(self.bb, "radix_arena", None)

    def _forward_step(
        self,
        ids: torch.Tensor,
        pos: torch.Tensor,
        ranges: torch.Tensor,
        prefix_cu: torch.Tensor,
        prefix_lens: torch.Tensor,
        n_prefixes: torch.Tensor,
        branch_cu: torch.Tensor,
        branch_lens: torch.Tensor,
        branch_h0: torch.Tensor,
        n_branches: torch.Tensor,
        reads: torch.Tensor,
    ) -> torch.Tensor:
        return self.bb.forward_flat_tensors(
            ids, pos, ranges,
            prefix_cu, prefix_lens, n_prefixes,
            branch_cu, branch_lens, branch_h0, n_branches,
            reads,
        )

    def _forward_media_step(
        self,
        inputs_embeds: torch.Tensor,
        pos3: torch.Tensor,
        ranges: torch.Tensor,
        prefix_cu: torch.Tensor,
        prefix_lens: torch.Tensor,
        n_prefixes: torch.Tensor,
        branch_cu: torch.Tensor,
        branch_lens: torch.Tensor,
        branch_h0: torch.Tensor,
        n_branches: torch.Tensor,
        reads: torch.Tensor,
    ) -> torch.Tensor:
        T = inputs_embeds.shape[0]
        dummy = torch.zeros(T, dtype=torch.int32, device=inputs_embeds.device)
        return self.bb.forward_flat_tensors(
            dummy, dummy, ranges,
            prefix_cu, prefix_lens, n_prefixes,
            branch_cu, branch_lens, branch_h0, n_branches,
            reads,
            inputs_embeds=inputs_embeds,
            pos3=pos3,
        )

    def _forward_tree_step(
        self,
        ids: torch.Tensor,
        pos: torch.Tensor,
        ranges: torch.Tensor,
        page_table: torch.Tensor,
        kv_write_idx: torch.Tensor,
        lvl_seg_cu: torch.Tensor,
        lvl_seg_lens: torch.Tensor,
        lvl_n_segs: torch.Tensor,
        lvl_read_idx: torch.Tensor,
        lvl_write_idx: torch.Tensor,
        lvl_skip_wb: torch.Tensor,
        reads: torch.Tensor,
    ) -> torch.Tensor:
        return self.bb.forward_tree_tensors(
            ids, pos, ranges, page_table, kv_write_idx,
            lvl_seg_cu, lvl_seg_lens, lvl_n_segs,
            lvl_read_idx, lvl_write_idx, lvl_skip_wb,
            reads,
        )

    def _forward_tree_media_step(
        self,
        inputs_embeds: torch.Tensor,
        pos3: torch.Tensor,
        ranges: torch.Tensor,
        page_table: torch.Tensor,
        kv_write_idx: torch.Tensor,
        lvl_seg_cu: torch.Tensor,
        lvl_seg_lens: torch.Tensor,
        lvl_n_segs: torch.Tensor,
        lvl_read_idx: torch.Tensor,
        lvl_write_idx: torch.Tensor,
        lvl_skip_wb: torch.Tensor,
        reads: torch.Tensor,
    ) -> torch.Tensor:
        T = inputs_embeds.shape[0]
        dummy = torch.zeros(T, dtype=torch.int32, device=inputs_embeds.device)
        return self.bb.forward_tree_tensors(
            dummy, dummy, ranges, page_table, kv_write_idx,
            lvl_seg_cu, lvl_seg_lens, lvl_n_segs,
            lvl_read_idx, lvl_write_idx, lvl_skip_wb,
            reads,
            inputs_embeds=inputs_embeds,
            pos3=pos3,
        )

    @staticmethod
    def whole(req) -> bool:
        return False

    @staticmethod
    def flat_cost(req) -> tuple[int, int, int, int]:
        """(tokens, branch_slots, chunks, reads) for one flat item."""
        pre, sufs = req[0], req[1]
        if not sufs or len(sufs) == 1:
            n = len(pre) + sum(map(len, sufs))
            n_reads = len(req[4]) if len(req) > 4 else 1
            return n, 0, -(-n // CHUNK), n_reads
        n_reads = sum(map(len, req[4])) if len(req) > 4 else len(sufs)
        n_chunks = -(-len(pre) // CHUNK) + sum(-(-len(x) // CHUNK) for x in sufs)
        return len(pre) + sum(map(len, sufs)), len(sufs), n_chunks, n_reads

    def flat_rung(self, requests: int, tokens: int, branches: int, chunks: int, reads: int = 0) -> int | None:
        del chunks
        if not requests or requests > self.p_max or branches > self.b_max or reads > self.r_max:
            return None
        need = max(tokens, reads)
        for T in self.flat_ladder:
            if T >= need:
                return T
        return None

    def flat_shape(self, reqs) -> int | None:
        cost = [self.flat_cost(r) for r in reqs]
        return self.flat_rung(len(reqs), *(sum(c[k] for c in cost) for k in range(4)))

    def fits(self, prefix_len: int, branch_lens: list[int]) -> bool:
        return self.flat_rung(1, prefix_len + sum(branch_lens), len(branch_lens), 0, len(branch_lens)) is not None

    def _stage_flat(self, reqs: list, T: int) -> tuple[tuple[torch.Tensor, ...], int]:
        """Pack a round of requests into fixed-shape static-bucket tensors of length T."""
        ids = np.zeros(T, dtype=np.int32)
        pos = np.zeros(T, dtype=np.int32)
        ranges = np.zeros((4, T), dtype=np.int32)
        prefix_cu = np.zeros(self.p_max + 1, dtype=np.int32)
        prefix_lens = np.zeros(self.p_max, dtype=np.int32)
        branch_cu = np.zeros(self.b_max + 1, dtype=np.int32)
        branch_lens = np.zeros(self.b_max, dtype=np.int32)
        branch_h0 = np.zeros(self.b_max, dtype=np.int32)
        r_bucket = min(self.r_max, int(T))
        reads = np.zeros(r_bucket, dtype=np.int32)

        # Normalize single-branch requests into one causal sequence (matching Flide)
        items = []
        for req in reqs:
            pre, sufs = req[0], req[1]
            blk = len(req) > 3 and req[3]
            spots = req[4] if len(req) > 4 else None
            if len(sufs) == 1:
                items.append((list(pre) + list(sufs[0]), [], len(pre), blk, spots))
            else:
                items.append((list(pre), [list(s) for s in sufs], len(pre), blk, spots))

        # 1. Lay out all prefixes contiguously
        at = 0
        starts: list[int] = []
        n_pre = len(items)
        for j, (seq, _, p_len, blk, _) in enumerate(items):
            n = len(seq)
            s = slice(at, at + n)
            ar = np.arange(n, dtype=np.int32)
            ids[s] = seq
            pos[s] = ar
            ranges[0, s] = at
            if blk == "prefix":
                ranges[1, s] = np.where(ar < p_len, at + p_len, at + ar + 1)
            elif blk:
                ranges[1, s] = np.where(ar < p_len, at + p_len, at + n)
            else:
                ranges[1, s] = at + ar + 1
            ranges[2:, s] = 0
            prefix_cu[j] = at
            prefix_lens[j] = n
            starts.append(at)
            at += n
        prefix_cu[n_pre:] = at

        # 2. Lay out all branches contiguously after prefixes
        nread = 0
        b = 0
        for j, (seq, sufs, _, blk, spots) in enumerate(items):
            n = len(seq)
            p0 = starts[j]
            if not sufs:
                for a in spots or (n - 1,):
                    reads[nread] = p0 + int(a)
                    nread += 1
            for k, sfx in enumerate(sufs):
                m = len(sfx)
                s = slice(at, at + m)
                ar = np.arange(m, dtype=np.int32)
                ids[s] = sfx
                pos[s] = ar + n
                ranges[0, s] = p0
                ranges[1, s] = p0 + n
                ranges[2, s] = at
                ranges[3, s] = (at + m) if (blk and blk != "prefix") else (at + ar + 1)
                branch_cu[b] = at
                branch_lens[b] = m
                branch_h0[b] = j
                if m == 0:
                    fallback_pos = p0 + max(n - 1, 0)
                    for _ in (spots[k] if spots else (0,)):
                        reads[nread] = fallback_pos
                        nread += 1
                else:
                    for a in (spots[k] if spots else (m - 1,)):
                        reads[nread] = at + int(a)
                        nread += 1
                at += m
                b += 1
        branch_cu[b:] = at

        # 3. Padding tokens attend only to themselves (zero contamination)
        if at < T:
            ar_pad = np.arange(at, T, dtype=np.int32)
            ranges[0, at:T] = 0
            ranges[1, at:T] = 0
            ranges[2, at:T] = ar_pad
            ranges[3, at:T] = ar_pad + 1

        dev = self.device
        tensors = (
            torch.from_numpy(ids).to(dev),
            torch.from_numpy(pos).to(dev),
            torch.from_numpy(ranges).to(dev),
            torch.from_numpy(prefix_cu).to(dev),
            torch.from_numpy(prefix_lens).to(dev),
            torch.tensor([n_pre], dtype=torch.int32, device=dev),
            torch.from_numpy(branch_cu).to(dev),
            torch.from_numpy(branch_lens).to(dev),
            torch.from_numpy(branch_h0).to(dev),
            torch.tensor([b], dtype=torch.int32, device=dev),
            torch.from_numpy(reads).to(dev),
        )
        return tensors, nread

    @torch.inference_mode()
    def capture(self, shape: tuple[str, int]) -> bool:
        if shape in self.graphs:
            return True
        if shape in self.failed:
            return False
        kind, T = shape
        if kind != "flat":
            return False
        self._ensure_dynamo_limit()
        t0 = time.perf_counter()
        try:
            # Warmup with a valid dummy request containing 1 prefix + 2 branches so both passes compile
            p_len = max(16, T // 2)
            b_len = max(4, min(32, (T - p_len) // 2))
            dummy = [([1] * p_len, [[2] * b_len, [3] * b_len])]
            tensors, _ = self._stage_flat(dummy, T)
            out = self._compiled_fn(*tensors)
            synchronize(self.device)
            _ = out[0, 0].item()
            self.graphs[shape] = True
            log.info("compiled TPU flat graph T=%d in %.1fs", T, time.perf_counter() - t0)
            return True
        except Exception as exc:
            import traceback
            log.warning("TPU flat graph T=%d failed (%s: %s)\n%s", T, type(exc).__name__, str(exc)[:300], traceback.format_exc())
            self.failed.add(shape)
            return False

    def capture_flat(self, log_fn=None, max_tokens: int | None = None) -> None:
        t0 = time.perf_counter()
        shapes = [("flat", T) for T in self.flat_ladder if max_tokens is None or T <= max_tokens]
        for sh in shapes:
            self.capture(sh)
        msg = f"compiled {len(self.graphs)} TPU flat graphs in {time.perf_counter() - t0:.1f}s"
        if log_fn is not None:
            log_fn(msg)
        else:
            log.info(msg)

    def capture_all(self, log_fn=None, max_tokens: int | None = None) -> None:
        self.capture_flat(log_fn=log_fn, max_tokens=max_tokens)

    @staticmethod
    def _is_vision_dict(obj: Any) -> bool:
        return isinstance(obj, dict) and any(
            k in obj for k in ("pixel_values", "pixel_values_u8", "pixel_images_u8", "pixel_values_videos", "image_grid_thw", "video_grid_thw")
        )

    @classmethod
    def _has_req_media(cls, reqs: list, media: Any = None, vision: Any = None) -> bool:
        if vision is not None and any(v is not None for v in vision):
            return True
        if media is not None and isinstance(media, (list, tuple)) and any(cls._is_vision_dict(m) for m in media):
            return True
        for req in reqs:
            if len(req) > 2 and req[2] is not None:
                return True
        return False

    @classmethod
    def _has_unsupported_branch_media(cls, media: Any) -> bool:
        if media is None:
            return False
        if isinstance(media, (list, tuple)):
            return any(m is not None and not cls._is_vision_dict(m) for m in media)
        return not cls._is_vision_dict(media)

    def _stage_flat_media(
        self,
        reqs: list,
        T: int,
        *,
        vision: list | None = None,
        positions: list | None = None,
    ) -> tuple[tuple[torch.Tensor, ...], int]:
        """Stage a multimodal flat round into `(inputs_embeds, pos3, ranges, ...)` of static length T."""
        base_tensors, nread = self._stage_flat(reqs, T)
        ids_t, pos_t, *rest = base_tensors
        dev = self.device
        pos3_np = np.broadcast_to(pos_t.cpu().numpy()[None, :], (3, T)).copy()
        h_emb = self.bb.lm.embed_tokens(ids_t.long()).clone()

        # Normalize request layout identical to _stage_flat so offsets match 1:1
        items = []
        for j, req in enumerate(reqs):
            pre, sufs = list(req[0]), [list(s) for s in req[1]]
            raw_m = req[2] if len(req) > 2 else None
            v_dict, v_pos3, v_off = None, None, 0
            if isinstance(raw_m, tuple) and len(raw_m) >= 3:
                v_dict, v_pos3, v_off = raw_m[0], raw_m[1], int(raw_m[2] or 0)
            elif isinstance(raw_m, dict):
                v_dict = raw_m
                v_pos3 = raw_m.get("positions")
                v_off = int(raw_m.get("offset", 0) or 0)
            if vision is not None and j < len(vision) and vision[j] is not None:
                v_dict = vision[j]
            if positions is not None and j < len(positions) and positions[j] is not None:
                p_arg = positions[j]
                if isinstance(p_arg, tuple) and len(p_arg) == 2:
                    v_pos3, v_off = p_arg[0], int(p_arg[1] or 0)
                else:
                    v_pos3 = p_arg
            if v_dict is not None and v_pos3 is None:
                v_pos3, v_off = self.bb.vision_positions(pre, v_dict)
            if len(sufs) == 1:
                items.append((pre + sufs[0], [], len(pre), v_dict, v_pos3, v_off))
            else:
                items.append((pre, sufs, len(pre), v_dict, v_pos3, v_off))

        at = 0
        for seq, _, p_len, v_dict, v_pos3, v_off in items:
            n = len(seq)
            if v_pos3 is not None:
                rp3 = np.asarray(v_pos3, dtype=np.int32).reshape(3, p_len)
                pos3_np[:, at : at + p_len] = rp3
                if n > p_len:
                    tail = np.arange(p_len + v_off, n + v_off, dtype=np.int32)
                    pos3_np[:, at + p_len : at + n] = tail[None, :]
            if v_dict is not None:
                h_emb[at : at + p_len] = self.bb.encode_vision(
                    ids_t[at : at + p_len], h_emb[at : at + p_len], [v_dict], host_ids=seq[:p_len]
                )
            at += n

        for seq, sufs, _, _, _, v_off in items:
            n = len(seq)
            for sfx in sufs:
                m = len(sfx)
                if m > 0:
                    pos3_np[:, at : at + m] = (np.arange(m, dtype=np.int32) + n + v_off)[None, :]
                at += m

        pos3_t = torch.from_numpy(pos3_np).to(dev)
        return (h_emb, pos3_t, *rest), nread

    @torch.inference_mode()
    def capture_tree(
        self,
        log_fn=None,
        max_tokens: int | None = None,
        *,
        rungs: tuple[int, ...] | list[int] | None = None,
    ) -> None:
        """Initialize `TPURadixKVArena` and pre-warm ALL configured tree rungs up to `max_tokens` on TPU."""
        if not self.experimental_prefix_tree:
            return
        self._ensure_dynamo_limit()
        if getattr(self.bb, "radix_arena", None) is None and hasattr(self.bb, "init_radix_arena"):
            self.bb.init_radix_arena()
        if (
            is_tpu_device(self.device)
            and self.radix_arena is not None
            and self.radix_arena.k_pools
            and (self.radix_arena.num_gdn_layers == 0 or bool(self.radix_arena.rec_pools))
        ):
            t0 = time.perf_counter()
            s_max = max(self.p_max, self.b_max)
            r_max = self.r_max
            target_rungs = (
                list(rungs)
                if rungs is not None
                else [T for T in self.flat_ladder if max_tokens is None or T <= max_tokens]
            )
            compiled = 0
            dev = self.device
            for T in target_rungs:
                p_bucket = self.bb._select_tree_p_bucket(max(16, (int(T) + TPU_PAGE - 1) // TPU_PAGE))
                r_bucket = min(r_max, int(T))
                try:
                    out = self._tree_compiled_fn(
                        torch.zeros(T, dtype=torch.int32, device=dev),
                        torch.zeros(T, dtype=torch.int32, device=dev),
                        torch.zeros((6, T), dtype=torch.int32, device=dev),
                        torch.zeros(p_bucket, dtype=torch.int32, device=dev),
                        torch.zeros(T, dtype=torch.int32, device=dev),
                        torch.zeros((4, s_max + 1), dtype=torch.int32, device=dev),
                        torch.zeros((4, s_max), dtype=torch.int32, device=dev),
                        torch.zeros((4, 1), dtype=torch.int32, device=dev),
                        torch.zeros((4, s_max), dtype=torch.int32, device=dev),
                        torch.zeros((4, s_max), dtype=torch.int32, device=dev),
                        torch.ones((4, s_max), dtype=torch.bool, device=dev),
                        torch.zeros(r_bucket, dtype=torch.int32, device=dev),
                    )
                    synchronize(dev)
                    _ = out[0, 0].item()
                    self.graphs[("tree", T)] = True
                    compiled += 1
                except Exception as exc:
                    log.warning("TPU prefix-tree warmup T=%d failed (%s: %s)", T, type(exc).__name__, str(exc)[:300])
            msg = f"initialized TPU prefix-tree radix arena and compiled {compiled} tree graph(s) in {time.perf_counter() - t0:.1f}s"
        else:
            msg = "initialized TPU experimental prefix-tree radix arena"
        if log_fn is not None:
            log_fn(msg)
        else:
            log.info(msg)

    def radix_apply_step_plan(self, plan_or_flat: Any):
        """Forward Rank-0 broadcast `StepPlan` to the underlying backbone's `TPURadixKVArena`."""
        return self.bb.radix_apply_step_plan(plan_or_flat)

    @torch.inference_mode()
    def run_tree(
        self,
        reqs: list,
        media: Any = None,
        *,
        media_keys: Any = None,
        vision: Any = None,
        positions: Any = None,
        media_key_page_size: int = 64,
    ) -> torch.Tensor | None:
        """Execute causal text or multimodal requests through `Qwen35Tpu.forward_tree` when prefix-tree mode is active."""
        if not self.experimental_prefix_tree:
            return None
        if self._has_unsupported_branch_media(media):
            return None
        if not hasattr(self.bb, "forward_tree"):
            return None
        self._ensure_dynamo_limit()
        eff_vision = vision
        if eff_vision is None and media is not None:
            if isinstance(media, (list, tuple)) and any(self._is_vision_dict(m) for m in media):
                eff_vision = list(media)
            elif self._is_vision_dict(media):
                eff_vision = [media]
        return self.bb.forward_tree(
            reqs,
            flat_ladder=self.flat_ladder,
            s_max=max(self.p_max, self.b_max),
            r_max=self.r_max,
            step_fn=self._tree_compiled_fn,
            media_step_fn=self._tree_media_compiled_fn,
            vision=eff_vision,
            positions=positions,
            media_keys=media_keys,
            media_key_page_size=media_key_page_size,
        )

    def _split_flat_batches(self, reqs: list, max_tokens: int) -> list[list] | None:
        """Greedily partition `reqs` into VMEM-safe sub-batches that each fit `flat_shape` and `max_tokens`.

        A single request whose token count exceeds `max_tokens` is still emitted as its own
        singleton sub-batch `[req]` as long as `self.flat_shape([req]) is not None`.
        """
        batches: list[list] = []
        cur: list = []
        cur_tok = 0
        for req in reqs:
            if self.flat_shape([req]) is None:
                return None
            tok_r = self.flat_cost(req)[0]
            if tok_r > max_tokens:
                if cur:
                    batches.append(cur)
                    cur = []
                    cur_tok = 0
                batches.append([req])
                continue
            if cur and (cur_tok + tok_r > max_tokens or self.flat_shape(cur + [req]) is None):
                batches.append(cur)
                cur = [req]
                cur_tok = tok_r
            else:
                cur.append(req)
                cur_tok += tok_r
        if cur:
            batches.append(cur)
        return batches

    @torch.inference_mode()
    def run_flat(
        self,
        reqs: list,
        media: Any = None,
        *,
        media_keys: Any = None,
        vision: Any = None,
        positions: Any = None,
        media_key_page_size: int = 64,
    ) -> torch.Tensor | None:
        if self._has_unsupported_branch_media(media):
            return None
        self._ensure_dynamo_limit()
        if self.experimental_prefix_tree and self.radix_arena is not None:
            out_tree = self.run_tree(
                reqs,
                media=media,
                media_keys=media_keys,
                vision=vision,
                positions=positions,
                media_key_page_size=media_key_page_size,
            )
            if out_tree is not None:
                return out_tree

        has_mm = self._has_req_media(reqs, media=media, vision=vision)
        if has_mm and not self.media:
            return None

        max_safe = self.bb.max_safe_flat_tokens() if hasattr(self.bb, "max_safe_flat_tokens") else None
        eff_cap = min(self.flat_max, max_safe) if max_safe is not None else self.flat_max
        total_tok = sum(self.flat_cost(r)[0] for r in reqs)
        T = self.flat_shape(reqs)

        # VMEM-safe chunked round fallback when multi-request flat batch exceeds safe token budget
        if len(reqs) > 1 and (T is None or total_tok > eff_cap):
            sub_batches = self._split_flat_batches(reqs, eff_cap)
            if sub_batches is None:
                return None
            parts: list[torch.Tensor] = []
            offset = 0
            for sub in sub_batches:
                n_s = len(sub)
                sub_media = media[offset : offset + n_s] if isinstance(media, (list, tuple)) else media
                sub_mk = media_keys[offset : offset + n_s] if isinstance(media_keys, (list, tuple)) else media_keys
                sub_vis = vision[offset : offset + n_s] if isinstance(vision, (list, tuple)) else vision
                sub_pos = positions[offset : offset + n_s] if isinstance(positions, (list, tuple)) else positions
                out_s = self.run_flat(
                    sub,
                    media=sub_media,
                    media_keys=sub_mk,
                    vision=sub_vis,
                    positions=sub_pos,
                    media_key_page_size=media_key_page_size,
                )
                if out_s is None:
                    return None
                parts.append(out_s)
                offset += n_s
            return torch.cat(parts, dim=0)

        if T is None:
            return None
        if has_mm:
            eff_vision = vision
            if eff_vision is None and media is not None:
                if isinstance(media, (list, tuple)) and any(self._is_vision_dict(m) for m in media):
                    eff_vision = list(media)
                elif self._is_vision_dict(media):
                    eff_vision = [media]
            tensors, nread = self._stage_flat_media(reqs, T, vision=eff_vision, positions=positions)
            out = self._media_compiled_fn(*tensors)
            return out[:nread]

        if not self.capture(("flat", T)):
            return None
        tensors, nread = self._stage_flat(reqs, T)
        out = self._compiled_fn(*tensors)
        return out[:nread]

    @torch.inference_mode()
    def run_media(
        self,
        prefix: list[int],
        suffixes: list[list[int]],
        vision: dict[str, Any],
        positions: Any,
        offset: int,
        *,
        media_keys: Any = None,
        lazy: bool = True,
    ) -> torch.Tensor | None:
        """Flide `RequestGraphs.run_media` contract for multimodal prefixes (with optional `media_keys`)."""
        del lazy
        if not self.media:
            return None
        req = (prefix, suffixes, (vision, positions, int(offset)))
        mk_arg = [media_keys] if media_keys is not None else None
        return self.run_flat([req], media_keys=mk_arg)

    @torch.inference_mode()
    def run(self, prefix: list[int], suffixes: list[list[int]], lazy: bool = True) -> torch.Tensor | None:
        del lazy
        return self.run_flat([(prefix, suffixes)])
