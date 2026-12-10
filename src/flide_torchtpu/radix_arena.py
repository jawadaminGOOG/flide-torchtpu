# SPDX-License-Identifier: Apache-2.0
"""TPU 128-token Patricia Radix KV + GDN Mark Arena (`TPURadixKVArena`).

Opt-in experimental prefix-tree cache designed for TorchTPU:
  - `TPU_PAGE = 128`: aligns every KV page to the TPU MXU 128x128 tile size.
  - Static per-layer KV pools of shape `(H_kv, max_pages + 1, TPU_PAGE, D)` where
    **page index `0` is the eagerly reserved dump page** and allocatable pages are
    strictly `1..max_pages` (zero out-of-bounds accesses).
  - Unified byte budget covering both KV pages and GDN recurrent/conv state marks
    (`mark_dtype` defaults to `"fp32"`; `"bf16"` is allowed only when not batch-invariant).
  - Patricia-compressed radix edges over `TPU_PAGE = 128` aligned blocks with
    128-bit `blake2b` digests, optional per-block `media_keys` salt (preventing
    multimodal `<|image_pad|>` collisions), and exact `np.array_equal` verification.
  - Sub-page remainders (`0..127` tokens) never enter the trie and are returned
    cleanly for live recomputation/merging.
  - O(1) leaf-only SLRU eviction (`probation` / `protected` OrderedDicts over leaves;
    internal ancestor nodes and pinned in-flight nodes are never evicted).
  - Generation/step-fenced `match_and_pin` / `unpin` lifecycle.
  - Rank-0 lockstep broadcast payload (`export_step_plan` / `apply_step_plan`)
    producing compact `int32` arrays `(page_table, write_pages, mark_slots)` for
    ICI broadcast across TP ranks.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
import hashlib
import os
import struct
from typing import Any, Callable, Sequence

import numpy as np
import torch

TPU_PAGE: int = 128
DUMP_PAGE_IDX: int = 0
DUMP_MARK_IDX: int = 0
DEFAULT_PROTECTED_RATIO: float = 0.75

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_DTYPE_BYTES = {
    torch.float32: 4,
    torch.bfloat16: 2,
    torch.float16: 2,
    torch.float8_e4m3fn: 1,
    torch.int8: 1,
    torch.uint8: 1,
}


def is_prefix_tree_enabled() -> bool:
    """Return True iff `FLIDE_TPU_PREFIX_TREE` opts into the experimental prefix tree."""
    return os.environ.get("FLIDE_TPU_PREFIX_TREE", "0").strip().lower() in _TRUE_VALUES


def resolve_session_mark_dtype(
    mark_dtype: str | None = None,
    *,
    batch_invariant: bool = False,
    experimental_prefix_tree: bool = True,
) -> str:
    """Validate and resolve GDN session mark dtype (`'fp32'` or `'bf16'`).

    Auto-refuses `'bf16'` when `batch_invariant=True` or when `experimental_prefix_tree=False`.
    """
    raw = mark_dtype if mark_dtype is not None else os.environ.get("FLIDE_TPU_SESSION_MARK_DTYPE", "fp32")
    resolved = str(raw).strip().lower()
    if resolved not in ("fp32", "bf16"):
        raise ValueError(f"session mark dtype must be 'fp32' or 'bf16', got {raw!r}")
    if resolved == "bf16" and batch_invariant:
        raise ValueError(
            "session mark dtype 'bf16' is refused when --batch-invariant / batch_invariant=True; use 'fp32'"
        )
    if resolved == "bf16" and not experimental_prefix_tree:
        raise ValueError(
            "session mark dtype 'bf16' is refused when --experimental-prefix-tree is off; "
            "enable --experimental-prefix-tree or FLIDE_TPU_PREFIX_TREE=1"
        )
    return resolved


def _mark_dtype_to_torch(mark_dtype: str) -> torch.dtype:
    return torch.float32 if mark_dtype == "fp32" else torch.bfloat16


def _encode_media_key(key: Any) -> bytes | None:
    if key is None or key == "" or key == b"":
        return None
    if isinstance(key, bytes):
        return key
    if isinstance(key, bytearray):
        return bytes(key) if len(key) > 0 else None
    if isinstance(key, str):
        return key.encode("utf-8")
    return repr(key).encode("utf-8")


def rebucket_media_keys_64_to_128(
    media_keys_64: Sequence[Any] | dict[int, Any] | np.ndarray | None,
    n_pages_128: int,
) -> tuple[bytes | None, ...]:
    """Re-bucket Flide's 64-token-page `media_keys` (2-to-1) into `TPU_PAGE=128` block media salts."""
    if n_pages_128 <= 0:
        return ()
    if media_keys_64 is None:
        return (None,) * n_pages_128
    if isinstance(media_keys_64, dict):
        get_key = lambda idx: _encode_media_key(media_keys_64.get(idx))
    else:
        seq = media_keys_64.tolist() if isinstance(media_keys_64, np.ndarray) else list(media_keys_64)
        get_key = lambda idx: _encode_media_key(seq[idx]) if idx < len(seq) else None

    out: list[bytes | None] = []
    for p in range(n_pages_128):
        k0 = get_key(2 * p)
        k1 = get_key(2 * p + 1)
        if k0 is None and k1 is None:
            out.append(None)
        else:
            h = hashlib.blake2b(digest_size=16)
            for k in (k0, k1):
                if k is None:
                    h.update(b"\x00")
                else:
                    h.update(b"\x01")
                    h.update(struct.pack("!I", len(k)))
                    h.update(k)
            out.append(h.digest())
    return tuple(out)


def _normalize_block_media_keys(
    n_pages: int,
    media_keys: Any,
    n_tokens: int,
) -> tuple[bytes | None, ...]:
    """Normalize optional per-block, per-token, dict, or scalar media salt into length `n_pages`."""
    if n_pages == 0:
        return ()
    if media_keys is None:
        return (None,) * n_pages
    if isinstance(media_keys, (bytes, bytearray, str)):
        enc = _encode_media_key(media_keys)
        return (enc,) * n_pages
    if isinstance(media_keys, dict):
        return tuple(_encode_media_key(media_keys.get(i)) for i in range(n_pages))
    if isinstance(media_keys, np.ndarray):
        seq = media_keys.tolist()
    elif isinstance(media_keys, Sequence):
        seq = list(media_keys)
    else:
        enc = _encode_media_key(media_keys)
        return (enc,) * n_pages

    if len(seq) == n_pages:
        return tuple(_encode_media_key(k) for k in seq)
    if len(seq) >= n_pages * TPU_PAGE and len(seq) == n_tokens:
        out: list[bytes | None] = []
        for i in range(n_pages):
            chunk = seq[i * TPU_PAGE : (i + 1) * TPU_PAGE]
            if all(x is None or x == 0 or x == "" or x == b"" for x in chunk):
                out.append(None)
            else:
                h = hashlib.blake2b(digest_size=16)
                for x in chunk:
                    enc = _encode_media_key(x)
                    if enc is None:
                        h.update(b"\x00")
                    else:
                        h.update(b"\x01")
                        h.update(struct.pack("!I", len(enc)))
                        h.update(enc)
                out.append(h.digest())
        return tuple(out)
    raise ValueError(
        f"media_keys length ({len(seq)}) must match n_full_pages ({n_pages}) or n_tokens ({n_tokens})"
    )


def hash_page_block(tokens_128: np.ndarray, media_key: bytes | None = None) -> bytes:
    """Compute a 128-bit `blake2b` digest for one `TPU_PAGE=128` token block + optional media salt."""
    arr = np.ascontiguousarray(tokens_128, dtype=np.int32)
    if arr.shape != (TPU_PAGE,):
        raise ValueError(f"Expected block shape ({TPU_PAGE},), got {arr.shape}")
    h = hashlib.blake2b(digest_size=16)
    if media_key is None:
        h.update(b"\x00")
    else:
        h.update(b"\x01")
        h.update(struct.pack("!Q", len(media_key)))
        h.update(media_key)
    h.update(arr.tobytes())
    return h.digest()


def _normalize_tokens(tokens: Sequence[int] | np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(tokens, torch.Tensor):
        arr = tokens.detach().cpu().numpy()
    else:
        arr = np.asarray(tokens)
    if arr.ndim != 1:
        raise ValueError(f"tokens must be 1D, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.int32)


@dataclass(eq=False)
class RadixNode:
    """Patricia-compressed radix edge holding `k >= 1` contiguous 128-token blocks."""

    node_id: int
    parent: RadixNode | None
    tokens: np.ndarray  # [k, TPU_PAGE] int32
    media_keys: tuple[bytes | None, ...]
    block_digests: tuple[bytes, ...]
    page_ids: list[int]
    mark_slots: list[int | None]
    children: dict[bytes, list[RadixNode]] = field(default_factory=dict)
    pin_count: int = 0
    hits: int = 0
    in_protected: bool = False

    @property
    def num_blocks(self) -> int:
        return len(self.page_ids)

    @property
    def first_digest(self) -> bytes:
        return self.block_digests[0]

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    @property
    def num_marks(self) -> int:
        return sum(1 for m in self.mark_slots if m is not None)


@dataclass(frozen=True)
class PinLease:
    """Generation- and step-fenced pin lease over matched radix nodes."""

    lease_id: int
    step_id: int
    generation: int
    node_ids: tuple[int, ...]
    page_ids: tuple[int, ...]
    mark_slot: int


@dataclass(frozen=True)
class MatchResult:
    """Result of matching a token sequence against `TPURadixKVArena`."""

    matched_pages: tuple[int, ...]
    matched_tokens: int
    unmatched_tokens: np.ndarray
    subpage_remainder: np.ndarray
    mark_slot: int
    mark_token_pos: int
    lease_id: int | None
    step_id: int
    generation: int
    node_ids: tuple[int, ...]


@dataclass(frozen=True)
class InsertResult:
    """Result of inserting a token sequence's full 128-token pages into `TPURadixKVArena`."""

    page_ids: tuple[int, ...]
    new_page_ids: tuple[int, ...]
    mark_slots: tuple[int, ...]
    cached_tokens: int
    subpage_remainder: np.ndarray
    leaf_node_id: int | None
    evicted_pages: tuple[int, ...]
    evicted_marks: tuple[int, ...]


@dataclass(frozen=True)
class StepPlan:
    """Rank-0 lockstep broadcast payload (`int32` arrays) for TP ranks."""

    step_id: int
    generation: int
    page_table: np.ndarray       # [max_logical_pages] int32, 0 = dump page
    write_pages: np.ndarray      # [n_write] int32, 0 = dump/skip
    mark_slots: np.ndarray       # [n_marks] int32, 0 = dump/skip
    read_mark_slots: np.ndarray  # [n_read_marks] int32, 0 = fresh zero
    evicted_pages: np.ndarray    # [n_evicted_pages] int32
    evicted_marks: np.ndarray    # [n_evicted_marks] int32
    page_ops: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    mark_ops: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))

    def as_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return compact `(page_table, write_pages, mark_slots)` int32 arrays."""
        return (self.page_table, self.write_pages, self.mark_slots)

    def to_flat_int32(self) -> np.ndarray:
        """Pack the entire plan into one contiguous `int32` vector for ICI broadcast."""
        arrays = (
            self.page_table,
            self.write_pages,
            self.mark_slots,
            self.read_mark_slots,
            self.evicted_pages,
            self.evicted_marks,
            self.page_ops,
            self.mark_ops,
        )
        header = np.array(
            [self.step_id, self.generation, *(int(a.size) for a in arrays)],
            dtype=np.int32,
        )
        return np.concatenate([header, *(np.ascontiguousarray(a, dtype=np.int32).ravel() for a in arrays)])

    @classmethod
    def from_flat_int32(cls, flat: np.ndarray) -> "StepPlan":
        """Unpack a flat `int32` vector produced by `to_flat_int32()`."""
        arr = np.ascontiguousarray(flat, dtype=np.int32).ravel()
        if arr.size < 10:
            raise ValueError(f"Corrupt StepPlan buffer: length {arr.size} < 10")
        step_id = int(arr[0])
        generation = int(arr[1])
        lengths = [int(x) for x in arr[2:10]]
        if any(n < 0 for n in lengths) or 10 + sum(lengths) != arr.size:
            raise ValueError(f"Corrupt StepPlan buffer: header lengths {lengths} vs size {arr.size}")
        off = 10
        parts: list[np.ndarray] = []
        for n in lengths:
            parts.append(arr[off : off + n].copy())
            off += n
        return cls(
            step_id=step_id,
            generation=generation,
            page_table=parts[0],
            write_pages=parts[1],
            mark_slots=parts[2],
            read_mark_slots=parts[3],
            evicted_pages=parts[4],
            evicted_marks=parts[5],
            page_ops=parts[6],
            mark_ops=parts[7],
        )


class TPURadixKVArena:
    """128-token paged Patricia Radix KV + GDN state mark arena with O(1) leaf-only SLRU."""

    def __init__(
        self,
        *,
        num_attn_layers: int,
        num_kv_heads: int,
        head_dim: int,
        max_pages: int | None = None,
        budget_bytes: int | None = None,
        kv_dtype: torch.dtype = torch.bfloat16,
        num_gdn_layers: int = 0,
        gdn_num_v_heads: int = 0,
        gdn_head_k_dim: int = 0,
        gdn_head_v_dim: int = 0,
        gdn_conv_dim: int = 0,
        gdn_conv_kernel: int = 4,
        max_marks: int | None = None,
        mark_dtype: str = "fp32",
        batch_invariant: bool = False,
        protected_ratio: float = DEFAULT_PROTECTED_RATIO,
        mark_stride_pages: int = 2,
        device: str | torch.device = "cpu",
        allocate_buffers: bool = True,
        hash_fn: Callable[[np.ndarray, bytes | None], bytes] | None = None,
    ):
        if num_attn_layers < 1 or num_kv_heads < 1 or head_dim < 1:
            raise ValueError(
                f"Invalid attention dims: layers={num_attn_layers}, hkv={num_kv_heads}, hd={head_dim}"
            )
        if not (0.0 < protected_ratio <= 1.0):
            raise ValueError(f"protected_ratio must be in (0, 1], got {protected_ratio}")
        if mark_stride_pages < 1:
            raise ValueError(f"mark_stride_pages must be >= 1, got {mark_stride_pages}")

        self.mark_dtype = resolve_session_mark_dtype(mark_dtype, batch_invariant=batch_invariant)
        self.batch_invariant = bool(batch_invariant)
        self.rec_torch_dtype = _mark_dtype_to_torch(self.mark_dtype)
        self.kv_dtype = kv_dtype
        self.device = torch.device(device)
        self.protected_ratio = float(protected_ratio)
        self._hash_fn = hash_fn

        self.num_attn_layers = int(num_attn_layers)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)

        self.num_gdn_layers = int(num_gdn_layers)
        self.gdn_num_v_heads = int(gdn_num_v_heads)
        self.gdn_head_k_dim = int(gdn_head_k_dim)
        self.gdn_head_v_dim = int(gdn_head_v_dim)
        self.gdn_conv_dim = int(gdn_conv_dim)
        self.gdn_conv_kernel = int(gdn_conv_kernel)

        kv_elem_bytes = _DTYPE_BYTES.get(kv_dtype, torch.tensor([], dtype=kv_dtype).element_size())
        rec_elem_bytes = 4 if self.mark_dtype == "fp32" else 2
        self.kv_page_bytes: int = self.num_attn_layers * 2 * self.num_kv_heads * TPU_PAGE * self.head_dim * kv_elem_bytes
        if self.num_gdn_layers > 0:
            conv_elems = max(self.gdn_conv_kernel - 1, 0) * self.gdn_conv_dim
            rec_elems = self.gdn_num_v_heads * self.gdn_head_k_dim * self.gdn_head_v_dim
            self.mark_slot_bytes: int = self.num_gdn_layers * (rec_elems * rec_elem_bytes + conv_elems * 4)
        else:
            self.mark_slot_bytes = 0

        # Resolve max_pages, max_marks, and unified budget_bytes
        dump_bytes = 0
        deducted_dump_mark = False
        if allocate_buffers and max_pages is None and budget_bytes is not None:
            # Index 0 is eagerly reserved as dump page (and dump mark when GDN marks are enabled)
            has_gdn_marks = self.num_gdn_layers > 0 and self.mark_slot_bytes > 0 and (max_marks is None or max_marks > 0)
            if has_gdn_marks and max_marks is None and int(budget_bytes) - self.kv_page_bytes - self.mark_slot_bytes < self.kv_page_bytes:
                # Budget cannot fit dump mark + >=2 KV pages; drop GDN marks rather than failing needlessly
                has_gdn_marks = False
            dump_bytes = self.kv_page_bytes + (self.mark_slot_bytes if has_gdn_marks else 0)
            deducted_dump_mark = bool(has_gdn_marks)

        if max_pages is None:
            if budget_bytes is None:
                raise ValueError("Must specify at least one of `max_pages` or `budget_bytes`")
            usable_budget = int(budget_bytes) - dump_bytes
            if usable_budget < self.kv_page_bytes:
                raise ValueError(
                    f"budget_bytes ({budget_bytes}) is smaller than one KV page ({self.kv_page_bytes}) "
                    f"plus dump slot overhead ({dump_bytes})"
                )
            if self.num_gdn_layers > 0 and self.mark_slot_bytes > 0 and (not allocate_buffers or deducted_dump_mark or max_marks is not None):
                if max_marks is not None:
                    rem = usable_budget - max_marks * self.mark_slot_bytes
                    if rem < self.kv_page_bytes:
                        raise ValueError("budget_bytes too small for requested max_marks plus >=1 KV page")
                    max_pages = rem // self.kv_page_bytes
                else:
                    # Unified budget sizing: 1 mark per `mark_stride_pages` pages
                    bundle_bytes = mark_stride_pages * self.kv_page_bytes + self.mark_slot_bytes
                    bundles = max(1, usable_budget // bundle_bytes)
                    max_marks = min(bundles, usable_budget // max(self.mark_slot_bytes, 1))
                    rem = usable_budget - max_marks * self.mark_slot_bytes
                    max_pages = max(1, rem // self.kv_page_bytes)
                    # Guarantee static capacities never exceed usable_budget when both are allocated
                    while max_pages * self.kv_page_bytes + max_marks * self.mark_slot_bytes > usable_budget and max_marks > 0:
                        max_marks -= 1
                        max_pages = (usable_budget - max_marks * self.mark_slot_bytes) // self.kv_page_bytes
                    # If max_marks shrank to 0, GDN pools are not allocated -> refund dump mark overhead
                    if max_marks == 0 and deducted_dump_mark:
                        dump_bytes = self.kv_page_bytes
                        deducted_dump_mark = False
                        usable_budget = int(budget_bytes) - dump_bytes
                        max_pages = usable_budget // self.kv_page_bytes
            else:
                max_pages = usable_budget // self.kv_page_bytes
                max_marks = 0
        else:
            if max_pages < 1:
                raise ValueError(f"max_pages must be >= 1, got {max_pages}")
            if max_marks is None:
                if self.num_gdn_layers > 0 and self.mark_slot_bytes > 0:
                    if budget_bytes is not None:
                        rem = max(0, budget_bytes - max_pages * self.kv_page_bytes)
                        max_marks = max(1, rem // self.mark_slot_bytes) if rem >= self.mark_slot_bytes else max(
                            1, (max_pages + mark_stride_pages - 1) // mark_stride_pages
                        )
                    else:
                        max_marks = max(1, (max_pages + mark_stride_pages - 1) // mark_stride_pages)
                else:
                    max_marks = 0
            elif max_marks < 0:
                raise ValueError(f"max_marks must be >= 0, got {max_marks}")

        self.max_pages: int = int(max_pages)
        self.max_marks: int = int(max_marks)
        if budget_bytes is None:
            self.budget_bytes: int = self.max_pages * self.kv_page_bytes + self.max_marks * self.mark_slot_bytes
        elif dump_bytes > 0:
            self.budget_bytes = int(budget_bytes) - dump_bytes
        else:
            if budget_bytes < self.kv_page_bytes:
                raise ValueError(
                    f"budget_bytes ({budget_bytes}) must hold at least one KV page ({self.kv_page_bytes})"
                )
            self.budget_bytes = int(budget_bytes)

        # Static per-layer KV and GDN mark pools (index 0 eagerly reserved as dump slot)
        self.k_pools: list[torch.Tensor] = []
        self.v_pools: list[torch.Tensor] = []
        self.conv_pools: list[torch.Tensor] = []
        self.rec_pools: list[torch.Tensor] = []
        if allocate_buffers:
            for _ in range(self.num_attn_layers):
                self.k_pools.append(
                    torch.zeros(
                        (self.num_kv_heads, self.max_pages + 1, TPU_PAGE, self.head_dim),
                        dtype=self.kv_dtype,
                        device=self.device,
                    )
                )
                self.v_pools.append(
                    torch.zeros(
                        (self.num_kv_heads, self.max_pages + 1, TPU_PAGE, self.head_dim),
                        dtype=self.kv_dtype,
                        device=self.device,
                    )
                )
            if self.num_gdn_layers > 0 and self.max_marks > 0:
                conv_k_minus_1 = max(self.gdn_conv_kernel - 1, 0)
                for _ in range(self.num_gdn_layers):
                    self.conv_pools.append(
                        torch.zeros(
                            (self.max_marks + 1, conv_k_minus_1, self.gdn_conv_dim),
                            dtype=torch.float32,
                            device=self.device,
                        )
                    )
                    self.rec_pools.append(
                        torch.zeros(
                            (self.max_marks + 1, self.gdn_num_v_heads, self.gdn_head_k_dim, self.gdn_head_v_dim),
                            dtype=self.rec_torch_dtype,
                            device=self.device,
                        )
                    )

        # Initialize trie, SLRU, free lists, leases, and fencing counters
        self.generation: int = 0
        self.step_id: int = 0
        self._init_runtime_state()

    def _init_runtime_state(self) -> None:
        # Page 0 and mark 0 are eagerly reserved dump slots; free lists contain 1..max_* strictly.
        self._free_pages: deque[int] = deque(range(1, self.max_pages + 1))
        self._allocated_pages: set[int] = set()
        self._free_marks: deque[int] = deque(range(1, self.max_marks + 1))
        self._allocated_marks: set[int] = set()

        self._next_node_id: int = 1
        self._root = RadixNode(
            node_id=0,
            parent=None,
            tokens=np.empty((0, TPU_PAGE), dtype=np.int32),
            media_keys=(),
            block_digests=(),
            page_ids=[],
            mark_slots=[],
        )
        self._nodes: dict[int, RadixNode] = {0: self._root}

        # O(1) leaf-only SLRU queues: node_id -> RadixNode (LRU at front, MRU at end)
        self._probation: OrderedDict[int, RadixNode] = OrderedDict()
        self._protected: OrderedDict[int, RadixNode] = OrderedDict()
        self._protected_bytes: int = 0

        # Active in-flight leases: lease_id -> set[node_id] (plus PinLease record)
        self._next_lease_id: int = 1
        self._leases: dict[int, PinLease] = {}
        self._lease_nodes: dict[int, set[int]] = {}

        # Pending evictions & chronological slot op-log (+id=alloc, -id=evict) since last `export_step_plan()`
        self._pending_evicted_pages: list[int] = []
        self._pending_evicted_marks: list[int] = []
        self._pending_page_ops: list[int] = []
        self._pending_mark_ops: list[int] = []

        # Telemetry
        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0
        self.hash_collisions: int = 0

    def reset(self) -> None:
        """Clear trie and free all non-dump pages/marks, advancing the generation fence."""
        self.generation += 1
        self._init_runtime_state()
        for kp, vp in zip(self.k_pools, self.v_pools):
            kp[:, DUMP_PAGE_IDX].zero_()
            vp[:, DUMP_PAGE_IDX].zero_()
        for cp, rp in zip(self.conv_pools, self.rec_pools):
            cp[DUMP_MARK_IDX].zero_()
            rp[DUMP_MARK_IDX].zero_()

    # ---- Accounting properties ------------------------------------------------

    @property
    def used_pages(self) -> int:
        return len(self._allocated_pages)

    @property
    def free_pages_count(self) -> int:
        return len(self._free_pages)

    @property
    def used_marks(self) -> int:
        return len(self._allocated_marks)

    @property
    def free_marks_count(self) -> int:
        return len(self._free_marks)

    @property
    def used_bytes(self) -> int:
        return self.used_pages * self.kv_page_bytes + self.used_marks * self.mark_slot_bytes

    @property
    def pool_bytes(self) -> int:
        """Total physical bytes allocated across static KV and GDN pools (including dump slots)."""
        total = 0
        for t in (*self.k_pools, *self.v_pools, *self.conv_pools, *self.rec_pools):
            total += int(t.numel()) * int(t.element_size())
        return total

    @property
    def active_lease_count(self) -> int:
        return len(self._leases)

    def _node_bytes(self, node: RadixNode) -> int:
        return node.num_blocks * self.kv_page_bytes + node.num_marks * self.mark_slot_bytes

    def _hash_block(self, tokens_128: np.ndarray, media_key: bytes | None) -> bytes:
        fn = self._hash_fn if self._hash_fn is not None else hash_page_block
        return fn(tokens_128, media_key)

    # ---- Pool read/write helpers (bounds-checked; index 0 is dump) ------------

    def write_kv_page(
        self,
        layer_idx: int,
        page_id: int,
        k_page: torch.Tensor,
        v_page: torch.Tensor,
    ) -> None:
        """Write `[H_kv, 128, D]` K and V slices into physical `page_id` (0 = no-op dump)."""
        if page_id < 0 or page_id > self.max_pages:
            raise IndexError(f"KV page_id {page_id} out of bounds [0, {self.max_pages}]")
        if page_id == DUMP_PAGE_IDX:
            return
        self.k_pools[layer_idx][:, page_id].copy_(k_page.to(dtype=self.kv_dtype, device=self.device))
        self.v_pools[layer_idx][:, page_id].copy_(v_page.to(dtype=self.kv_dtype, device=self.device))

    def read_kv_page(self, layer_idx: int, page_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Read `[H_kv, 128, D]` views from physical `page_id` in `[0, max_pages]`."""
        if page_id < 0 or page_id > self.max_pages:
            raise IndexError(f"KV page_id {page_id} out of bounds [0, {self.max_pages}]")
        return self.k_pools[layer_idx][:, page_id], self.v_pools[layer_idx][:, page_id]

    def write_gdn_mark(
        self,
        gdn_layer_idx: int,
        mark_slot: int,
        conv_state: torch.Tensor,
        rec_state: torch.Tensor,
    ) -> None:
        """Write GDN `(conv_state, rec_state)` into `mark_slot` (0 = no-op dump)."""
        if mark_slot < 0 or mark_slot > self.max_marks:
            raise IndexError(f"GDN mark_slot {mark_slot} out of bounds [0, {self.max_marks}]")
        if mark_slot == DUMP_MARK_IDX:
            return
        self.conv_pools[gdn_layer_idx][mark_slot].copy_(conv_state.to(dtype=torch.float32, device=self.device))
        self.rec_pools[gdn_layer_idx][mark_slot].copy_(rec_state.to(dtype=self.rec_torch_dtype, device=self.device))

    # ---- O(1) leaf-only SLRU maintenance --------------------------------------

    def _slru_remove(self, node: RadixNode) -> None:
        nid = node.node_id
        if nid in self._probation:
            del self._probation[nid]
        elif nid in self._protected:
            del self._protected[nid]
            self._protected_bytes = max(0, self._protected_bytes - self._node_bytes(node))

    def _slru_add_leaf(self, node: RadixNode, *, to_protected: bool = False) -> None:
        if node is self._root or not node.is_leaf:
            return
        self._slru_remove(node)
        nid = node.node_id
        if to_protected:
            node.in_protected = True
            self._protected[nid] = node
            self._protected_bytes += self._node_bytes(node)
            self._enforce_protected_cap()
        else:
            node.in_protected = False
            self._probation[nid] = node

    def _slru_touch_leaf(self, node: RadixNode) -> None:
        if node is self._root or not node.is_leaf:
            return
        nid = node.node_id
        if nid in self._protected:
            self._protected.move_to_end(nid)
        elif nid in self._probation:
            # Promote probation -> protected on hit
            del self._probation[nid]
            node.in_protected = True
            self._protected[nid] = node
            self._protected_bytes += self._node_bytes(node)
            self._enforce_protected_cap()
        else:
            self._slru_add_leaf(node, to_protected=(node.hits > 0))

    def _enforce_protected_cap(self) -> None:
        cap = int(self.budget_bytes * self.protected_ratio)
        # Keep at least the single most recently promoted leaf if it alone exceeds cap
        while len(self._protected) > 1 and self._protected_bytes > cap:
            _, demoted = self._protected.popitem(last=False)
            self._protected_bytes = max(0, self._protected_bytes - self._node_bytes(demoted))
            demoted.in_protected = False
            self._probation[demoted.node_id] = demoted

    def _select_eviction_victim(self, protected_nids: set[int] | None = None) -> RadixNode | None:
        # O(1) when front of probation/protected is unpinned; skips only actively pinned leaves.
        for queue in (self._probation, self._protected):
            for nid, node in queue.items():
                if node.pin_count == 0 and (protected_nids is None or nid not in protected_nids):
                    assert node.is_leaf, "SLRU invariant violated: non-leaf found in SLRU queue"
                    return node
        return None

    def evict_one(self, *, protected_nids: set[int] | None = None) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
        """Evict one unpinned leaf node via O(1) leaf-only SLRU.

        Returns `(freed_pages, freed_marks)` or `None` if no evictable leaf exists.
        """
        victim = self._select_eviction_victim(protected_nids=protected_nids)
        if victim is None:
            return None
        self._slru_remove(victim)

        parent = victim.parent
        assert parent is not None
        bucket = parent.children.get(victim.first_digest)
        if bucket is not None:
            bucket.remove(victim)
            if not bucket:
                del parent.children[victim.first_digest]

        del self._nodes[victim.node_id]

        freed_pages: list[int] = []
        for pid in victim.page_ids:
            assert pid != DUMP_PAGE_IDX
            self._allocated_pages.remove(pid)
            self._free_pages.append(pid)
            freed_pages.append(pid)
            self._pending_evicted_pages.append(pid)
            self._pending_page_ops.append(-pid)

        freed_marks: list[int] = []
        for ms in victim.mark_slots:
            if ms is not None:
                assert ms != DUMP_MARK_IDX
                self._allocated_marks.remove(ms)
                self._free_marks.append(ms)
                freed_marks.append(ms)
                self._pending_evicted_marks.append(ms)
                self._pending_mark_ops.append(-ms)

        self.evictions += 1

        # If parent lost its last child, it is now a leaf and enters SLRU in O(1)
        if parent is not self._root and parent.is_leaf:
            self._slru_add_leaf(parent, to_protected=(parent.in_protected or parent.hits > 0))

        return tuple(freed_pages), tuple(freed_marks)

    def _ensure_capacity(
        self,
        need_pages: int,
        need_marks: int,
        *,
        protected_nids: set[int] | None = None,
    ) -> tuple[list[int], list[int]]:
        need_bytes = need_pages * self.kv_page_bytes + need_marks * self.mark_slot_bytes
        if need_pages > self.max_pages or need_marks > self.max_marks or need_bytes > self.budget_bytes:
            raise MemoryError(
                f"Single insert requires ({need_pages} pages, {need_marks} marks, {need_bytes} B) "
                f"exceeding arena capacity ({self.max_pages} pages, {self.max_marks} marks, {self.budget_bytes} B)"
            )
        ev_pages: list[int] = []
        ev_marks: list[int] = []
        while (
            len(self._free_pages) < need_pages
            or len(self._free_marks) < need_marks
            or (self.used_bytes + need_bytes) > self.budget_bytes
        ):
            evicted = self.evict_one(protected_nids=protected_nids)
            if evicted is None:
                raise MemoryError(
                    f"TPURadixKVArena exhausted: need ({need_pages} pages, {need_marks} marks, {need_bytes} B) "
                    f"but all remaining leaves are pinned"
                )
            ev_pages.extend(evicted[0])
            ev_marks.extend(evicted[1])
        return ev_pages, ev_marks

    def _alloc_pages(self, count: int) -> list[int]:
        out: list[int] = []
        for _ in range(count):
            pid = self._free_pages.popleft()
            assert 1 <= pid <= self.max_pages
            self._allocated_pages.add(pid)
            self._pending_page_ops.append(pid)
            out.append(pid)
        return out

    def _alloc_marks(self, count: int) -> list[int]:
        out: list[int] = []
        for _ in range(count):
            ms = self._free_marks.popleft()
            assert 1 <= ms <= self.max_marks
            self._allocated_marks.add(ms)
            self._pending_mark_ops.append(ms)
            out.append(ms)
        return out

    def alloc_transient_pages(self, count: int, *, protected_nids: set[int] | None = None) -> list[int]:
        """Borrow `count` non-trie transient pages for one live forward step (must call `free_transient_pages`)."""
        if count <= 0:
            return []
        self._ensure_capacity(count, 0, protected_nids=protected_nids)
        return self._alloc_pages(count)

    def free_transient_pages(self, pages: Sequence[int]) -> None:
        """Return transient pages borrowed via `alloc_transient_pages` back to the free list."""
        for pid in pages:
            p = int(pid)
            if p != DUMP_PAGE_IDX and p in self._allocated_pages:
                self._allocated_pages.remove(p)
                self._free_pages.append(p)
                self._pending_page_ops.append(-p)

    def alloc_transient_marks(self, count: int, *, protected_nids: set[int] | None = None) -> list[int]:
        """Borrow `count` non-trie transient GDN mark slots for one live forward step."""
        if count <= 0:
            return []
        self._ensure_capacity(0, count, protected_nids=protected_nids)
        return self._alloc_marks(count)

    def free_transient_marks(self, marks: Sequence[int]) -> None:
        """Return transient GDN mark slots borrowed via `alloc_transient_marks` back to the free list."""
        for ms in marks:
            m = int(ms)
            if m != DUMP_MARK_IDX and m in self._allocated_marks:
                self._allocated_marks.remove(m)
                self._free_marks.append(m)
                self._pending_mark_ops.append(-m)

    # ---- Patricia traversal & split -------------------------------------------

    def _traverse(
        self,
        blocks: np.ndarray,
        b_media: tuple[bytes | None, ...],
        digests: tuple[bytes, ...],
    ) -> tuple[RadixNode, int, list[RadixNode], list[int], int, int]:
        """Walk the compressed trie from root.

        Returns `(stop_node, split_idx, visited_nodes, matched_pages, mark_slot, mark_token_pos)`.
        - If `split_idx == 0`: matched cleanly through `stop_node` (stop_node may be root).
        - If `0 < split_idx < stop_node.num_blocks`: matched strictly partway through `stop_node`.
        """
        n_full = len(digests)
        node = self._root
        pos = 0
        visited: list[RadixNode] = []
        matched_pages: list[int] = []
        mark_slot = DUMP_MARK_IDX
        mark_token_pos = 0

        while pos < n_full:
            candidates = node.children.get(digests[pos])
            if not candidates:
                return node, 0, visited, matched_pages, mark_slot, mark_token_pos

            chosen: RadixNode | None = None
            for cand in candidates:
                if cand.media_keys[0] == b_media[pos] and np.array_equal(cand.tokens[0], blocks[pos]):
                    chosen = cand
                    break
                else:
                    self.hash_collisions += 1

            if chosen is None:
                return node, 0, visited, matched_pages, mark_slot, mark_token_pos

            visited.append(chosen)
            edge_limit = min(chosen.num_blocks, n_full - pos)
            matched_in_edge = 1
            while matched_in_edge < edge_limit:
                if (
                    chosen.block_digests[matched_in_edge] == digests[pos + matched_in_edge]
                    and chosen.media_keys[matched_in_edge] == b_media[pos + matched_in_edge]
                    and np.array_equal(chosen.tokens[matched_in_edge], blocks[pos + matched_in_edge])
                ):
                    matched_in_edge += 1
                else:
                    if chosen.block_digests[matched_in_edge] == digests[pos + matched_in_edge]:
                        self.hash_collisions += 1
                    break

            for j in range(matched_in_edge):
                matched_pages.append(chosen.page_ids[j])
                ms = chosen.mark_slots[j]
                if ms is not None:
                    mark_slot = ms
                    mark_token_pos = (pos + j + 1) * TPU_PAGE

            pos += matched_in_edge
            if matched_in_edge < chosen.num_blocks:
                return chosen, matched_in_edge, visited, matched_pages, mark_slot, mark_token_pos
            node = chosen

        return node, 0, visited, matched_pages, mark_slot, mark_token_pos

    def _split_node(self, node: RadixNode, split_idx: int) -> RadixNode:
        """Split compressed edge `node` at `0 < split_idx < node.num_blocks`, returning the new upper node."""
        assert node is not self._root and 0 < split_idx < node.num_blocks
        parent = node.parent
        assert parent is not None

        was_protected_leaf = node.node_id in self._protected
        old_bytes = self._node_bytes(node) if was_protected_leaf else 0

        upper = RadixNode(
            node_id=self._next_node_id,
            parent=parent,
            tokens=node.tokens[:split_idx].copy(),
            media_keys=node.media_keys[:split_idx],
            block_digests=node.block_digests[:split_idx],
            page_ids=node.page_ids[:split_idx],
            mark_slots=node.mark_slots[:split_idx],
            pin_count=node.pin_count,
            hits=node.hits,
            in_protected=node.in_protected,
        )
        self._next_node_id += 1
        self._nodes[upper.node_id] = upper

        # Replace `node` with `upper` in parent's bucket
        old_first = node.first_digest
        bucket = parent.children[old_first]
        idx_in_bucket = bucket.index(node)
        bucket[idx_in_bucket] = upper

        # Shrink `node` in place to represent the suffix [split_idx:]
        node.tokens = node.tokens[split_idx:].copy()
        node.media_keys = node.media_keys[split_idx:]
        node.block_digests = node.block_digests[split_idx:]
        node.page_ids = node.page_ids[split_idx:]
        node.mark_slots = node.mark_slots[split_idx:]
        node.parent = upper
        upper.children[node.first_digest] = [node]

        # Keep active pin leases consistent across the split
        if node.pin_count > 0:
            for lid, nset in self._lease_nodes.items():
                if node.node_id in nset:
                    nset.add(upper.node_id)
                    old_lease = self._leases[lid]
                    self._leases[lid] = PinLease(
                        lease_id=old_lease.lease_id,
                        step_id=old_lease.step_id,
                        generation=old_lease.generation,
                        node_ids=tuple(sorted(nset)),
                        page_ids=old_lease.page_ids,
                        mark_slot=old_lease.mark_slot,
                    )

        # Update SLRU protected byte accounting if `node` remained a protected leaf
        if was_protected_leaf:
            new_bytes = self._node_bytes(node)
            self._protected_bytes = max(0, self._protected_bytes - old_bytes + new_bytes)

        return upper

    # ---- Public lookup, pin/unpin, insert -------------------------------------

    def match(
        self,
        tokens: Sequence[int] | np.ndarray | torch.Tensor,
        *,
        media_keys: Any = None,
    ) -> MatchResult:
        """Read-only longest-prefix match over `TPU_PAGE=128`-aligned blocks (does not pin)."""
        return self._match_impl(tokens, media_keys=media_keys, pin=False)

    def match_and_pin(
        self,
        tokens: Sequence[int] | np.ndarray | torch.Tensor,
        *,
        media_keys: Any = None,
        step_id: int | None = None,
    ) -> MatchResult:
        """Match longest aligned prefix and pin all matched nodes until `unpin()` / `release_step()`."""
        return self._match_impl(tokens, media_keys=media_keys, pin=True, step_id=step_id)

    def _match_impl(
        self,
        tokens: Sequence[int] | np.ndarray | torch.Tensor,
        *,
        media_keys: Any = None,
        pin: bool,
        step_id: int | None = None,
    ) -> MatchResult:
        tok_arr = _normalize_tokens(tokens)
        n_tokens = int(tok_arr.size)
        n_full = n_tokens // TPU_PAGE
        subpage_rem = tok_arr[n_full * TPU_PAGE :].copy()
        eff_step = self.step_id if step_id is None else int(step_id)

        if n_full == 0:
            self.misses += 1
            return MatchResult(
                matched_pages=(),
                matched_tokens=0,
                unmatched_tokens=tok_arr.copy(),
                subpage_remainder=subpage_rem,
                mark_slot=DUMP_MARK_IDX,
                mark_token_pos=0,
                lease_id=None,
                step_id=eff_step,
                generation=self.generation,
                node_ids=(),
            )

        blocks = tok_arr[: n_full * TPU_PAGE].reshape(n_full, TPU_PAGE)
        b_media = _normalize_block_media_keys(n_full, media_keys, n_tokens)
        digests = tuple(self._hash_block(blocks[i], b_media[i]) for i in range(n_full))
        _, _, visited, matched_pages, mark_slot, mark_token_pos = self._traverse(blocks, b_media, digests)

        if matched_pages:
            self.hits += 1
            for nd in visited:
                nd.hits += 1
            last_node = visited[-1]
            if last_node.is_leaf:
                self._slru_touch_leaf(last_node)
        else:
            self.misses += 1

        lease_id: int | None = None
        visited_ids = tuple(nd.node_id for nd in visited)
        if pin and visited:
            lease_id = self._next_lease_id
            self._next_lease_id += 1
            for nd in visited:
                nd.pin_count += 1
            nset = set(visited_ids)
            self._lease_nodes[lease_id] = nset
            self._leases[lease_id] = PinLease(
                lease_id=lease_id,
                step_id=eff_step,
                generation=self.generation,
                node_ids=visited_ids,
                page_ids=tuple(matched_pages),
                mark_slot=mark_slot,
            )

        matched_tokens = len(matched_pages) * TPU_PAGE
        return MatchResult(
            matched_pages=tuple(matched_pages),
            matched_tokens=matched_tokens,
            unmatched_tokens=tok_arr[matched_tokens:].copy(),
            subpage_remainder=subpage_rem,
            mark_slot=mark_slot,
            mark_token_pos=mark_token_pos,
            lease_id=lease_id,
            step_id=eff_step,
            generation=self.generation,
            node_ids=visited_ids,
        )

    def unpin(self, lease_or_id: int | PinLease | MatchResult) -> bool:
        """Release an active pin lease. Returns False if stale or already released."""
        if isinstance(lease_or_id, MatchResult):
            if lease_or_id.lease_id is None:
                return False
            if lease_or_id.generation != self.generation:
                return False
            lid = lease_or_id.lease_id
        elif isinstance(lease_or_id, PinLease):
            if lease_or_id.generation != self.generation:
                return False
            lid = lease_or_id.lease_id
        else:
            lid = int(lease_or_id)

        lease = self._leases.pop(lid, None)
        nset = self._lease_nodes.pop(lid, None)
        if lease is None or nset is None:
            return False
        if lease.generation != self.generation:
            return False
        for nid in nset:
            nd = self._nodes.get(nid)
            if nd is not None:
                nd.pin_count = max(0, nd.pin_count - 1)
        return True

    def release_step(self, step_id: int) -> int:
        """Step fence: unpin all active leases with `lease.step_id <= step_id`."""
        to_release = [lid for lid, lease in self._leases.items() if lease.step_id <= step_id]
        for lid in to_release:
            self.unpin(lid)
        return len(to_release)

    def insert(
        self,
        tokens: Sequence[int] | np.ndarray | torch.Tensor,
        *,
        media_keys: Any = None,
        mark_block_indices: Sequence[int] | None = None,
        save_terminal_mark: bool = False,
    ) -> InsertResult:
        """Insert all full `TPU_PAGE=128` blocks of `tokens` into the Patricia radix trie.

        Sub-page remainders (`0..127` tokens) never enter the trie and are returned in
        `InsertResult.subpage_remainder`.
        """
        tok_arr = _normalize_tokens(tokens)
        n_tokens = int(tok_arr.size)
        n_full = n_tokens // TPU_PAGE
        subpage_rem = tok_arr[n_full * TPU_PAGE :].copy()
        if n_full == 0:
            return InsertResult(
                page_ids=(),
                new_page_ids=(),
                mark_slots=(),
                cached_tokens=0,
                subpage_remainder=subpage_rem,
                leaf_node_id=None,
                evicted_pages=(),
                evicted_marks=(),
            )

        requested_marks: set[int] = set()
        if mark_block_indices is not None:
            for idx in mark_block_indices:
                b_idx = int(idx)
                if not (0 <= b_idx < n_full):
                    raise ValueError(f"mark_block_index {b_idx} out of range [0, {n_full})")
                requested_marks.add(b_idx)
        if save_terminal_mark and self.max_marks > 0:
            requested_marks.add(n_full - 1)
        if requested_marks and self.max_marks == 0:
            raise ValueError("Cannot allocate GDN marks when arena has max_marks == 0")

        blocks = tok_arr[: n_full * TPU_PAGE].reshape(n_full, TPU_PAGE)
        b_media = _normalize_block_media_keys(n_full, media_keys, n_tokens)
        digests = tuple(self._hash_block(blocks[i], b_media[i]) for i in range(n_full))

        stop_node, split_idx, visited, matched_pages, _, _ = self._traverse(blocks, b_media, digests)
        matched_count = len(matched_pages)
        need_pages = n_full - matched_count

        # Count how many requested marks fall on unmatched blocks (or existing blocks without marks)
        existing_mark_targets: list[tuple[RadixNode, int]] = []
        if requested_marks:
            block_cursor = 0
            for nd in visited:
                take = split_idx if (nd is stop_node and split_idx > 0) else nd.num_blocks
                for local_j in range(take):
                    global_b = block_cursor + local_j
                    if global_b in requested_marks and nd.mark_slots[local_j] is None:
                        existing_mark_targets.append((nd, local_j))
                block_cursor += take
        new_block_mark_offsets = sorted(b - matched_count for b in requested_marks if b >= matched_count)
        need_marks = len(existing_mark_targets) + len(new_block_mark_offsets)

        protected_nids = {nd.node_id for nd in visited}
        ev_pages, ev_marks = self._ensure_capacity(need_pages, need_marks, protected_nids=protected_nids)

        allocated_marks: list[int] = []
        if existing_mark_targets:
            extra_m = self._alloc_marks(len(existing_mark_targets))
            for (nd, local_j), ms in zip(existing_mark_targets, extra_m):
                was_prot = nd.node_id in self._protected
                nd.mark_slots[local_j] = ms
                if was_prot:
                    self._protected_bytes += self.mark_slot_bytes
                    self._enforce_protected_cap()
            allocated_marks.extend(extra_m)

        if need_pages == 0:
            # Fully already in trie
            if visited and visited[-1].is_leaf:
                self._slru_touch_leaf(visited[-1])
            return InsertResult(
                page_ids=tuple(matched_pages),
                new_page_ids=(),
                mark_slots=tuple(allocated_marks),
                cached_tokens=n_full * TPU_PAGE,
                subpage_remainder=subpage_rem,
                leaf_node_id=visited[-1].node_id if visited else None,
                evicted_pages=tuple(ev_pages),
                evicted_marks=tuple(ev_marks),
            )

        # Split existing compressed edge if the divergence happened inside `stop_node`
        if split_idx > 0:
            parent_node = self._split_node(stop_node, split_idx)
        else:
            parent_node = stop_node

        # Parent is about to have a child -> must NOT stay in leaf-only SLRU
        if parent_node is not self._root and parent_node.is_leaf:
            self._slru_remove(parent_node)

        new_pages = self._alloc_pages(need_pages)
        new_marks_raw = self._alloc_marks(len(new_block_mark_offsets))
        new_mark_list: list[int | None] = [None] * need_pages
        for local_off, ms in zip(new_block_mark_offsets, new_marks_raw):
            new_mark_list[local_off] = ms
        allocated_marks.extend(new_marks_raw)

        new_leaf = RadixNode(
            node_id=self._next_node_id,
            parent=parent_node,
            tokens=blocks[matched_count:].copy(),
            media_keys=b_media[matched_count:],
            block_digests=digests[matched_count:],
            page_ids=list(new_pages),
            mark_slots=new_mark_list,
        )
        self._next_node_id += 1
        self._nodes[new_leaf.node_id] = new_leaf
        parent_node.children.setdefault(new_leaf.first_digest, []).append(new_leaf)

        # Newly inserted leaf starts in probation (SLRU)
        self._slru_add_leaf(new_leaf, to_protected=False)

        all_pages = tuple(matched_pages) + tuple(new_pages)
        return InsertResult(
            page_ids=all_pages,
            new_page_ids=tuple(new_pages),
            mark_slots=tuple(allocated_marks),
            cached_tokens=n_full * TPU_PAGE,
            subpage_remainder=subpage_rem,
            leaf_node_id=new_leaf.node_id,
            evicted_pages=tuple(ev_pages),
            evicted_marks=tuple(ev_marks),
        )

    # ---- Rank-0 TP lockstep broadcast helpers ---------------------------------

    def _validate_page_indices(self, arr: np.ndarray, name: str) -> None:
        if arr.size == 0:
            return
        lo, hi = int(arr.min()), int(arr.max())
        if lo < 0 or hi > self.max_pages:
            raise IndexError(f"{name} contains out-of-bounds page index [{lo}, {hi}] (max_pages={self.max_pages})")

    def _validate_mark_indices(self, arr: np.ndarray, name: str) -> None:
        if arr.size == 0:
            return
        lo, hi = int(arr.min()), int(arr.max())
        if lo < 0 or hi > self.max_marks:
            raise IndexError(f"{name} contains out-of-bounds mark index [{lo}, {hi}] (max_marks={self.max_marks})")

    def _validate_slot_ops(self, arr: np.ndarray, max_slot: int, name: str) -> None:
        if arr.size == 0:
            return
        abs_arr = np.abs(arr.astype(np.int64))
        lo, hi = int(abs_arr.min()), int(abs_arr.max())
        if lo < 1 or hi > max_slot:
            raise IndexError(f"{name} contains out-of-bounds slot op magnitude [{lo}, {hi}] (max={max_slot})")

    @staticmethod
    def _apply_slot_ops(
        ops: np.ndarray,
        free_q: deque[int],
        alloc_set: set[int],
        kind: str,
    ) -> None:
        for op in ops.tolist():
            if op > 0:
                slot = op
                if slot in alloc_set:
                    raise ValueError(f"StepPlan {kind}_ops attempted to allocate already-allocated slot {slot}")
                if free_q and free_q[0] == slot:
                    free_q.popleft()
                else:
                    try:
                        free_q.remove(slot)
                    except ValueError as exc:
                        raise ValueError(f"StepPlan {kind}_ops slot {slot} missing from free list") from exc
                alloc_set.add(slot)
            else:
                slot = -op
                if slot not in alloc_set:
                    raise ValueError(f"StepPlan {kind}_ops attempted to evict unallocated slot {slot}")
                alloc_set.remove(slot)
                free_q.append(slot)

    def export_step_plan(
        self,
        *,
        page_table: Sequence[int] | np.ndarray,
        write_pages: Sequence[int] | np.ndarray = (),
        mark_slots: Sequence[int] | np.ndarray = (),
        read_mark_slots: Sequence[int] | np.ndarray = (),
        max_logical_pages: int | None = None,
    ) -> StepPlan:
        """Rank-0 helper: export compact `int32` arrays for lockstep TP ICI broadcast."""
        pt = np.ascontiguousarray(np.asarray(page_table, dtype=np.int32).ravel())
        if max_logical_pages is not None:
            if pt.size > max_logical_pages:
                raise ValueError(f"page_table length ({pt.size}) exceeds max_logical_pages ({max_logical_pages})")
            if pt.size < max_logical_pages:
                padded = np.full(max_logical_pages, DUMP_PAGE_IDX, dtype=np.int32)
                padded[: pt.size] = pt
                pt = padded
        wp = np.ascontiguousarray(np.asarray(write_pages, dtype=np.int32).ravel())
        ms = np.ascontiguousarray(np.asarray(mark_slots, dtype=np.int32).ravel())
        rms = np.ascontiguousarray(np.asarray(read_mark_slots, dtype=np.int32).ravel())
        ev_p = np.ascontiguousarray(np.asarray(self._pending_evicted_pages, dtype=np.int32))
        ev_m = np.ascontiguousarray(np.asarray(self._pending_evicted_marks, dtype=np.int32))
        p_ops = np.ascontiguousarray(np.asarray(self._pending_page_ops, dtype=np.int32))
        m_ops = np.ascontiguousarray(np.asarray(self._pending_mark_ops, dtype=np.int32))

        self._validate_page_indices(pt, "page_table")
        self._validate_page_indices(wp, "write_pages")
        self._validate_page_indices(ev_p, "evicted_pages")
        self._validate_mark_indices(ms, "mark_slots")
        self._validate_mark_indices(rms, "read_mark_slots")
        self._validate_mark_indices(ev_m, "evicted_marks")
        self._validate_slot_ops(p_ops, self.max_pages, "page_ops")
        self._validate_slot_ops(m_ops, self.max_marks, "mark_ops")

        self.step_id += 1
        self._pending_evicted_pages.clear()
        self._pending_evicted_marks.clear()
        self._pending_page_ops.clear()
        self._pending_mark_ops.clear()

        return StepPlan(
            step_id=self.step_id,
            generation=self.generation,
            page_table=pt,
            write_pages=wp,
            mark_slots=ms,
            read_mark_slots=rms,
            evicted_pages=ev_p,
            evicted_marks=ev_m,
            page_ops=p_ops,
            mark_ops=m_ops,
        )

    def apply_step_plan(self, plan: StepPlan) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Worker-rank helper: apply Rank-0's broadcast `StepPlan` in lockstep.

        Returns `(page_table, write_pages, mark_slots)` as `int32` arrays.
        """
        if plan.generation < self.generation:
            raise ValueError(f"Stale StepPlan generation {plan.generation} < current {self.generation}")
        if plan.generation == self.generation and plan.step_id <= self.step_id:
            raise ValueError(
                f"Non-monotonic StepPlan step_id {plan.step_id} <= current {self.step_id} "
                f"(generation={self.generation})"
            )

        self._validate_page_indices(plan.page_table, "page_table")
        self._validate_page_indices(plan.write_pages, "write_pages")
        self._validate_page_indices(plan.evicted_pages, "evicted_pages")
        self._validate_mark_indices(plan.mark_slots, "mark_slots")
        self._validate_mark_indices(plan.read_mark_slots, "read_mark_slots")
        self._validate_mark_indices(plan.evicted_marks, "evicted_marks")
        self._validate_slot_ops(plan.page_ops, self.max_pages, "page_ops")
        self._validate_slot_ops(plan.mark_ops, self.max_marks, "mark_ops")

        # Stage all mutations on shallow copies so `apply_step_plan` is strictly atomic
        reset_gen = plan.generation > self.generation
        if reset_gen:
            staged_free_p: deque[int] = deque(range(1, self.max_pages + 1))
            staged_alloc_p: set[int] = set()
            staged_free_m: deque[int] = deque(range(1, self.max_marks + 1))
            staged_alloc_m: set[int] = set()
        else:
            staged_free_p = deque(self._free_pages)
            staged_alloc_p = set(self._allocated_pages)
            staged_free_m = deque(self._free_marks)
            staged_alloc_m = set(self._allocated_marks)

        # Synchronize slot ownership with Rank 0 via exact chronological op-log when present
        if plan.page_ops.size > 0:
            self._apply_slot_ops(plan.page_ops, staged_free_p, staged_alloc_p, "page")
        else:
            for pid in plan.evicted_pages.tolist():
                if pid != DUMP_PAGE_IDX and pid in staged_alloc_p:
                    staged_alloc_p.remove(pid)
                    staged_free_p.append(pid)
            if plan.write_pages.size > 0:
                to_reserve_p = {int(p) for p in plan.write_pages.tolist() if p != DUMP_PAGE_IDX}
                if to_reserve_p:
                    staged_free_p = deque(p for p in staged_free_p if p not in to_reserve_p)
                    staged_alloc_p.update(to_reserve_p)

        if plan.mark_ops.size > 0:
            self._apply_slot_ops(plan.mark_ops, staged_free_m, staged_alloc_m, "mark")
        else:
            for ms in plan.evicted_marks.tolist():
                if ms != DUMP_MARK_IDX and ms in staged_alloc_m:
                    staged_alloc_m.remove(ms)
                    staged_free_m.append(ms)
            if plan.mark_slots.size > 0:
                to_reserve_m = {int(m) for m in plan.mark_slots.tolist() if m != DUMP_MARK_IDX}
                if to_reserve_m:
                    staged_free_m = deque(m for m in staged_free_m if m not in to_reserve_m)
                    staged_alloc_m.update(to_reserve_m)

        # Commit atomically only after both page and mark operations succeed
        if reset_gen:
            self.generation = plan.generation
            self._init_runtime_state()
        self._free_pages = staged_free_p
        self._allocated_pages = staged_alloc_p
        self._free_marks = staged_free_m
        self._allocated_marks = staged_alloc_m
        self.step_id = int(plan.step_id)
        return plan.as_arrays()

    # ---- Diagnostic helpers ---------------------------------------------------

    def debug_invariants(self) -> None:
        """Assert all structural arena invariants (for testing & verification)."""
        assert DUMP_PAGE_IDX not in self._allocated_pages
        assert DUMP_PAGE_IDX not in self._free_pages
        assert DUMP_MARK_IDX not in self._allocated_marks
        assert DUMP_MARK_IDX not in self._free_marks
        assert len(self._allocated_pages) + len(self._free_pages) == self.max_pages
        assert len(self._allocated_marks) + len(self._free_marks) == self.max_marks
        assert self.used_bytes <= self.budget_bytes
        assert self._protected_bytes == sum(self._node_bytes(nd) for nd in self._protected.values())
        # Leaf-only SLRU invariant
        for nid, nd in self._probation.items():
            assert nd.is_leaf and nd is not self._root and nid not in self._protected
        for nid, nd in self._protected.items():
            assert nd.is_leaf and nd is not self._root and nid not in self._probation
        # Every leaf in trie must be in either probation or protected
        for nid, nd in self._nodes.items():
            if nd is not self._root and nd.is_leaf:
                assert (nid in self._probation) ^ (nid in self._protected)
            else:
                assert nid not in self._probation and nid not in self._protected
