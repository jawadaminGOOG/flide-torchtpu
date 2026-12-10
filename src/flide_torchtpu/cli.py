"""`flide-tpu` CLI: runs `OmniJev/Flide` cleanly on TorchTPU.

Registers `Qwen35Tpu`, applies TPU graph/warmup overrides, supports `TPxDP` distributed
serving via `serve-dist`, and gates legacy `flide==0.1.22` CUDA/Triton runtime shims
behind feature detection so `flide>=0.2` runs without CUDA monkeypatches.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import inspect
import logging
import os
import pickle
import select
import socket
import struct
import sys
import threading
import time
import traceback
import types
from typing import Any

import numpy as np

from . import is_tpu_backend_enabled
from .backbones.qwen35 import Qwen35Tpu
from .device import (
    ensure_tpu_imported,
    import_flide_pack,
    is_tpu_device,
    launch_tpu_tp,
    resolve_device,
    synchronize,
)
from .radix_arena import is_prefix_tree_enabled, resolve_session_mark_dtype

log = logging.getLogger("flide_torchtpu.cli")

_SHIMS_INSTALLED = False


def _pure_numpy_runs(ranges: np.ndarray, by_row: bool = False) -> int:
    """Pure-NumPy equivalent of `flide.kernels.attention.runs` (avoids top-level Triton import)."""
    if ranges.size == 0:
        return 0
    if not by_row and ranges.shape[0] == 4 and ranges.shape[1] != 4:
        lo1, hi1, lo2, hi2 = ranges[0], ranges[1], ranges[2], ranges[3]
    else:
        lo1, hi1, lo2, hi2 = ranges[:, 0], ranges[:, 1], ranges[:, 2], ranges[:, 3]
    key = np.where(lo1 < hi1, lo1 * 2 + (lo2 < hi2).astype(np.int64), -1)
    return int(1 + np.sum(key[1:] != key[:-1]))


def _flide_has_native_env() -> bool:
    """True when installed Flide exposes device-agnostic `flide.runtime.env.synchronize`."""
    try:
        from flide.runtime import env as flide_env
    except Exception:
        return False
    return hasattr(flide_env, "synchronize")


def install_flide_tpu_shims() -> None:
    """Register TPU backbone/graph overrides and legacy `flide==0.1.22` CUDA guards when needed."""
    global _SHIMS_INSTALLED
    if _SHIMS_INSTALLED:
        return
    _SHIMS_INSTALLED = True

    os.environ.setdefault("FLIDE_BACKEND", "tpu")
    if is_tpu_backend_enabled():
        ensure_tpu_imported()
    legacy_flide = not _flide_has_native_env()

    # 1. Legacy 0.1.22 shim: pure-NumPy `flide.kernels.attention.runs` if Triton is absent
    if legacy_flide:
        try:
            import triton  # noqa: F401
        except Exception:
            if "flide.kernels.attention" not in sys.modules:
                stub = types.ModuleType("flide.kernels.attention")
                stub.runs = _pure_numpy_runs  # type: ignore[attr-defined]
                sys.modules["flide.kernels.attention"] = stub

    # 2. Register Qwen35Tpu in flide.backbones (all Flide versions)
    try:
        from flide import backbones
        backbones.register(Qwen35Tpu)
    except Exception as exc:
        log.debug("flide.backbones not importable: %s", exc)
        return

    # 3. Legacy 0.1.22 shim: guard `torch.cuda.set_device` inside Batcher._loop
    if legacy_flide:
        try:
            import torch
            from flide.runtime import online

            _orig_set_device = torch.cuda.set_device

            def _safe_set_device(device):
                if is_tpu_device(device):
                    return
                if torch.cuda.is_available():
                    _orig_set_device(device)

            if not getattr(torch.cuda.set_device, "_flide_tpu_guarded", False):
                _safe_set_device._flide_tpu_guarded = True  # type: ignore[attr-defined]
                torch.cuda.set_device = _safe_set_device  # type: ignore[assignment]
            _ = online
        except Exception as exc:
            log.debug("online shim skipped: %s", exc)

    # 4. Legacy 0.1.22 shim: route `flide.runtime.tp.launch` to `launch_tpu_tp` when device is TPU
    if legacy_flide:
        try:
            from flide.runtime import tp as flide_tp

            if not getattr(flide_tp.launch, "_flide_tpu_guarded", False):
                _orig_launch = flide_tp.launch

                def _dispatch_launch(model_type: str, model_dir: str, device: str, dtype: str, size: int, options: dict):
                    if is_tpu_device(device):
                        return launch_tpu_tp(model_type, model_dir, device, dtype, size, options)
                    return _orig_launch(model_type, model_dir, device, dtype, size, options)

                _dispatch_launch._flide_tpu_guarded = True  # type: ignore[attr-defined]
                flide_tp.launch = _dispatch_launch  # type: ignore[assignment]
        except Exception as exc:
            log.debug("tp shim skipped: %s", exc)

    # 5. TPU graph policy (all Flide versions): disable eager_tokens cutoff & packed-eager warmup on TPU
    try:
        import torch
        from flide.runtime import engine as flide_engine

        if not getattr(flide_engine.eager_tokens, "_flide_tpu_guarded", False):
            _orig_eager = flide_engine.eager_tokens

            def _tpu_eager_tokens(model_type: str, backbone, *args, **kwargs):
                if is_tpu_device(getattr(backbone, "device", "")):
                    return None
                return _orig_eager(model_type, backbone, *args, **kwargs)

            _tpu_eager_tokens._flide_tpu_guarded = True  # type: ignore[attr-defined]
            flide_engine.eager_tokens = _tpu_eager_tokens  # type: ignore[assignment]

        if not getattr(flide_engine.Engine.warmup, "_flide_tpu_guarded", False):
            _orig_warmup = flide_engine.Engine.warmup

            def _tpu_warmup(self, *args, **kwargs):
                if is_tpu_device(getattr(self.backbone, "device", "")):
                    log.info("skipping CUDA packed-eager warmup on TPU (static flat graphs compiled)")
                    return
                return _orig_warmup(self, *args, **kwargs)

            _tpu_warmup._flide_tpu_guarded = True  # type: ignore[attr-defined]
            flide_engine.Engine.warmup = _tpu_warmup  # type: ignore[method-assign]

        # Legacy 0.1.22 shim: host transfer without CUDA pinned memory
        if legacy_flide and not getattr(flide_engine.Engine._host, "_flide_tpu_guarded", False):
            _orig_host = flide_engine.Engine._host

            def _safe_host(self, y, head):
                if is_tpu_device(getattr(self.backbone, "device", "")) or not torch.cuda.is_available():
                    if self._kept(head):
                        return _orig_host(self, y, head)
                    synchronize(self.backbone.device)
                    return y.float().to("cpu", non_blocking=False)
                return _orig_host(self, y, head)

            _safe_host._flide_tpu_guarded = True  # type: ignore[attr-defined]
            flide_engine.Engine._host = _safe_host  # type: ignore[method-assign]
    except Exception as exc:
        log.debug("eager_tokens shim skipped: %s", exc)

    # 6. Legacy 0.1.22 shim: guard `torch.cuda.synchronize()` inside Engine.run_plans warmup
    if legacy_flide:
        try:
            import torch
            _orig_sync = torch.cuda.synchronize

            def _safe_sync(device=None):
                if device is not None and is_tpu_device(device):
                    synchronize(device)
                    return
                if torch.cuda.is_available():
                    _orig_sync(device)
                else:
                    synchronize()

            if not getattr(torch.cuda.synchronize, "_flide_tpu_guarded", False):
                _safe_sync._flide_tpu_guarded = True  # type: ignore[attr-defined]
                torch.cuda.synchronize = _safe_sync  # type: ignore[assignment]
        except Exception as exc:
            log.debug("sync shim skipped: %s", exc)


class _TcpLink:
    """Loopback TCP lockstep broadcaster for `torch.distributed.run` TPU TP ranks."""

    def __init__(
        self,
        rank: int,
        size: int,
        coord_port: int,
        *,
        connect_timeout: float = 30.0,
    ):
        self.rank = rank
        self.size = size
        self.lock = threading.RLock()
        self.conns: list[socket.socket] = []
        self.sock: socket.socket | None = None
        if rank == 0:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                srv.bind(("127.0.0.1", coord_port))
                srv.listen(size)
                deadline = time.monotonic() + connect_timeout
                for _ in range(size - 1):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"TPU TP coordinator timed out waiting for workers on 127.0.0.1:{coord_port}"
                        )
                    srv.settimeout(remaining)
                    try:
                        c, _ = srv.accept()
                    except socket.timeout as exc:
                        raise TimeoutError(
                            f"TPU TP coordinator timed out waiting for workers on 127.0.0.1:{coord_port}"
                        ) from exc
                    c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self.conns.append(c)
            except BaseException:
                for c in self.conns:
                    c.close()
                self.conns.clear()
                raise
            finally:
                srv.close()
        else:
            deadline = time.monotonic() + connect_timeout
            while True:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                try:
                    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    s.settimeout(max(0.1, min(2.0, deadline - time.monotonic())))
                    s.connect(("127.0.0.1", coord_port))
                    s.settimeout(None)
                    self.sock = s
                    break
                except OSError:
                    s.close()
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))
            if self.sock is None:
                raise RuntimeError(f"TPU TP rank {rank} failed to connect to coordinator on 127.0.0.1:{coord_port}")

    @staticmethod
    def _send_obj(sock: socket.socket, obj) -> None:
        data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        sock.sendall(struct.pack("!Q", len(data)) + data)

    @staticmethod
    def _recv_exact(sock: socket.socket, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise EOFError("TP coordinator socket closed")
            buf.extend(chunk)
        return bytes(buf)

    @classmethod
    def _recv_obj(cls, sock: socket.socket):
        n = struct.unpack("!Q", cls._recv_exact(sock, 8))[0]
        return pickle.loads(cls._recv_exact(sock, n))

    def send(self, target: str, name: str, args: tuple, kwargs: dict) -> None:
        payload = (target, name, args, kwargs)
        for c in self.conns:
            self._send_obj(c, payload)

    def recv(self):
        assert self.sock is not None
        return self._recv_obj(self.sock)

    def send_ready(self) -> None:
        assert self.sock is not None
        self._send_obj(self.sock, "ready")

    def send_error(self, tb: str) -> None:
        if self.sock is None:
            return
        try:
            self._send_obj(self.sock, ("error", tb))
        except OSError:
            pass

    def wait_ready(self, timeout: float | None = 600.0) -> None:
        pending = list(self.conns)
        deadline = None if timeout is None else (time.monotonic() + timeout)
        while pending:
            remaining = None if deadline is None else (deadline - time.monotonic())
            if remaining is not None and remaining <= 0:
                raise TimeoutError(f"Timed out waiting for {len(pending)} TPU TP worker(s) to become ready")
            ready, _, _ = select.select(pending, [], [], remaining)
            if not ready:
                raise TimeoutError(f"Timed out waiting for {len(pending)} TPU TP worker(s) to become ready")
            for c in ready:
                c.settimeout(None if deadline is None else max(0.1, deadline - time.monotonic()))
                try:
                    msg = self._recv_obj(c)
                except EOFError as exc:
                    raise RuntimeError("TPU TP worker exited before ready") from exc
                finally:
                    c.settimeout(None)
                if msg == "ready":
                    pending.remove(c)
                elif isinstance(msg, tuple) and len(msg) == 2 and msg[0] == "error":
                    raise RuntimeError(f"TPU TP worker failed to start:\n{msg[1]}")
                else:
                    raise RuntimeError(f"Unexpected TPU TP worker handshake: {msg!r}")

    def close(self) -> None:
        for c in self.conns:
            try:
                self._send_obj(c, None)
            except OSError:
                pass
            c.close()
        self.conns.clear()
        if self.sock is not None:
            self.sock.close()
            self.sock = None


@dataclass(frozen=True)
class TpDpLayout:
    """Rank partitioning and port assignment for a `TP x DP` distributed serving job."""

    rank: int
    world_size: int
    tp_size: int
    dp_size: int
    dp_idx: int
    local_rank: int
    http_port: int
    coord_port: int | None
    replica_ranks: tuple[int, ...]
    tp_groups: tuple[tuple[int, ...], ...]

    @property
    def local_tp_rank(self) -> int:
        return self.local_rank


def compute_tp_dp_layout(
    world_size: int,
    tp_size: int,
    *,
    global_rank: int = 0,
    base_port: int = 8008,
    coord_port_base: int | None = None,
) -> TpDpLayout:
    """Validate and compute `TP x DP` rank mapping, disjoint TP groups, and per-replica ports."""
    if tp_size < 1:
        raise ValueError(f"--tp must be >= 1, got {tp_size}")
    if world_size < 1:
        raise ValueError(f"WORLD_SIZE must be >= 1, got {world_size}")
    if not (0 <= global_rank < world_size):
        raise ValueError(f"RANK ({global_rank}) out of range for WORLD_SIZE ({world_size})")
    if world_size % tp_size != 0:
        raise ValueError(f"WORLD_SIZE ({world_size}) must be divisible by --tp ({tp_size})")

    dp_size = world_size // tp_size
    http_start, http_end = base_port, base_port + dp_size - 1
    if not (1 <= http_start and http_end <= 65535):
        raise ValueError(f"HTTP port range {http_start}..{http_end} out of valid range 1..65535")

    if tp_size > 1:
        c_base = (base_port + 1000) if coord_port_base is None else coord_port_base
        c_start, c_end = c_base, c_base + dp_size - 1
        if not (1 <= c_start and c_end <= 65535):
            raise ValueError(f"Coordinator port range {c_start}..{c_end} out of valid range 1..65535")
        if http_start <= c_end and c_start <= http_end:
            raise ValueError(
                f"HTTP port range {http_start}..{http_end} overlaps coordinator port range {c_start}..{c_end}"
            )
    else:
        c_base = None

    dp_idx = global_rank // tp_size
    local_rank = global_rank % tp_size
    http_port = base_port + dp_idx
    coord_port = (c_base + dp_idx) if c_base is not None else None
    tp_groups = tuple(
        tuple(range(d * tp_size, (d + 1) * tp_size))
        for d in range(dp_size)
    )
    return TpDpLayout(
        rank=global_rank,
        world_size=world_size,
        tp_size=tp_size,
        dp_size=dp_size,
        dp_idx=dp_idx,
        local_rank=local_rank,
        http_port=http_port,
        coord_port=coord_port,
        replica_ranks=tp_groups[dp_idx],
        tp_groups=tp_groups,
    )


def _init_tp_subgroups(layout: TpDpLayout) -> Any:
    """Create disjoint TP process groups for `TP > 1` with `DP > 1`; return this rank's group.

    All ranks call `dist.new_group(...)` in identical replica order to prevent collective hangs.
    Returns `None` when `tp_size == 1` or `dp_size == 1` (global WORLD is already the TP group).
    """
    if layout.tp_size <= 1 or layout.dp_size <= 1:
        return None
    import torch.distributed as dist

    groups = [dist.new_group(ranks=list(ranks)) for ranks in layout.tp_groups]
    return groups[layout.dp_idx]


def build_serve_dist_parser() -> argparse.ArgumentParser:
    """Build the argument parser for `flide-tpu serve-dist`."""
    ap = argparse.ArgumentParser(prog="flide-tpu serve-dist")
    ap.add_argument("--model", required=True)
    ap.add_argument("--format", default=None)
    ap.add_argument("--format-arg", action="append", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--device", default="tpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--quantize", default=None, choices=["fp8"])
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--base-port", type=int, default=8008)
    ap.add_argument("--planners", type=int, default=4)
    ap.add_argument("--batch-window-ms", type=float, default=0.0)
    ap.add_argument("--gather-ms", type=float, default=None)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument(
        "--experimental-prefix-tree",
        action="store_true",
        default=False,
        help="Opt into experimental 128-token TPU Patricia radix KV/GDN prefix tree (default: off).",
    )
    ap.add_argument(
        "--session-mark-dtype",
        default=None,
        choices=["fp32", "bf16"],
        help="GDN recurrent state mark dtype ('fp32' default; 'bf16' refused when --batch-invariant is set).",
    )
    ap.add_argument(
        "--batch-invariant",
        action="store_true",
        default=False,
        help="Enforce batch-invariant numerics (refuses --session-mark-dtype bf16).",
    )
    return ap


def resolve_prefix_tree_cli_options(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve and validate opt-in prefix-tree + session-mark-dtype CLI flags."""
    batch_inv = bool(getattr(args, "batch_invariant", False))
    enabled = bool(getattr(args, "experimental_prefix_tree", False) or is_prefix_tree_enabled())
    mark_dtype = resolve_session_mark_dtype(
        getattr(args, "session_mark_dtype", None),
        batch_invariant=batch_inv,
        experimental_prefix_tree=enabled,
    )
    opts: dict[str, Any] = {
        "experimental_prefix_tree": enabled,
        "session_mark_dtype": mark_dtype,
        "batch_invariant": batch_inv,
    }
    return opts


def _serve_dist(argv: list[str]) -> None:
    """Serve Flide on TorchTPU under `torch.distributed.run` (supports `TP=1 DP=N`, `TP=N DP=1`, and `TPxDP`)."""
    import torch
    import torch.distributed as dist
    import uvicorn

    from flide import backbones, formats
    from flide.api.serve import _family_options, default_name, freeze_heap
    from flide.api.server import create_app
    from flide.runtime import online as flide_online
    from flide.runtime.engine import Engine, model_config, resolve_model
    from flide.runtime.offline import parse_kv

    from .device import TpuTPBackbone

    pack = import_flide_pack()

    ap = build_serve_dist_parser()
    args = ap.parse_args(argv)
    try:
        prefix_tree_opts = resolve_prefix_tree_cli_options(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(world_size)))
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s r{rank} %(name)s %(levelname)s %(message)s")

    tp_size = int(args.tp)
    if tp_size > 1 and (tp_size > local_world_size or local_world_size % tp_size != 0):
        raise SystemExit(
            f"--tp ({tp_size}) incompatible with LOCAL_WORLD_SIZE ({local_world_size}); "
            "each TP group must reside on a single host for loopback coordination"
        )
    try:
        layout = compute_tp_dp_layout(world_size, tp_size, global_rank=rank, base_port=args.base_port)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    dev = resolve_device(args.device)
    if world_size > 1:
        dist.init_process_group(backend=os.environ.get("FLIDE_TPU_DIST_BACKEND", "tpu_dist"))

    link: _TcpLink | None = None
    flide_tp_mod = None
    orig_tp_launch = None
    try:
        tp_group = _init_tp_subgroups(layout)
        if tp_size > 1:
            assert layout.coord_port is not None
            link = _TcpLink(layout.local_rank, tp_size, layout.coord_port)

        model_dir = resolve_model(args.model)
        cfg = model_config(model_dir)
        family = formats.detect(model_dir, cfg, args.format)
        fmt_opts = _family_options(family, parse_kv(args.format_arg))
        bb_opts = {"cuda_graphs": not args.no_compile, "quantize": args.quantize}
        if (
            prefix_tree_opts["experimental_prefix_tree"]
            or args.session_mark_dtype is not None
            or prefix_tree_opts["batch_invariant"]
        ):
            bb_opts.update(prefix_tree_opts)

        if tp_size > 1 and layout.local_rank > 0:
            assert link is not None
            try:
                bb = backbones.get(cfg.model_type).load(
                    model_dir,
                    device=str(dev),
                    dtype=args.dtype,
                    tp=(layout.local_rank, tp_size),
                    tp_group=tp_group,
                    **bb_opts,
                )
            except Exception:
                link.send_error(traceback.format_exc())
                raise
            link.send_ready()
            objs = {"bb": bb}
            log.info(
                "TPU TP worker rank=%d (dp=%d/%d local_rank=%d/%d) ready, entering lockstep loop",
                rank, layout.dp_idx, layout.dp_size, layout.local_rank, tp_size,
            )
            with torch.inference_mode():
                while True:
                    try:
                        msg = link.recv()
                    except EOFError:
                        log.info("TPU TP worker rank=%d exiting cleanly (coordinator closed)", rank)
                        break
                    if msg is None:
                        break
                    target, name, m_args, m_kwargs = msg
                    if target == "bb" and name == "forward":
                        bb.forward(pack(m_args[0], bb.device), **m_kwargs)
                    else:
                        out = getattr(objs[target], name)(*m_args, **m_kwargs)
                        if name == "request_graphs":
                            objs["graphs"] = out
            return

        # Replica coordinator (local_rank == 0, or every independent DP worker when tp_size == 1)
        if tp_size > 1:
            assert link is not None
            from flide.runtime import tp as flide_tp

            flide_tp_mod = flide_tp
            orig_tp_launch = flide_tp.launch

            def _attach_prelaunched(
                model_type,
                mdir,
                device_s,
                dtype_s,
                size_i,
                opts_d,
                experimental_prefix_tree: bool | None = None,
                session_mark_dtype: str | None = None,
                **_extra,
            ):
                del size_i, _extra
                opts = {k: v for k, v in opts_d.items() if k not in ("tp", "tp_group")}
                if experimental_prefix_tree is not None and "experimental_prefix_tree" not in opts:
                    opts["experimental_prefix_tree"] = bool(experimental_prefix_tree)
                if session_mark_dtype is not None and "session_mark_dtype" not in opts:
                    opts["session_mark_dtype"] = str(session_mark_dtype)
                local = backbones.get(model_type).load(
                    mdir,
                    device=device_s,
                    dtype=dtype_s,
                    tp=(0, tp_size),
                    tp_group=tp_group,
                    **opts,
                )
                link.wait_ready()
                return TpuTPBackbone(local, link)

            flide_tp.launch = _attach_prelaunched  # type: ignore[assignment]
            bb_opts["tp"] = tp_size

        engine_params = inspect.signature(Engine.__init__).parameters
        engine_extra: dict[str, Any] = {}
        if "batch_invariant" in engine_params:
            engine_extra["batch_invariant"] = prefix_tree_opts["batch_invariant"]
        if "experimental_prefix_tree" in engine_params:
            engine_extra["experimental_prefix_tree"] = prefix_tree_opts["experimental_prefix_tree"]
        if "session_mark_dtype" in engine_params:
            engine_extra["session_mark_dtype"] = prefix_tree_opts["session_mark_dtype"]
        if prefix_tree_opts["experimental_prefix_tree"] and "session_cache_gb" in engine_params:
            engine_extra["session_cache_gb"] = "auto"

        engine = Engine(
            model_dir,
            format=family.name,
            device=str(dev),
            dtype=args.dtype,
            backbone_options=bb_opts,
            capture=not args.no_compile,
            **engine_extra,
            **fmt_opts,
        )
        batcher_cls = (
            getattr(flide_online, "RadixBatcher", flide_online.Batcher)
            if prefix_tree_opts["experimental_prefix_tree"]
            else flide_online.Batcher
        )
        batcher = batcher_cls(engine, planners=args.planners, window_ms=args.batch_window_ms, gather_ms=args.gather_ms)
        freeze_heap()
        name = args.name or default_name(args.model)
        app = create_app(engine, model_name=name, batcher=batcher)
        log.info(
            "serving %s (%s) on http://%s:%d (rank=%d/%d dp=%d/%d tp=%d fp8=%s)",
            name, family.name, args.host, layout.http_port,
            rank, world_size, layout.dp_idx, layout.dp_size, tp_size, args.quantize == "fp8",
        )
        uvicorn.run(app, host=args.host, port=layout.http_port, log_level="warning", access_log=False)
    finally:
        if flide_tp_mod is not None and orig_tp_launch is not None:
            flide_tp_mod.launch = orig_tp_launch
        if link is not None:
            link.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def _flide_serve_supports_prefix_tree() -> bool:
    """Return True iff installed `flide.api.serve` natively accepts `--experimental-prefix-tree`."""
    try:
        from flide.api import serve as flide_serve

        p = argparse.ArgumentParser()
        sub = p.add_subparsers()
        flide_serve.add_parser(sub)
        serve_p = sub.choices.get("serve")
        if serve_p is None:
            return False
        opts = getattr(serve_p, "_option_string_actions", {})
        return "--experimental-prefix-tree" in opts and "--session-mark-dtype" in opts
    except Exception:
        return False


def _extract_tpu_prefix_tree_flags(
    argv: list[str],
    *,
    keep_flide_flags: bool | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Validate and optionally preserve/strip prefix-tree CLI flags for `flide-tpu serve/verify/run`.

    When `flide`'s `serve` parser natively supports `--experimental-prefix-tree` and
    `--session-mark-dtype`, those flags are preserved in `remaining` so `flide/api/serve.py`
    enforces `--lora` refusal, reports `"experimental"` in `/v1/models` and `/stats`, and
    builds `RadixBatcher`. On legacy `flide` or non-`serve` subcommands, they are stripped and
    forwarded via `FLIDE_TPU_PREFIX_TREE` / `FLIDE_TPU_SESSION_MARK_DTYPE`.
    """
    keep = (
        bool(keep_flide_flags)
        if keep_flide_flags is not None
        else bool(argv and argv[0] == "serve" and _flide_serve_supports_prefix_tree())
    )
    remaining: list[str] = []
    prefix_flag = False
    mark_dtype: str | None = None
    batch_inv = False
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--experimental-prefix-tree":
            prefix_flag = True
            if keep:
                remaining.append(tok)
            i += 1
        elif tok == "--session-mark-dtype":
            if i + 1 >= len(argv):
                raise SystemExit("--session-mark-dtype requires a value ('fp32' or 'bf16')")
            mark_dtype = argv[i + 1]
            if keep:
                remaining.extend([tok, mark_dtype])
            i += 2
        elif tok.startswith("--session-mark-dtype="):
            mark_dtype = tok.split("=", 1)[1]
            if keep:
                remaining.append(tok)
            i += 1
        elif tok == "--batch-invariant":
            batch_inv = True
            remaining.append(tok)
            i += 1
        else:
            remaining.append(tok)
            i += 1
    enabled = bool(prefix_flag or is_prefix_tree_enabled())
    try:
        resolved_dtype = resolve_session_mark_dtype(
            mark_dtype,
            batch_invariant=batch_inv,
            experimental_prefix_tree=enabled,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    return remaining, {
        "experimental_prefix_tree": enabled,
        "session_mark_dtype": resolved_dtype,
        "batch_invariant": batch_inv,
        "explicit_prefix_flag": prefix_flag,
        "explicit_mark_dtype": mark_dtype is not None,
    }


def main(argv: list[str] | None = None) -> None:
    install_flide_tpu_shims()
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "serve-dist":
        _serve_dist(args[1:])
        return
    args, pt_opts = _extract_tpu_prefix_tree_flags(args)
    if pt_opts["explicit_prefix_flag"]:
        os.environ["FLIDE_TPU_PREFIX_TREE"] = "1"
    if pt_opts["explicit_mark_dtype"]:
        os.environ["FLIDE_TPU_SESSION_MARK_DTYPE"] = pt_opts["session_mark_dtype"]
    # Default --device to tpu:0 for serve/verify/run when caller omitted --device
    if args and args[0] in ("serve", "verify", "run") and "--device" not in args:
        args.extend(["--device", "tpu:0"])
    from flide.cli import main as flide_main
    flide_main(args)


if __name__ == "__main__":
    main()
