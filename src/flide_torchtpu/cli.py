"""`flide-tpu` CLI: runs unmodified `OmniJev/Flide 0.1.22` cleanly on TorchTPU.

Installs minimal, non-invasive in-memory runtime guards for the 4 CUDA-only lines in
unmodified `flide==0.1.22` (never modifying installed package files on disk):
  1. `flide.runtime.online.Batcher._loop` (`online.py:280` unguarded `torch.cuda.set_device`)
  2. `flide.runtime.pack.pack` (`pack.py:108` -> `flide.kernels.attention.runs` top-level `import triton`)
  3. `flide.runtime.tp.launch` (`tp.py:196` hardcoded NCCL -> routes TPU devices to `launch_tpu_tp`)
  4. Registers `Qwen35Tpu` into `flide.backbones` for `qwen3_5` / `qwen3_5_text`.
"""
from __future__ import annotations

import argparse
import logging
import os
import pickle
import socket
import struct
import sys
import threading
import time
import types

import numpy as np

from .backbones.qwen35 import Qwen35Tpu
from .device import is_tpu_device, launch_tpu_tp, resolve_device, synchronize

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


def install_flide_tpu_shims() -> None:
    """Install in-memory runtime guards so unmodified `flide==0.1.22` runs on TPU devices."""
    global _SHIMS_INSTALLED
    if _SHIMS_INSTALLED:
        return
    _SHIMS_INSTALLED = True

    os.environ.setdefault("FLIDE_BACKEND", "tpu")

    # 1. Provide pure-NumPy `flide.kernels.attention.runs` if Triton is absent
    try:
        import triton  # noqa: F401
    except Exception:
        if "flide.kernels.attention" not in sys.modules:
            stub = types.ModuleType("flide.kernels.attention")
            stub.runs = _pure_numpy_runs  # type: ignore[attr-defined]
            sys.modules["flide.kernels.attention"] = stub

    # 2. Register Qwen35Tpu in flide.backbones
    try:
        from flide import backbones
        backbones.register(Qwen35Tpu)
    except Exception as exc:
        log.debug("flide.backbones not importable: %s", exc)
        return

    # 3. Guard `torch.cuda.set_device` inside Batcher._loop (online.py:280)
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

    # 4. Route `flide.runtime.tp.launch` to `launch_tpu_tp` when device is TPU
    try:
        from flide.runtime import tp as flide_tp

        _orig_launch = flide_tp.launch

        def _dispatch_launch(model_type: str, model_dir: str, device: str, dtype: str, size: int, options: dict):
            if is_tpu_device(device):
                return launch_tpu_tp(model_type, model_dir, device, dtype, size, options)
            return _orig_launch(model_type, model_dir, device, dtype, size, options)

        flide_tp.launch = _dispatch_launch  # type: ignore[assignment]
    except Exception as exc:
        log.debug("tp shim skipped: %s", exc)

    # 5. Disable CUDA-specific eager_tokens cutoff on TPU (compiled flat graphs always beat eager on XLA)
    try:
        from flide.runtime import engine as flide_engine

        _orig_eager = flide_engine.eager_tokens

        def _tpu_eager_tokens(model_type: str, backbone):
            if is_tpu_device(getattr(backbone, "device", "")):
                return None
            return _orig_eager(model_type, backbone)

        flide_engine.eager_tokens = _tpu_eager_tokens  # type: ignore[assignment]

        _orig_warmup = flide_engine.Engine.warmup

        def _tpu_warmup(self):
            if is_tpu_device(getattr(self.backbone, "device", "")):
                log.info("skipping CUDA packed-eager warmup on TPU (static flat graphs compiled)")
                return
            return _orig_warmup(self)

        flide_engine.Engine.warmup = _tpu_warmup  # type: ignore[method-assign]

        _orig_host = flide_engine.Engine._host

        def _safe_host(self, y, head):
            if is_tpu_device(getattr(self.backbone, "device", "")) or not torch.cuda.is_available():
                if self._kept(head):
                    return _orig_host(self, y, head)
                synchronize(self.backbone.device)
                return y.float().to("cpu", non_blocking=False)
            return _orig_host(self, y, head)

        flide_engine.Engine._host = _safe_host  # type: ignore[method-assign]
    except Exception as exc:
        log.debug("eager_tokens shim skipped: %s", exc)

    # 6. Guard `torch.cuda.synchronize()` inside Engine.run_plans warmup (engine.py:531)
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

    def __init__(self, rank: int, size: int, coord_port: int):
        self.rank = rank
        self.size = size
        self.lock = threading.RLock()
        self.conns: list[socket.socket] = []
        self.sock: socket.socket | None = None
        if rank == 0:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", coord_port))
            srv.listen(size)
            for _ in range(size - 1):
                c, _ = srv.accept()
                c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.conns.append(c)
            srv.close()
        else:
            for _ in range(120):
                try:
                    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    s.connect(("127.0.0.1", coord_port))
                    self.sock = s
                    break
                except OSError:
                    time.sleep(0.25)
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

    def send(self, target: str, name: str, args: tuple, kwargs: dict) -> None:
        payload = (target, name, args, kwargs)
        for c in self.conns:
            self._send_obj(c, payload)

    def recv(self):
        assert self.sock is not None
        n = struct.unpack("!Q", self._recv_exact(self.sock, 8))[0]
        return pickle.loads(self._recv_exact(self.sock, n))

    def close(self) -> None:
        for c in self.conns:
            try:
                self._send_obj(c, None)
            except OSError:
                pass
            c.close()
        if self.sock is not None:
            self.sock.close()


def _serve_dist(argv: list[str]) -> None:
    """Serve Flide on TorchTPU under `torch.distributed.run` (supports TP=1 DP=8 and TP=2/4)."""
    import torch
    import torch.distributed as dist
    import uvicorn

    from flide import backbones, formats
    from flide.api.serve import _family_options, default_name, freeze_heap
    from flide.api.server import create_app
    from flide.runtime.engine import Engine, model_config, resolve_model
    from flide.runtime.offline import parse_kv
    from flide.runtime.online import Batcher
    from flide.runtime.pack import pack

    from .device import TpuTPBackbone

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
    args = ap.parse_args(argv)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s r{rank} %(name)s %(levelname)s %(message)s")

    dev = resolve_device(args.device)
    if world_size > 1:
        dist.init_process_group(backend=os.environ.get("FLIDE_TPU_DIST_BACKEND", "tpu_dist"))

    tp_size = int(args.tp)
    if tp_size > 1:
        if world_size != tp_size:
            raise SystemExit(f"Expected WORLD_SIZE == --tp ({tp_size}), got {world_size}")
        http_port = args.base_port
        link = _TcpLink(rank, tp_size, args.base_port + 1000)
    else:
        http_port = args.base_port + rank
        link = None

    model_dir = resolve_model(args.model)
    cfg = model_config(model_dir)
    family = formats.detect(model_dir, cfg, args.format)
    fmt_opts = _family_options(family, parse_kv(args.format_arg))
    bb_opts = {"cuda_graphs": not args.no_compile, "quantize": args.quantize}

    if tp_size > 1 and rank > 0:
        assert link is not None
        bb = backbones.get(cfg.model_type).load(
            model_dir, device=str(dev), dtype=args.dtype, tp=(rank, tp_size), **bb_opts
        )
        objs = {"bb": bb}
        log.info("TPU TP rank %d ready, entering lockstep worker loop", rank)
        try:
            with torch.inference_mode():
                while True:
                    msg = link.recv()
                    if msg is None:
                        break
                    target, name, m_args, m_kwargs = msg
                    if target == "bb" and name == "forward":
                        bb.forward(pack(m_args[0], bb.device), **m_kwargs)
                    else:
                        out = getattr(objs[target], name)(*m_args, **m_kwargs)
                        if name == "request_graphs":
                            objs["graphs"] = out
        finally:
            link.close()
            if dist.is_initialized():
                dist.destroy_process_group()
        return

    # Rank 0 (or every independent DP worker when tp_size == 1)
    if tp_size > 1:
        assert link is not None
        from flide.runtime import tp as flide_tp

        def _attach_prelaunched(model_type, mdir, device_s, dtype_s, size_i, opts_d):
            del size_i
            local = backbones.get(model_type).load(
                mdir, device=device_s, dtype=dtype_s, tp=(0, tp_size), **opts_d
            )
            return TpuTPBackbone(local, link)

        flide_tp.launch = _attach_prelaunched  # type: ignore[assignment]
        bb_opts["tp"] = tp_size

    engine = Engine(
        model_dir,
        format=family.name,
        device=str(dev),
        dtype=args.dtype,
        backbone_options=bb_opts,
        capture=not args.no_compile,
        **fmt_opts,
    )
    batcher = Batcher(engine, planners=args.planners, window_ms=args.batch_window_ms, gather_ms=args.gather_ms)
    freeze_heap()
    name = args.name or default_name(args.model)
    app = create_app(engine, model_name=name, batcher=batcher)
    log.info("serving %s (%s) on http://%s:%d (rank=%d/%d tp=%d fp8=%s)",
             name, family.name, args.host, http_port, rank, world_size, tp_size, args.quantize == "fp8")
    try:
        uvicorn.run(app, host=args.host, port=http_port, log_level="warning", access_log=False)
    finally:
        if link is not None:
            link.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def main(argv: list[str] | None = None) -> None:
    install_flide_tpu_shims()
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "serve-dist":
        _serve_dist(args[1:])
        return
    # Default --device to tpu:0 for serve/verify/run when caller omitted --device
    if args and args[0] in ("serve", "verify", "run") and "--device" not in args:
        args.extend(["--device", "tpu:0"])
    from flide.cli import main as flide_main
    flide_main(args)


if __name__ == "__main__":
    main()
