"""Device, synchronization, and distributed TP utilities for TorchTPU."""
from __future__ import annotations

import logging
import os
import socket
import threading
import traceback
from typing import Any

import torch

log = logging.getLogger("flide_torchtpu.device")


def ensure_tpu_imported() -> bool:
    """Import torch_tpu lazily so PrivateUse1 'tpu' device type is registered."""
    try:
        import torch_tpu  # noqa: F401
        install_flide_env_shim()
        return True
    except Exception:
        return False


def install_flide_env_shim() -> None:
    """Route Flide's `env.synchronize`/`env.empty_cache` on TPU through `torch.accelerator` instead of internal
    `torch.tpu.synchronize()` (which newer `torch_tpu` builds restrict to PyTorch internals)."""
    try:
        from flide.runtime import env as flide_env
    except Exception:
        return
    if getattr(flide_env, "_torchtpu_shimmed", False):
        return
    orig_sync = flide_env.synchronize
    orig_empty = flide_env.empty_cache

    def _sync(device) -> None:
        if is_tpu_device(device):
            synchronize(device)
            return
        orig_sync(device)

    def _empty(device) -> None:
        if is_tpu_device(device):
            acc = getattr(torch, "accelerator", None)
            if acc is not None and hasattr(acc, "empty_cache") and acc.is_available():
                try:
                    acc.empty_cache()
                except Exception:
                    pass
            return
        orig_empty(device)

    flide_env.synchronize = _sync
    flide_env.empty_cache = _empty
    flide_env._torchtpu_shimmed = True
    try:
        from flide.runtime import engine as flide_engine
        flide_engine.synchronize = _sync
        flide_engine.empty_cache = _empty
    except Exception:
        pass


def is_tpu_device(device: str | torch.device) -> bool:
    return str(device).startswith("tpu")


def resolve_device(device: str | torch.device) -> torch.device:
    if is_tpu_device(device):
        ensure_tpu_imported()
    return torch.device(device)


def synchronize(device: str | torch.device | None = None) -> None:
    if device is not None and not is_tpu_device(device):
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        return
    acc = getattr(torch, "accelerator", None)
    if acc is not None and hasattr(acc, "synchronize") and acc.is_available():
        acc.synchronize()
    elif torch.cuda.is_available():
        torch.cuda.synchronize()


def device_count() -> int:
    ensure_tpu_imported()
    acc = getattr(torch, "accelerator", None)
    if acc is not None and hasattr(acc, "device_count") and acc.is_available():
        try:
            return int(acc.device_count())
        except Exception:
            pass
    return 0


def configure_dynamo_for_tpu(cache_limit: int = 64) -> None:
    """Raise Dynamo cache/recompile limits so static bucket ladders never drop to eager."""
    try:
        import torch._dynamo as dynamo
        dynamo.config.cache_size_limit = max(int(dynamo.config.cache_size_limit), cache_limit)
        if hasattr(dynamo.config, "recompile_limit"):
            dynamo.config.recompile_limit = max(int(dynamo.config.recompile_limit), cache_limit)
    except Exception as exc:
        log.debug("could not configure torch._dynamo cache limits: %s", exc)


def dist_all_reduce(x: torch.Tensor, group: Any = None) -> torch.Tensor:
    """In-place sum all-reduce across active TP group (no-op when group size == 1)."""
    import torch.distributed as dist
    if not (dist.is_available() and dist.is_initialized()):
        return x
    world_size = dist.get_world_size(group) if group is not None else dist.get_world_size()
    if world_size > 1:
        dist.all_reduce(x, op=dist.ReduceOp.SUM, group=group)
    return x


def import_flide_pack():
    """Import Flide's `pack` helper across `flide>=0.2` (`backbones.pack`) and `0.1.x` (`runtime.pack`)."""
    try:
        from flide.backbones.pack import pack
    except ImportError:
        from flide.runtime.pack import pack
    return pack


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def init_tpu_dist(rank: int, size: int, port: int, device: torch.device) -> None:
    """Initialize TorchTPU distributed process group (`tpu_dist`) for tensor parallelism."""
    import torch.distributed as dist

    ensure_tpu_imported()
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(port))
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(size)
    tpu_mod = getattr(torch, "tpu", None)
    if tpu_mod is not None and hasattr(tpu_mod, "set_device"):
        tpu_mod.set_device(device)
    backend = os.environ.get("FLIDE_TPU_DIST_BACKEND", "tpu_dist")
    dist.init_process_group(
        backend=backend,
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=size,
    )


class _TpuMirror:
    """Rank-0 proxy mirroring graph/backbone calls to TP worker ranks in lockstep."""

    def __init__(self, local: Any, target: str, calls: set[str], link: "_TpuLink"):
        object.__setattr__(self, "_local", local)
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_calls", calls)
        object.__setattr__(self, "_link", link)

    def __getattr__(self, name: str):
        attr = getattr(self._local, name)
        if name not in self._calls or not callable(attr):
            return attr
        link, target = self._link, self._target

        def call(*args, **kwargs):
            with link.lock:
                link.send(target, name, args, kwargs)
                return attr(*args, **kwargs)

        return call

    def __setattr__(self, name: str, value: Any):
        setattr(self._local, name, value)


class _TpuLink:
    def __init__(self, conns: list, procs: list):
        self.conns = conns
        self.procs = procs
        self.lock = threading.RLock()

    def send(self, target: str, name: str, args: tuple, kwargs: dict) -> None:
        for c in self.conns:
            c.send((target, name, args, kwargs))

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(None)
            except (OSError, BrokenPipeError):
                pass
        for p in self.procs:
            p.join(timeout=30)


MIRRORED_BACKBONE_CALLS = {
    "init_radix_arena",
    "radix_apply_step_plan",
    "forward_tree",
}

MIRRORED_GRAPH_CALLS = {
    "run",
    "run_flat",
    "run_media",
    "run_tree",
    "capture",
    "capture_all",
    "capture_flat",
    "capture_tree",
    "reset",
    "radix_apply_step_plan",
}


class TpuTPBackbone(_TpuMirror):
    """Rank-0 TP backbone wrapper mirroring calls to TorchTPU worker processes."""

    def __init__(self, local: Any, link: _TpuLink):
        super().__init__(local, "bb", MIRRORED_BACKBONE_CALLS, link)
        object.__setattr__(self, "_graphs", None)

    def forward(self, b, pad_to: int | None = None):
        with self._link.lock:
            self._link.send("bb", "forward", (b.jobs,), {"pad_to": pad_to})
            return self._local.forward(b, pad_to=pad_to)

    def request_graphs(self):
        if self._graphs is None:
            with self._link.lock:
                self._link.send("bb", "request_graphs", (), {})
                g = self._local.request_graphs()
            object.__setattr__(
                self,
                "_graphs",
                None if g is None else _TpuMirror(g, "graphs", MIRRORED_GRAPH_CALLS, self._link),
            )
        return self._graphs

    def close(self) -> None:
        self._link.close()


def _tpu_tp_worker(rank: int, size: int, port: int, model_type: str, model_dir: str,
                   device: str, dtype: str, options: dict, conn) -> None:
    from .cli import install_flide_tpu_shims
    install_flide_tpu_shims()
    from flide import backbones
    try:
        import flide.settings as flide_settings
        if options.get("batch_invariant"):
            flide_settings.batch_invariant = True
        if "experimental_prefix_tree" in options and hasattr(flide_settings, "experimental_prefix_tree"):
            flide_settings.experimental_prefix_tree = bool(options["experimental_prefix_tree"])
        if "session_mark_dtype" in options and hasattr(flide_settings, "session_mark_dtype"):
            flide_settings.session_mark_dtype = str(options["session_mark_dtype"])
    except ImportError:
        pass
    pack = import_flide_pack()

    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s tpu-tp{rank} %(name)s %(message)s")
    try:
        dev = resolve_device(device)
        init_tpu_dist(rank, size, port, dev)
        bb = backbones.get(model_type).load(model_dir, device=str(dev), dtype=dtype, tp=(rank, size), **options)
        conn.send("ready")
    except Exception:
        conn.send(("error", traceback.format_exc()))
        raise
    objs = {"bb": bb}
    with torch.inference_mode():
        while True:
            msg = conn.recv()
            if msg is None:
                break
            target, name, args, kwargs = msg
            try:
                if target == "bb" and name == "forward":
                    bb.forward(pack(args[0], bb.device), **kwargs)
                else:
                    out = getattr(objs[target], name)(*args, **kwargs)
                    if name == "request_graphs":
                        objs["graphs"] = out
            except Exception:
                log.error("TPU TP rank %d failed in %s.%s:\n%s", rank, target, name, traceback.format_exc())
                raise


def launch_tpu_tp(
    model_type: str,
    model_dir: str,
    device: str,
    dtype: str,
    size: int,
    options: dict,
    tp_group: Any = None,
    experimental_prefix_tree: bool | None = None,
    session_mark_dtype: str | None = None,
    **_extra,
) -> TpuTPBackbone:
    """Launch `size` TorchTPU TP workers (rank 0 in current process, ranks 1..size-1 spawned)."""
    del _extra
    if size < 1:
        raise ValueError(f"TP size must be >= 1, got {size}")
    opts = dict(options)
    if experimental_prefix_tree is not None and "experimental_prefix_tree" not in opts:
        opts["experimental_prefix_tree"] = bool(experimental_prefix_tree)
    if session_mark_dtype is not None and "session_mark_dtype" not in opts:
        opts["session_mark_dtype"] = str(session_mark_dtype)
    try:
        import flide.settings as flide_settings
        if "batch_invariant" not in opts and bool(getattr(flide_settings, "batch_invariant", False)):
            opts["batch_invariant"] = True
        if (
            experimental_prefix_tree is None
            and "experimental_prefix_tree" not in opts
            and bool(getattr(flide_settings, "experimental_prefix_tree", False))
        ):
            opts["experimental_prefix_tree"] = True
        if (
            session_mark_dtype is None
            and "session_mark_dtype" not in opts
            and getattr(flide_settings, "session_mark_dtype", None) is not None
        ):
            opts["session_mark_dtype"] = str(flide_settings.session_mark_dtype)
    except ImportError:
        pass
    opts.pop("tp", None)
    opts_group = opts.pop("tp_group", None)
    if tp_group is not None or opts_group is not None:
        raise ValueError(
            "launch_tpu_tp creates a standalone TP WORLD and does not accept an external tp_group; "
            "use `flide-tpu serve-dist` under torch.distributed.run for TPxDP subgroups"
        )
    import torch.multiprocessing as mp
    from flide import backbones

    dev0 = resolve_device(device)
    first = dev0.index or 0
    avail = device_count()
    if avail > 0 and first + size > avail:
        raise ValueError(f"requested TP={size} starting at tpu:{first}, but only {avail} TPU devices visible")
    port = _free_port()
    ctx = mp.get_context("spawn")
    conns, procs = [], []
    for r in range(1, size):
        a, b = ctx.Pipe()
        p = ctx.Process(
            target=_tpu_tp_worker,
            args=(r, size, port, model_type, model_dir, f"tpu:{first + r}", dtype, opts, b),
            daemon=True,
        )
        p.start()
        conns.append(a)
        procs.append(p)
    init_tpu_dist(0, size, port, dev0)
    local = backbones.get(model_type).load(
        model_dir, device=str(dev0), dtype=dtype, tp=(0, size), **opts
    )
    for r, c in enumerate(conns, 1):
        msg = c.recv()
        if msg != "ready":
            raise RuntimeError(f"TPU TP rank {r} failed to start:\n{msg[1] if isinstance(msg, tuple) else msg}")
    log.info("TPU tensor parallel ready over %d devices (tpu:%d..tpu:%d)", size, first, first + size - 1)
    return TpuTPBackbone(local, _TpuLink(conns, procs))
