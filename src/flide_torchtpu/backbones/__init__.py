"""Flide backbone entry points provided by flide-torchtpu."""
from __future__ import annotations

from .. import is_tpu_backend_enabled
from ..device import ensure_tpu_imported
from .qwen35 import Qwen35Tpu


def register_qwen35():
    """Programmatic helper registering and returning `Qwen35Tpu` only when TPU backend is enabled."""
    if not is_tpu_backend_enabled():
        raise RuntimeError("TPU backend disabled (no TPU detected and FLIDE_BACKEND != tpu)")
    ensure_tpu_imported()
    try:
        from flide import backbones as flide_backbones
        flide_backbones.register(Qwen35Tpu)
    except ImportError:
        pass
    return Qwen35Tpu


def __getattr__(name: str):
    """PEP-562 entry-point target (`flide_torchtpu.backbones:ActiveQwen35Tpu`).

    `flide.backbones._load()` calls `register(ep.load())` expecting a `Backbone` subclass.
    Raising `ImportError` on non-TPU hosts lets CUDA hosts skip this plugin cleanly and
    keep Flide's built-in CUDA `Qwen35` backbone untouched.
    """
    if name == "ActiveQwen35Tpu":
        if not is_tpu_backend_enabled():
            raise ImportError("flide-torchtpu inactive on non-TPU host (set FLIDE_BACKEND=tpu to force)")
        ensure_tpu_imported()
        return Qwen35Tpu
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["Qwen35Tpu", "register_qwen35"]
