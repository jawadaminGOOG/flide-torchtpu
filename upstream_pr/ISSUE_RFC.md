# Issue: Out-of-Tree Accelerator Plugin Support (Runtime CUDA Guards + `flide.tp` Entry Point)

## Summary

Per `CONTRIBUTING.md`, opening this issue before submitting a small engine PR (`flide/runtime/`).

Flide already provides `[project.entry-points."flide.backbones"]` and guards most CUDA calls in `Engine`. Five remaining unconditional CUDA/Triton assumptions in `flide/runtime/` currently block out-of-tree accelerator plugins (such as our independent open-source Apache-2.0 TorchTPU backend, [jawadaminGOOG/flide-torchtpu](https://github.com/jawadaminGOOG/flide-torchtpu)) from running via native `flide serve --device tpu:0`.

## Proposed Engine Changes (~45 LOC across 4 files, zero new dependencies)

1. `flide/runtime/online.py`: Guard `torch.cuda.set_device(dev)` in `Batcher._loop` when `dev.type != "cuda"`.
2. `flide/runtime/pack.py`: Fall back to a pure-NumPy run counter when `flide.kernels.attention` cannot import Triton on non-CUDA hosts.
3. `flide/runtime/engine.py`: Guard `torch.cuda.synchronize()` after warmup micro-batches, and use `non_blocking=self.backbone.device.type == "cuda"` in `Engine._host` so non-CUDA D2H transfers finish before host readout when no CUDA event is recorded.
4. `flide/runtime/tp.py`: Dispatch `--tp > 1` on non-CUDA devices to a matching `[project.entry-points."flide.tp"]` entry point.

All existing CUDA paths are unchanged and verified on NVIDIA B200 (`OmniJev/OneJev1.6-4B` and `jaredpalmer/kev-27b` across `TP=1/2/4`).

## Full Design RFC & Companion Repos

- **RFC:** [RFC-001: Out-of-Tree Accelerator Plugin Support and TorchTPU Backend for Flide](https://github.com/jawadaminGOOG/flide-torchtpu/blob/main/docs/RFC-001-flide-torchtpu.md)
- **Out-of-Tree Plugin (Apache-2.0, independent community contribution):** [jawadaminGOOG/flide-torchtpu](https://github.com/jawadaminGOOG/flide-torchtpu)
- **Cross-Accelerator Benchmarks:** [jawadaminGOOG/DecisionX](https://github.com/jawadaminGOOG/DecisionX)

Would maintainers be open to a focused PR with these five runtime guards and the `flide.tp` entry point?
