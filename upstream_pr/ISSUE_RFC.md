# runtime: guard CUDA-only calls so non-CUDA backbone plugins can serve

## Question

Per `CONTRIBUTING.md`, checking with maintainers before opening two small engine PRs under `flide/runtime/` (split so each PR makes one focused change):

Flide already exposes `[project.entry-points."flide.backbones"]` and guards `torch.cuda.set_device` in `flide/runtime/online.py`. A few remaining CUDA/Triton assumptions in `flide/runtime/` and `flide/backbones/pack.py` prevent out-of-tree non-CUDA backbone plugins (such as our Apache-2.0 TorchTPU plugin, [jawadaminGOOG/flide-torchtpu](https://github.com/jawadaminGOOG/flide-torchtpu)) from running `pack()` and `Engine` without patching core runtime internals:[^1]

1. **PR 1 — Non-CUDA `pack()` and `Engine` runtime guards (`01_runtime_cuda_guards.patch`):**
   - Move pure-NumPy `runs()` from `flide/kernels/attention.py` into a Triton-free `flide/runtime/ranges.py` (re-exported by `flide/kernels/attention.py` and imported by `flide/backbones/pack.py`, preserving `settings.batch_invariant` behavior).
   - Guard `torch.cuda.empty_cache()` (OOM retry) and `torch.cuda.synchronize()` (warmup) in `flide/runtime/engine.py` with `if torch.cuda.is_available():`.
   - Use `non_blocking=self.backbone.device.type == "cuda"` in `Engine._host` so non-CUDA D2H transfers finish before host readout when no CUDA event is recorded.
   - Includes CPU tests in `tests/test_non_cuda_runtime_guards.py`.
2. **PR 2 — `flide.tp` entry-point dispatch (`02_flide_tp_entrypoint.patch`, follow-up after PR 1):**
   - Dispatch `flide/runtime/tp.py:launch` for `dev0.type != "cuda"` to a matching `[project.entry-points."flide.tp"]` entry point `(model_type, model_dir, device, dtype, size, options)`, mirroring `flide.backbones`.
   - Includes CPU tests in `tests/test_tp_entrypoint.py`.

All CUDA paths stay unchanged with zero new dependencies in Flide core. Would maintainers be open to PR 1 first, followed by PR 2?

- **Design RFC:** [RFC-001](https://github.com/jawadaminGOOG/flide-torchtpu/blob/main/docs/RFC-001-flide-torchtpu.md)
- **Out-of-Tree Plugin (Apache-2.0):** [jawadaminGOOG/flide-torchtpu](https://github.com/jawadaminGOOG/flide-torchtpu)
- **Benchmarks:** [jawadaminGOOG/DecisionX](https://github.com/jawadaminGOOG/DecisionX)

## Environment

- Flide version (`pip show flide`): `main` (`v0.2.1`, commit `86e372f`; plugin tested on `v0.1.22`)
- GPU: NVIDIA B200 (regression check) and Google Cloud TPU v7x (plugin target)
- Model: `OmniJev/OneJev1.6-4B`, `jaredpalmer/kev-27b`

[^1]: `flide-torchtpu`'s `flide-tpu serve-dist` CLI also currently sets `eager_tokens` and skips packed warmup on TPU; we can discuss a separate backbone-level hook after these core guards land.
