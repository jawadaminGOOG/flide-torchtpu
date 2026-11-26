# PR: Enable Out-of-Tree Accelerator Plugins (Device-Agnostic Runtime Guards + `flide.tp` Hook)

## Summary

`Flide` already provides `[project.entry-points."flide.backbones"]` and guards almost every CUDA call in `Engine`. This minimal (~35 LOC) hygiene PR removes the last four unconditional CUDA/Triton assumptions in the runtime so out-of-tree accelerator plugins (such as `flide-torchtpu` for Google Cloud TPU) can plug into `flide serve` with **zero new dependencies**, **zero overhead**, and **zero behavioral change** on CUDA:

1. **`flide/runtime/online.py`**: Guard `torch.cuda.set_device(dev)` inside `Batcher._loop` when `dev.type != "cuda"`.
2. **`flide/runtime/pack.py`**: Provide a pure-NumPy `_range_runs` fallback when `flide.kernels.attention` cannot import Triton on non-CUDA hosts.
3. **`flide/runtime/engine.py`**: Guard `torch.cuda.synchronize()` after warmup micro-batches (matching line 551).
4. **`flide/runtime/tp.py`**: Dispatch `--tp > 1` on non-CUDA devices to a matching `[project.entry-points."flide.tp"]` launcher.

## Design RFC & Companion Plugin

- **RFC:** [RFC-001: Out-of-Tree Accelerator Plugin Support & TorchTPU Backend for Flide](../docs/RFC-001-flide-torchtpu.md)
- **Companion Plugin:** `flide-torchtpu` (Apache-2.0) — Qwen3.5 TorchTPU backbone (`OneJev1.6-4B`, `kev-27b`, `Drex`, `JevAny`), multi-request flat continuous batching up to 20k tokens, dual-path Pallas GDN v3 / JAX `lax.scan`, O(T) tiled fork attention, BF16 + FP8, and `tpu_dist` TP/DP.
- **Verification & Benchmarks:** Accompanied by `DecisionX` bundled-vs-isolated exactness parity, `S1MB` calibration parity, and NVIDIA B200 vs. Cloud TPU v7x Pareto charts.

## Testing

- Existing CUDA test suite and `flide verify` unchanged.
- Verified non-CUDA dispatch paths with `flide-torchtpu` CPU unit tests (12/12 passing, including negative controls for GDN state isolation, cross-request attention isolation, and padding contamination) and live Cloud TPU v7x `DecisionX` parity runs.
