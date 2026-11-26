# PR: Enable Out-of-Tree Accelerator Plugins (Runtime CUDA Guards + `flide.tp` Hook)

## Summary

`Flide` already provides `[project.entry-points."flide.backbones"]` and guards most CUDA calls in `Engine`. This PR guards the remaining unconditional CUDA/Triton assumptions in the runtime so out-of-tree accelerator plugins — starting with [flide-torchtpu](https://github.com/jawadaminGOOG/flide-torchtpu) for Google Cloud TPU — can plug into `flide serve` with zero new dependencies and unchanged CUDA behavior:

1. **`flide/runtime/online.py`**: Guard `torch.cuda.set_device(dev)` inside `Batcher._loop` when `dev.type != "cuda"`.
2. **`flide/runtime/pack.py`**: Fall back to a pure-NumPy `_range_runs` helper when `flide.kernels.attention` cannot import Triton on non-CUDA hosts.
3. **`flide/runtime/engine.py`**: Guard `torch.cuda.synchronize()` after warmup micro-batches (matching end-of-forward sync), and set `non_blocking=self.backbone.device.type == "cuda"` in `Engine._host` so non-CUDA D2H transfers complete before host readout when no CUDA event is recorded.
4. **`flide/runtime/tp.py`**: Dispatch `--tp > 1` on non-CUDA devices to a matching `[project.entry-points."flide.tp"]` launcher.

## Design RFC & Companion Repositories

- **RFC:** [RFC-001: Out-of-Tree Accelerator Plugin Support and TorchTPU Backend for Flide](../docs/RFC-001-flide-torchtpu.md)
- **Companion Plugin (Apache-2.0):** [jawadaminGOOG/flide-torchtpu](https://github.com/jawadaminGOOG/flide-torchtpu) — independent open-source community contribution (not affiliated with Google) providing a Qwen3.5 TorchTPU backbone, multi-request flat continuous batching, dual-path GDN, Pallas block-sparse fork attention, BF16 + FP8, and `tpu_dist` TP/DP.
- **Benchmarks & Parity Proof:** [jawadaminGOOG/DecisionX](https://github.com/jawadaminGOOG/DecisionX)

## Testing

- Existing CUDA paths are untouched.
- Non-CUDA dispatch paths verified with `flide-torchtpu` unit tests (including negative controls for GDN state isolation, cross-request attention isolation, and padding contamination) and live Cloud TPU v7x `DecisionX` parity runs.
