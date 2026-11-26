# flide-torchtpu

Out-of-tree **TorchTPU** backend plugin for [OmniJev/Flide](https://github.com/OmniJev/Flide) System-One decision inference on Google Cloud TPUs (v7x / v6e).

## Architecture

`flide-torchtpu` plugs into Flide's native `flide.backbones` entry-point mechanism while keeping **zero TPU dependencies in Flide core** and **zero serving-engine code in DecisionX**:

- **Backbone (`flide_torchtpu.backbones.qwen35.Qwen35Tpu`):** Registers for `qwen3_5` and `qwen3_5_text`, unlocking `OmniJev/OneJev1.6-4B`, `jaredpalmer/kev-27b`, `Drex`, `JevAny`, and all other Qwen3.5 System-One families.
- **Multi-Request Continuous Batching (`TpuRequestGraphs.run_flat`):** Implements Flide's flat-graph contract (`run_flat`, `capture_flat`, `flat_cost`, `flat_rung`, `read_spots`, `block_attention`, `prefix_attention`) with static XLA bucket ladders (`512`..`20480` tokens) compiled via `torch.compile(backend="tpu")`.
- **Dual-Path Gated DeltaNet (`flide_torchtpu.kernels.gdn`):**
  - **Fast path:** Auto-dispatches to `vllm_torchtpu.kernels.gdn.v3.wrapper.fused_conv1d_gdn` (Pallas GDN v3) via `torch_tpu._internal.pallas.jax_op` when `vllm_torchtpu` is installed, using fork-safe 2-pass prefix -> branch state isolation.
  - **Standalone path:** Pure-JAX `jax.lax.scan` chunked GDN with exact `solve_triangular` (O(1) XLA compile time up to 20k+ tokens, zero hard dependency on `vllm_torchtpu`).
- **Pallas Block-Sparse Fork Attention (`flide_torchtpu.kernels.fork_attention`):** Custom TPU Mosaic `pl.pallas_call` kernel (`256×512` GQA-shared tiles via `PrefetchScalarGridSpec`) with runtime-dynamic dual-span `(lo1, hi1, lo2, hi2)` SMEM block skipping (eliding HBM->VMEM DMA and compute on cross-request/padding tiles) plus a `jax.lax.scan` fallback (`FLIDE_TPU_FORK_ATTN=scan`). Measured **9.53×** faster than scan at `T=8192` (`1.00 ms` vs `9.55 ms`, `89.1%` block skip) and **4.42×** faster at `T=20480` (`11.23 ms` vs `49.63 ms`) on Cloud TPU v7x.
- **Row-Wise FP8 (`flide_torchtpu.kernels.fp8`):** Matches Flide's `float8_e4m3fn` per-output-row weight + dynamic per-token activation quantization (keeping GDN gate projections `in_proj_a`/`in_proj_b` in BF16), auto-dispatching to `vllm_torchtpu`'s `quantized_matmul` or standalone XLA FP8.
- **Tensor Parallelism (`--tp 2/4`) & Data Parallelism (`--dp 8`):** Uses `torch.distributed` (`tpu_dist`) + rank-0 lockstep broadcast for TP and multi-worker replica pools for DP.

## Quick Start (Unmodified `flide==0.1.22`)

```bash
pip install --no-deps flide
pip install --no-deps -e /path/to/flide-torchtpu

# Serve OmniJev/OneJev1.6-4B (BF16) on Cloud TPU v7x
flide-tpu serve --model OmniJev/OneJev1.6-4B --device tpu:0 --port 8000

# Serve jaredpalmer/kev-27b (BF16 or FP8, TP=2)
flide-tpu serve --model jaredpalmer/kev-27b --format drex --format-arg context=32768 \
  --device tpu:0 --tp 2 --port 8000
```

## Upstream Flide PR & Design RFC

- `docs/RFC-001-flide-torchtpu.md`: Architecture RFC detailing multi-request flat batching, two-pass GDN forking, and Pallas block-sparse fork attention.
- `upstream_pr/flide_backend_seam.patch`: Focused device-agnostic guard patch against `OmniJev/Flide v0.1.22` (`online.py`, `pack.py`, `engine.py`, `tp.py`) so native `flide serve --device tpu:0` works without `flide-tpu`.
