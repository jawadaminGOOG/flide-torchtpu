# flide-torchtpu

Out-of-tree **TorchTPU** backend plugin for [OmniJev/Flide](https://github.com/OmniJev/Flide) System-One decision inference on Google Cloud TPUs (v7x / v6e / v5e).

## Architecture

`flide-torchtpu` plugs into Flide's native `flide.backbones` entry-point mechanism while keeping **zero TPU dependencies in Flide core** and **zero serving-engine code in DecisionX**:

- **Backbone (`flide_torchtpu.backbones.qwen35.Qwen35Tpu`):** Registers for `qwen3_5` and `qwen3_5_text`, unlocking `OmniJev/OneJev1.6-4B`, `jaredpalmer/kev-27b`, `Drex`, `JevAny`, and all other Qwen3.5 System-One families.
- **Multi-Request Continuous Batching (`TpuRequestGraphs.run_flat`):** Implements Flide's flat-graph contract (`run_flat`, `capture_flat`, `flat_cost`, `flat_rung`, `read_spots`, `block_attention`, `prefix_attention`) with static XLA bucket ladders (`512`..`20480` default; configurable via `FLIDE_TPU_FLAT_LADDER`) and configurable per-bucket prefix/branch capacity (`FLIDE_TPU_P_MAX`, `FLIDE_TPU_B_MAX`, `FLIDE_TPU_R_MAX`) compiled via `torch.compile(backend="tpu")`.
- **Dual-Path Gated DeltaNet (`flide_torchtpu.kernels.gdn`):**
  - **Fast path:** Auto-dispatches to `vllm_torchtpu.kernels.gdn.v3.wrapper.fused_conv1d_gdn` (Pallas GDN v3) via `torch_tpu._internal.pallas.jax_op` when `vllm_torchtpu` is installed, using fork-safe 2-pass prefix -> branch state isolation.
  - **Standalone path:** Pure-JAX `jax.lax.while_loop` chunked GDN with exact `solve_triangular` (O(1) XLA compile time up to 20k+ tokens, zero hard dependency on `vllm_torchtpu`).
- **Pallas Block-Sparse Fork Attention (`flide_torchtpu.kernels.fork_attention`):** Custom TPU Mosaic `pl.pallas_call` kernel (`256×512` default GQA-shared tiles via `PrefetchScalarGridSpec`, configurable via `FLIDE_TPU_ATTN_BQ`/`FLIDE_TPU_ATTN_BK`) with runtime-dynamic dual-span `(lo1, hi1, lo2, hi2)` SMEM block skipping (eliding HBM->VMEM DMA and compute on cross-request/padding tiles) plus a manual `jax.lax.scan` debug mode (`FLIDE_TPU_FORK_ATTN=scan`). Measured **9.53×** faster than scan at `T=8192` (`1.00 ms` vs `9.55 ms`, `89.1%` block skip) and **4.42×** faster at `T=20480` (`11.23 ms` vs `49.63 ms`) on Cloud TPU v7x.
- **Row-Wise FP8 (`flide_torchtpu.kernels.fp8`, experimental):**[^fp8] Matches Flide's `float8_e4m3fn` per-output-row weight + dynamic per-token activation quantization (keeping GDN gate projections `in_proj_a`/`in_proj_b` in BF16), auto-dispatching to `vllm_torchtpu`'s `quantized_matmul` or standalone XLA FP8.
- **Tensor & Data Parallelism (`flide-tpu serve-dist`):** Uses `torch.distributed` (`tpu_dist`) with disjoint TP process groups + loopback TCP lockstep coordination for `TP=1..N`, `DP=1..M`, and hybrid `TP×DP` replica pools (including `TP=8` KV-head replication when `TP > num_key_value_heads` and headless `TpuVocabParallelEmbedding` for 16 GB Cloud TPU v5e).

## Quick Start (`flide>=0.1.22,<0.3`)[^shim]

Install from PyPI on a Cloud TPU VM (Python 3.11+), mirroring [`vllm-torchtpu`](https://pypi.org/project/vllm-torchtpu/)'s PyTorch CPU wheel index so `torch` does not pull CUDA libraries onto TPU hosts. By default `flide-torchtpu 0.3.0` resolves `flide>=0.1.22,<0.3` (`0.2.3` latest, using Flide's native device-agnostic `flide.runtime.env` without CUDA monkeypatches) and retains automatic compatibility shims when `flide==0.1.22` is installed:

```bash
# Using uv (recommended)
UV_TORCH_BACKEND=cpu uv pip install flide-torchtpu

# Or using pip
pip install --extra-index-url https://download.pytorch.org/whl/cpu flide-torchtpu

# Or editable source install
UV_TORCH_BACKEND=cpu uv pip install -e /path/to/flide-torchtpu
```

```bash
# Single-replica serving on Cloud TPU v7x / v6e / v5e
flide-tpu serve --model OmniJev/OneJev1.6-4B --device tpu:0 --port 8000

# TP=8 serving of kev-27b on Cloud TPU v5e-8 (16 GB HBM/chip, KV-head replication + vocab sharding)
python3 -m torch.distributed.run --nproc_per_node=8 \
  -m flide_torchtpu.cli serve-dist \
  --model jaredpalmer/kev-27b --format drex --format-arg context=32768 \
  --device tpu --tp 8 --base-port 8008
```

## Live Performance (Cloud TPU v7x vs. NVIDIA B200 & vLLM)

Benchmarked end-to-end with [DecisionX](https://github.com/jawadaminGOOG/DecisionX) (`0` failed requests; BF16 dedicated models within Gate 1 `max TVD < 0.02` and matching `S1MB` calibration against same-version `flide 0.1.22` on B200):[^shim]

| Model (BF16) | Engine & Accelerator | Peak W1 (1k/5Q) | Peak W2 (4k/15Q) | Peak W3 (16k/20Q) | W3 Forking Speedup | S1MB Acc / Brier (`n=100`) |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `jaredpalmer/kev-27b` | **Flide 0.1.22** (NVIDIA B200) | 86.9 d/s/c | 70.2 d/s/c | 24.2 d/s/c | 18.76× | 99.0% / 0.0230 |
| `jaredpalmer/kev-27b` | **flide-torchtpu 0.1.0** (Cloud TPU v7x) | 50.1 d/s/c | 50.6 d/s/c | 20.4 d/s/c (**84%**) | 18.10× | 99.0% / 0.0231 |
| `OmniJev/OneJev1.6-4B` | **Flide 0.1.22** (NVIDIA B200) | 399.7 d/s/c | 314.5 d/s/c | 103.2 d/s/c | 16.45× | 91.0% / 0.1179 |
| `OmniJev/OneJev1.6-4B` | **flide-torchtpu 0.1.0** (Cloud TPU v7x) | 165.2 d/s/c | 173.4 d/s/c | 89.6 d/s/c (**87%**) | 16.27× | 91.0% / 0.1172 |
| `Qwen/Qwen3.5-27B`[^qwen] | **Flide 0.1.22** (NVIDIA B200) | 80.7 d/s/c | 64.8 d/s/c | 23.0 d/s/c | 18.25× | — |
| `Qwen/Qwen3.5-27B`[^qwen] | **flide-torchtpu 0.1.0** (Cloud TPU v7x) | 42.4 d/s/c | 38.7 d/s/c | 20.3 d/s/c | 17.99× | — |
| `Qwen/Qwen3.5-27B`[^qwen] | **vLLM 0.34.0** (NVIDIA B200, APC ON) | 48.5 d/s/c | 20.8 d/s/c | 14.8 d/s/c | 1.13× | — |
| `Qwen/Qwen3.5-27B`[^qwen] | **vllm-torchtpu 0.33.0** (Cloud TPU v7x, APC ON) | 19.7 d/s/c | 9.05 d/s/c | 3.62 d/s/c | 1.90× | — |

[^fp8]: Dynamic per-token FP8 measured `max TVD = 0.0277` on TPU v7x (`0.0321–0.0401` on B200), above the `0.02` Gate 1 threshold; treat FP8 as experimental.
[^shim]: Peaks are closed-loop. v0.1 TPU numbers were collected through `flide-tpu serve-dist` (applying `flide==0.1.22` shims including disabling `eager_tokens` and packed warmup) with `FLIDE_TPU_FLAT_LADDER=1024,2048,4096,8192,20480` and `trials=1`. The B200 baseline ran seam-patched `flide 0.1.22` for same-version parity with TPU (an earlier unpatched `0.1.21` B200 run scored `96.0% / 0.0343` Brier on OneJev S1MB and `99.0% / 0.0094` Brier on kev S1MB). Pallas `interpret=True` CPU tests and a post-refactor TPU smoke check are deferred (the `jax_gdn_two_pass_while` refactor changed only its signature/comments).
[^qwen]: Experimental cross-engine `/v1/systemone` check (`max TVD 0.023–0.061` across all four stacks; `vllm-torchtpu` ran `TP=2 DP=4` with [vllm-torchtpu#3922](https://github.com/vllm-project/vllm-torchtpu/pull/3922) vs. `flide-torchtpu` `TP=1 DP=8`; B200 `vLLM` swept to `c=16`). On TPU v7x, `flide-torchtpu` runs at **2.15× (W1)**, **4.28× (W2)**, and **5.60× (W3)** over `vllm-torchtpu` — and **1.86× (W2)** / **1.37× (W3)** over B200 `vLLM 0.34.0`.

### Cloud TPU v6e & v5e Certified BF16 Results (`flide 0.2.3`, 3-trial medians)

| Model (BF16) | Engine & Accelerator | Layout | Peak W1 | Peak W2 | Peak W3 | W3 Forking Speedup | S1MB Acc (`n=100`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `OmniJev/OneJev1.6-4B` | **flide-torchtpu 0.2.0** (Cloud TPU v6e) | `TP=1 DP=4` | 67.8 d/s/c | 69.9 d/s/c | 30.9 d/s/c | 16.16× | 91.0% |
| `OmniJev/OneJev1.6-4B` | **flide-torchtpu 0.3.0** (Cloud TPU v5e) | `TP=1 DP=4` | 29.0 d/s/c | 29.7 d/s/c | 11.0 d/s/c | 17.79× | 91.0% |
| `jaredpalmer/kev-27b` | **flide-torchtpu 0.2.0** (Cloud TPU v6e) | `TP=4 DP=1` | 12.8 d/s/c | 13.0 d/s/c | 5.12 d/s/c | 17.80× | 99.0% |
| `jaredpalmer/kev-27b` | **flide-torchtpu 0.3.0** (Cloud TPU v5e) | `TP=8 DP=1` | 3.96 d/s/c | 3.31 d/s/c | 1.52 d/s/c | 18.72× | 99.0% |

## Upstream Flide PRs & Design RFC

- `docs/RFC-001-flide-torchtpu.md`: Architecture RFC detailing multi-request flat batching, two-pass GDN forking, and Pallas block-sparse fork attention.
- `upstream_pr/ISSUE_RFC.md`: Upstream issue proposal (formatted for `OmniJev/Flide`'s issue-first policy).
- `upstream_pr/PR_DESCRIPTION.md`: Two single-change PR descriptions matching `OmniJev/Flide/.github/pull_request_template.md`.
- `upstream_pr/01_runtime_cuda_guards.patch` & `upstream_pr/02_flide_tp_entrypoint.patch`: Original split seam patches against `OmniJev/Flide` `v0.2.1` (`86e372f`). Starting with `flide>=0.2.2` (`0.2.3`), Flide natively provides `flide.runtime.env` and `flide.tp` entry-point dispatch, so `flide-torchtpu 0.2.0` auto-detects `flide.runtime.env.synchronize` and skips all legacy `0.1.22` CUDA/Triton patches while keeping TPU graph/warmup overrides active.
