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

## Verified Live Performance (Cloud TPU v7x vs. NVIDIA B200 & vLLM 0.34.0)

Benchmarked end-to-end with [DecisionX](https://github.com/jawadaminGOOG/DecisionX) (`0` failed requests; `100%` Gate 1 branch-isolation exactness and `S1MB` calibration parity on dedicated decision models):

| Model (BF16) | Engine & Accelerator | Peak W1 (1k/5Q) | Peak W2 (4k/15Q) | Peak W3 (16k/20Q) | W3 Forking Speedup | S1MB Acc / Brier (`n=100`) |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `jaredpalmer/kev-27b` | **Flide 0.1.22** (NVIDIA B200) | 86.9 d/s/c | 70.2 d/s/c | 24.2 d/s/c | 18.76× | 99.0% / 0.0230 |
| `jaredpalmer/kev-27b` | **flide-torchtpu 0.1.0** (Cloud TPU v7x) | 49.9 d/s/c | 52.4 d/s/c | 20.4 d/s/c (**84%**) | 18.10× | 99.0% / 0.0231 |
| `OmniJev/OneJev1.6-4B` | **Flide 0.1.22** (NVIDIA B200) | 405.1 d/s/c | 323.6 d/s/c | 103.2 d/s/c | 16.45× | 91.0% / 0.1179 |
| `OmniJev/OneJev1.6-4B` | **flide-torchtpu 0.1.0** (Cloud TPU v7x) | 165.2 d/s/c | 221.6 d/s/c | 89.6 d/s/c (**87%**) | 16.27× | 91.0% / 0.1172 |
| `Qwen/Qwen3.5-27B`\* | **Flide 0.1.22** (NVIDIA B200) | 80.7 d/s/c | 64.8 d/s/c | 23.0 d/s/c | 18.25× | — |
| `Qwen/Qwen3.5-27B`\* | **flide-torchtpu 0.1.0** (Cloud TPU v7x) | 42.4 d/s/c | 38.7 d/s/c | 20.3 d/s/c | 17.99× | — |
| `Qwen/Qwen3.5-27B`\* | **vLLM 0.34.0** (NVIDIA B200, APC ON) | 48.5 d/s/c | 20.8 d/s/c | 14.8 d/s/c | 1.13× | — |
| `Qwen/Qwen3.5-27B`\* | **vllm-torchtpu 0.33.0** (Cloud TPU v7x, APC ON) | 19.7 d/s/c | 9.05 d/s/c | 3.62 d/s/c | 0.60× | — |

\*Cross-engine `/v1/systemone` comparison on the base `Qwen/Qwen3.5-27B` checkpoint (`--format next_token` on Flide, `NextTokenStrategy` + APC on vLLM; `vllm-torchtpu` run with our `logprob_token_ids` gather fix). On identical Cloud TPU v7x hardware, `flide-torchtpu` outperforms `vllm-torchtpu` by **2.15× (W1)**, **4.28× (W2)**, and **5.61× (W3)** per chip — and outperforms NVIDIA B200 `vLLM 0.34.0` by **1.86× (W2)** and **1.37× (W3)**.

## Upstream Flide PR & Design RFC

- `docs/RFC-001-flide-torchtpu.md`: Architecture RFC detailing multi-request flat batching, two-pass GDN forking, and Pallas block-sparse fork attention.
- `upstream_pr/ISSUE_RFC.md`: Upstream issue proposal (per `OmniJev/Flide/CONTRIBUTING.md` issue-first policy for core runtime changes).
- `upstream_pr/PR_DESCRIPTION.md`: Upstream pull request description matching `OmniJev/Flide/.github/pull_request_template.md` (with live NVIDIA B200 regression & CUDA coexistence proof).
- `upstream_pr/flide_backend_seam.patch`: Focused device-agnostic guard patch against `OmniJev/Flide v0.1.22` (`online.py`, `pack.py`, `engine.py`, `tp.py`) so native `flide serve --device tpu:0` works without `flide-tpu`.
