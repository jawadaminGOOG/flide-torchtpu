# flide-torchtpu

**flide-torchtpu** is an out-of-tree **TorchTPU** backend plugin for [OmniJev/Flide](https://github.com/OmniJev/Flide), bringing native System-One decision inference with exact state forking to **Google Cloud TPU v5e, v6e, and v7x**.

For an infrastructure or ML platform engineer deploying decision models on Cloud TPU, `flide-torchtpu` delivers three concrete capabilities without modifying Flide core:

1. **Zero-dependency plugin integration:** Registers through Flide's native backbone entry-point mechanism while keeping zero TPU dependencies in Flide core—working natively with `flide 0.2.3` and retaining automatic compatibility for `flide 0.1.22`.
2. **Exact single-pass state forking across full and linear attention:** Executes shared document prefixes once and fans out across isolated question branches using custom Mosaic Pallas block-sparse attention and two-pass Gated DeltaNet state forking.
3. **Full multi-chip scaling across TPU generations:** Scales seamlessly from single-chip replicas to multi-chip tensor-parallel and data-parallel pools—including memory-optimized eight-chip serving of 27B models on 16 GB Cloud TPU v5e.

---

## 1. Why a Dedicated TorchTPU Plugin for Flide

System-One decision models evaluate five to twenty structured questions against a shared document in a single prefill forward pass with zero autoregressive decode steps. Flide's execution model—static padded token ladders paired with exact prefix-to-branch state forking—maps naturally onto Cloud TPU and XLA compilation, where static shapes eliminate graph recompilation and unlock peak matrix-unit utilization.

Rather than duplicating Flide's HTTP API, model format catalog, admission scheduler, or exactness verifier, `flide-torchtpu` reuses Flide's entire accelerator-agnostic runtime and provides only the TPU execution layer underneath.

---

## 2. Architecture: How `flide-torchtpu` Works Layer by Layer

```mermaid
flowchart LR
    API["OmniJev/Flide Core<br/>API · Formats · Scheduler · Verifier<br/>(Zero TPU Dependencies)"] --> BB["Qwen3.5 TPU Backbone<br/>Static Flat-Graph Bucket Ladders<br/>Compiled via torch.compile"]
    BB --> ATTN["Pallas Block-Sparse<br/>Fork Attention Kernel<br/>SMEM Tile Elision"]
    BB --> GDN["Two-Pass State-Forking<br/>Gated DeltaNet<br/>Pallas v3 or Standalone JAX"]
    BB --> DIST["Multi-Chip Runtime<br/>Tensor & Data Parallelism<br/>KV-Head Replication · Vocab Sharding"]
```

### Layer 1: Static Flat-Graph Continuous Batching
Incoming multi-question decision requests are packed into a single flat token stream over a compact ladder of static XLA token buckets and compiled ahead of time via TorchTPU. Keeping the bucket ladder coarse avoids long XLA compile times while supporting multi-request continuous batching up to twenty thousand tokens per step.

### Layer 2: Block-Sparse Fork Attention on TPU Mosaic
Full-attention layers execute on a custom Mosaic Pallas kernel tailored to dual-span fork visibility (shared prefix span plus causal self-branch span). A scalar-memory tile planner skips both DMA transfers and matrix-unit compute on empty cross-request and padding tiles while reusing loaded key-value tiles across each GQA query-head group—delivering `4.42x–9.53x` faster attention than a dense scan reference on Cloud TPU v7x.

### Layer 3: Dual-Path Two-Pass Gated DeltaNet
Hybrid linear-attention layers process all shared prefixes in Pass 1, copy each branch's parent convolution and recurrent states into distinct private branch slots so siblings never clobber one another, and execute all branch suffixes in Pass 2. When `vllm-torchtpu` is installed, the plugin automatically dispatches to its fused Pallas GDN v3 kernel; otherwise, it falls back cleanly to a standalone pure-JAX chunked solver with exact triangular solves and constant compile time up to twenty thousand tokens.

### Layer 4: Multi-Chip Tensor Parallelism, Data Parallelism, and Experimental FP8
A distributed launcher coordinates disjoint tensor-parallel groups and independent data-parallel replicas over standard PyTorch distributed primitives. On memory-constrained 16 GB Cloud TPU v5e chips, automatic KV-head replication and headless vocabulary-parallel embeddings enable eight-chip serving of 27-billion-parameter models. An experimental row-wise FP8 path is also included for research and quantization testing.[^fp8]

---

## 3. Measured Performance Across Cloud TPU v5e, v6e, and v7x

All results below were measured end-to-end with [DecisionX](https://github.com/jawadaminGOOG/DecisionX) (`0` failed requests; certified BF16 dedicated models pass Gate 1 `max TVD < 0.02` and match `S1MB` calibration across accelerators).

### Cloud TPU v7x vs. NVIDIA B200 & vLLM (`flide 0.1.22` Reference)[^shim]

| Model (BF16) | Engine & Accelerator | Peak W1 (1k/5Q) | Peak W2 (4k/15Q) | Peak W3 (16k/20Q) | W3 Forking Speedup | S1MB Acc / Brier (`n=100`) |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `jaredpalmer/kev-27b` | **Flide 0.1.22** (NVIDIA B200) | 86.9 d/s/c | 70.2 d/s/c | 24.2 d/s/c | 18.76x | 99.0% / 0.0230 |
| `jaredpalmer/kev-27b` | **flide-torchtpu 0.1.0** (Cloud TPU v7x) | 50.1 d/s/c | 50.6 d/s/c | 20.4 d/s/c (**84%**) | 18.10x | 99.0% / 0.0231 |
| `OmniJev/OneJev1.6-4B` | **Flide 0.1.22** (NVIDIA B200) | 399.7 d/s/c | 314.5 d/s/c | 103.2 d/s/c | 16.45x | 91.0% / 0.1179 |
| `OmniJev/OneJev1.6-4B` | **flide-torchtpu 0.1.0** (Cloud TPU v7x) | 165.2 d/s/c | 173.4 d/s/c | 89.6 d/s/c (**87%**) | 16.27x | 91.0% / 0.1172 |
| `Qwen/Qwen3.5-27B`[^qwen] | **Flide 0.1.22** (NVIDIA B200) | 80.7 d/s/c | 64.8 d/s/c | 23.0 d/s/c | 18.25x | — |
| `Qwen/Qwen3.5-27B`[^qwen] | **flide-torchtpu 0.1.0** (Cloud TPU v7x) | 42.4 d/s/c | 38.7 d/s/c | 20.3 d/s/c | 17.99x | — |
| `Qwen/Qwen3.5-27B`[^qwen] | **vLLM 0.34.0** (NVIDIA B200, APC ON) | 48.5 d/s/c | 20.8 d/s/c | 14.8 d/s/c | 1.13x | — |
| `Qwen/Qwen3.5-27B`[^qwen] | **vllm-torchtpu 0.33.0** (Cloud TPU v7x, APC ON) | 19.7 d/s/c | 9.05 d/s/c | 3.62 d/s/c | 1.90x | — |

### Cloud TPU v6e & v5e Certified BF16 Results (`flide 0.2.3`, 3-Trial Medians)

| Model (BF16) | Engine & Accelerator | Layout | Peak W1 | Peak W2 | Peak W3 | W3 Forking Speedup | S1MB Acc (`n=100`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `OmniJev/OneJev1.6-4B` | **flide-torchtpu 0.2.0** (Cloud TPU v6e) | `TP=1 DP=4` | 67.8 d/s/c | 69.9 d/s/c | 30.9 d/s/c | 16.16x | 91.0% |
| `OmniJev/OneJev1.6-4B` | **flide-torchtpu 0.3.0** (Cloud TPU v5e) | `TP=1 DP=4` | 29.0 d/s/c | 29.7 d/s/c | 11.0 d/s/c | 17.79x | 91.0% |
| `jaredpalmer/kev-27b` | **flide-torchtpu 0.2.0** (Cloud TPU v6e) | `TP=4 DP=1` | 12.8 d/s/c | 13.0 d/s/c | 5.12 d/s/c | 17.80x | 99.0% |
| `jaredpalmer/kev-27b` | **flide-torchtpu 0.3.0** (Cloud TPU v5e) | `TP=8 DP=1` | 3.96 d/s/c | 3.31 d/s/c | 1.52 d/s/c | 18.72x | 99.0% |

[^fp8]: Dynamic per-token FP8 measured `max TVD = 0.0277` on TPU v7x (`0.0321–0.0401` on B200), above DecisionX's `0.02` Gate 1 threshold; treat FP8 as experimental.
[^shim]: Peaks are closed-loop. v0.1 TPU numbers were collected through `flide-tpu serve-dist` (applying `flide==0.1.22` shims including disabling `eager_tokens` and packed warmup) with `FLIDE_TPU_FLAT_LADDER=1024,2048,4096,8192,20480` and `trials=1`. The B200 baseline ran seam-patched `flide 0.1.22` for same-version parity with TPU.
[^qwen]: Experimental cross-engine `/v1/systemone` check (`max TVD 0.023–0.061` across all four stacks; `vllm-torchtpu` ran `TP=2 DP=4` with [vllm-torchtpu#3922](https://github.com/vllm-project/vllm-torchtpu/pull/3922) vs. `flide-torchtpu` `TP=1 DP=8`; B200 `vLLM` swept to `c=16`). On TPU v7x, `flide-torchtpu` runs at `2.15x` (W1), `4.28x` (W2), and `5.60x` (W3) over baseline `vllm-torchtpu`—and `1.86x` (W2) / `1.37x` (W3) over B200 `vLLM 0.34.0`.

---

## 4. Getting Started

Install from PyPI on a Cloud TPU VM (Python 3.11+), pointing PyTorch at its CPU wheel index (mirroring [`vllm-torchtpu`](https://pypi.org/project/vllm-torchtpu/)) so CUDA libraries are never downloaded onto TPU hosts. `flide-torchtpu 0.3.0` resolves `flide>=0.1.22,<0.3` (`0.2.3` latest) natively via Flide's device-agnostic runtime:

```bash
# Using uv (recommended)
UV_TORCH_BACKEND=cpu uv pip install flide-torchtpu

# Or using pip
pip install --extra-index-url https://download.pytorch.org/whl/cpu flide-torchtpu

# Or editable source install
UV_TORCH_BACKEND=cpu uv pip install -e /path/to/flide-torchtpu
```

### Launch Examples

```bash
# Single-replica serving on Cloud TPU v7x / v6e / v5e
flide-tpu serve --model OmniJev/OneJev1.6-4B --device tpu:0 --port 8000

# TP=8 serving of kev-27b on Cloud TPU v5e-8 (16 GB HBM/chip, KV-head replication + vocab sharding)
python3 -m torch.distributed.run --nproc_per_node=8 \
  -m flide_torchtpu.cli serve-dist \
  --model jaredpalmer/kev-27b --format drex --format-arg context=32768 \
  --device tpu --tp 8 --base-port 8008
```

---

## 5. Technical Reference & Design RFCs

### Registered Components & Configuration Knobs
- **Backbone entry point:** `flide_torchtpu.backbones.qwen35.Qwen35Tpu` (`qwen3_5`, `qwen3_5_text` — supporting `OmniJev/OneJev1.6-4B`, `jaredpalmer/kev-27b`, `Drex`, `JevAny`, and Qwen3.5 families).
- **Bucket ladder & capacity env vars:** `FLIDE_TPU_FLAT_LADDER` (default `512..20480`), `FLIDE_TPU_P_MAX`, `FLIDE_TPU_B_MAX`, `FLIDE_TPU_R_MAX`.
- **Attention kernel env vars:** `FLIDE_TPU_ATTN_BQ` (`256`), `FLIDE_TPU_ATTN_BK` (`512`), `FLIDE_TPU_FORK_ATTN` (`pallas` default or `scan` debug reference; Pallas measured `1.00 ms` vs. `9.55 ms` at `T=8192` with `89.1%` block skip, and `11.23 ms` vs. `49.63 ms` at `T=20480` on TPU v7x).
- **GDN dispatch:** `flide_torchtpu.kernels.gdn` auto-dispatches to `vllm_torchtpu.kernels.gdn.v3.wrapper.fused_conv1d_gdn` when installed, or standalone JAX `while_loop` + `solve_triangular`.
- **Experimental FP8:** `flide_torchtpu.kernels.fp8` (`float8_e4m3fn` per-output-row weight + dynamic per-token activation, keeping `in_proj_a`/`in_proj_b` in BF16).

### Design Documents & Upstream Artifacts
- [`docs/RFC-001-flide-torchtpu.md`](docs/RFC-001-flide-torchtpu.md): Architecture RFC detailing multi-request flat batching, two-pass GDN forking, and Pallas block-sparse fork attention.
- [`upstream_pr/ISSUE_RFC.md`](upstream_pr/ISSUE_RFC.md): Upstream issue proposal formatted for `OmniJev/Flide`'s issue-first policy.
- [`upstream_pr/PR_DESCRIPTION.md`](upstream_pr/PR_DESCRIPTION.md): Two single-change PR descriptions matching `OmniJev/Flide/.github/pull_request_template.md`.
- `upstream_pr/01_runtime_cuda_guards.patch` & `upstream_pr/02_flide_tp_entrypoint.patch`: Original split seam patches against `OmniJev/Flide` `v0.2.1` (`86e372f`), superseded natively starting in `flide>=0.2.2` (`0.2.3`).
