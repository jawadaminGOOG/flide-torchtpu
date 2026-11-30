# RFC-001: Out-of-Tree Accelerator Plugin Support and TorchTPU Backend for Flide

- **Author:** Jawad Amin
- **Affiliation / Disclaimer:** Independent open-source community contribution. Not affiliated with, sponsored by, or endorsed by Google or any hardware vendor program.
- **Target Repository:** [OmniJev/Flide](https://github.com/OmniJev/Flide) (Apache-2.0)
- **Companion Plugin Repository:** [jawadaminGOOG/flide-torchtpu](https://github.com/jawadaminGOOG/flide-torchtpu) (Apache-2.0)
- **Benchmarking Suite:** [jawadaminGOOG/DecisionX](https://github.com/jawadaminGOOG/DecisionX) (Apache-2.0)
- **Status:** Draft v0.4 (Published alongside `flide-torchtpu` v0.1 and the companion upstream PR)

---

## 1. Executive Summary

[Flide](https://github.com/OmniJev/Flide) is an emerging open-source serving engine for **System-One decision models**, exposing the `/v1/systemone` API, shared-state forking, multi-request flat batching, and support for multiple decision-model families.

Today, running `flide serve` on non-CUDA accelerators such as Google Cloud TPUs (`torch_tpu`) is prevented by a small set of unconditional CUDA/Triton assumptions in the core runtime, even though Flide already exposes an out-of-tree backbone entry-point hook (`flide.backbones`).

This RFC accompanies two concrete deliverables:
1. **A focused upstream PR to `OmniJev/Flide`** that guards those CUDA/Triton assumptions in the runtime (including device-aware D2H copy synchronization in `Engine._host`) and adds a `flide.tp` entry-point dispatch hook for non-CUDA tensor parallelism — introducing zero new dependencies and preserving existing CUDA behavior unchanged.
2. **An out-of-tree Apache-2.0 plugin ([flide-torchtpu](https://github.com/jawadaminGOOG/flide-torchtpu))** implementing the Qwen3.5 backbone on TorchTPU with multi-request flat batching, two-pass state forking, a custom TPU Mosaic Pallas block-sparse fork-attention kernel, BF16 and row-wise FP8 precision, and distributed tensor/data parallelism (`OmniJev/OneJev1.6-4B`, `jaredpalmer/kev-27b`, and other Qwen3.5 decision models).

---

## 2. How Flide Maps to TPU and XLA

Flide separates HTTP serving, format prompt planning, readout heads, and request scheduling from accelerator-specific backbone execution. That separation maps onto TPU and XLA execution along three structural lines:

- **Fixed-length flat streams:** Flide's online batcher packs concurrent requests into a flat token stream padded to a static length drawn from a length ladder. On CUDA this feeds CUDA Graphs; on TPU the same flat-stream contract feeds static-shape `torch.compile(backend="tpu")` XLA graphs without dynamic-shape recompilation on every request.
- **Shared format and head layers:** Prompt templates, tokenizer caches, `/v1/systemone` request/response schemas, cyclic debiasing, and slot/pointer readout heads execute outside the backbone. Implementing one TorchTPU backbone (`qwen3_5` / `qwen3_5_text`) enables all Flide formats built on that backbone.
- **Explicit fork-span metadata:** Flide represents every token's visible prefix and branch ranges explicitly rather than relying on implicit autoregressive KV-cache assumptions, allowing TPU attention and recurrent-state kernels to enforce branch and cross-request isolation directly.

---

## 3. Architecture: Core Runtime Seam vs. Out-of-Tree Plugin

To keep `OmniJev/Flide` free of TPU, JAX, or Pallas dependencies, all accelerator-specific code lives in the external `flide-torchtpu` package and registers via standard Python entry points:

```mermaid
flowchart TB
    subgraph CORE["OmniJev/Flide Core (CUDA Default, Zero New Dependencies)"]
        API["HTTP API & Model Formats<br/>(/v1/systemone, OneJev, Kev, Drex, etc.)"]
        RT["Device-Agnostic Runtime<br/>(Engine, Online Batcher, Scheduler)"]
        EP["Entry-Point Hooks<br/>(flide.backbones + flide.tp)"]
    end

    subgraph CUDA["Built-In CUDA Backends (Unchanged)"]
        CU["Triton / FLA Kernels,<br/>CUDA Graphs, NCCL TP"]
    end

    subgraph TPU["External Package: flide-torchtpu (Apache-2.0)"]
        TB["Qwen3.5 TorchTPU Backbone<br/>(BF16 + Row-Wise FP8)"]
        TG["Static-Bucket Flat Graphs<br/>(torch.compile, Buckets up to 20k)"]
        TK["TPU Kernels<br/>(Dual-Path GDN + Pallas Block-Sparse Fork Attention)"]
        TD["tpu_dist TP & Multi-Replica DP"]
    end

    API --> RT
    RT --> EP
    EP --> CU
    EP --> TB
    TB --> TG
    TG --> TK
    TB --> TD
```

### Runtime Touchpoints in `OmniJev/Flide` (`main` `v0.2.1`, split into 2 PRs)

`flide/runtime/online.py` already guards `torch.cuda.set_device` on `main`. The remaining touchpoints are split into two single-change patches (`01_runtime_cuda_guards.patch` and `02_flide_tp_entrypoint.patch`):

| Runtime Component | Current Behavior (`main` `86e372f`) | Change in Upstream PR | CUDA Impact |
| :--- | :--- | :--- | :--- |
| **Micro-Batch Packer** (`flide/backbones/pack.py`, `flide/runtime/ranges.py`) | Imports pure-NumPy `runs()` from Triton-importing `flide/kernels/attention.py` | Move `runs()` to Triton-free `flide/runtime/ranges.py` and re-export from `attention.py` (PR 1) | Unchanged |
| **Offline Warmup Sync** (`flide/runtime/engine.py`) | Calls `torch.cuda.synchronize()` unconditionally after warmup | Guard with `torch.cuda.is_available()` (PR 1) | Unchanged |
| **Host Output Transfer** (`flide/runtime/engine.py`) | Calls `y.float().to("cpu", non_blocking=True)` unconditionally | Use `non_blocking=self.backbone.device.type == "cuda"` (PR 1) | Unchanged |
| **Tensor-Parallel Launcher** (`flide/runtime/tp.py`) | Hardcodes NCCL and CUDA device indexing for `--tp > 1` | Dispatch non-CUDA devices to a matching `flide.tp` entry point (PR 2) | Unchanged |

---

## 4. Multi-Request State Forking and Continuous Flat Batching in `flide-torchtpu`

A System-One request consists of one shared context prefix followed by `Q` independent decision questions (branches). To saturate TPU matrix units across both large models (`27B`) and smaller low-latency models (`4B`) under concurrent load, `flide-torchtpu` implements Flide's full multi-request flat-graph contract (`run_flat`).

### Flat Stream Layout

Flide's online batcher groups up to `R` concurrent requests (`1 <= R <= 64`) into a single flat token stream padded to the next static bucket `T` (`T in {512, 1024, 2048, 4096, 8192, 16384, 20480}`):

```mermaid
flowchart LR
    subgraph STREAM["Static Flat Token Stream (Length T)"]
        P0["Req 0 Prefix"] --> P1["Req 1 Prefix"] --> B00["Req 0 Q0..Q4"] --> B10["Req 1 Q0..Q14"] --> PAD["Self-Masked Padding"]
    end

    subgraph GDN["Gated DeltaNet Layers (3 of 4)"]
        G1["Pass 1: Prefixes<br/>Fresh Zero Init -> Slots 1..P"]
        G2["Fork Gather via h0<br/>Copy Parent State -> Dedicated Branch Slots 1..B"]
        G3["Pass 2: Branches (when B > 0)<br/>Independent Forward per Branch"]
        G1 --> G2 --> G3
    end

    subgraph ATTN["Full-Attention Layers (1 of 4)"]
        A1["Per-Token Dual Ranges (lo1, hi1, lo2, hi2)<br/>Pallas 256x512 GQA-Shared Block-Sparse Kernel"]
    end

    STREAM --> GDN
    STREAM --> ATTN
```

### How Exact Isolation Is Maintained

1. **Two-Pass Fork-Safe Gated DeltaNet (Linear Attention):**
   - **Pass 1 (Prefixes):** Executes all active prefixes contiguously from zero initial state and writes each request `j`'s terminal convolution window and recurrent state into prefix slot `j + 1` (reserving slot `0` as a null block).
   - **Fork Gather:** A vectorized gather maps every branch `b` to its parent request `h0[b]` and copies `(conv_state[h0[b] + 1], recurrent_state[h0[b] + 1])` into a **dedicated, non-overlapping branch slot `b + 1`**. This guarantees sibling branches sharing a prefix never mutate one another's initial recurrent state in place.
   - **Pass 2 (Branches):** Executes all active branches in one kernel pass starting from their dedicated forked states, guarded by `n_branches > 0` so single-branch (`Q = 1`) requests skip Pass 2 completely.
2. **Pallas Block-Sparse Range-Masked Fork Attention (Full Attention):**
   - Every token `t` carries four integer indices `(lo1, hi1, lo2, hi2)` defining its visible prefix span `[lo1, hi1)` and branch span `[lo2, hi2)` (supporting causal, block-bidirectional, and prefix-bidirectional plans).
   - Padding tokens at `[real_tokens, T)` attend exclusively to themselves (`[t, t + 1)`), preventing padding contamination.
   - Outside the kernel, `ranges` is reduced into a compact SMEM block plan `[NQ, NK]` (`256×512` tiles, `0 = skip`, `1 = partial`, `2 = full unmasked`) and a carry-forward `k_idx` table (`pltpu.PrefetchScalarGridSpec`), avoiding trace-time static mask recompilation on dynamic multi-request batches.
   - Inside the Mosaic Pallas kernel (`grid = (Hkv, NQ, NK)`), each KV tile is shared across all `Hq / Hkv` GQA query heads in VMEM; empty cross-request/padding tiles (`0`) elide HBM->VMEM DMA and skip MXU/VPU compute; full shared-prefix tiles (`2`) skip elementwise masking; boundary tiles (`1`) apply the exact dual-span mask with float32 online softmax accumulation.
   - Measured on Cloud TPU v7x (`Hq=16, Hkv=4, D=256`, BF16), the Pallas block-sparse kernel matches the `jax.lax.scan` reference to 1 BF16 ULP (`max_abs_diff = 0.003906`) while achieving **`9.53×`** speedup on a 4-request `T = 8192` batch (`1.00 ms` vs `9.55 ms`, `89.1%` block skip) and **`4.42×`** speedup on a 16k+20Q `T = 20480` batch (`11.23 ms` vs `49.63 ms`).
3. **Flexible Readouts:**
   - Final hidden states are gathered at static index buffer `reads` and sliced to the batch's exact read count before handing off to Flide's format heads — supporting single-position slot readouts (`OneJev`) and multi-position pointer readouts (`Kev`, `Drex`) through the same compiled graph.

---

## 5. Key TPU Design Choices, Implementation Status, and Reference Implementations

| Design Choice | Status | Reference Implementation |
| :--- | :--- | :--- |
| **Coarse static flat-graph bucket ladder** (`512` to `20,480` tokens, covering 16k-context + 20-question bundles without eager fallback) | **Implemented in v0.1** | `flide-torchtpu`: `src/flide_torchtpu/backbones/qwen35_graphs.py` |
| **Dual-path two-pass Gated DeltaNet** (auto-dispatches to Pallas GDN v3 when installed; standalone JAX `lax.while_loop` + `solve_triangular` fallback with O(1) compile time) | **Implemented in v0.1** | `flide-torchtpu`: `src/flide_torchtpu/kernels/gdn.py`; upstream Pallas GDN v3 in [vllm-project/vllm-torchtpu](https://github.com/vllm-project/vllm-torchtpu) |
| **Custom Pallas block-sparse VMEM-skip Fork Attention** (`256×512` GQA-shared Mosaic kernel via `PrefetchScalarGridSpec` with runtime-dynamic dual-span SMEM skip, plus `jax.lax.scan` fallback) | **Implemented in v0.1** | `flide-torchtpu`: `src/flide_torchtpu/kernels/fork_attention.py`; Mosaic SMEM prefetch pattern from [jax-ml/jax](https://github.com/jax-ml/jax) (`splash_attention`) |
| **Row-wise FP8 (`float8_e4m3fn`) matmul** (per-output-row weight scales + dynamic per-token activation scaling; GDN gates `in_proj_a`/`in_proj_b` kept in BF16) | **Experimental in v0.1** (`max TVD 0.0277`, above `0.02` Gate 1) | `flide-torchtpu`: `src/flide_torchtpu/kernels/fp8.py`; upstream TPU quantized matmul in [vllm-project/vllm-torchtpu](https://github.com/vllm-project/vllm-torchtpu) |
| **CPU-staged safetensors loader + `tpu_dist` TP (`TP=2/4`) and multi-replica DP (`DP=8`)** | **Implemented in v0.1** | `flide-torchtpu`: `src/flide_torchtpu/loader.py`, `device.py`, `cli.py` |
| **Additional backbones (`gemma4`, `qwen2`, `qwen3`, `qwen3_5_moe`)** | **Roadmap** | CUDA backbone contracts in [OmniJev/Flide](https://github.com/OmniJev/Flide) (`flide/backbones/`) |
| **Session-cache prefix continuation & multimodal vision compilation** | **Roadmap** | Session graph contract in [OmniJev/Flide](https://github.com/OmniJev/Flide) (`flide/runtime/session.py`) |

---

## 6. Verification and Benchmarking

`flide-torchtpu` is validated against three reproducible checks:

1. **Automated Unit and Negative-Control Tests:** CPU tests in `flide-torchtpu/tests/` verify chunked GDN parity against token-by-token float32 recurrence (including correlated-key stress inputs), Pallas block-sparse plan parity and multi-request skip ratios against dense float32 attention, multi-position pointer readouts, FP8 gate preservation, and `TP=2` sharding equivalence — paired with explicit negative controls confirming tests fail under in-place GDN state clobbering, cross-request attention leakage, or padding contamination.
2. **Probability Integrity and Calibration Parity:** End-to-end verification via [DecisionX](https://github.com/jawadaminGOOG/DecisionX) (`decisionx verify`) checks bundled-vs-isolated Total Variation Distance (`max TVD < 0.02`, `mean TVD < 0.005`, zero top-1 flips) and `S1MB (n=100)` calibration accuracy/Brier score against a same-version seam-patched `flide 0.1.22` NVIDIA B200 baseline (for reference, an earlier unpatched `0.1.21` B200 run scored `96.0% / 0.0343` Brier on OneJev and `99.0% / 0.0094` Brier on kev):
   - `jaredpalmer/kev-27b` (BF16): TPU v7x `max TVD = 0.00771` (`0.01244` across all TPs), `S1MB = 99.0%` (`Brier = 0.0231`) vs. NVIDIA B200 `max TVD = 0.01122` (`0.01278` across all TPs), `S1MB = 99.0%` (`Brier = 0.0230`); W3 (16k/20Q) measured state-forking speedup `18.10x`.
   - `OmniJev/OneJev1.6-4B` (BF16): TPU v7x `max TVD = 0.00629` (`0.00792` across all TPs), `S1MB = 91.0%` (`Brier = 0.1172`) vs. NVIDIA B200 `max TVD = 0.00850`, `S1MB = 91.0%` (`Brier = 0.1179`); W3 measured state-forking speedup `16.27x`.
3. **Cross-Accelerator and Cross-Engine Pareto Benchmarks:** Standardized closed-loop and open-loop latency-throughput frontiers across `W1` (1k/5Q), `W2` (4k/15Q), and `W3` (16k/20Q) are published in [DecisionX](https://github.com/jawadaminGOOG/DecisionX) (v0.1 TPU runs executed via `flide-tpu serve-dist` shims). On `W3`, Cloud TPU v7x (`flide-torchtpu`) reaches `84–87%` of NVIDIA B200 (`Flide 0.1.22`) per-chip throughput (`20.4` vs `24.2` d/s/c on `kev-27b`; `89.6` vs `103.2` d/s/c on `OneJev1.6-4B`). On the experimental `Qwen/Qwen3.5-27B` (`/v1/systemone`, BF16, `max TVD 0.023–0.061`) comparison, `flide-torchtpu` (`TP=1 DP=8`) on Cloud TPU v7x runs at `2.15x` on W1 (`42.4` vs `19.7` d/s/c), `4.28x` on W2 (`38.7` vs `9.05` d/s/c), and `5.60x` on W3 (`20.3` vs `3.62` d/s/c) over `vllm-torchtpu 0.33.0` (`TP=2 DP=4`, APC ON, with [vllm-torchtpu#3922](https://github.com/vllm-project/vllm-torchtpu/pull/3922)), and `1.86x` on W2 (`38.7` vs `20.8` d/s/c) / `1.37x` on W3 (`20.3` vs `14.8` d/s/c) over NVIDIA B200 `vLLM 0.34.0` (APC ON, swept to `c=16`). Note: `torch_tpu._internal.pallas.jax_op` is currently an internal TorchTPU API and is tracked as a version-pinning risk until stabilized upstream.

---

## 7. Tentative Roadmap

Items beyond `flide-torchtpu` v0.1 are exploratory candidates rather than committed deliverables:

- **Backbone expansion:** Add TorchTPU implementations for `gemma4`, `qwen2`, `qwen3`, and `qwen3_5_moe` using the same `flide.backbones` plugin contract.
- **Agent sessions and multimodal inputs:** Add prefix session-state save/restore graphs for multi-turn agent evaluation and compiled vision-tower support.
- **Additional quantization formats:** Explore `int8` and blockwise FP8 weight/activation paths as TPU kernel support matures.

---

## 8. Design Decisions Made in v0.1 and Areas for Community Contribution

The following architectural decisions are established in `flide-torchtpu` v0.1, leaving clear extension points for community contributors without requiring rewrites of the v0.1 foundation:

1. **Out-of-tree package boundary (`flide.backbones` + `flide.tp`):** Keeping TPU, JAX, and Pallas dependencies outside `OmniJev/Flide` avoids packaging friction for CUDA users. Contributors building other accelerator plugins (AMD ROCm, Intel XPU, AWS Neuron, Apple MLX) can reuse the same runtime guards and `flide.tp` entry-point pattern.
2. **Flat-graph continuous batching as the unified TPU execution path:** Routing both single requests and batched rounds through `TpuRequestGraphs.run_flat` keeps the compiled shape surface bounded (7 default buckets `512..20480`; the v0.1 reference recipe used 5 buckets `1024..20480` via `FLIDE_TPU_FLAT_LADDER`). Contributors can tune ladders or swap attention backends (`FLIDE_TPU_FORK_ATTN=pallas|scan`) without changing the staging contract.
3. **Dual-path kernel dispatch:** Auto-selecting `vllm-torchtpu` Pallas kernels when present while preserving standalone JAX/Pallas implementations allows `flide-torchtpu` to run in minimal `torch_tpu` environments as well as full TPU serving containers. Community contributions for additional Pallas or quantized kernels slot directly into `flide_torchtpu/kernels/`.
4. **Decoupled CI responsibility:** `OmniJev/Flide` needs lightweight CPU tests covering the non-CUDA guard paths, while TPU hardware verification and [DecisionX](https://github.com/jawadaminGOOG/DecisionX) regression benchmarks remain owned by `flide-torchtpu`.
