# RFC-001: Out-of-Tree Accelerator Plugin Support & TorchTPU Backend for Flide

- **Target Repository:** `OmniJev/Flide` (Apache-2.0)
- **Companion Plugin Repository:** `flide-torchtpu` (Apache-2.0)
- **Status:** Draft v0.2 (Accompanied by a minimal upstream patch and `DecisionX` benchmark validation)
- **Author:** Community proposal (open-source, vendor-neutral)

---

## 1. Executive Summary

`Flide` has become the reference open-source serving engine for **System-One decision models** — exposing the `/v1/systemone` API, exact shared-state forking, multi-request flat batching, and 28+ decision model families through a clean, composable architecture.

Today, however, serving on non-CUDA accelerators such as **Google Cloud TPUs (`torch_tpu`)** is blocked by only four small CUDA-specific assumptions in the core runtime, even though Flide **already ships an out-of-tree backbone entry-point system** and over 85% of the codebase is completely device-agnostic.

This RFC proposes:
1. **A tiny (~40-line) device-agnostic hygiene PR to `OmniJev/Flide`** that guards four CUDA/Triton assumptions in the runtime and allows out-of-tree accelerator plugins to register seamlessly — with **zero new dependencies**, **zero overhead**, and **zero behavioral change** on NVIDIA CUDA.
2. **A companion out-of-tree Apache-2.0 plugin (`flide-torchtpu`)** that uses Flide's existing backbone entry-point contract to bring **exact multi-request state forking, continuous flat batching, BF16 & FP8 precision, and tensor/data parallelism** to Cloud TPU for the Qwen3.5 backbone family (`OmniJev/OneJev1.6-4B`, `jaredpalmer/kev-27b`, `Drex`, `JevAny`, and future Qwen3.5 decision models).

---

## 2. Why Flide Maps Naturally to TPU and XLA

At first glance, porting a CUDA-first inference server to TPU often requires rewriting the scheduler and batcher. Flide is an exception because its core serving design already aligns with how XLA and TPU matrix units execute best:

- **Static-shape flat streams:** Flide's online batcher packs concurrent requests into fixed-length flat streams drawn from a length ladder, eliminating dynamic control flow per step. On CUDA this feeds CUDA Graphs; on TPU the exact same flat-stream contract feeds static-shape `torch.compile` XLA graphs with zero recompilation churn.
- **Clean separation of formats, heads, and backbones:** Prompt rendering, tokenizer caching, `/v1/systemone` validation, cyclic debiasing, slot/pointer readouts, and HTTP admission control live entirely outside the accelerator layer. One TPU backbone implementation immediately unlocks every System-One format built on that architecture.
- **Exact fork isolation as a first-class invariant:** Flide already represents each token's visible prefix and branch spans explicitly, making it straightforward to implement exact fork attention and two-pass recurrent state forking on TPU without cross-branch or cross-request leakage.

---

## 3. Architecture: Keep Core Thin, Keep Accelerator Logic Out-of-Tree

Rather than adding TPU or JAX dependencies to `OmniJev/Flide`, this proposal follows the proven out-of-tree plugin pattern used across the PyTorch and vLLM ecosystems:

```mermaid
flowchart TB
    subgraph CORE["OmniJev/Flide Core (CUDA Default, Zero New Dependencies)"]
        API["HTTP API & Formats<br/>(/v1/systemone, 28+ Model Families)"]
        RT["Device-Agnostic Runtime<br/>(Engine, Online Batcher, Scheduler)"]
        EP["Existing Plugin Entry Points<br/>(flide.backbones + Backend Dispatch)"]
    end

    subgraph CUDA["Built-In CUDA Backends (Unchanged)"]
        CU["Triton / FLA Kernels,<br/>CUDA Graphs, NCCL TP"]
    end

    subgraph TPU["External Package: flide-torchtpu (Apache-2.0)"]
        TB["Qwen3.5 TorchTPU Backbone<br/>(BF16 + Row-Wise FP8)"]
        TG["Static-Bucket Flat Graphs<br/>(torch.compile, 7 Buckets up to 20k)"]
        TK["TPU Kernels<br/>(Dual-Path GDN + O(T) Fork Attention)"]
        TD["Distributed TP & Multi-Replica DP"]
    end

    API --> RT
    RT --> EP
    EP --> CU
    EP --> TB
    TB --> TG
    TG --> TK
    TB --> TD
```

### The Only Four Core Touchpoints Needed in `OmniJev/Flide`

Inspecting Flide's current release shows that nearly every GPU memory query, CUDA event, and synchronization call in the engine is already guarded when running on non-CUDA devices. Only four small spots assume CUDA unconditionally:

| Runtime Area | Current Assumption | Proposed Hygiene Fix | Impact on CUDA |
| :--- | :--- | :--- | :--- |
| **Online Batcher Thread** | Calls CUDA device binding unconditionally at worker thread startup | Bind device only when the active device is CUDA (or delegate to a device hook) | Identical behavior |
| **Micro-Batch Packer** | Imports a tiny pure-arithmetic run-count helper from a Triton kernel module | Move the run-count helper out of the Triton module so packing never requires Triton | Identical behavior |
| **Offline Warmup Sync** | Calls CUDA synchronize unconditionally after warmup micro-batches | Guard with device-availability check (matching the end-of-forward sync 20 lines later) | Identical behavior |
| **Tensor-Parallel Launcher** | Hardcodes NCCL and CUDA device indexing when launching worker ranks | Allow non-CUDA devices to dispatch to a registered distributed launcher hook | Identical behavior |

All four changes together are roughly 40 lines of Python with zero runtime overhead on the hot path.

---

## 4. Key TPU Design Choices in `flide-torchtpu`

Four engineering constraints distinguish high-throughput TPU serving from CUDA serving and shape the companion plugin:

1. **Coarse Static Bucket Ladder Covering 16k+ Contexts:**
   - CUDA Graph capture takes tens of milliseconds per shape, allowing fine-grained ladders of 30+ stream lengths. XLA compilation takes seconds per unique shape, so the TPU flat-graph ladder uses seven coarse buckets spanning 512 through 20,480 tokens.
   - Extending the top bucket to 20,480 tokens allows full 16k-context, 15-question audit bundles (~18.3k total tokens) to run entirely inside the compiled flat path rather than falling back to eager execution.
2. **Fork-Safe Two-Pass Gated DeltaNet with O(1) Compile Time:**
   - Unrolled per-chunk Python loops stall XLA compilation at long contexts, and naive matrix-doubling solvers lose numerical stability on correlated keys.
   - `flide-torchtpu` executes linear-attention layers in two fork-safe passes: Pass 1 processes all prefixes in the flat batch and saves each request's terminal convolution and recurrent states; a vectorized gather copies each prefix's state into dedicated per-branch slots so sibling branches never clobber one another; Pass 2 evaluates all branches in parallel.
   - When Pallas TPU Gated DeltaNet kernels are present in the environment, the plugin dispatches to them automatically; otherwise it falls back seamlessly to a standalone scanned triangular-solve implementation with constant compile time and zero extra dependencies.
3. **O(T)-Memory Tiled Fork Attention:**
   - Materializing a dense quadratic attention mask at 20k tokens consumes hundreds of megabytes per batch. Instead, the TPU fork-attention kernel streams keys in fixed blocks and computes each query's visible prefix and branch spans on the fly with online float32 softmax accumulation, preserving exact bit-level isolation across concurrent requests and sibling branches.
4. **Row-Wise FP8 Compatibility:**
   - The plugin mirrors Flide's exact FP8 quantization contract — per-output-row 8-bit floating-point decoder weights paired with dynamic per-token activation scaling, while keeping the sensitive Gated DeltaNet gate projections in 16-bit precision — enabling direct apples-to-apples quality and throughput comparisons across GPU and TPU.

---

## 5. Verification & Proof Standards

Before requesting merge of the minimal upstream hygiene PR, `flide-torchtpu` is validated against three objective gates:

1. **Automated Unit & Negative-Control Suite (CPU):** Verifies exact Gated DeltaNet parity against token-by-token float32 recurrence (including correlated-key stress inputs), multi-request cross-isolation in tiled fork attention, multi-position pointer readouts, FP8 gate preservation, and tensor-parallel sharding equivalence — paired with explicit negative controls that fail if state clobbering, cross-request leakage, or padding contamination occur.
2. **Live Probability & Calibration Parity (Cloud TPU):** Verified end-to-end on both `OmniJev/OneJev1.6-4B` and `jaredpalmer/kev-27b` against bundled-vs-isolated exactness gates (`max TVD < 0.02`, `mean TVD < 0.005`, zero top-1 flips) and standardized `S1MB` calibration accuracy/Brier score relative to an NVIDIA B200 Flide control.
3. **Vendor-Neutral Systems Benchmarks (`DecisionX`):** Measured Pareto latency-throughput frontiers across short inline triage (1k/5Q), mid-context policy audits (4k/15Q), and long-context document audits (16k/15Q) in both offline throughput and open-loop online arrival modes.

---

## 6. Phased Delivery Plan

- **Phase 1 (Upstream Hygiene PR — ~40 LOC):** Land the four device-agnostic guards in `OmniJev/Flide` with unit tests confirming zero CUDA regression.
- **Phase 2 (Companion Plugin v0.1 — `flide-torchtpu`):** Publish the standalone Apache-2.0 plugin supporting Qwen3.5 backbones, multi-request flat batching, BF16 + FP8, and TP/DP scaling, backed by live `DecisionX` Pareto charts.
- **Phase 3 (Follow-Up v0.2+):** Extend `flide-torchtpu` to Gemma 4, Qwen2/Qwen3, and MoE backbones, persistent prefix session caching for multi-turn agent workloads, and multimodal vision tower compilation.

---

## 7. Open Questions for `OmniJev/Flide` Maintainers

1. **Entry-Point Naming for Distributed TP:** Would maintainers prefer a dedicated `flide.backends` entry-point group (covering device binding, synchronization, and TP launch together) or keeping the existing `flide.backbones` entry point plus a lightweight `flide.tp` hook?
2. **Default `--device` Resolution:** Should `flide serve` keep `--device cuda:0` as the explicit default, or support `--device auto` when an out-of-tree accelerator plugin is installed and no CUDA GPU is present?
3. **CI Scope:** Is a CPU unit test covering non-CUDA dispatch paths (with live TPU validation maintained in `flide-torchtpu`'s CI) the right boundary for `OmniJev/Flide` GitHub Actions?
