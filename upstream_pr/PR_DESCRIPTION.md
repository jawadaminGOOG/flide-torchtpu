## What and why

Guards five unconditional CUDA/Triton assumptions in `flide/runtime/` and adds a `[project.entry-points."flide.tp"]` dispatch hook so out-of-tree non-CUDA accelerator plugins (starting with the independent Apache-2.0 TorchTPU plugin [jawadaminGOOG/flide-torchtpu](https://github.com/jawadaminGOOG/flide-torchtpu)) can serve through `flide serve` with zero new dependencies in Flide core and unchanged CUDA behavior.

Design RFC: [RFC-001: Out-of-Tree Accelerator Plugin Support and TorchTPU Backend for Flide](https://github.com/jawadaminGOOG/flide-torchtpu/blob/main/docs/RFC-001-flide-torchtpu.md).

## Issue

<!-- Replace with the GitHub issue URL opened from ISSUE_RFC.md prior to submitting this PR -->
Closes #<issue-number>

## How it was tested

**GPU regression verification (NVIDIA B200, 1x/2x/4x NVLink, `flide==0.1.22` + this patch + `flide-torchtpu` installed to verify coexistence):**

```bash
# Coexistence check: built-in CUDA backbone stays active on B200
python3 -c 'from flide import backbones; cls = backbones.get("qwen3_5"); assert cls.__module__.startswith("flide.backbones.")'

# Serving + DecisionX Gate 1 exactness + Gate 2 S1MB (n=100) + W1/W2/W3 sweeps
flide serve --model OmniJev/OneJev1.6-4B --tp 1 --dtype bfloat16 --port 8000
flide serve --model jaredpalmer/kev-27b --format drex --format-arg context=32768 --tp 1 --dtype bfloat16 --port 8000
flide serve --model jaredpalmer/kev-27b --format drex --format-arg context=32768 --tp 2 --dtype bfloat16 --port 8000
flide serve --model jaredpalmer/kev-27b --format drex --format-arg context=32768 --tp 4 --dtype bfloat16 --port 8000
```

Measured on NVIDIA B200 (patched `flide==0.1.22` vs. unpatched `flide==0.1.21` baseline — identical answers and speed within noise):
- `OmniJev/OneJev1.6-4B` (BF16, `TP=1`): `max_tvd=0.00850` (`mean=0.00124`, PASS), `S1MB (n=100)` `91.0%` acc / `0.1179` Brier, `W1=399.7` / `W2=314.5` / `W3=103.2` dec/s/GPU.
- `jaredpalmer/kev-27b` (BF16, `TP=1`): `max_tvd=0.01122` (`mean=0.00145`, PASS), `S1MB (n=100)` `99.0%` acc / `0.0230` Brier, `W1=86.9` / `W2=70.2` (`p50=232.4ms` vs `233.2ms` unpatched, `+0.3%`) / `W3=24.2` (`p50=854.3ms` vs `861.5ms` unpatched, `+0.8%`) dec/s/GPU.
- `jaredpalmer/kev-27b` (BF16, `TP=2` & `TP=4` NVLink): exercises patched `flide/runtime/tp.py` on CUDA — `TP=2` `max_tvd=0.00895` (`brier=0.00014`, PASS), `TP=4` `max_tvd=0.01278` (`brier=0.00015`, PASS).

**Non-CUDA verification (Cloud TPU v7x via `flide-torchtpu`):**
- `OmniJev/OneJev1.6-4B` (BF16, `TP=1 DP=8`): `max_tvd=0.00629` (PASS), `S1MB (n=100)` `91.0%` acc / `0.1172` Brier.
- `jaredpalmer/kev-27b` (BF16, `TP=1 DP=8` / `TP=2` / `TP=4`): `max_tvd=0.00771` / `0.00957` / `0.01244` (all PASS), `S1MB (n=100)` `99.0%` acc / `0.0231` Brier.

## Engine files touched

- `flide/runtime/online.py`: `Batcher._loop` runs in the core worker thread before any backbone call and calls `torch.cuda.set_device` unconditionally, which raises on non-CUDA devices; cannot be intercepted cleanly from a backbone plugin.
- `flide/runtime/pack.py`: `pack()` imports `runs` from `flide.kernels.attention` (which imports `triton` at module top level) during host-side micro-batching; a backbone plugin cannot override this import without monkey-patching `sys.modules`.
- `flide/runtime/engine.py`: `Engine.run_plans` calls `torch.cuda.synchronize()` unconditionally after warmup, and `Engine._host` passes `non_blocking=True` unconditionally even though `forward_launch` sets `done = None` on non-CUDA devices (causing host readout before async D2H DMA completion); both live in `Engine` outside `Backbone`.
- `flide/runtime/tp.py`: `launch()` hardcodes CUDA device indexing and NCCL workers when `--tp > 1`; dispatching non-CUDA devices to `[project.entry-points."flide.tp"]` mirrors the existing `flide.backbones` entry-point seam without adding non-CUDA dependencies to core.

## Checklist

- [x] One change in this pull request
- [x] The tests that cover the change pass on the GPU named above
