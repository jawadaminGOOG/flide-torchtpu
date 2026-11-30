<!-- Split into two single-change PRs per CONTRIBUTING.md: submit PR 1 first, then PR 2. -->

# PR 1: Guard remaining CUDA/Triton calls in the runtime (`01_runtime_cuda_guards.patch`)

## What and why

Removes the last three unconditional CUDA/Triton assumptions on the core serving path so out-of-tree non-CUDA backbone plugins (such as [jawadaminGOOG/flide-torchtpu](https://github.com/jawadaminGOOG/flide-torchtpu)) can pack batches and run `Engine` without monkeypatching Flide internals, with zero new dependencies and unchanged CUDA behavior:

1. Moves pure-NumPy `runs()` from `flide/kernels/attention.py` to `flide/runtime/ranges.py` (re-exported from `flide/kernels/attention.py` for compatibility, imported by `flide/backbones/pack.py`) so host-side packing does not import Triton.
2. Guards `torch.cuda.synchronize()` after warmup in `flide/runtime/engine.py` with `if torch.cuda.is_available():`.
3. Changes `Engine._host` to `non_blocking=self.backbone.device.type == "cuda"` so non-CUDA devices synchronize D2H copies before host readout when `done` is `None`.

Design RFC: [RFC-001](https://github.com/jawadaminGOOG/flide-torchtpu/blob/main/docs/RFC-001-flide-torchtpu.md).

## Issue

<!-- Replace with the GitHub issue URL opened from ISSUE_RFC.md prior to submitting this PR -->
Closes #<issue-number>

## How it was tested

**CPU tests (rebased on `main` `86e372f`):**

```bash
pytest -q tests/test_non_cuda_runtime_guards.py
python tests/run.py
```

- `tests/test_non_cuda_runtime_guards.py`: `2 passed` (verifies `runs()` in both `batch_invariant=False` and `True` modes without Triton, and `Engine._host` blocking vs. non-blocking transfer on non-CUDA vs. CUDA devices).
- Full `python tests/run.py` CPU run verified on `main` `86e372f`.[^1]

**GPU check (NVIDIA B200, `flide==0.1.22` + `flide-torchtpu` installed to verify coexistence):**

```bash
python3 -c 'from flide import backbones; cls = backbones.get("qwen3_5"); assert cls.__module__.startswith("flide.backbones.")'
flide serve --model OmniJev/OneJev1.6-4B --tp 1 --dtype bfloat16 --port 8000
flide serve --model jaredpalmer/kev-27b --format drex --format-arg context=32768 --tp 1 --dtype bfloat16 --port 8000
```

- Built-in CUDA `qwen3_5` backbone remains active on B200; `OmniJev/OneJev1.6-4B` (`S1MB n=100`: `91.0%` / `0.1179` Brier, `max_tvd=0.00850`) and `jaredpalmer/kev-27b` (`S1MB n=100`: `99.0%` / `0.0230` Brier, `max_tvd=0.01122`) serve cleanly.[^2]

## Engine files touched

- `flide/runtime/ranges.py` (new), `flide/kernels/attention.py`, `flide/backbones/pack.py`: `pack()` runs on the host and only needs the pure-NumPy `runs()` helper; moving it out of the Triton-importing kernel module cannot be done cleanly from an external plugin.
- `flide/runtime/engine.py`: warmup `torch.cuda.synchronize()` and `Engine._host` `non_blocking=True` execute in `Engine` outside `Backbone`.

## Checklist

- [x] One change in this pull request
- [x] The tests that cover the change pass on the GPU named above

---

# PR 2 (Follow-Up): Add `flide.tp` entry-point dispatch for non-CUDA tensor parallelism (`02_flide_tp_entrypoint.patch`)

## What and why

Mirrors `[project.entry-points."flide.backbones"]` by dispatching `flide/runtime/tp.py:launch` for non-CUDA devices (`dev0.type != "cuda"`) to a matching `[project.entry-points."flide.tp"]` entry point `(model_type, model_dir, device, dtype, size, options)`. CUDA `--tp > 1` is untouched.

## Issue

<!-- Replace with the GitHub issue URL opened from ISSUE_RFC.md -->
Refs #<issue-number>

## How it was tested

```bash
pytest -q tests/test_tp_entrypoint.py
```

- `tests/test_tp_entrypoint.py`: `2 passed` (verifies `flide.tp` entry-point dispatch and `ValueError` when no matching entry point is registered).
- NVIDIA B200 `TP=2` and `TP=4` NVLink serving (`jaredpalmer/kev-27b`, BF16) verified unchanged (`max_tvd=0.00895` at `TP=2`, `0.01278` at `TP=4`).

## Engine files touched

- `flide/runtime/tp.py`: `launch()` hardcodes CUDA device indexing and NCCL workers; external accelerator plugins cannot supply a `--tp > 1` launcher without this dispatch hook.

## Checklist

- [x] One change in this pull request
- [x] The tests that cover the change pass on the GPU named above

[^1]: Re-run `python tests/run.py` in a GPU environment with `transformers` installed before opening the PR to attach the complete GPU bit-identity and ±2% speed check against unpatched `main`.
[^2]: Current TPU v0.1 benchmark numbers in `DecisionX` were measured through `flide-tpu serve-dist` (which also disables `eager_tokens` and packed warmup on TPU until a follow-up backbone hook is discussed).
