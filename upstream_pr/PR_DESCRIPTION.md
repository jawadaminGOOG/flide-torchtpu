<!-- Split into two single-change PRs per CONTRIBUTING.md: submit PR 1 first, then PR 2. -->

# PR 1: Guard non-CUDA `pack()` and `Engine` runtime paths (`01_runtime_cuda_guards.patch`)

## What and why

One cohesive change enabling `pack()` and `Engine` to run on non-CUDA backbone plugins (such as [jawadaminGOOG/flide-torchtpu](https://github.com/jawadaminGOOG/flide-torchtpu)) without hitting CUDA/Triton calls, introducing zero new dependencies and keeping all CUDA paths unchanged:

1. Moves pure-NumPy `runs()` from `flide/kernels/attention.py` to `flide/runtime/ranges.py` (re-exported from `flide/kernels/attention.py` for compatibility, imported by `flide/backbones/pack.py`) so host-side packing does not import Triton.
2. Guards `torch.cuda.empty_cache()` (OOM retry) and `torch.cuda.synchronize()` (warmup) in `flide/runtime/engine.py` with `if torch.cuda.is_available():`.
3. Changes `Engine._host` to `non_blocking=self.backbone.device.type == "cuda"` so non-CUDA devices synchronize D2H copies before host readout when `done` is `None`.

Design RFC: [RFC-001](https://github.com/jawadaminGOOG/flide-torchtpu/blob/main/docs/RFC-001-flide-torchtpu.md).

## Issue

<!-- Replace with the GitHub issue URL opened from ISSUE_RFC.md prior to submitting this PR -->
Closes #<issue-number>

## How it was tested

**GPU verification (`2× NVIDIA B200`, `torch 2.14.1+cu130`, `CUDA 13.0`, rebased on `main` `86e372f`):**

```bash
python3 -m pytest -q tests/test_non_cuda_runtime_guards.py
python3 tests/run.py
```

- `tests/test_non_cuda_runtime_guards.py`: **`2 passed`** (verifies `runs()` in both `batch_invariant=False` and `True` modes without Triton, and `Engine._host` blocking vs. non-blocking transfer on non-CUDA vs. CUDA devices).
- Full `python3 tests/run.py` on `2× NVIDIA B200` (with both patches applied): **`52 passed, 2 skipped, 2 failed`** (`0` regressions — `test_attention.py` fails identically on unpatched `86e372f` on B200 SM100, and `test_online_admission.py` failed collection due to missing `httpx` in the `omnijev/flide:latest` container).
- Same-base unpatched vs. patched `OmniJev/OneJev1.6-4B` (BF16, `TP=1`, 50 timed `Engine.decide` calls after 10 warmups on NVIDIA B200): **`bit_identical=True`**, median `54.25 ms` vs. `55.14 ms` unpatched (**`-1.63%`**).
- CPU-only `python3 tests/run.py` (`main` `86e372f` base vs. patched): **0 regressions** (`33 pass` vs. `29 pass`; `test_set_attention` and `test_template_shared_blocks` newly pass on CPU without Triton).[^1]

## Engine files touched

- `flide/runtime/ranges.py` (new), `flide/kernels/attention.py`, `flide/backbones/pack.py`: `pack()` runs on the host and only needs the pure-NumPy `runs()` helper; moving it out of the Triton-importing kernel module cannot be done cleanly from an external plugin.
- `flide/runtime/engine.py`: OOM `empty_cache()`, warmup `torch.cuda.synchronize()`, and `Engine._host` `non_blocking=True` execute in `Engine` outside `Backbone`.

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

**GPU verification (`2× NVIDIA B200`, `torch 2.14.1+cu130`, `CUDA 13.0`, rebased on `main` `86e372f`):**

```bash
python3 -m pytest -q tests/test_tp_entrypoint.py
python3 tests/run.py
```

- `tests/test_tp_entrypoint.py`: **`2 passed`** (verifies `flide.tp` entry-point dispatch and `ValueError` when no matching entry point is registered); `tests/test_tp_read.py` passed on B200 (`52 passed` in `tests/run.py`, `0` regressions).
- Same-base unpatched vs. patched `OmniJev/OneJev1.6-4B` (BF16 on `2× NVIDIA B200`):
  - `TP=1`: **`bit_identical=True`**, median `55.64 ms` vs. `55.14 ms` unpatched (**`+0.90%`**).
  - `TP=2` NVLink: **`bit_identical=True`** (exercising the unchanged CUDA `tp.py:launch` path; `tp.py:launch` runs once at startup and adds zero code to the CUDA forward pass; single-run `c=1` median `75.99 ms` vs. `69.61 ms`).

## Engine files touched

- `flide/runtime/tp.py`: `launch()` hardcodes CUDA device indexing and NCCL workers; external accelerator plugins cannot supply a `--tp > 1` launcher without this dispatch hook.

## Checklist

- [x] One change in this pull request
- [x] The tests that cover the change pass on the GPU named above

[^1]: Current TPU v0.1 benchmark numbers in `DecisionX` were measured through `flide-tpu serve-dist` (which also disables `eager_tokens` and packed warmup on TPU until a follow-up backbone hook is discussed).
