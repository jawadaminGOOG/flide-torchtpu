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

**CPU tests (rebased on `main` `86e372f`):**

```bash
pytest -q tests/test_non_cuda_runtime_guards.py
python tests/run.py
```

- `tests/test_non_cuda_runtime_guards.py`: `2 passed` (verifies `runs()` in both `batch_invariant=False` and `True` modes without Triton, and `Engine._host` blocking vs. non-blocking transfer on non-CUDA vs. CUDA devices).
- Full `python tests/run.py` CPU run (`main` `86e372f` base vs. patched): **0 regressions** (patched `33 pass` vs. base `29 pass`; 4 tests newly pass on CPU without Triton — the 2 new tests plus `test_set_attention` and `test_template_shared_blocks` because `runs()` no longer imports Triton).

**Prior GPU check (`flide==0.1.22` + earlier seam patch on NVIDIA B200; full GPU run on `main` pending before opening PR):**[^1]

- Verified CUDA `qwen3_5` coexistence with `flide-torchtpu` installed on B200, serving `OmniJev/OneJev1.6-4B` (`S1MB n=100`: `91.0%` / `0.1179` Brier, `max_tvd=0.00850`) and `jaredpalmer/kev-27b` (`S1MB n=100`: `99.0%` / `0.0230` Brier, `max_tvd=0.01122`).[^2]

## Engine files touched

- `flide/runtime/ranges.py` (new), `flide/kernels/attention.py`, `flide/backbones/pack.py`: `pack()` runs on the host and only needs the pure-NumPy `runs()` helper; moving it out of the Triton-importing kernel module cannot be done cleanly from an external plugin.
- `flide/runtime/engine.py`: OOM `empty_cache()`, warmup `torch.cuda.synchronize()`, and `Engine._host` `non_blocking=True` execute in `Engine` outside `Backbone`.

## Checklist

- [x] One change in this pull request
- [ ] The tests that cover the change pass on the GPU named above *(pending full `python tests/run.py` + bit-identity/speed GPU check on `main` before opening PR)*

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
- Earlier NVIDIA B200 `TP=2` and `TP=4` NVLink check on `flide==0.1.22` (`jaredpalmer/kev-27b`, BF16: `max_tvd=0.00895` at `TP=2`, `0.01278` at `TP=4`); re-run on `main` pending before opening PR.[^1]

## Engine files touched

- `flide/runtime/tp.py`: `launch()` hardcodes CUDA device indexing and NCCL workers; external accelerator plugins cannot supply a `--tp > 1` launcher without this dispatch hook.

## Checklist

- [x] One change in this pull request
- [ ] The tests that cover the change pass on the GPU named above *(pending GPU run on `main` before opening PR)*

[^1]: Before opening each PR upstream, run `python tests/run.py` and same-base unpatched vs. patched GPU bit-identity and speed (±2%) checks on NVIDIA B200 and tick the GPU checklist box.
[^2]: Current TPU v0.1 benchmark numbers in `DecisionX` were measured through `flide-tpu serve-dist` (which also disables `eager_tokens` and packed warmup on TPU until a follow-up backbone hook is discussed).
