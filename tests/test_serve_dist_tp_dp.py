"""Unit and negative-control tests for TPxDP serving, subgroup all-reduce, weight release, and Flide 0.2 compat."""
from __future__ import annotations

import copy
import inspect
import os
import socket
import sys
import threading
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import flide_torchtpu.backbones as bb_pkg
from flide_torchtpu import cli
from flide_torchtpu.backbones.qwen35 import Qwen35Tpu, TpuRowParallel, _merge_linears
from flide_torchtpu.backbones.qwen35_graphs import TpuRequestGraphs
from flide_torchtpu.cli import (
    _TcpLink,
    _init_tp_subgroups,
    _serve_dist,
    compute_tp_dp_layout,
    install_flide_tpu_shims,
)
from flide_torchtpu.device import _free_port, dist_all_reduce, import_flide_pack, launch_tpu_tp
from flide_torchtpu.kernels.fp8 import quantize_rows
from tests.test_flat_graphs import _MiniQwen35CausalLM


def test_compute_tp_dp_layout_valid_topologies_and_ports():
    """Verify (world, tp) -> (dp, disjoint tp_groups, rank coords, http/coord ports)."""
    # (world=8, tp=4) -> dp=2
    l84 = compute_tp_dp_layout(8, 4)
    assert l84.dp_size == 2
    assert l84.tp_groups == ((0, 1, 2, 3), (4, 5, 6, 7))
    assert l84.dp_idx == 0 and l84.local_tp_rank == 0
    assert l84.http_port == 8008 and l84.coord_port == 9008

    l84_r5 = compute_tp_dp_layout(8, 4, global_rank=5, base_port=8100)
    assert l84_r5.dp_idx == 1 and l84_r5.local_tp_rank == 1
    assert l84_r5.replica_ranks == (4, 5, 6, 7)
    assert l84_r5.http_port == 8101 and l84_r5.coord_port == 9101

    # (world=4, tp=2) -> dp=2
    l42 = compute_tp_dp_layout(4, 2)
    assert l42.dp_size == 2
    assert l42.tp_groups == ((0, 1), (2, 3))
    l42_r2 = compute_tp_dp_layout(4, 2, global_rank=2, base_port=8008)
    assert (l42_r2.dp_idx, l42_r2.local_tp_rank) == (1, 0)
    assert (l42_r2.http_port, l42_r2.coord_port) == (8009, 9009)

    # (world=4, tp=1) -> dp=4, no coord_port needed
    l41 = compute_tp_dp_layout(4, 1)
    assert l41.dp_size == 4
    assert l41.tp_groups == ((0,), (1,), (2,), (3,))
    for r in range(4):
        lr = compute_tp_dp_layout(4, 1, global_rank=r, base_port=8008)
        assert (lr.dp_idx, lr.local_tp_rank) == (r, 0)
        assert lr.http_port == 8008 + r
        assert lr.coord_port is None

    # (world=8, tp=8) -> dp=1
    l88 = compute_tp_dp_layout(8, 8, global_rank=7, base_port=8008)
    assert l88.dp_size == 1
    assert l88.tp_groups == ((0, 1, 2, 3, 4, 5, 6, 7),)
    assert (l88.dp_idx, l88.local_tp_rank) == (0, 7)
    assert (l88.http_port, l88.coord_port) == (8008, 9008)


def test_compute_tp_dp_layout_rejects_invalid_configs():
    """Indivisible world_size/tp_size, out-of-range inputs, and bad/overlapping ports raise ValueError."""
    with pytest.raises(ValueError, match="divisible"):
        compute_tp_dp_layout(6, 4)
    with pytest.raises(ValueError, match="divisible"):
        compute_tp_dp_layout(4, 8)
    with pytest.raises(ValueError):
        compute_tp_dp_layout(4, 0)
    with pytest.raises(ValueError):
        compute_tp_dp_layout(0, 1)
    with pytest.raises(ValueError, match="out of range"):
        compute_tp_dp_layout(4, 2, global_rank=4)
    # Port range bounds & non-overlap
    with pytest.raises(ValueError, match="HTTP port range"):
        compute_tp_dp_layout(4, 2, base_port=0)
    with pytest.raises(ValueError, match="HTTP port range"):
        compute_tp_dp_layout(4, 2, base_port=65535)
    with pytest.raises(ValueError, match="Coordinator port range"):
        compute_tp_dp_layout(4, 2, base_port=65000)
    with pytest.raises(ValueError, match="Coordinator port range"):
        compute_tp_dp_layout(4, 2, base_port=8008, coord_port_base=65535)
    with pytest.raises(ValueError, match="overlaps"):
        compute_tp_dp_layout(8, 2, base_port=8008, coord_port_base=8010)
    # Valid explicit coord_port_base succeeds
    custom = compute_tp_dp_layout(4, 2, global_rank=3, base_port=8008, coord_port_base=19000)
    assert (custom.http_port, custom.coord_port) == (8009, 19001)


def test_init_tp_subgroups_creates_disjoint_groups_in_identical_order(monkeypatch):
    """Every rank must call dist.new_group in identical replica order and select its own group."""
    calls: list[list[int]] = []
    created = {}

    def _fake_new_group(ranks=None, **kwargs):
        del kwargs
        ranks_list = list(ranks)
        calls.append(ranks_list)
        handle = f"pg:{ranks_list}"
        created[tuple(ranks_list)] = handle
        return handle

    monkeypatch.setattr(dist, "new_group", _fake_new_group)

    # Replica 0 rank 2
    g0 = _init_tp_subgroups(compute_tp_dp_layout(8, 4, global_rank=2))
    assert calls == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert g0 == "pg:[0, 1, 2, 3]"

    # Replica 1 rank 5 sees identical creation order but selects replica 1's subgroup
    calls.clear()
    g1 = _init_tp_subgroups(compute_tp_dp_layout(8, 4, global_rank=5))
    assert calls == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert g1 == "pg:[4, 5, 6, 7]"
    assert g0 != g1

    # Single-DP (tp==world) and pure-DP (tp==1) skip subgroup creation and return None
    calls.clear()
    assert _init_tp_subgroups(compute_tp_dp_layout(8, 8, global_rank=0)) is None
    assert _init_tp_subgroups(compute_tp_dp_layout(4, 1, global_rank=2)) is None
    assert calls == []


def test_row_parallel_forwards_tp_group_and_never_uses_global_world(monkeypatch):
    """Negative control: TpuRowParallel on replica 0 must pass group=group_0, never None/WORLD."""
    group_0 = object()
    group_1 = object()
    seen_groups: list[object] = []

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 4 if group in (group_0, group_1) else 8)

    def _fake_all_reduce(x, op=None, group=None):
        del op
        seen_groups.append(group)
        x.mul_(2.0)

    monkeypatch.setattr(dist, "all_reduce", _fake_all_reduce)

    w = torch.ones(4, 8)
    x = torch.ones(2, 8)
    proj0 = TpuRowParallel(w, tp_group=group_0)
    out = proj0(x)

    assert out.shape == (2, 4)
    assert seen_groups == [group_0]
    assert None not in seen_groups
    assert group_1 not in seen_groups

    # Verify full Qwen35Tpu threads tp_group into every row-parallel projection (down, out, o)
    seen_groups.clear()
    torch.manual_seed(7)
    lm = _MiniQwen35CausalLM().eval()
    bb = Qwen35Tpu(lm, device=torch.device("cpu"), dtype=torch.float32, compile_graphs=True, tp=(0, 2), tp_group=group_0)
    graphs = TpuRequestGraphs(bb, flat_ladder=(64,))
    assert graphs.capture(("flat", 64))
    assert len(seen_groups) == 4 and all(g is group_0 for g in seen_groups)
    seen_groups.clear()
    h = graphs.run_flat([([1, 2, 3, 4], [[5, 6]])], media=None)
    assert h is not None
    # 2 layers x (1 mixer row-parallel + 1 MLP down row-parallel) = 4 all_reduces, all on group_0
    assert len(seen_groups) == 4
    assert all(g is group_0 for g in seen_groups)
    assert None not in seen_groups

    # Direct dist_all_reduce with group=None uses global WORLD
    seen_groups.clear()
    dist_all_reduce(torch.ones(2, 2))
    assert seen_groups == [None]


def test_prepare_weights_releases_merged_linears_to_meta_with_exact_parity():
    """After _merge_linears, source Linear.weight tensors become zero-byte meta tensors while outputs match unmerged."""
    torch.manual_seed(19)
    lm_ref = _MiniQwen35CausalLM().eval()
    lm_tpu = copy.deepcopy(lm_ref)

    # Snapshot original shapes and reference merged tensors before _prepare_weights mutates lm_tpu
    layer0_gdn = lm_ref.model.layers[0]
    layer1_attn = lm_ref.model.layers[1]
    ref_gate_up_0 = torch.cat([layer0_gdn.mlp.gate_proj.weight.data, layer0_gdn.mlp.up_proj.weight.data], dim=0)
    ref_in_0 = torch.cat([
        layer0_gdn.linear_attn.in_proj_qkv.weight.data,
        layer0_gdn.linear_attn.in_proj_z.weight.data,
        layer0_gdn.linear_attn.in_proj_b.weight.data,
        layer0_gdn.linear_attn.in_proj_a.weight.data,
    ], dim=0)
    ref_qkv_1 = torch.cat([
        layer1_attn.self_attn.q_proj.weight.data,
        layer1_attn.self_attn.k_proj.weight.data,
        layer1_attn.self_attn.v_proj.weight.data,
    ], dim=0)
    orig_shapes = {
        "gate0": layer0_gdn.mlp.gate_proj.weight.shape,
        "up0": layer0_gdn.mlp.up_proj.weight.shape,
        "qkv0": layer0_gdn.linear_attn.in_proj_qkv.weight.shape,
        "z0": layer0_gdn.linear_attn.in_proj_z.weight.shape,
        "b0": layer0_gdn.linear_attn.in_proj_b.weight.shape,
        "a0": layer0_gdn.linear_attn.in_proj_a.weight.shape,
        "q1": layer1_attn.self_attn.q_proj.weight.shape,
        "k1": layer1_attn.self_attn.k_proj.weight.shape,
        "v1": layer1_attn.self_attn.v_proj.weight.shape,
    }

    def _live_param_bytes(mod: torch.nn.Module) -> int:
        return sum(p.numel() * p.element_size() for p in mod.parameters() if not p.is_meta)

    expected_freed_bytes = sum(
        m.weight.numel() * m.weight.element_size()
        for m in (
            lm_tpu.model.layers[0].mlp.gate_proj,
            lm_tpu.model.layers[0].mlp.up_proj,
            lm_tpu.model.layers[0].linear_attn.in_proj_qkv,
            lm_tpu.model.layers[0].linear_attn.in_proj_z,
            lm_tpu.model.layers[0].linear_attn.in_proj_b,
            lm_tpu.model.layers[0].linear_attn.in_proj_a,
            lm_tpu.model.layers[1].mlp.gate_proj,
            lm_tpu.model.layers[1].mlp.up_proj,
            lm_tpu.model.layers[1].self_attn.q_proj,
            lm_tpu.model.layers[1].self_attn.k_proj,
            lm_tpu.model.layers[1].self_attn.v_proj,
        )
    )
    bytes_before = _live_param_bytes(lm_tpu)

    bb = Qwen35Tpu(lm_tpu, device=torch.device("cpu"), dtype=torch.float32, compile_graphs=True)
    bytes_after = _live_param_bytes(lm_tpu)
    assert bytes_before - bytes_after == expected_freed_bytes

    # Every merged source Linear.weight must now reside on 'meta' device (0 bytes) with shape preserved
    merged_sources = [
        (bb.layers[0].mlp.gate_proj, orig_shapes["gate0"]),
        (bb.layers[0].mlp.up_proj, orig_shapes["up0"]),
        (bb.layers[0].linear_attn.in_proj_qkv, orig_shapes["qkv0"]),
        (bb.layers[0].linear_attn.in_proj_z, orig_shapes["z0"]),
        (bb.layers[0].linear_attn.in_proj_b, orig_shapes["b0"]),
        (bb.layers[0].linear_attn.in_proj_a, orig_shapes["a0"]),
        (bb.layers[1].mlp.gate_proj, orig_shapes["gate0"]),
        (bb.layers[1].mlp.up_proj, orig_shapes["up0"]),
        (bb.layers[1].self_attn.q_proj, orig_shapes["q1"]),
        (bb.layers[1].self_attn.k_proj, orig_shapes["k1"]),
        (bb.layers[1].self_attn.v_proj, orig_shapes["v1"]),
    ]
    for mod, expected_shape in merged_sources:
        assert mod.weight.device.type == "meta"
        assert mod.weight.is_meta
        assert mod.weight.shape == expected_shape

    # Unmerged shared projections stay materialized on CPU
    assert not bb.layers[0].mlp.down_proj.weight.is_meta
    assert not bb.layers[0].linear_attn.out_proj.weight.is_meta
    assert not bb.layers[1].self_attn.o_proj.weight.is_meta

    # Merged tensors in self._w match the concatenated source weights bit-for-bit
    assert torch.equal(bb._w[0]["gate_up"], ref_gate_up_0)
    assert torch.equal(bb._w[0]["in"], ref_in_0)
    assert torch.equal(bb._w[1]["qkv"], ref_qkv_1)

    # Forward pass through merged weights matches explicit unmerged linear matmuls numerically
    x = torch.randn(6, 64)
    y_merged_mlp = x @ bb._w[0]["gate_up"].T
    y_unmerged_mlp = torch.cat([layer0_gdn.mlp.gate_proj(x), layer0_gdn.mlp.up_proj(x)], dim=-1)
    assert (y_merged_mlp - y_unmerged_mlp).abs().max().item() < 1e-5

    y_merged_qkv = x @ bb._w[1]["qkv"].T
    y_unmerged_qkv = torch.cat([
        layer1_attn.self_attn.q_proj(x),
        layer1_attn.self_attn.k_proj(x),
        layer1_attn.self_attn.v_proj(x),
    ], dim=-1)
    assert (y_merged_qkv - y_unmerged_qkv).abs().max().item() < 1e-5

    # Full flat graph run succeeds cleanly after source release
    graphs = TpuRequestGraphs(bb, flat_ladder=(64,))
    out = graphs.run_flat([([1, 2, 3, 4], [[5, 6], [7, 8]])], media=None)
    assert out is not None and out.shape == (2, 64) and torch.isfinite(out).all()


def _build_fake_flide(monkeypatch, *, has_native_env_sync: bool):
    """Install isolated fake `flide` modules into sys.modules for shim-gating tests."""
    registered = []
    flide_pkg = types.ModuleType("flide")
    backbones_mod = types.ModuleType("flide.backbones")
    backbones_mod.register = registered.append

    runtime_pkg = types.ModuleType("flide.runtime")
    online_mod = types.ModuleType("flide.runtime.online")
    tp_mod = types.ModuleType("flide.runtime.tp")

    def orig_launch(model_type, model_dir, device, dtype, size, options):
        return ("orig_launch", model_type, device, size)

    tp_mod.launch = orig_launch

    engine_mod = types.ModuleType("flide.runtime.engine")

    def orig_eager(model_type, backbone):
        return 128

    class FakeEngine:
        def __init__(self, device):
            self.backbone = types.SimpleNamespace(device=device)
            self.warmed = False

        def warmup(self):
            self.warmed = True
            return "cuda_warmup"

        def _host(self, y, head):
            del head
            return ("orig_host", y)

    engine_mod.eager_tokens = orig_eager
    engine_mod.Engine = FakeEngine

    flide_pkg.backbones = backbones_mod
    flide_pkg.runtime = runtime_pkg
    runtime_pkg.online = online_mod
    runtime_pkg.tp = tp_mod
    runtime_pkg.engine = engine_mod

    monkeypatch.setitem(sys.modules, "flide", flide_pkg)
    monkeypatch.setitem(sys.modules, "flide.backbones", backbones_mod)
    monkeypatch.setitem(sys.modules, "flide.runtime", runtime_pkg)
    monkeypatch.setitem(sys.modules, "flide.runtime.online", online_mod)
    monkeypatch.setitem(sys.modules, "flide.runtime.tp", tp_mod)
    monkeypatch.setitem(sys.modules, "flide.runtime.engine", engine_mod)

    if has_native_env_sync:
        env_mod = types.ModuleType("flide.runtime.env")
        env_mod.synchronize = lambda device=None: None
        runtime_pkg.env = env_mod
        monkeypatch.setitem(sys.modules, "flide.runtime.env", env_mod)
    else:
        monkeypatch.delitem(sys.modules, "flide.runtime.env", raising=False)

    # Ensure triton is absent and flide.kernels.attention is not pre-populated
    monkeypatch.setitem(sys.modules, "triton", None)
    monkeypatch.delitem(sys.modules, "flide.kernels.attention", raising=False)

    # Isolate torch.cuda.set_device and torch.cuda.synchronize
    orig_set_device = lambda device: ("orig_set_device", device)
    orig_sync = lambda device=None: ("orig_sync", device)
    monkeypatch.setattr(torch.cuda, "set_device", orig_set_device)
    monkeypatch.setattr(torch.cuda, "synchronize", orig_sync)
    monkeypatch.setattr(cli, "_SHIMS_INSTALLED", False)

    return types.SimpleNamespace(
        registered=registered,
        tp_mod=tp_mod,
        engine_mod=engine_mod,
        orig_launch=orig_launch,
        orig_eager=orig_eager,
        orig_warmup=FakeEngine.warmup,
        orig_host=FakeEngine._host,
        orig_set_device=orig_set_device,
        orig_sync=orig_sync,
        FakeEngine=FakeEngine,
    )


def test_shims_skip_legacy_cuda_patches_on_flide_023_while_keeping_tpu_overrides(monkeypatch):
    """When flide.runtime.env.synchronize exists, skip all 5 legacy patches but keep backbone/eager/warmup."""
    fx = _build_fake_flide(monkeypatch, has_native_env_sync=True)
    install_flide_tpu_shims()

    # 5 legacy 0.1.22 patches MUST be skipped
    assert "flide.kernels.attention" not in sys.modules
    assert torch.cuda.set_device is fx.orig_set_device
    assert fx.tp_mod.launch is fx.orig_launch
    assert fx.FakeEngine._host is fx.orig_host
    assert torch.cuda.synchronize is fx.orig_sync

    # Always-on TPU overrides MUST remain active
    assert fx.registered == [Qwen35Tpu]
    assert fx.engine_mod.eager_tokens is not fx.orig_eager
    assert fx.engine_mod.eager_tokens("qwen3_5", types.SimpleNamespace(device="tpu:0")) is None
    assert fx.engine_mod.eager_tokens("qwen3_5", types.SimpleNamespace(device="cuda:0")) == 128

    assert fx.FakeEngine.warmup is not fx.orig_warmup
    tpu_eng = fx.FakeEngine("tpu:0")
    assert tpu_eng.warmup() is None and not tpu_eng.warmed
    cuda_eng = fx.FakeEngine("cuda:0")
    assert cuda_eng.warmup() == "cuda_warmup" and cuda_eng.warmed


def test_shims_apply_legacy_cuda_patches_when_env_synchronize_absent(monkeypatch):
    """Positive control: legacy Flide (no flide.runtime.env.synchronize) receives all 5 CUDA/Triton guards."""
    fx = _build_fake_flide(monkeypatch, has_native_env_sync=False)
    install_flide_tpu_shims()

    assert "flide.kernels.attention" in sys.modules
    assert torch.cuda.set_device is not fx.orig_set_device
    assert fx.tp_mod.launch is not fx.orig_launch
    assert fx.FakeEngine._host is not fx.orig_host
    assert torch.cuda.synchronize is not fx.orig_sync
    assert fx.registered == [Qwen35Tpu]
    assert fx.engine_mod.eager_tokens is not fx.orig_eager
    assert fx.FakeEngine.warmup is not fx.orig_warmup


def test_import_flide_pack_dual_compat(monkeypatch):
    """import_flide_pack prefers flide.backbones.pack and falls back to flide.runtime.pack."""
    flide_pkg = types.ModuleType("flide")
    bb_pkg = types.ModuleType("flide.backbones")
    rt_pkg = types.ModuleType("flide.runtime")
    bb_pack = types.ModuleType("flide.backbones.pack")
    rt_pack = types.ModuleType("flide.runtime.pack")
    fn_new = object()
    fn_old = object()
    bb_pack.pack = fn_new
    rt_pack.pack = fn_old

    monkeypatch.setitem(sys.modules, "flide", flide_pkg)
    monkeypatch.setitem(sys.modules, "flide.backbones", bb_pkg)
    monkeypatch.setitem(sys.modules, "flide.runtime", rt_pkg)
    monkeypatch.setitem(sys.modules, "flide.backbones.pack", bb_pack)
    monkeypatch.setitem(sys.modules, "flide.runtime.pack", rt_pack)
    assert import_flide_pack() is fn_new

    monkeypatch.setitem(sys.modules, "flide.backbones.pack", None)
    assert import_flide_pack() is fn_old


def test_run_flat_media_signature_compat():
    """TpuRequestGraphs.run_flat accepts media=None / all-None lists and returns None for real media."""
    sig = inspect.signature(TpuRequestGraphs.run_flat)
    assert "media" in sig.parameters
    assert sig.parameters["media"].default is None

    torch.manual_seed(23)
    bb = Qwen35Tpu(_MiniQwen35CausalLM().eval(), device=torch.device("cpu"), dtype=torch.float32, compile_graphs=True)
    graphs = TpuRequestGraphs(bb, flat_ladder=(64,))
    req = ([1, 2, 3, 4, 5], [[6, 7], [8, 9]])

    out_default = graphs.run_flat([req])
    out_pos_none = graphs.run_flat([req], None)
    out_kw_none = graphs.run_flat([req], media=None)
    out_all_none = graphs.run_flat([req], media=[None])
    out_empty_list = graphs.run_flat([req], media=[])
    assert out_default is not None
    assert torch.equal(out_default, out_pos_none)
    assert torch.equal(out_default, out_kw_none)
    assert torch.equal(out_default, out_all_none)
    assert torch.equal(out_default, out_empty_list)

    # Non-None media must return None fallback sentinel instead of silently dropping media
    assert graphs.run_flat([req], media=[object()]) is None
    assert graphs.run_flat([req], media=[None, object()]) is None
    assert graphs.run_flat([req], media={"image": "pixels"}) is None


def test_launch_tpu_tp_rejects_external_tp_group():
    """launch_tpu_tp creates a standalone WORLD and must reject non-None tp_group (kwarg or options)."""
    pg = object()
    with pytest.raises(ValueError, match="tp_group"):
        launch_tpu_tp("qwen3_5", "/nonexistent", "tpu:0", "bfloat16", 2, {}, tp_group=pg)
    with pytest.raises(ValueError, match="tp_group"):
        launch_tpu_tp("qwen3_5", "/nonexistent", "tpu:0", "bfloat16", 2, {"tp_group": pg})
    with pytest.raises(ValueError, match="tp_group"):
        launch_tpu_tp("qwen3_5", "/nonexistent", "tpu:0", "bfloat16", 2, {"tp_group": pg}, tp_group=pg)


def test_fp8_and_fp8_store_weight_release_meta_fail_fast_and_tp_validation():
    """Verify FP8 weight release, fp8_store release, meta-weight ValueError, and tp_rank/tp_size checks."""
    # 1. quantize="fp8" releases BOTH merged and unmerged (down/out/o) source weights to meta
    torch.manual_seed(29)
    lm_fp8 = _MiniQwen35CausalLM().eval()
    bb_fp8 = Qwen35Tpu(lm_fp8, device=torch.device("cpu"), dtype=torch.float32, compile_graphs=True, quantize="fp8")
    assert bb_fp8.fp8 is True
    for layer in bb_fp8.layers:
        assert layer.mlp.gate_proj.weight.is_meta
        assert layer.mlp.up_proj.weight.is_meta
        assert layer.mlp.down_proj.weight.is_meta
    assert bb_fp8.layers[0].linear_attn.out_proj.weight.is_meta
    assert bb_fp8.layers[1].self_attn.o_proj.weight.is_meta

    # 2. Fail-fast ValueError if _merge_linears / Qwen35Tpu sees already-released meta weights (fp8_store=None)
    with pytest.raises(ValueError, match="meta"):
        _merge_linears([bb_fp8.layers[0].mlp.gate_proj, bb_fp8.layers[0].mlp.up_proj])
    with pytest.raises(ValueError, match="meta"):
        Qwen35Tpu(lm_fp8, device=torch.device("cpu"), dtype=torch.float32, compile_graphs=False)

    # 3. fp8_store path releases both stored fp8 linears and BF16 tail_mods (in_proj_b, in_proj_a)
    torch.manual_seed(31)
    lm_store = _MiniQwen35CausalLM().eval()
    names = {id(m): n for n, m in lm_store.named_modules()}
    store = {}
    for layer in lm_store.model.layers:
        targets = [layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj]
        if hasattr(layer, "linear_attn"):
            targets += [layer.linear_attn.in_proj_qkv, layer.linear_attn.in_proj_z, layer.linear_attn.out_proj]
        else:
            targets += [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.o_proj]
        for mod in targets:
            store[names[id(mod)] + ".weight"] = quantize_rows(mod.weight.data)
    bb_store = Qwen35Tpu(
        lm_store,
        device=torch.device("cpu"),
        dtype=torch.float32,
        compile_graphs=True,
        fp8_store=(store, names),
    )
    assert bb_store.fp8 is True
    assert not store
    assert bb_store.layers[0].linear_attn.in_proj_b.weight.is_meta
    assert bb_store.layers[0].linear_attn.in_proj_a.weight.is_meta
    assert bb_store.layers[0].mlp.gate_proj.weight.is_meta
    assert bb_store.layers[1].self_attn.o_proj.weight.is_meta
    out = TpuRequestGraphs(bb_store, flat_ladder=(64,)).run_flat([([1, 2, 3, 4], [[5, 6]])])
    assert out is not None and torch.isfinite(out).all()

    # 4. tp_rank / tp_size bounds validation
    lm_v = _MiniQwen35CausalLM().eval()
    with pytest.raises(ValueError, match="tp_rank is required"):
        Qwen35Tpu(copy.deepcopy(lm_v), device=torch.device("cpu"), dtype=torch.float32, tp_size=2)
    with pytest.raises(ValueError, match="0 <= tp_rank < tp_size"):
        Qwen35Tpu(copy.deepcopy(lm_v), device=torch.device("cpu"), dtype=torch.float32, tp_rank=2, tp_size=2)
    with pytest.raises(ValueError, match="0 <= tp_rank < tp_size"):
        Qwen35Tpu(copy.deepcopy(lm_v), device=torch.device("cpu"), dtype=torch.float32, tp=(-1, 2))
    with pytest.raises(ValueError, match="without tp_size"):
        Qwen35Tpu(copy.deepcopy(lm_v), device=torch.device("cpu"), dtype=torch.float32, tp_rank=0)
    bb_tp1 = Qwen35Tpu(copy.deepcopy(lm_v), device=torch.device("cpu"), dtype=torch.float32, tp_size=1)
    assert bb_tp1.tp is None
    bb_tp2 = Qwen35Tpu(copy.deepcopy(lm_v), device=torch.device("cpu"), dtype=torch.float32, tp_rank=1, tp_size=2)
    assert bb_tp2.tp == (1, 2)


def _gloo_tp_dp_worker(rank: int, world_size: int, tp_size: int, master_port: int, coord_base: int, q) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{master_port}",
        rank=rank,
        world_size=world_size,
    )
    link = None
    try:
        layout = compute_tp_dp_layout(
            world_size, tp_size, global_rank=rank, base_port=8008, coord_port_base=coord_base
        )
        tp_group = _init_tp_subgroups(layout)
        assert tp_group is not None
        assert layout.coord_port is not None

        # Subgroup all-reduce isolation: replica 0 ([0,1]) sums 1+2=3; replica 1 ([2,3]) sums 10+20=30
        val = float((1 + layout.local_rank) * (10 ** layout.dp_idx))
        t = torch.tensor([val], dtype=torch.float32)
        dist_all_reduce(t, group=tp_group)

        # Real _TcpLink ready handshake + broadcast round-trip + EOFError clean exit
        link = _TcpLink(layout.local_rank, tp_size, layout.coord_port, connect_timeout=10.0)
        if layout.local_rank == 0:
            link.wait_ready(timeout=10.0)
            link.send("bb", "ping", (layout.dp_idx,), {"from_rank": rank})
            # Close raw sockets without sending None sentinel to exercise worker EOFError path
            for c in link.conns:
                c.close()
            link.conns.clear()
            got_msg = None
            eof_clean = True
        else:
            link.send_ready()
            got_msg = link.recv()
            try:
                link.recv()
                eof_clean = False
            except EOFError:
                eof_clean = True
        q.put((rank, layout.dp_idx, layout.local_rank, float(t.item()), got_msg, eof_clean))
    finally:
        if link is not None:
            link.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def _free_port_pair(avoid: int) -> int:
    for _ in range(32):
        base = _free_port()
        if base >= 65535 or abs(base - avoid) < 2:
            continue
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", base + 1))
                return base
            except OSError:
                continue
    raise RuntimeError("could not allocate adjacent free loopback ports")


def test_real_gloo_tp2_dp2_subgroup_isolation_and_tcplink_lifecycle():
    """Real 4-rank CPU gloo test proving TP=2xDP=2 subgroup isolation, _TcpLink handshake, and EOF exit."""
    if not dist.is_gloo_available():
        pytest.skip("torch.distributed gloo backend unavailable")
    master_port = _free_port()
    coord_base = _free_port_pair(avoid=master_port)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_gloo_tp_dp_worker, args=(r, 4, 2, master_port, coord_base, q))
        for r in range(4)
    ]
    for p in procs:
        p.start()
    try:
        for p in procs:
            p.join(timeout=30)
            assert p.exitcode == 0, f"gloo worker exited with {p.exitcode}"
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)

    results = {}
    for _ in range(4):
        rank, dp_idx, local_rank, reduced, got_msg, eof_clean = q.get(timeout=5)
        results[rank] = (dp_idx, local_rank, reduced, got_msg, eof_clean)

    # Replica 0 ([0, 1]) MUST sum only 1 + 2 = 3.0; Replica 1 ([2, 3]) MUST sum only 10 + 20 = 30.0
    assert results[0][2] == pytest.approx(3.0)
    assert results[1][2] == pytest.approx(3.0)
    assert results[2][2] == pytest.approx(30.0)
    assert results[3][2] == pytest.approx(30.0)
    # _TcpLink messages stayed isolated per replica and EOFError was caught cleanly
    assert results[1][3] == ("bb", "ping", (0,), {"from_rank": 0})
    assert results[3][3] == ("bb", "ping", (1,), {"from_rank": 2})
    assert all(r[4] is True for r in results.values())


def test_tcplink_error_handshake_and_accept_timeout():
    """Verify _TcpLink propagates worker ('error', tb) immediately and times out if worker never connects."""
    port = _free_port()
    with pytest.raises(TimeoutError):
        _TcpLink(0, 2, port, connect_timeout=0.15)

    port2 = _free_port()
    worker_err: list[BaseException] = []

    def _failing_worker():
        try:
            w = _TcpLink(1, 2, port2, connect_timeout=5.0)
            try:
                w.send_error("ValueError: simulated OOM during load")
            finally:
                w.close()
        except BaseException as exc:
            worker_err.append(exc)

    t = threading.Thread(target=_failing_worker, daemon=True)
    t.start()
    coord = _TcpLink(0, 2, port2, connect_timeout=5.0)
    try:
        with pytest.raises(RuntimeError, match="simulated OOM during load"):
            coord.wait_ready(timeout=5.0)
    finally:
        coord.close()
        t.join(timeout=5.0)
    assert not worker_err


def test_serve_dist_rejects_tp_exceeding_local_world_size(monkeypatch):
    """_serve_dist fails fast when --tp > LOCAL_WORLD_SIZE (multi-host loopback trap)."""
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setitem(sys.modules, "uvicorn", types.ModuleType("uvicorn"))
    # Provide minimal stub flide imports so _serve_dist reaches its LOCAL_WORLD_SIZE guard
    flide_pkg = types.ModuleType("flide")
    flide_pkg.backbones = types.ModuleType("flide.backbones")
    flide_pkg.formats = types.ModuleType("flide.formats")
    api_pkg = types.ModuleType("flide.api")
    serve_mod = types.ModuleType("flide.api.serve")
    serve_mod._family_options = serve_mod.default_name = serve_mod.freeze_heap = lambda *a, **k: None
    server_mod = types.ModuleType("flide.api.server")
    server_mod.create_app = lambda *a, **k: None
    rt_pkg = types.ModuleType("flide.runtime")
    eng_mod = types.ModuleType("flide.runtime.engine")
    eng_mod.Engine = eng_mod.model_config = eng_mod.resolve_model = lambda *a, **k: None
    off_mod = types.ModuleType("flide.runtime.offline")
    off_mod.parse_kv = lambda *a, **k: {}
    on_mod = types.ModuleType("flide.runtime.online")
    on_mod.Batcher = lambda *a, **k: None
    pack_mod = types.ModuleType("flide.backbones.pack")
    pack_mod.pack = lambda *a, **k: None
    for name, mod in {
        "flide": flide_pkg,
        "flide.backbones": flide_pkg.backbones,
        "flide.backbones.pack": pack_mod,
        "flide.formats": flide_pkg.formats,
        "flide.api": api_pkg,
        "flide.api.serve": serve_mod,
        "flide.api.server": server_mod,
        "flide.runtime": rt_pkg,
        "flide.runtime.engine": eng_mod,
        "flide.runtime.offline": off_mod,
        "flide.runtime.online": on_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    with pytest.raises(SystemExit, match="LOCAL_WORLD_SIZE"):
        _serve_dist(["--model", "dummy", "--tp", "4", "--device", "cpu"])


def test_ensure_tpu_imported_runs_on_native_env_shims_and_entrypoint(monkeypatch):
    """ensure_tpu_imported() runs inside install_flide_tpu_shims() (even on flide>=0.2) and ActiveQwen35Tpu."""
    calls: list[str] = []
    monkeypatch.setenv("FLIDE_BACKEND", "tpu")
    monkeypatch.setattr(cli, "ensure_tpu_imported", lambda: calls.append("cli") or True)
    monkeypatch.setattr(bb_pkg, "ensure_tpu_imported", lambda: calls.append("ep") or True)

    _build_fake_flide(monkeypatch, has_native_env_sync=True)
    install_flide_tpu_shims()
    assert calls == ["cli"]

    assert getattr(bb_pkg, "ActiveQwen35Tpu") is Qwen35Tpu
    assert calls == ["cli", "ep"]

    # When FLIDE_BACKEND=cuda, shims must NOT force torch_tpu import
    calls.clear()
    monkeypatch.setenv("FLIDE_BACKEND", "cuda")
    monkeypatch.setattr(cli, "_SHIMS_INSTALLED", False)
    install_flide_tpu_shims()
    assert calls == []


def test_real_flide_shims_and_pack_integration(monkeypatch):
    """Real `flide` package integration test (runs in CI on both latest 0.2.x and legacy 0.1.22)."""
    flide = pytest.importorskip("flide")
    _ = flide
    monkeypatch.setenv("FLIDE_BACKEND", "tpu")
    monkeypatch.setattr(cli, "_SHIMS_INSTALLED", False)
    install_flide_tpu_shims()

    from flide import backbones
    from flide.runtime import engine as flide_engine
    from flide.runtime import tp as flide_tp

    assert backbones.get("qwen3_5") is Qwen35Tpu
    assert backbones.get("qwen3_5_text") is Qwen35Tpu
    assert flide_engine.eager_tokens("qwen3_5", types.SimpleNamespace(device="tpu:0")) is None
    assert callable(import_flide_pack())
    tp_guarded = getattr(flide_tp.launch, "_flide_tpu_guarded", False)
    assert tp_guarded is (not cli._flide_has_native_env())
