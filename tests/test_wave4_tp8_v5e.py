"""Unit and negative-control tests for Wave 4 TPU v5e & TP=8 support in flide-torchtpu v0.3.0."""
from __future__ import annotations

import copy
import importlib
import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn

from flide_torchtpu.backbones.qwen35 import Qwen35Tpu, TpuVocabParallelEmbedding, _Headless
from flide_torchtpu.backbones.qwen35_graphs import TpuRequestGraphs
from flide_torchtpu.loader import qwen35_tp_cuts, slice_tensor, split_dim, split_kv_heads

fa = importlib.import_module("flide_torchtpu.kernels.fork_attention")


class _DummyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
        self.variance_epsilon = eps


class _DummyRotary(nn.Module):
    def __init__(self, head_dim: int):
        super().__init__()
        self.head_dim = head_dim

    def forward(self, x: torch.Tensor, pos: torch.Tensor):
        T = pos.shape[-1]
        angles = pos[0, 0].float().unsqueeze(-1) * torch.linspace(0.01, 0.1, self.head_dim // 2, device=x.device)
        cos = torch.cat([angles.cos(), angles.cos()], dim=-1).unsqueeze(0).to(x.dtype)
        sin = torch.cat([angles.sin(), angles.sin()], dim=-1).unsqueeze(0).to(x.dtype)
        return cos, sin


class _MiniFullAttn(nn.Module):
    def __init__(self, hidden: int, nh: int, nkv: int, hd: int):
        super().__init__()
        self.head_dim = hd
        self.scaling = hd ** -0.5
        self.q_proj = nn.Linear(hidden, nh * 2 * hd, bias=False)
        self.k_proj = nn.Linear(hidden, nkv * hd, bias=False)
        self.v_proj = nn.Linear(hidden, nkv * hd, bias=False)
        self.o_proj = nn.Linear(nh * hd, hidden, bias=False)
        self.q_norm = _DummyRMSNorm(hd)
        self.k_norm = _DummyRMSNorm(hd)


class _MiniLinearAttn(nn.Module):
    def __init__(self, hidden: int, n_kq: int, n_v: int, d_k: int, d_v: int, k_size: int = 4):
        super().__init__()
        self.num_k_heads = n_kq
        self.num_v_heads = n_v
        self.head_k_dim = d_k
        self.head_v_dim = d_v
        self.key_dim = n_kq * d_k
        self.value_dim = n_v * d_v
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.in_proj_qkv = nn.Linear(hidden, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(hidden, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(hidden, n_v, bias=False)
        self.in_proj_a = nn.Linear(hidden, n_v, bias=False)
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, k_size, groups=self.conv_dim, bias=False)
        self.A_log = nn.Parameter(torch.randn(n_v) * 0.2 - 1.0)
        self.dt_bias = nn.Parameter(torch.randn(n_v) * 0.1)
        self.norm = _DummyRMSNorm(d_v)
        self.out_proj = nn.Linear(self.value_dim, hidden, bias=False)


class _MiniMLP(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)


class _MiniLayer(nn.Module):
    def __init__(self, layer_type: str, hidden: int, inter: int):
        super().__init__()
        self.input_layernorm = _DummyRMSNorm(hidden)
        self.post_attention_layernorm = _DummyRMSNorm(hidden)
        self.mlp = _MiniMLP(hidden, inter)
        if layer_type == "linear_attention":
            self.linear_attn = _MiniLinearAttn(hidden, n_kq=8, n_v=16, d_k=8, d_v=8)
        else:
            self.self_attn = _MiniFullAttn(hidden, nh=24, nkv=4, hd=8)


class _MiniBackbone(nn.Module):
    def __init__(self, vocab: int = 256, hidden: int = 64, inter: int = 128):
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            tie_word_embeddings=True,
        )
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.rotary_emb = _DummyRotary(head_dim=8)
        self.layers = nn.ModuleList([
            _MiniLayer("linear_attention", hidden, inter),
            _MiniLayer("full_attention", hidden, inter),
        ])
        self.norm = _DummyRMSNorm(hidden)


def _clone_sharded_for_rank(full_lm: _MiniBackbone, rank: int, tp_size: int, *, wrong_kv_rank: int | None = None) -> _MiniBackbone:
    """Create a TP-sharded copy of `full_lm` matching `load_qwen35_weights(..., shard_embed=True)`."""
    import copy

    m = copy.deepcopy(full_lm)
    cuts = qwen35_tp_cuts(list(m.layers), list(m.config.layer_types), rank, tp_size)
    if wrong_kv_rank is not None:
        # Negative control: corrupt rank's KV-head slice to wrong rank.
        bad_cuts = qwen35_tp_cuts(list(m.layers), list(m.config.layer_types), wrong_kv_rank, tp_size)
        cuts[1]["self_attn.k_proj.weight"] = bad_cuts[1]["self_attn.k_proj.weight"]
        cuts[1]["self_attn.v_proj.weight"] = bad_cuts[1]["self_attn.v_proj.weight"]

    # Shard embed_tokens
    emb_s = split_dim(m.embed_tokens.weight.shape[0], rank, tp_size)
    m.embed_tokens.weight = nn.Parameter(slice_tensor(m.embed_tokens.weight.data, emb_s, 0), requires_grad=False)

    sd = m.state_dict(keep_vars=True)
    for li, layer_cuts in enumerate(cuts):
        for sub, (dim, idx) in layer_cuts.items():
            full_name = f"layers.{li}.{sub}"
            mod_name, pn = full_name.rsplit(".", 1)
            mod = m.get_submodule(mod_name)
            sliced = slice_tensor(sd[full_name].data, idx, dim)
            setattr(mod, pn, nn.Parameter(sliced, requires_grad=False))

    for i, lt in enumerate(m.config.layer_types):
        if lt == "linear_attention":
            la = m.layers[i].linear_attn
            la.num_k_heads //= tp_size
            la.num_v_heads //= tp_size
            la.key_dim //= tp_size
            la.value_dim //= tp_size
            la.conv_dim = 2 * la.key_dim + la.value_dim
    return m


def test_split_kv_heads_tp8_replicates_pairs_and_rejects_non_multiple():
    # kev-27b: nkv=4, TP=8 -> ranks (0,1)->0, (2,3)->1, (4,5)->2, (6,7)->3
    got = [split_kv_heads(4, r, 8) for r in range(8)]
    assert got == [
        slice(0, 1), slice(0, 1),
        slice(1, 2), slice(1, 2),
        slice(2, 3), slice(2, 3),
        slice(3, 4), slice(3, 4),
    ]
    # TP <= nkv still shards normally
    assert [split_kv_heads(4, r, 2) for r in range(2)] == [slice(0, 2), slice(2, 4)]
    assert [split_kv_heads(4, r, 4) for r in range(4)] == [slice(r, r + 1) for r in range(4)]

    with pytest.raises(ValueError, match="multiple"):
        split_kv_heads(4, 0, 6)


def test_tp8_kv_replication_and_headless_vocab_parallel_parity_and_negative_control():
    """Verify TP=8 (nh=24, nkv=4, n_kq=8, n_v=16) matches TP=1 FP32 ref, and wrong KV slice fails."""
    torch.manual_seed(123)
    full_lm = _MiniBackbone(vocab=256, hidden=64, inter=128)
    for p in full_lm.parameters():
        if p.ndim >= 2:
            p.data.mul_(0.25)

    ref_bb = Qwen35Tpu(_Headless(copy.deepcopy(full_lm)), device=torch.device("cpu"), dtype=torch.float32, compile_graphs=False)

    # Build a small flat forked batch: 1 prefix (12 tokens) + 2 branches (5 and 6 tokens)
    T = 23
    ids = torch.randint(0, 256, (T,), dtype=torch.int32)
    pos = torch.tensor(list(range(12)) + list(range(12, 17)) + list(range(12, 18)), dtype=torch.int32)
    ranges = torch.zeros((4, T), dtype=torch.int32)
    for i in range(12):
        ranges[0, i], ranges[1, i] = 0, i + 1
    for i in range(12, 17):
        ranges[0, i], ranges[1, i], ranges[2, i], ranges[3, i] = 0, 12, 12, i + 1
    for i in range(17, 23):
        ranges[0, i], ranges[1, i], ranges[2, i], ranges[3, i] = 0, 12, 17, i + 1
    p_cu = torch.tensor([0, 12], dtype=torch.int32)
    p_lens = torch.tensor([12], dtype=torch.int32)
    n_p = torch.tensor([1], dtype=torch.int32)
    b_cu = torch.tensor([12, 17, 23], dtype=torch.int32)
    b_lens = torch.tensor([5, 6], dtype=torch.int32)
    b_h0 = torch.tensor([0, 0], dtype=torch.int32)
    n_b = torch.tensor([2], dtype=torch.int32)
    reads = torch.tensor([16, 22], dtype=torch.int32)

    with torch.inference_mode():
        ref_out = ref_bb.forward_flat_tensors(ids, pos, ranges, p_cu, p_lens, n_p, b_cu, b_lens, b_h0, n_b, reads)

    def _run_tp8(corrupt_rank1: bool) -> torch.Tensor:
        # Simulate synchronous 8-rank all_reduce via per-stage step execution across 8 rank objects
        tp_size = 8
        ranks = [
            Qwen35Tpu(
                _Headless(
                    _clone_sharded_for_rank(
                        full_lm, r, tp_size, wrong_kv_rank=(4 if corrupt_rank1 and r == 1 else None)
                    )
                ),
                device=torch.device("cpu"),
                dtype=torch.float32,
                compile_graphs=False,
                tp=(r, tp_size),
                sharded_embed=True,
            )
            for r in range(tp_size)
        ]
        # Verify TpuVocabParallelEmbedding wrapped embed_tokens and k_norm stayed 1D [8]
        for r, bb in enumerate(ranks):
            assert isinstance(bb.lm.embed_tokens, TpuVocabParallelEmbedding)
            assert bb.layers[1].self_attn.k_norm.weight.shape == (8,)
            assert bb._w[1]["heads"] == (3, 1, 8)

        # Run 8-rank lockstep via thread barrier mock all_reduce
        import threading

        barrier = threading.Barrier(tp_size)
        slot: list[torch.Tensor | None] = [None] * tp_size
        reduced: list[torch.Tensor | None] = [None] * tp_size
        tls = threading.local()

        def fake_all_reduce(x: torch.Tensor, group=None) -> torch.Tensor:
            del group
            r = tls.rank
            slot[r] = x.clone()
            barrier.wait()
            if r == 0:
                total = sum(t for t in slot if t is not None)
                for j in range(tp_size):
                    reduced[j] = total.clone()
            barrier.wait()
            out = reduced[r]
            assert out is not None
            return out

        outs: list[torch.Tensor | None] = [None] * tp_size
        errs: list[BaseException] = []

        def worker(r: int):
            tls.rank = r
            try:
                with torch.inference_mode():
                    outs[r] = ranks[r].forward_flat_tensors(
                        ids, pos, ranges, p_cu, p_lens, n_p, b_cu, b_lens, b_h0, n_b, reads
                    )
            except BaseException as exc:
                errs.append(exc)

        with patch("flide_torchtpu.backbones.qwen35.dist_all_reduce", side_effect=fake_all_reduce):
            threads = [threading.Thread(target=worker, args=(r,)) for r in range(tp_size)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
        assert not errs, errs
        for r in range(1, tp_size):
            assert torch.allclose(outs[0], outs[r], atol=1e-6)
        assert outs[0] is not None
        return outs[0]

    tp8_out = _run_tp8(corrupt_rank1=False)
    max_diff = (tp8_out - ref_out).abs().max().item()
    assert max_diff < 1e-4, f"TP=8 mismatch vs TP=1 ref: max_diff={max_diff}"

    # Negative control: wrong KV-head slice on rank 1 MUST fail parity
    bad_out = _run_tp8(corrupt_rank1=True)
    bad_diff = (bad_out - ref_out).abs().max().item()
    assert bad_diff > 1e-3, f"Negative control failed: corrupted KV head gave diff={bad_diff}"


def test_tied_embedding_guard_rejects_sharded_embed():
    class _TiedCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _MiniBackbone(vocab=256, hidden=64, inter=128)
            self.lm_head = nn.Linear(64, 256, bias=False)
            self.lm_head.weight = self.model.embed_tokens.weight

        def get_output_embeddings(self):
            return self.lm_head

    with pytest.raises(ValueError, match="headless or untied"):
        Qwen35Tpu(
            _TiedCausalLM(),
            device=torch.device("cpu"),
            dtype=torch.float32,
            compile_graphs=False,
            tp=(0, 4),
            sharded_embed=True,
        )


def test_dynamic_pmax_bmax_and_fork_attn_tile_config(monkeypatch):
    # 1. Dynamic FLIDE_TPU_P_MAX / FLIDE_TPU_B_MAX per TpuRequestGraphs instance
    monkeypatch.setenv("FLIDE_TPU_P_MAX", "32")
    monkeypatch.setenv("FLIDE_TPU_B_MAX", "128")
    dummy_bb = SimpleNamespace(device=torch.device("cpu"))
    g = TpuRequestGraphs(dummy_bb, flat_ladder=(512, 1024))
    assert g.p_max == 32 and g.b_max == 128
    assert g.flat_rung(32, 512, 128, 1, 128) == 512
    assert g.flat_rung(33, 512, 1, 1, 1) is None
    assert g.flat_rung(1, 512, 129, 1, 129) is None
    tensors, _ = g._stage_flat([([1, 2, 3], [[4], [5]])], 512)
    assert tensors[3].shape == (33,)   # prefix_cu: p_max + 1
    assert tensors[6].shape == (129,)  # branch_cu: b_max + 1

    # 2. Configurable FLIDE_TPU_ATTN_BQ / BK validation and cache-key isolation
    monkeypatch.setenv("FLIDE_TPU_ATTN_BQ", "128")
    monkeypatch.setenv("FLIDE_TPU_ATTN_BK", "256")
    assert fa._resolve_pallas_blocks() == (128, 256)
    with pytest.raises(ValueError, match="multiple of 128"):
        fa._resolve_pallas_blocks(64, 256)
    with pytest.raises(ValueError, match="multiple of 128"):
        fa._resolve_pallas_blocks(128, 300)

    # 3. Non-multiple-of-128 T=137 parity across block sizes (128x256 vs 256x512)
    torch.manual_seed(7)
    T, hq, hkv, hd = 137, 3, 1, 64
    q = torch.randn(T, hq, hd) * 0.4
    k = torch.randn(T, hkv, hd) * 0.4
    v = torch.randn(T, hkv, hd) * 0.4
    ranges = np.zeros((4, T), dtype=np.int32)
    for i in range(80):
        ranges[0, i], ranges[1, i] = 0, i + 1
    for i in range(80, 110):
        ranges[0, i], ranges[1, i], ranges[2, i], ranges[3, i] = 0, 80, 80, i + 1
    for i in range(110, T):
        ranges[0, i], ranges[1, i], ranges[2, i], ranges[3, i] = 0, 80, 110, i + 1
    r_t = torch.from_numpy(ranges)
    bm_128, _ = fa.build_block_sparse_plan_np(ranges, block_q=128, block_k=256)
    bm_256, _ = fa.build_block_sparse_plan_np(ranges, block_q=256, block_k=512)
    assert bm_128.shape == (2, 1) and bm_256.shape == (1, 1)
    o_256 = fa.fork_attention(q, k, v, r_t, hd ** -0.5, k_block=256)
    o_512 = fa.fork_attention(q, k, v, r_t, hd ** -0.5, k_block=512)
    assert (o_256 - o_512).abs().max().item() < 1e-5
