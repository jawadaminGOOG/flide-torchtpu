"""End-to-end synthetic Qwen3.5 tests for TpuRequestGraphs.run_flat() and Negative Control C."""
from __future__ import annotations

import types

import torch
import torch.nn as nn

from flide_torchtpu.backbones.qwen35 import Qwen35Tpu
from flide_torchtpu.backbones.qwen35_graphs import TpuRequestGraphs


class _MiniRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim) * 0.05)
        self.eps = eps
        self.variance_epsilon = eps


class _MiniRotary(nn.Module):
    def __init__(self, rot_dim: int = 8, *, config=None, device=None):
        super().__init__()
        if config is not None:
            rot_dim = getattr(config, "rot_dim", rot_dim)
        inv = 1.0 / (10000.0 ** (torch.arange(0, rot_dim, 2, device=device).float() / rot_dim))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, h: torch.Tensor, pos3: torch.Tensor):
        pos = pos3[0, 0].float()  # [T]
        freqs = torch.outer(pos, self.inv_freq)  # [T, rot_dim // 2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, rot_dim]
        return emb.cos().unsqueeze(0), emb.sin().unsqueeze(0)


class _MiniMLP(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)


class _MiniGDN(nn.Module):
    def __init__(self, hidden: int, n_kq: int, n_v: int, d_k: int, d_v: int, k_sz: int = 4):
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
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, kernel_size=k_sz, groups=self.conv_dim, bias=False)
        self.A_log = nn.Parameter(torch.randn(n_v) * 0.2 - 1.0)
        self.dt_bias = nn.Parameter(torch.randn(n_v) * 0.1)
        self.norm = _MiniRMSNorm(d_v)
        self.out_proj = nn.Linear(self.value_dim, hidden, bias=False)


class _MiniSelfAttn(nn.Module):
    def __init__(self, hidden: int, nh: int, nkv: int, hd: int):
        super().__init__()
        self.head_dim = hd
        self.scaling = hd ** -0.5
        self.q_proj = nn.Linear(hidden, nh * 2 * hd, bias=False)  # interleaved q + gate
        self.k_proj = nn.Linear(hidden, nkv * hd, bias=False)
        self.v_proj = nn.Linear(hidden, nkv * hd, bias=False)
        self.o_proj = nn.Linear(nh * hd, hidden, bias=False)
        self.q_norm = _MiniRMSNorm(hd)
        self.k_norm = _MiniRMSNorm(hd)


class _MiniLayer(nn.Module):
    def __init__(self, hidden: int, inter: int, layer_type: str):
        super().__init__()
        self.input_layernorm = _MiniRMSNorm(hidden)
        self.post_attention_layernorm = _MiniRMSNorm(hidden)
        self.mlp = _MiniMLP(hidden, inter)
        if layer_type == "linear_attention":
            self.linear_attn = _MiniGDN(hidden, n_kq=2, n_v=4, d_k=8, d_v=8)
        else:
            self.self_attn = _MiniSelfAttn(hidden, nh=4, nkv=2, hd=16)


class _MiniQwen35CausalLM(nn.Module):
    def __init__(self, vocab: int = 256, hidden: int = 64, inter: int = 128):
        super().__init__()
        layer_types = ["linear_attention", "full_attention"]
        self.model = nn.Module()
        self.model.config = types.SimpleNamespace(
            num_hidden_layers=len(layer_types),
            layer_types=layer_types,
            hidden_size=hidden,
        )
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.rotary_emb = _MiniRotary(rot_dim=8)  # partial RoPE: 8 of 16 dims
        self.model.layers = nn.ModuleList([_MiniLayer(hidden, inter, lt) for lt in layer_types])
        self.model.norm = _MiniRMSNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def get_output_embeddings(self):
        return self.lm_head


def build_mini_backbone(seed: int = 0, quantize: str | None = None) -> Qwen35Tpu:
    torch.manual_seed(seed)
    lm = _MiniQwen35CausalLM().eval()
    return Qwen35Tpu(lm, device=torch.device("cpu"), dtype=torch.float32, compile_graphs=True, quantize=quantize)


def test_flat_graphs_multi_request_parity_and_read_spots():
    """2 concurrent multi-branch requests packed in one run_flat() match isolated single-branch runs exactly."""
    bb = build_mini_backbone(seed=17)
    graphs = TpuRequestGraphs(bb, flat_ladder=(64, 128, 256))

    # Request 0: OneJev-style (read last token of each of 3 branches)
    pre0 = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    sufs0 = [[20, 21, 22], [30, 31, 32, 33], [40, 41]]

    # Request 1: Kev-style (multi-position pointer reads per branch via 5th tuple field)
    pre1 = [50, 51, 52, 53, 54, 55]
    sufs1 = [[60, 61, 62, 63, 64], [70, 71, 72, 73]]
    spots1 = ((1, 3, 4), (0, 2, 3))  # 3 read positions in branch 0, 3 in branch 1

    # Packed multi-request round
    h_flat = graphs.run_flat([
        (pre0, sufs0, None),
        (pre1, sufs1, None, False, spots1),
    ])
    assert h_flat is not None
    assert h_flat.shape == (3 + 6, 64)

    # Compare Request 0 branches vs isolated single-branch calls
    for k, s in enumerate(sufs0):
        h_iso = graphs.run_flat([(pre0, [s], None)])
        assert h_iso is not None and h_iso.shape == (1, 64)
        diff = (h_flat[k] - h_iso[0]).abs().max().item()
        assert diff < 1e-4, f"Req0 branch {k} mismatch vs isolated: {diff}"

    # Compare Request 1 multi-position reads vs isolated single-branch spot reads
    offset = 3
    for k, (s, sp) in enumerate(zip(sufs1, spots1)):
        # For a single-branch request, spots are positions in (pre1 + s)
        full_spots = tuple(len(pre1) + p for p in sp)
        h_iso = graphs.run_flat([(pre1, [s], None, False, full_spots)])
        assert h_iso is not None and h_iso.shape == (len(sp), 64)
        diff = (h_flat[offset: offset + len(sp)] - h_iso).abs().max().item()
        assert diff < 1e-4, f"Req1 branch {k} spot mismatch vs isolated: {diff}"
        offset += len(sp)


def test_negative_control_padding_contamination():
    """Negative Control C: garbage tokens in padding region must NOT affect real outputs."""
    bb = build_mini_backbone(seed=29)
    graphs = TpuRequestGraphs(bb, flat_ladder=(64, 128))
    req = ([5, 6, 7, 8, 9, 10], [[11, 12, 13], [14, 15, 16]])

    tensors_clean, nread = graphs._stage_flat([req], 64)
    out_clean = graphs._forward_step(*tensors_clean)[:nread]

    # Inject extreme token IDs into the padding tail [12:64]
    tensors_dirty = list(tensors_clean)
    ids_dirty = tensors_clean[0].clone()
    ids_dirty[12:] = 255
    tensors_dirty[0] = ids_dirty
    out_dirty = graphs._forward_step(*tensors_dirty)[:nread]

    assert (out_clean - out_dirty).abs().max().item() == 0.0

    # Negative check: corrupting the mask so real tokens attend to padding MUST diverge!
    ranges_bad = tensors_dirty[2].clone()
    ranges_bad[1, :12] = 64  # let real tokens attend into padding!
    tensors_bad = list(tensors_dirty)
    tensors_bad[2] = ranges_bad
    out_bad = graphs._forward_step(*tensors_bad)[:nread]
    assert (out_clean - out_bad).abs().max().item() > 1e-2


def test_flat_rung_limits_zero_branch_and_log_fn(monkeypatch):
    """Cover bucket limits (empty, P_MAX, B_MAX, R_MAX, >max), zero-length branch read, and 1-arg log_fn."""
    bb = build_mini_backbone(seed=31)
    graphs = TpuRequestGraphs(bb, flat_ladder=(64, 128))

    assert graphs.flat_rung(0, 10, 0, 1, 1) is None
    assert graphs.flat_rung(65, 10, 0, 1, 1) is None
    assert graphs.flat_rung(1, 10, 257, 1, 1) is None
    assert graphs.flat_rung(1, 10, 1, 1, 1025) is None
    assert graphs.flat_rung(1, 129, 1, 1, 1) is None
    assert graphs.flat_rung(1, 64, 2, 1, 2) == 64
    assert graphs.flat_rung(1, 65, 2, 1, 2) == 128

    # Zero-length branch must read parent prefix's last token, never at-1
    req = ([10, 11, 12, 13], [[], [20, 21]])
    tensors, nread = graphs._stage_flat([req], 64)
    reads = tensors[-1][:nread].tolist()
    assert reads == [3, 5]

    # capture_flat log_fn receives a single formatted string (Flide's Callable[[str], None] contract)
    messages: list[str] = []
    graphs.capture_flat(log_fn=messages.append, max_tokens=64)
    assert len(messages) == 1 and "compiled" in messages[0]

    # Custom ladder env validation
    monkeypatch.setenv("FLIDE_TPU_FLAT_LADDER", "256, 128, 256")
    g_env = TpuRequestGraphs(bb)
    assert g_env.flat_ladder == (128, 256)
