"""Unit tests for TPU FP8 row-wise quantization and TP=2/4 weight sharding equivalence."""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from flide_torchtpu.backbones.qwen35 import Qwen35Tpu
from flide_torchtpu.backbones.qwen35_graphs import TpuRequestGraphs
from flide_torchtpu.kernels.fp8 import TpuFp8Weight
from flide_torchtpu.loader import qwen35_tp_cuts, slice_tensor
from tests.test_flat_graphs import _MiniQwen35CausalLM, build_mini_backbone


def test_fp8_quantization_preserves_gdn_gates_and_accuracy():
    bb_bf = build_mini_backbone(seed=5, quantize=None)
    bb_fp8 = build_mini_backbone(seed=5, quantize="fp8")

    # Verify GDN `in` projection keeps 2 * num_v_heads gate rows in 16/32-bit tail!
    w_in = bb_fp8._w[0]["in"]
    assert isinstance(w_in, TpuFp8Weight)
    assert w_in.tail is not None
    assert w_in.tail.shape[0] == 2 * bb_fp8.layers[0].linear_attn.num_v_heads
    assert w_in.q.dtype == torch.float8_e4m3fn

    g_bf = TpuRequestGraphs(bb_bf, flat_ladder=(64,))
    g_fp8 = TpuRequestGraphs(bb_fp8, flat_ladder=(64,))
    req = ([1, 2, 3, 4, 5, 6, 7, 8], [[9, 10, 11], [12, 13, 14]])
    h_bf = g_bf.run_flat([req])
    h_fp8 = g_fp8.run_flat([req])

    cos = F.cosine_similarity(h_bf.float(), h_fp8.float(), dim=-1).min().item()
    assert cos > 0.995, f"FP8 cosine similarity too low: {cos}"


def test_tp2_sharding_matches_tp1_exactly():
    """Simulated TP=2 sharding (cuts + partial-sum sum-reduce) must match TP=1 on both GDN & FullAttn."""
    torch.manual_seed(33)
    lm_full = _MiniQwen35CausalLM().eval()
    bb_full = Qwen35Tpu(copy.deepcopy(lm_full), device=torch.device("cpu"), dtype=torch.float32, compile_graphs=True)

    # Build 2 sharded rank models using loader.qwen35_tp_cuts
    tp_size = 2
    layer_types = list(lm_full.model.config.layer_types)
    rank_bbs = []
    for r in range(tp_size):
        lm_r = copy.deepcopy(lm_full)
        cuts = qwen35_tp_cuts(list(lm_r.model.layers), layer_types, r, tp_size)
        for i, layer in enumerate(lm_r.model.layers):
            for path, (dim, idx) in cuts[i].items():
                mod_path, pn = path.rsplit(".", 1)
                mod = layer.get_submodule(mod_path)
                sharded = slice_tensor(getattr(mod, pn).data, idx, dim)
                setattr(mod, pn, torch.nn.Parameter(sharded, requires_grad=False))
            if layer_types[i] == "linear_attention":
                m = layer.linear_attn
                m.num_k_heads //= tp_size
                m.num_v_heads //= tp_size
                m.key_dim //= tp_size
                m.value_dim //= tp_size
                m.conv_dim = 2 * m.key_dim + m.value_dim
        rank_bbs.append(Qwen35Tpu(lm_r, device=torch.device("cpu"), dtype=torch.float32, compile_graphs=True))

    # Verify per-layer partial-sum reduction across the 2 shards equals full model
    g_full = TpuRequestGraphs(bb_full, flat_ladder=(64,))
    req = ([2, 3, 4, 5, 6, 7], [[8, 9, 10], [11, 12, 13]])
    tensors, _ = g_full._stage_flat([req], 64)
    ids, pos, ranges, p_cu, p_lens, n_pre, b_cu, b_lens, b_h0, n_br, _ = tensors

    # Check both Layer 0 (GDN) and Layer 1 (FullAttn) output projections + MLP
    from flide_torchtpu.kernels.fork_attention import fork_attention
    from flide_torchtpu.kernels.gdn import gdn_flat_two_pass
    from flide_torchtpu.kernels.pointwise import gate_out, gated_rms, qk_norm_rope, rms_norm, swiglu

    h = bb_full.lm.embed_tokens(ids.long())
    pos3 = pos.long().view(1, 1, 64).expand(3, 1, 64)
    cos, sin = bb_full.lm.rotary_emb(h.unsqueeze(0), pos3)
    cos, sin = cos[0], sin[0]

    for i in range(2):
        x = rms_norm(h, bb_full.layers[i].input_layernorm.weight, bb_full.layers[i].input_layernorm.eps)

        def _run_mixer(bb):
            w = bb._w[i]
            if bb.layer_types[i] == "linear_attention":
                m = bb.layers[i].linear_attn
                n_kq, n_v, d_k, d_v, kd, vd = w["gdn_dims"]
                cd = 2 * kd + vd
                p = x @ w["in"].T
                o = gdn_flat_two_pass(
                    p[:, :cd], p[:, cd + vd: cd + vd + n_v], p[:, cd + vd + n_v:],
                    w["conv_w"], w["conv_b"], w["A_log"], w["dt_bias"],
                    p_cu, p_lens, n_pre, b_cu, b_lens, b_h0, n_br, n_kq, n_v, d_k, d_v,
                )
                return gated_rms(o, p[:, cd: cd + vd], m.norm.weight, m.norm.variance_epsilon) @ w["out"].T
            m = bb.layers[i].self_attn
            nh, nkv, hd = w["heads"]
            p = x @ w["qkv"].T
            qg = p[:, : nh * 2 * hd].view(64, nh, 2 * hd)
            q, g = qg[..., :hd], qg[..., hd:]
            k = p[:, nh * 2 * hd: nh * 2 * hd + nkv * hd].view(64, nkv, hd)
            v = p[:, nh * 2 * hd + nkv * hd:].view(64, nkv, hd)
            q, k = qk_norm_rope(q, k, cos, sin, m.q_norm.weight, m.k_norm.weight, m.q_norm.eps)
            return gate_out(fork_attention(q, k, v, ranges, w["scaling"]), g) @ w["o"].T

        d_full = _run_mixer(bb_full)
        d_tp = sum(_run_mixer(rb) for rb in rank_bbs)
        assert (d_full - d_tp).abs().max().item() < 1e-4, f"Layer {i} mixer TP mismatch"

        # MLP check
        mlp_full = swiglu(x @ bb_full._w[i]["gate_up"].T, bb_full._w[i]["inter"]) @ bb_full._w[i]["down"].T
        mlp_tp = sum(swiglu(x @ rb._w[i]["gate_up"].T, rb._w[i]["inter"]) @ rb._w[i]["down"].T for rb in rank_bbs)
        assert (mlp_full - mlp_tp).abs().max().item() < 1e-4, f"Layer {i} MLP TP mismatch"


def test_loader_safetensors_tied_and_tp2(tmp_path):
    """Exercise load_qwen35_weights on real safetensors with both tied lm_head and TP=2 sharding."""
    import pytest

    st_torch = pytest.importorskip("safetensors.torch")
    from flide_torchtpu.loader import load_qwen35_weights

    torch.manual_seed(41)
    src_lm = _MiniQwen35CausalLM().eval()
    # Save weights WITHOUT lm_head.weight to verify tied-embedding fallback
    sd = {k: v.contiguous() for k, v in src_lm.state_dict().items() if k != "lm_head.weight"}
    st_torch.save_file(sd, str(tmp_path / "model.safetensors"))

    with torch.device("meta"):
        dst_lm = _MiniQwen35CausalLM()
    dst_lm.get_input_embeddings = lambda: dst_lm.model.embed_tokens
    load_qwen35_weights(dst_lm, str(tmp_path), torch.device("cpu"), torch.float32)

    assert not dst_lm.lm_head.weight.is_meta
    assert torch.equal(dst_lm.lm_head.weight, src_lm.model.embed_tokens.weight)

    # Also verify TP=2 sharding through load_qwen35_weights updates linear_attn dims and slices weights
    with torch.device("meta"):
        tp_lm = _MiniQwen35CausalLM()
    tp_lm.get_input_embeddings = lambda: tp_lm.model.embed_tokens
    _, cuts = load_qwen35_weights(
        tp_lm, str(tmp_path), torch.device("cpu"), torch.float32,
        tp=(1, 2), layer_types=list(src_lm.model.config.layer_types),
    )
    assert cuts is not None
    assert tp_lm.model.layers[0].linear_attn.num_v_heads == 2
    assert tp_lm.model.layers[0].mlp.gate_proj.weight.shape[0] == 64
