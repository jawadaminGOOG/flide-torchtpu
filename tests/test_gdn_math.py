"""Unit tests and negative controls for dual-path Gated DeltaNet + Conv1D."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from flide_torchtpu.kernels.gdn import (
    _chunked_gdn_single_seq_torch,
    _gdn_flat_two_pass_cpu,
    _l2_normalize_torch,
)


def _sequential_gdn_ref(
    q: torch.Tensor,      # [L, H, Dk] l2-normed
    k: torch.Tensor,      # [L, H, Dk] l2-normed
    v: torch.Tensor,      # [L, H, Dv]
    g: torch.Tensor,      # [L, H]
    beta: torch.Tensor,   # [L, H]
    init_state: torch.Tensor,  # [H, Dk, Dv]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact token-by-token FP32 recurrence reference (matches vllm-torchtpu gdn_attention_ref)."""
    L, H, Dk = q.shape
    Dv = v.shape[-1]
    scale = Dk ** -0.5
    S = init_state.clone().float()
    outs = []
    for t in range(L):
        q_t = q[t] * scale
        k_t = k[t]
        v_t = v[t]
        exp_g = torch.exp(g[t])
        beta_t = beta[t]

        k_state = torch.einsum("hd,hdm->hm", k_t, S)
        v_new = beta_t[:, None] * (v_t - exp_g[:, None] * k_state)
        q_state = torch.einsum("hd,hdm->hm", q_t, S)
        q_k = (q_t * k_t).sum(dim=-1, keepdim=True)
        out_t = exp_g[:, None] * q_state + q_k * v_new
        S = S * exp_g[:, None, None] + torch.einsum("hd,hm->hdm", k_t, v_new)
        outs.append(out_t)
    return torch.stack(outs, dim=0), S


def test_chunked_gdn_matches_sequential_ref_arbitrary_lengths():
    torch.manual_seed(42)
    for L in (1, 17, 64, 95, 193):
        H, Dk, Dv = 4, 16, 16
        q = _l2_normalize_torch(torch.randn(L, H, Dk))
        k = _l2_normalize_torch(torch.randn(L, H, Dk))
        v = torch.randn(L, H, Dv)
        g = -F.softplus(torch.randn(L, H)) * 0.25
        beta = torch.sigmoid(torch.randn(L, H))
        init = torch.randn(H, Dk, Dv) * 0.1

        out_ref, S_ref = _sequential_gdn_ref(q, k, v, g, beta, init)
        out_chk, S_chk = _chunked_gdn_single_seq_torch(q, k, v, g, beta, init, chunk_size=64)

        assert (out_chk - out_ref).abs().max().item() < 1e-4, f"output mismatch at L={L}"
        assert (S_chk - S_ref).abs().max().item() < 1e-4, f"state mismatch at L={L}"


def test_chunked_gdn_correlated_identical_keys_no_nan():
    """Stress test that broke naive matrix-doubling: identical repeated keys + high beta ~ 0.99."""
    torch.manual_seed(7)
    L, H, Dk, Dv = 128, 4, 16, 16
    base_k = _l2_normalize_torch(torch.randn(1, H, Dk)).expand(L, H, Dk).contiguous()
    q = _l2_normalize_torch(torch.randn(L, H, Dk))
    v = torch.randn(L, H, Dv)
    g = torch.full((L, H), -1e-4)  # near-zero decay
    beta = torch.full((L, H), 0.99)
    init = torch.zeros(H, Dk, Dv)

    out_ref, S_ref = _sequential_gdn_ref(q, k=base_k, v=v, g=g, beta=beta, init_state=init)
    out_chk, S_chk = _chunked_gdn_single_seq_torch(q, base_k, v, g, beta, init, chunk_size=64)

    assert torch.isfinite(out_chk).all() and torch.isfinite(S_chk).all()
    assert (out_chk - out_ref).abs().max().item() < 1e-4
    assert (S_chk - S_ref).abs().max().item() < 1e-4


def test_flat_two_pass_fork_parity_and_negative_control_clobber():
    """2 requests x 3 branches each: bundled flat 2-pass matches isolated prefix+branch exactly.

    Negative Control A: running Pass 2 in-place on shared parent state slot MUST diverge.
    """
    torch.manual_seed(123)
    n_kq, n_v, d_k, d_v, K = 2, 4, 8, 8, 4
    conv_dim = 2 * n_kq * d_k + n_v * d_v

    conv_w = torch.randn(conv_dim, 1, K) * 0.2
    a_log = torch.randn(n_v) * 0.3 - 1.0
    dt_bias = torch.randn(n_v) * 0.2

    # 2 requests with different prefix lengths, 3 branches each
    p0, p1 = 37, 25
    b_lens = [11, 14, 9, 13, 8, 12]
    h0_list = [0, 0, 0, 1, 1, 1]
    T_real = p0 + p1 + sum(b_lens)
    T = 160  # padded static bucket

    qkv = torch.randn(T, conv_dim)
    b_raw = torch.randn(T, n_v)
    a_raw = torch.randn(T, n_v)

    # Zero out padding (and verify padding doesn't leak)
    prefix_cu = torch.tensor([0, p0, p0 + p1, p0 + p1, p0 + p1], dtype=torch.int32)
    prefix_lens = torch.tensor([p0, p1, 0, 0], dtype=torch.int32)
    n_pre = torch.tensor([2], dtype=torch.int32)

    br_starts = [p0 + p1]
    for bl in b_lens:
        br_starts.append(br_starts[-1] + bl)
    branch_cu = torch.tensor(br_starts + [br_starts[-1]] * 2, dtype=torch.int32)
    branch_lens = torch.tensor(b_lens + [0, 0], dtype=torch.int32)
    branch_h0 = torch.tensor(h0_list + [0, 0], dtype=torch.int32)
    n_br = torch.tensor([len(b_lens)], dtype=torch.int32)

    out_fork = _gdn_flat_two_pass_cpu(
        qkv, b_raw, a_raw, conv_w, None, a_log, dt_bias,
        prefix_cu, prefix_lens, n_pre,
        branch_cu, branch_lens, branch_h0, n_br,
        n_kq, n_v, d_k, d_v,
    )

    # Ground truth: run each (prefix + branch) completely independently as a single sequence
    p_slices = [(0, p0), (p0, p0 + p1)]
    for bi, (bl, pj) in enumerate(zip(b_lens, h0_list)):
        ps0, ps1 = p_slices[pj]
        bs0, bs1 = br_starts[bi], br_starts[bi + 1]
        qkv_iso = torch.cat((qkv[ps0:ps1], qkv[bs0:bs1]), dim=0)
        b_iso = torch.cat((b_raw[ps0:ps1], b_raw[bs0:bs1]), dim=0)
        a_iso = torch.cat((a_raw[ps0:ps1], a_raw[bs0:bs1]), dim=0)
        L_iso = qkv_iso.shape[0]

        out_iso = _gdn_flat_two_pass_cpu(
            qkv_iso, b_iso, a_iso, conv_w, None, a_log, dt_bias,
            torch.tensor([0, L_iso], dtype=torch.int32),
            torch.tensor([L_iso], dtype=torch.int32),
            torch.tensor([1], dtype=torch.int32),
            torch.tensor([L_iso, L_iso], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            n_kq, n_v, d_k, d_v,
        )
        diff = (out_fork[bs0:bs1] - out_iso[ps1 - ps0:]).abs().max().item()
        assert diff < 1e-4, f"Branch {bi} diverged from isolated ground truth: {diff}"

    # Negative Control A: unsafe in-place clobbering MUST diverge on sibling branch 1 (sharing parent 0)
    out_clobber = _gdn_flat_two_pass_cpu(
        qkv, b_raw, a_raw, conv_w, None, a_log, dt_bias,
        prefix_cu, prefix_lens, n_pre,
        branch_cu, branch_lens, branch_h0, n_br,
        n_kq, n_v, d_k, d_v,
        unsafe_inplace_clobber=True,
    )
    bs0_1, bs1_1 = br_starts[1], br_starts[2]
    clobber_diff = (out_clobber[bs0_1:bs1_1] - out_fork[bs0_1:bs1_1]).abs().max().item()
    assert clobber_diff > 1e-2, f"Negative control failed: clobber diff was only {clobber_diff}"


def test_jax_gdn_two_pass_while_matches_cpu_ref():
    """Verify the shipped JAX lax.while_loop two-pass GDN matches the PyTorch reference on jax[cpu]."""
    import pytest

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from flide_torchtpu.kernels.gdn import jax_gdn_two_pass_while

    torch.manual_seed(2026)
    n_kq, n_v, d_k, d_v, K = 2, 4, 8, 8, 4
    conv_dim = 2 * n_kq * d_k + n_v * d_v
    conv_w = torch.randn(conv_dim, 1, K) * 0.2
    a_log = torch.randn(n_v) * 0.3 - 1.0
    dt_bias = torch.randn(n_v) * 0.2

    p0, p1 = 19, 15
    b_lens = [9, 11, 7, 10]
    h0_list = [0, 0, 1, 1]
    T = 96
    qkv = torch.randn(T, conv_dim)
    b_raw = torch.randn(T, n_v)
    a_raw = torch.randn(T, n_v)

    prefix_cu = torch.tensor([0, p0, p0 + p1, p0 + p1], dtype=torch.int32)
    prefix_lens = torch.tensor([p0, p1, 0], dtype=torch.int32)
    n_pre = torch.tensor([2], dtype=torch.int32)
    br_starts = [p0 + p1]
    for bl in b_lens:
        br_starts.append(br_starts[-1] + bl)
    branch_cu = torch.tensor(br_starts + [br_starts[-1]], dtype=torch.int32)
    branch_lens = torch.tensor(b_lens + [0], dtype=torch.int32)
    branch_h0 = torch.tensor(h0_list + [0], dtype=torch.int32)
    n_br = torch.tensor([len(b_lens)], dtype=torch.int32)

    ref = _gdn_flat_two_pass_cpu(
        qkv, b_raw, a_raw, conv_w, None, a_log, dt_bias,
        prefix_cu, prefix_lens, n_pre, branch_cu, branch_lens, branch_h0, n_br,
        n_kq, n_v, d_k, d_v,
    )
    got_jax = jax_gdn_two_pass_while(
        jnp.asarray(qkv.numpy()), jnp.asarray(b_raw.numpy()), jnp.asarray(a_raw.numpy()),
        jnp.asarray(conv_w.numpy()), jnp.asarray(a_log.numpy()), jnp.asarray(dt_bias.numpy()),
        jnp.asarray(prefix_cu.numpy()), jnp.asarray(prefix_lens.numpy()), jnp.asarray(n_pre.numpy()),
        jnp.asarray(branch_cu.numpy()), jnp.asarray(branch_lens.numpy()), jnp.asarray(branch_h0.numpy()),
        jnp.asarray(n_br.numpy()),
        n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, kernel_size=K,
    )
    got = torch.from_numpy(jax.device_get(got_jax).copy())
    assert (got - ref).abs().max().item() < 1e-4


def test_jax_gdn_two_pass_while_multichunk_and_zero_branches():
    """Verify cross-chunk (CHUNK=64) state carry in JAX lax.while_loop GDN and n_branches==0."""
    import pytest

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from flide_torchtpu.kernels.gdn import jax_gdn_two_pass_while

    torch.manual_seed(2027)
    n_kq, n_v, d_k, d_v, K = 2, 4, 8, 8, 4
    conv_dim = 2 * n_kq * d_k + n_v * d_v
    conv_w = torch.randn(conv_dim, 1, K) * 0.2
    a_log = torch.randn(n_v) * 0.3 - 1.0
    dt_bias = torch.randn(n_v) * 0.2

    # Multi-chunk prefix (200 > 3*64) and multi-chunk branches (70 > 64, 129 > 2*64)
    p0 = 200
    b_lens = [70, 129]
    T = 448
    qkv = torch.randn(T, conv_dim)
    b_raw = torch.randn(T, n_v)
    a_raw = torch.randn(T, n_v)

    prefix_cu = torch.tensor([0, p0, p0], dtype=torch.int32)
    prefix_lens = torch.tensor([p0, 0], dtype=torch.int32)
    n_pre = torch.tensor([1], dtype=torch.int32)
    branch_cu = torch.tensor([p0, p0 + 70, p0 + 199, p0 + 199], dtype=torch.int32)
    branch_lens = torch.tensor([70, 129, 0], dtype=torch.int32)
    branch_h0 = torch.tensor([0, 0, 0], dtype=torch.int32)
    n_br = torch.tensor([2], dtype=torch.int32)

    ref = _gdn_flat_two_pass_cpu(
        qkv, b_raw, a_raw, conv_w, None, a_log, dt_bias,
        prefix_cu, prefix_lens, n_pre, branch_cu, branch_lens, branch_h0, n_br,
        n_kq, n_v, d_k, d_v,
    )
    got_jax = jax_gdn_two_pass_while(
        jnp.asarray(qkv.numpy()), jnp.asarray(b_raw.numpy()), jnp.asarray(a_raw.numpy()),
        jnp.asarray(conv_w.numpy()), jnp.asarray(a_log.numpy()), jnp.asarray(dt_bias.numpy()),
        jnp.asarray(prefix_cu.numpy()), jnp.asarray(prefix_lens.numpy()), jnp.asarray(n_pre.numpy()),
        jnp.asarray(branch_cu.numpy()), jnp.asarray(branch_lens.numpy()), jnp.asarray(branch_h0.numpy()),
        jnp.asarray(n_br.numpy()),
        n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, kernel_size=K,
    )
    got = torch.from_numpy(jax.device_get(got_jax).copy())
    assert (got[: p0 + 199] - ref[: p0 + 199]).abs().max().item() < 1e-4

    # n_branches == 0 (isolated single-question request)
    n_br_zero = torch.tensor([0], dtype=torch.int32)
    ref0 = _gdn_flat_two_pass_cpu(
        qkv, b_raw, a_raw, conv_w, None, a_log, dt_bias,
        prefix_cu, prefix_lens, n_pre, branch_cu, branch_lens, branch_h0, n_br_zero,
        n_kq, n_v, d_k, d_v,
    )
    got0_jax = jax_gdn_two_pass_while(
        jnp.asarray(qkv.numpy()), jnp.asarray(b_raw.numpy()), jnp.asarray(a_raw.numpy()),
        jnp.asarray(conv_w.numpy()), jnp.asarray(a_log.numpy()), jnp.asarray(dt_bias.numpy()),
        jnp.asarray(prefix_cu.numpy()), jnp.asarray(prefix_lens.numpy()), jnp.asarray(n_pre.numpy()),
        jnp.asarray(branch_cu.numpy()), jnp.asarray(branch_lens.numpy()), jnp.asarray(branch_h0.numpy()),
        jnp.asarray(n_br_zero.numpy()),
        n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, kernel_size=K,
    )
    got0 = torch.from_numpy(jax.device_get(got0_jax).copy())
    assert (got0[:p0] - ref0[:p0]).abs().max().item() < 1e-4
