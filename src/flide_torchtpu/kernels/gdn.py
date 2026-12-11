"""Dual-path ragged Gated DeltaNet + Causal Conv1D for TorchTPU.

Two-pass fork-safe flat execution (`gdn_flat_two_pass`):
  - Pass 1 (Prefixes): runs all `n_prefixes` prefix segments from fresh zero state,
    producing per-prefix final `(conv_state, recurrent_state)` in slots `0..P_MAX-1`.
  - Fork Gather: gathers `branch_conv_init = prefix_conv[branch_h0]` and
    `branch_rec_init = prefix_rec[branch_h0]` into DISTINCT branch slots `0..B_MAX-1`,
    guaranteeing sibling branches sharing a prefix never clobber each other's initial state.
  - Pass 2 (Branches): runs all `n_branches` branch segments starting from their
    dedicated forked initial states.

Backend dispatch on TPU:
  1. `pallas_v3` (auto-selected when `vllm_torchtpu` is installed): calls
     `vllm_torchtpu.kernels.gdn.v3.wrapper.fused_conv1d_gdn` via `torch_tpu._internal.pallas.jax_op`.
  2. `lax_while` (standalone zero-dep fallback): pure-JAX `jax.lax.while_loop` over 64-token chunks
     with exact unit-lower-triangular `jax.scipy.linalg.solve_triangular` via `pallas.jax_op`
     (O(1) XLA compile time even at T=20480, zero NaNs on correlated keys).
  3. `cpu` (for local unit tests on non-TPU hosts): exact PyTorch chunked `torch.linalg.solve_triangular`.
"""
import functools
import inspect
import logging
import threading
from typing import Callable

import torch
import torch.nn.functional as F

from .. import has_vllm_torchtpu_gdn
from ..device import is_tpu_device

log = logging.getLogger("flide_torchtpu.gdn")

_OP_CACHE: dict = {}
_OP_LOCK = threading.Lock()
_VLLM_V3_OP_IDS: set[int] = set()
# `vllm_torchtpu`'s `fused_conv1d_gdn` allocates 5x `s32[T]` metadata arrays in 1.00 MiB TPU SMEM;
# above 32768 tokens (e.g. T=58289 eager forward on kev-27b) SMEM overflows.
_VLLM_GDN_V3_MAX_TOKENS: int = 32768


def _l2_normalize_torch(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)


def _chunked_gdn_single_seq_torch(
    q: torch.Tensor,         # [L, H, Dk] float32 (already l2-normed, unscaled)
    k: torch.Tensor,         # [L, H, Dk] float32 (already l2-normed)
    v: torch.Tensor,         # [L, H, Dv] float32
    g: torch.Tensor,         # [L, H] float32 (<= 0 decay log-gate)
    beta: torch.Tensor,      # [L, H] float32 (in (0, 1))
    init_state: torch.Tensor,  # [H, Dk, Dv] float32
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact chunked gated delta rule using 1-op `torch.linalg.solve_triangular` (CPU/unit-test path)."""
    L, H, Dk = q.shape
    Dv = v.shape[-1]
    if L == 0:
        return torch.empty(0, H, Dv, dtype=torch.float32, device=q.device), init_state

    scale = Dk ** -0.5
    q = q * scale
    pad = (chunk_size - (L % chunk_size)) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        g = F.pad(g, (0, 0, 0, pad))
        beta = F.pad(beta, (0, 0, 0, pad))

    num_chunks = (L + pad) // chunk_size
    # [C, H, B, D]
    qc = q.view(num_chunks, chunk_size, H, Dk).permute(0, 2, 1, 3)
    kc = k.view(num_chunks, chunk_size, H, Dk).permute(0, 2, 1, 3)
    vc = v.view(num_chunks, chunk_size, H, Dv).permute(0, 2, 1, 3)
    gc = g.view(num_chunks, chunk_size, H).permute(0, 2, 1)       # [C, H, B]
    bc = beta.view(num_chunks, chunk_size, H).permute(0, 2, 1)    # [C, H, B]

    g_cum = torch.cumsum(gc, dim=-1)  # [C, H, B]
    # Strictly lower-triangular mask [B, B]
    idx = torch.arange(chunk_size, device=q.device)
    strict_lower = idx[:, None] > idx[None, :]
    lower_incl = idx[:, None] >= idx[None, :]

    # decay_mat[c, h, i, j] = exp(g_cum[i] - g_cum[j]) for i >= j else 0
    g_diff = (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(max=0.0)
    decay_strict = torch.where(strict_lower, torch.exp(g_diff), torch.zeros_like(g_diff))
    decay_incl = torch.where(lower_incl, torch.exp(g_diff), torch.zeros_like(g_diff))

    k_beta = kc * bc.unsqueeze(-1)  # [C, H, B, Dk]
    v_beta = vc * bc.unsqueeze(-1)  # [C, H, B, Dv]

    # A = I + strict_lower( (k_beta @ k^T) * decay_strict )
    kk = torch.matmul(k_beta, kc.transpose(-1, -2)) * decay_strict
    eye = torch.eye(chunk_size, device=q.device, dtype=torch.float32)
    A = eye + kk  # unit lower-triangular

    # Solve A @ U = v_beta and A @ W = k_beta * exp(g_cum) in one batched triangular solve!
    rhs = torch.cat((v_beta, k_beta * torch.exp(g_cum).unsqueeze(-1)), dim=-1)  # [C, H, B, Dv + Dk]
    sol = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)
    U = sol[..., :Dv]   # [C, H, B, Dv]
    W = sol[..., Dv:]   # [C, H, B, Dk]

    # Intra-chunk attention: (q @ k^T) * decay_incl
    qk_attn = torch.matmul(qc, kc.transpose(-1, -2)) * decay_incl  # [C, H, B, B]
    q_decay = qc * torch.exp(g_cum).unsqueeze(-1)                  # [C, H, B, Dk]

    S = init_state.clone()  # [H, Dk, Dv]
    out_chunks = []
    for c in range(num_chunks):
        # v_new = U[c] - W[c] @ S
        v_new = U[c] - torch.matmul(W[c], S)                       # [H, B, Dv]
        o_inter = torch.matmul(q_decay[c], S)                      # [H, B, Dv]
        o_intra = torch.matmul(qk_attn[c], v_new)                  # [H, B, Dv]
        out_chunks.append((o_inter + o_intra).transpose(0, 1))     # [B, H, Dv]

        # If this is the last chunk and we padded, only update state up to valid tokens!
        valid_len = chunk_size - pad if (c == num_chunks - 1 and pad > 0) else chunk_size
        if valid_len == chunk_size:
            g_end = g_cum[c, :, -1]                                # [H]
            k_scaled = kc[c] * torch.exp((g_end.unsqueeze(-1) - g_cum[c]).clamp(max=0.0)).unsqueeze(-1)
            S = S * torch.exp(g_end).view(H, 1, 1) + torch.matmul(k_scaled.transpose(-1, -2), v_new)
        else:
            # Update state using only the real tokens [0..valid_len) of the last chunk
            g_end = g_cum[c, :, valid_len - 1]
            mask_v = (idx < valid_len).float().view(1, chunk_size, 1)
            k_scaled = kc[c] * torch.exp((g_end.unsqueeze(-1) - g_cum[c]).clamp(max=0.0)).unsqueeze(-1) * mask_v
            S = S * torch.exp(g_end).view(H, 1, 1) + torch.matmul(k_scaled.transpose(-1, -2), v_new * mask_v)

    out = torch.cat(out_chunks, dim=0)[:L]  # [L, H, Dv]
    return out, S


def _causal_conv1d_single_seq_torch(
    x: torch.Tensor,           # [L, D]
    conv_weight: torch.Tensor, # [D, 1, K]
    conv_bias: torch.Tensor | None,
    init_conv: torch.Tensor,   # [K-1, D]
) -> tuple[torch.Tensor, torch.Tensor]:
    L, D = x.shape
    K = conv_weight.shape[-1]
    if L == 0:
        return torch.empty(0, D, dtype=x.dtype, device=x.device), init_conv
    x_full = torch.cat((init_conv.float(), x.float()), dim=0)  # [L + K - 1, D]
    w = conv_weight[:, 0, :].float()  # [D, K]
    acc = torch.zeros(L, D, dtype=torch.float32, device=x.device)
    for k in range(K):
        acc = acc + x_full[k: k + L] * w[:, k].unsqueeze(0)
    if conv_bias is not None:
        acc = acc + conv_bias.float().unsqueeze(0)
    new_conv = x_full[-(K - 1):].to(init_conv.dtype)
    return F.silu(acc).to(x.dtype), new_conv


def _gdn_flat_two_pass_cpu(
    qkv: torch.Tensor,             # [T, conv_dim]
    b: torch.Tensor,               # [T, n_v]
    a: torch.Tensor,               # [T, n_v]
    conv_weight: torch.Tensor,     # [conv_dim, 1, K]
    conv_bias: torch.Tensor | None,
    a_log: torch.Tensor,           # [n_v]
    dt_bias: torch.Tensor,         # [n_v]
    prefix_cu: torch.Tensor,       # [P_MAX + 1] int32
    prefix_lens: torch.Tensor,     # [P_MAX] int32
    n_prefixes: torch.Tensor,      # scalar int32
    branch_cu: torch.Tensor,       # [B_MAX + 1] int32
    branch_lens: torch.Tensor,     # [B_MAX] int32
    branch_h0: torch.Tensor,       # [B_MAX] int32
    n_branches: torch.Tensor,      # scalar int32
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    *,
    unsafe_inplace_clobber: bool = False,
) -> torch.Tensor:
    """Exact CPU / PyTorch reference for two-pass flat-stream GDN forking.

    `unsafe_inplace_clobber=True` is ONLY for negative-control unit tests proving
    that sharing state slots across sibling branches breaks parity.
    """
    T, conv_dim = qkv.shape
    K = conv_weight.shape[-1]
    P_MAX = int(prefix_lens.shape[0])
    out = torch.zeros(T, n_v, d_v, dtype=qkv.dtype, device=qkv.device)
    prefix_conv = torch.zeros(P_MAX, K - 1, conv_dim, dtype=torch.float32, device=qkv.device)
    prefix_rec = torch.zeros(P_MAX, n_v, d_k, d_v, dtype=torch.float32, device=qkv.device)

    key_dim = n_kq * d_k
    repeat_factor = n_v // n_kq
    n_pre = int(n_prefixes.item())
    n_br = int(n_branches.item())

    def _run_seq(start: int, end: int, c_init: torch.Tensor, r_init: torch.Tensor):
        qkv_c, c_new = _causal_conv1d_single_seq_torch(qkv[start:end], conv_weight, conv_bias, c_init)
        L = end - start
        q_s = qkv_c[:, :key_dim].view(L, n_kq, d_k)
        k_s = qkv_c[:, key_dim: 2 * key_dim].view(L, n_kq, d_k)
        v_s = qkv_c[:, 2 * key_dim:].view(L, n_v, d_v).float()
        if repeat_factor > 1:
            q_s = q_s.repeat_interleave(repeat_factor, dim=1)
            k_s = k_s.repeat_interleave(repeat_factor, dim=1)
        q_s = _l2_normalize_torch(q_s)
        k_s = _l2_normalize_torch(k_s)
        beta_s = torch.sigmoid(b[start:end].float())
        g_s = -torch.exp(a_log.float()).unsqueeze(0) * F.softplus(a[start:end].float() + dt_bias.float().unsqueeze(0))
        o_s, r_new = _chunked_gdn_single_seq_torch(q_s, k_s, v_s, g_s, beta_s, r_init)
        return o_s.to(qkv.dtype), c_new, r_new

    # Pass 1: Prefixes (fresh zero init)
    for j in range(n_pre):
        s0, s1 = int(prefix_cu[j].item()), int(prefix_cu[j + 1].item())
        if s1 <= s0:
            continue
        o_s, c_new, r_new = _run_seq(s0, s1, prefix_conv[j], prefix_rec[j])
        out[s0:s1] = o_s
        prefix_conv[j] = c_new
        prefix_rec[j] = r_new

    # Fork gather into dedicated branch slots (unless negative-control clobber mode is requested)
    if unsafe_inplace_clobber:
        for bi in range(n_br):
            s0, s1 = int(branch_cu[bi].item()), int(branch_cu[bi + 1].item())
            if s1 <= s0:
                continue
            parent = int(branch_h0[bi].item())
            o_s, c_new, r_new = _run_seq(s0, s1, prefix_conv[parent], prefix_rec[parent])
            out[s0:s1] = o_s
            prefix_conv[parent] = c_new
            prefix_rec[parent] = r_new
    else:
        br_conv = prefix_conv[branch_h0.long()]
        br_rec = prefix_rec[branch_h0.long()]
        for bi in range(n_br):
            s0, s1 = int(branch_cu[bi].item()), int(branch_cu[bi + 1].item())
            if s1 <= s0:
                continue
            o_s, _, _ = _run_seq(s0, s1, br_conv[bi], br_rec[bi])
            out[s0:s1] = o_s

    return out


# ---------------------------------------------------------------------------
# TPU JAX / Pallas custom ops (registered lazily via torch_tpu pallas.jax_op)
# ---------------------------------------------------------------------------

def jax_gdn_two_pass_while(
    qkv,
    b,
    a,
    conv_weight,
    a_log,
    dt_bias,
    prefix_cu,
    prefix_lens,
    n_prefixes,
    branch_cu,
    branch_lens,
    branch_h0,
    n_branches,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
):
    """Standalone zero-dep JAX `lax.while_loop` two-pass GDN (runs on TPU via `jax_op` and on `jax[cpu]`)."""
    import jax
    import jax.numpy as jnp
    from jax import lax

    CHUNK = 64
    key_dim = n_kq * d_k
    repeat_factor = n_v // n_kq
    scale = float(d_k ** -0.5)

    def _run_seq_while(qkv_p, b_p, a_p, w_c, neg_exp_a, dt_b, start, seq_len, init_conv, init_rec, out_buf):
        conv_dim = qkv_p.shape[1]
        idx_c = jnp.arange(CHUNK)
        strict_lower = idx_c[:, None] > idx_c[None, :]
        lower_incl = idx_c[:, None] >= idx_c[None, :]
        eye_c = jnp.eye(CHUNK, dtype=jnp.float32)

        def cond_fn(carry):
            off, _, _, _ = carry
            return off < seq_len

        def body_fn(carry):
            off, S, c_state, ob = carry
            valid = jnp.minimum(seq_len - off, CHUNK)

            raw_x = lax.dynamic_slice(qkv_p, (start + off, 0), (CHUNK, conv_dim))
            x_full = jnp.concatenate([c_state, raw_x], axis=0)
            acc = jnp.zeros((CHUNK, conv_dim), dtype=jnp.float32)
            for kk in range(kernel_size):
                acc = acc + x_full[kk: kk + CHUNK] * w_c[:, kk][None, :]
            qkv_c = jax.nn.silu(acc)
            new_c = lax.dynamic_slice(x_full, (valid, 0), (kernel_size - 1, conv_dim))

            q_s = qkv_c[:, :key_dim].reshape(CHUNK, n_kq, d_k)
            k_s = qkv_c[:, key_dim: 2 * key_dim].reshape(CHUNK, n_kq, d_k)
            v_s = qkv_c[:, 2 * key_dim:].reshape(CHUNK, n_v, d_v)
            if repeat_factor > 1:
                q_s = jnp.repeat(q_s, repeat_factor, axis=1)
                k_s = jnp.repeat(k_s, repeat_factor, axis=1)
            q_s = q_s * jax.lax.rsqrt(jnp.sum(q_s * q_s, axis=-1, keepdims=True) + 1e-6) * scale
            k_s = k_s * jax.lax.rsqrt(jnp.sum(k_s * k_s, axis=-1, keepdims=True) + 1e-6)

            b_c = jax.nn.sigmoid(lax.dynamic_slice(b_p, (start + off, 0), (CHUNK, n_v)))
            a_c = lax.dynamic_slice(a_p, (start + off, 0), (CHUNK, n_v))
            g_c = neg_exp_a * jax.nn.softplus(a_c + dt_b)

            m_tok = (idx_c < valid).astype(jnp.float32)
            g_c = g_c * m_tok[:, None]
            b_c = b_c * m_tok[:, None]

            qh = jnp.swapaxes(q_s, 0, 1)
            kh = jnp.swapaxes(k_s, 0, 1)
            vh = jnp.swapaxes(v_s, 0, 1)
            gh = jnp.swapaxes(g_c, 0, 1)
            bh = jnp.swapaxes(b_c, 0, 1)

            g_cum = jnp.cumsum(gh, axis=-1)
            g_diff = jnp.minimum(g_cum[:, :, None] - g_cum[:, None, :], 0.0)
            d_strict = jnp.where(strict_lower[None], jnp.exp(g_diff), 0.0)
            d_incl = jnp.where(lower_incl[None], jnp.exp(g_diff), 0.0)

            k_beta = kh * bh[:, :, None]
            v_beta = vh * bh[:, :, None]
            A = eye_c[None] + jnp.einsum("hid,hjd->hij", k_beta, kh) * d_strict
            rhs = jnp.concatenate([v_beta, k_beta * jnp.exp(g_cum)[:, :, None]], axis=-1)
            sol = jax.scipy.linalg.solve_triangular(A, rhs, lower=True, unit_diagonal=True)
            U = sol[:, :, :d_v]
            W = sol[:, :, d_v:]

            v_new = U - jnp.einsum("hid,hdm->him", W, S)
            q_dec = qh * jnp.exp(g_cum)[:, :, None]
            o_inter = jnp.einsum("hid,hdm->him", q_dec, S)
            qk = jnp.einsum("hid,hjd->hij", qh, kh) * d_incl
            o_intra = jnp.einsum("hij,hjm->him", qk, v_new)
            o_chunk = jnp.swapaxes(o_inter + o_intra, 0, 1)

            g_end = g_cum[:, jnp.maximum(valid - 1, 0)]
            k_sc = kh * jnp.exp(jnp.minimum(g_end[:, None] - g_cum, 0.0))[:, :, None] * m_tok[None, :, None]
            S_new = S * jnp.exp(g_end)[:, None, None] + jnp.einsum("hid,him->hdm", k_sc, v_new * m_tok[None, :, None])

            prev_slice = lax.dynamic_slice(ob, (start + off, 0, 0), (CHUNK, n_v, d_v))
            merged_chunk = jnp.where(idx_c[:, None, None] < valid, o_chunk.astype(ob.dtype), prev_slice)
            ob_new = lax.dynamic_update_slice(ob, merged_chunk, (start + off, 0, 0))
            return (off + CHUNK, S_new, new_c, ob_new)

        _, S_fin, c_fin, ob_fin = lax.while_loop(
            cond_fn, body_fn, (jnp.int32(0), init_rec, init_conv, out_buf)
        )
        return S_fin, c_fin, ob_fin

    T, conv_dim = qkv.shape
    p_max = prefix_lens.shape[0]
    pad_tail = CHUNK + kernel_size
    qkv_p = jnp.pad(qkv.astype(jnp.float32), ((0, pad_tail), (0, 0)))
    b_p = jnp.pad(b.astype(jnp.float32), ((0, pad_tail), (0, 0)))
    a_p = jnp.pad(a.astype(jnp.float32), ((0, pad_tail), (0, 0)))
    w_c = conv_weight[:, 0, :].astype(jnp.float32)
    neg_exp_a = -jnp.exp(a_log.astype(jnp.float32))[None, :]
    dt_b = dt_bias.astype(jnp.float32)[None, :]

    zero_conv = jnp.zeros((kernel_size - 1, conv_dim), dtype=jnp.float32)
    zero_rec = jnp.zeros((n_v, d_k, d_v), dtype=jnp.float32)
    pre_conv_all = jnp.zeros((p_max, kernel_size - 1, conv_dim), dtype=jnp.float32)
    pre_rec_all = jnp.zeros((p_max, n_v, d_k, d_v), dtype=jnp.float32)
    out_buf = jnp.zeros((T + pad_tail, n_v, d_v), dtype=qkv.dtype)

    def pre_cond(carry):
        return carry[0] < n_prefixes[0]

    def pre_body(carry):
        j, ob, pc_all, pr_all = carry
        s0 = prefix_cu[j]
        slen = prefix_lens[j]
        S_f, c_f, ob = _run_seq_while(qkv_p, b_p, a_p, w_c, neg_exp_a, dt_b, s0, slen, zero_conv, zero_rec, ob)
        pc_all = pc_all.at[j].set(c_f)
        pr_all = pr_all.at[j].set(S_f)
        return (j + 1, ob, pc_all, pr_all)

    _, out_buf, pre_conv_all, pre_rec_all = lax.while_loop(
        pre_cond, pre_body, (jnp.int32(0), out_buf, pre_conv_all, pre_rec_all)
    )

    def br_cond(carry):
        return carry[0] < n_branches[0]

    def br_body(carry):
        bi, ob = carry
        s0 = branch_cu[bi]
        slen = branch_lens[bi]
        parent = branch_h0[bi]
        _, _, ob = _run_seq_while(
            qkv_p, b_p, a_p, w_c, neg_exp_a, dt_b, s0, slen,
            pre_conv_all[parent], pre_rec_all[parent], ob,
        )
        return (bi + 1, ob)

    _, out_buf = lax.while_loop(br_cond, br_body, (jnp.int32(0), out_buf))
    return out_buf[:T]


def _get_tpu_gdn_op(n_kq: int, n_v: int, d_k: int, d_v: int, kernel_size: int, use_pallas_v3: bool) -> Callable:
    key = (n_kq, n_v, d_k, d_v, kernel_size, use_pallas_v3)
    if key in _OP_CACHE:
        return _OP_CACHE[key]
    with _OP_LOCK:
        if key in _OP_CACHE:
            return _OP_CACHE[key]

        import jax
        import jax.numpy as jnp
        from jax import lax
        from torch_tpu._internal import pallas

        if use_pallas_v3:
            import inspect
            from vllm_torchtpu.kernels.gdn.v3 import wrapper as gdn_v3_wrapper

            sig_params = set(inspect.signature(gdn_v3_wrapper.fused_conv1d_gdn).parameters)
            use_states_tuple = "states" in sig_params
            extra_kw = {"prefill_only": True} if "prefill_only" in sig_params else {}

            def _call_gdn_v3(qkv, b, a, c_st, r_st, conv_w, a_log, dt_bias, cu, st_idx, dist, slens):
                if use_states_tuple:
                    return gdn_v3_wrapper.fused_conv1d_gdn(
                        qkv=qkv, b=b, a=a, states=(c_st, r_st),
                        conv_weight=conv_w, conv_bias=None, a_log=a_log, dt_bias=dt_bias,
                        query_start_loc=cu, state_indices=st_idx, distribution=dist, seq_lens=slens,
                        n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, kernel_size=kernel_size,
                        zero_initialize_out=True, **extra_kw,
                    )
                return gdn_v3_wrapper.fused_conv1d_gdn(
                    qkv=qkv, b=b, a=a, conv_state=c_st, recurrent_state=r_st,
                    conv_weight=conv_w, conv_bias=None, a_log=a_log, dt_bias=dt_bias,
                    query_start_loc=cu, state_indices=st_idx, distribution=dist, seq_lens=slens,
                    n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, kernel_size=kernel_size,
                    zero_initialize_out=True,
                )

            def _jax_gdn_two_pass(
                qkv, b, a, conv_weight, a_log, dt_bias,
                prefix_cu, prefix_lens, n_prefixes,
                branch_cu, branch_lens, branch_h0, n_branches,
            ):
                T, conv_dim = qkv.shape
                p_max = prefix_lens.shape[0]
                b_max = branch_lens.shape[0]
                # Slot 0 is the null block per vllm-torchtpu GDN v3 convention; valid slots are 1..p_max / 1..b_max
                zero_conv = jnp.zeros((p_max + 1, kernel_size - 1, conv_dim), dtype=jnp.float32)
                zero_rec = jnp.zeros((p_max + 1, n_v, d_k, d_v), dtype=jnp.float32)

                # Pass 1: Prefixes (all prefill PER_SEQ mode, seq_lens == query_lens -> fresh zero init)
                pre_dist = jnp.array([0, 0, n_prefixes[0]], dtype=jnp.int32)
                pre_state_idx = jnp.arange(1, p_max + 1, dtype=jnp.int32)
                (pre_conv, pre_rec), out_pre = _call_gdn_v3(
                    qkv, b, a, zero_conv, zero_rec, conv_weight, a_log, dt_bias,
                    prefix_cu, pre_state_idx, pre_dist, prefix_lens,
                )

                # Pass 2: Branches — guard with lax.cond so n_branches==0 (isolated Q=1 requests)
                # never launches Pallas GDN v3 with 0 tiles!
                def _run_branches(_):
                    parent_slots = branch_h0 + 1
                    br_conv_init = jnp.concatenate(
                        [jnp.zeros((1, kernel_size - 1, conv_dim), dtype=pre_conv.dtype), pre_conv[parent_slots]], axis=0
                    )
                    br_rec_init = jnp.concatenate(
                        [jnp.zeros((1, n_v, d_k, d_v), dtype=pre_rec.dtype), pre_rec[parent_slots]], axis=0
                    )
                    br_dist = jnp.array([0, 0, n_branches[0]], dtype=jnp.int32)
                    br_state_idx = jnp.arange(1, b_max + 1, dtype=jnp.int32)
                    # seq_lens > query_lens forces has_initial_state = True on active branch slots
                    br_seq_lens = jnp.where(branch_lens > 0, branch_lens + 1, 0)
                    _, ob = _call_gdn_v3(
                        qkv, b, a, br_conv_init, br_rec_init, conv_weight, a_log, dt_bias,
                        branch_cu, br_state_idx, br_dist, br_seq_lens,
                    )
                    return ob

                out_br = lax.cond(
                    n_branches[0] > 0,
                    _run_branches,
                    lambda _: jnp.zeros_like(out_pre),
                    None,
                )

                prefix_end = prefix_cu[n_prefixes[0]]
                pos = jnp.arange(T, dtype=jnp.int32)[:, None]
                merged = jnp.where(pos < prefix_end, out_pre, out_br)
                return merged.reshape(T, n_v, d_v).astype(qkv.dtype)

            op_name = f"pallas::flide_gdn_v3_{n_kq}_{n_v}_{d_k}_{d_v}_{kernel_size}"
        else:
            def _jax_gdn_two_pass(
                qkv, b, a, conv_weight, a_log, dt_bias,
                prefix_cu, prefix_lens, n_prefixes,
                branch_cu, branch_lens, branch_h0, n_branches,
            ):
                return jax_gdn_two_pass_while(
                    qkv, b, a, conv_weight, a_log, dt_bias,
                    prefix_cu, prefix_lens, n_prefixes,
                    branch_cu, branch_lens, branch_h0, n_branches,
                    n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, kernel_size=kernel_size,
                )

            op_name = f"pallas::flide_gdn_scan_{n_kq}_{n_v}_{d_k}_{d_v}_{kernel_size}"

        _jax_gdn_two_pass.__annotations__ = {
            "qkv": jax.Array,
            "b": jax.Array,
            "a": jax.Array,
            "conv_weight": jax.Array,
            "a_log": jax.Array,
            "dt_bias": jax.Array,
            "prefix_cu": jax.Array,
            "prefix_lens": jax.Array,
            "n_prefixes": jax.Array,
            "branch_cu": jax.Array,
            "branch_lens": jax.Array,
            "branch_h0": jax.Array,
            "n_branches": jax.Array,
            "return": jax.Array,
        }
        op = pallas.jax_op(op_name, _jax_gdn_two_pass)

        def _fake(qkv, *args):
            del args
            return torch.empty(qkv.shape[0], n_v, d_v, dtype=qkv.dtype, device=qkv.device)

        op.register_fake(_fake)
        if use_pallas_v3:
            _VLLM_V3_OP_IDS.add(id(op))
        _OP_CACHE[key] = op
        return op


def get_tpu_gdn_op(n_kq: int, n_v: int, d_k: int, d_v: int, kernel_size: int, use_pallas_v3: bool) -> Callable:
    return _get_tpu_gdn_op(n_kq, n_v, d_k, d_v, kernel_size, use_pallas_v3)


def gdn_flat_two_pass(
    qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    prefix_cu: torch.Tensor,
    prefix_lens: torch.Tensor,
    n_prefixes: torch.Tensor,
    branch_cu: torch.Tensor,
    branch_lens: torch.Tensor,
    branch_h0: torch.Tensor,
    n_branches: torch.Tensor,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    *,
    tpu_op: Callable | None = None,
) -> torch.Tensor:
    """Two-pass fork-safe GDN + Conv1D on a flat token stream `[T, conv_dim]` -> `[T, n_v, d_v]`."""
    if is_tpu_device(qkv.device):
        if conv_bias is not None:
            raise ValueError("TPU GDN kernels do not support non-None conv_bias")
        T_tok = int(qkv.shape[0])
        op = tpu_op
        if T_tok > _VLLM_GDN_V3_MAX_TOKENS and (op is None or id(op) in _VLLM_V3_OP_IDS):
            # Bypass vllm_torchtpu pallas_v3 when T > 32768 to avoid 1 MiB TPU SMEM OOM.
            op = _get_tpu_gdn_op(n_kq, n_v, d_k, d_v, int(conv_weight.shape[-1]), False)
        elif op is None:
            use_pallas = has_vllm_torchtpu_gdn() and (T_tok <= _VLLM_GDN_V3_MAX_TOKENS)
            op = _get_tpu_gdn_op(n_kq, n_v, d_k, d_v, int(conv_weight.shape[-1]), use_pallas)
        return op(
            qkv, b, a, conv_weight, a_log, dt_bias,
            prefix_cu, prefix_lens, n_prefixes,
            branch_cu, branch_lens, branch_h0, n_branches,
        )
    return _gdn_flat_two_pass_cpu(
        qkv, b, a, conv_weight, conv_bias, a_log, dt_bias,
        prefix_cu, prefix_lens, n_prefixes,
        branch_cu, branch_lens, branch_h0, n_branches,
        n_kq, n_v, d_k, d_v,
    )


# ---------------------------------------------------------------------------
# Workstream 2C: Multi-level tree GDN with read-only parent slot indexing,
# leaf `skip_writeback` (eliminates B_MAX=256 gather), and mid-loop snapshots.
# ---------------------------------------------------------------------------

from dataclasses import dataclass
from typing import Any, Sequence

_TREE_OP_CACHE: dict = {}
_TREE_OP_LOCK = threading.Lock()


@dataclass(frozen=True)
class GdnTreeLevelSpec:
    """Descriptor for one depth level of a multi-level prefix tree GDN pass."""

    seg_cu: torch.Tensor                 # [S_MAX + 1] int32
    seg_lens: torch.Tensor               # [S_MAX] int32
    n_segs: torch.Tensor | int           # scalar or [1] int32
    read_state_indices: torch.Tensor     # [S_MAX] int32 (0 = fresh zero, >0 = read-only parent slot)
    write_state_indices: torch.Tensor    # [S_MAX] int32 (0 = no writeback / dump)
    skip_writeback: torch.Tensor | None = None  # [S_MAX] bool (True for leaves -> zero state writeback)
    snapshot_every: int = 0              # 0 or positive multiple of 128
    snapshot_slots: torch.Tensor | None = None  # [S_MAX, max_snaps] int32 (0 = skip)


def has_vllm_torchtpu_gdn_state_indexed(v3_fn: Callable | None = None) -> bool:
    """Detect whether an upstream `vllm_torchtpu` GDN v3 kernel supports read/write state indexing."""
    fn = v3_fn
    if fn is None:
        try:
            from vllm_torchtpu.kernels.gdn.v3 import wrapper as gdn_v3_wrapper
        except Exception:
            return False
        fn = getattr(gdn_v3_wrapper, "fused_conv1d_gdn", None)
    if fn is None or not callable(fn):
        return False
    try:
        params = set(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return False
    has_rw = (
        {"read_state_indices", "write_state_indices"} <= params
        or {"initial_state_indices", "output_state_indices"} <= params
    )
    return bool(has_rw)


def _validate_tree_level_args(
    snapshot_every: int,
    mark_dtype: str,
) -> tuple[int, str, torch.dtype]:
    snap = int(snapshot_every)
    if snap < 0 or (snap > 0 and snap % 128 != 0):
        raise ValueError(f"snapshot_every must be 0 or a positive multiple of 128, got {snapshot_every}")
    md = str(mark_dtype).strip().lower()
    if md not in ("fp32", "bf16"):
        raise ValueError(f"mark_dtype must be 'fp32' or 'bf16', got {mark_dtype!r}")
    torch_md = torch.float32 if md == "fp32" else torch.bfloat16
    return snap, md, torch_md


def _gdn_tree_level_step_cpu(
    qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_pool: torch.Tensor,
    rec_pool: torch.Tensor,
    seg_cu: torch.Tensor,
    seg_lens: torch.Tensor,
    n_segs: torch.Tensor | int,
    read_state_indices: torch.Tensor,
    write_state_indices: torch.Tensor,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    *,
    skip_writeback: torch.Tensor | None = None,
    snapshot_every: int = 0,
    snapshot_slots: torch.Tensor | None = None,
    mark_dtype: str = "fp32",
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU PyTorch tree-level GDN with read-only parent indexing, leaf skip_writeback, and snapshots."""
    snap_every, md, mark_torch_dtype = _validate_tree_level_args(snapshot_every, mark_dtype)
    if md == "fp32" and rec_pool.dtype != torch.float32:
        raise ValueError(f"mark_dtype='fp32' requires float32 rec_pool, got {rec_pool.dtype}")
    T, conv_dim = qkv.shape
    K = int(conv_weight.shape[-1])
    key_dim = n_kq * d_k
    repeat_factor = n_v // n_kq
    chunk_size = 64

    n_active = int(n_segs.item()) if isinstance(n_segs, torch.Tensor) else int(n_segs)
    out_buf = torch.zeros(T, n_v, d_v, dtype=qkv.dtype, device=qkv.device) if out is None else out
    if n_active <= 0:
        return out_buf, conv_pool, rec_pool

    # Guard bounds, duplicate non-zero writes, and writeback/snapshot clobbering of active read slots
    pool_size = min(int(conv_pool.shape[0]), int(rec_pool.shape[0]))
    read_counts: dict[int, int] = {}
    for i in range(n_active):
        if int(seg_lens[i].item()) <= 0:
            continue
        r_idx = int(read_state_indices[i].item())
        if r_idx < 0 or r_idx >= pool_size:
            raise IndexError(f"read_state_indices[{i}]={r_idx} out of bounds [0, {pool_size})")
        if r_idx > 0:
            read_counts[r_idx] = read_counts.get(r_idx, 0) + 1

    max_snaps = int(snapshot_slots.shape[1]) if (snap_every > 0 and snapshot_slots is not None) else 0
    seen_writes: set[int] = set()
    for i in range(n_active):
        if int(seg_lens[i].item()) <= 0:
            continue
        skip_i = bool(skip_writeback[i].item()) if skip_writeback is not None else False
        w_idx = int(write_state_indices[i].item())
        r_idx = int(read_state_indices[i].item())
        if not skip_i:
            if w_idx < 0 or w_idx >= pool_size:
                raise IndexError(f"write_state_indices[{i}]={w_idx} out of bounds [0, {pool_size})")
            if w_idx > 0:
                if w_idx in seen_writes:
                    raise ValueError(f"duplicate non-zero write_state_indices[{i}]={w_idx}")
                seen_writes.add(w_idx)
                allowed_reads = 1 if w_idx == r_idx else 0
                if read_counts.get(w_idx, 0) > allowed_reads:
                    raise ValueError(
                        f"write_state_indices[{i}]={w_idx} overlaps an active read_state_indices parent slot"
                    )
        if snap_every > 0 and max_snaps > 0:
            for k in range(max_snaps):
                snap_slot = int(snapshot_slots[i, k].item())
                if snap_slot < 0 or snap_slot >= pool_size:
                    raise IndexError(f"snapshot_slots[{i}, {k}]={snap_slot} out of bounds [0, {pool_size})")
                if snap_slot > 0:
                    allowed_reads = 1 if snap_slot == r_idx else 0
                    if read_counts.get(snap_slot, 0) > allowed_reads:
                        raise ValueError(
                            f"snapshot_slots[{i}, {k}]={snap_slot} overlaps an active read_state_indices parent slot"
                        )

    zero_conv = torch.zeros(K - 1, conv_dim, dtype=torch.float32, device=qkv.device)
    zero_rec = torch.zeros(n_v, d_k, d_v, dtype=torch.float32, device=qkv.device)

    for i in range(n_active):
        slen = int(seg_lens[i].item())
        if slen <= 0:
            continue
        s0 = int(seg_cu[i].item())
        r_idx = int(read_state_indices[i].item())
        w_idx = int(write_state_indices[i].item())
        skip_i = bool(skip_writeback[i].item()) if skip_writeback is not None else False

        # Read-only parent indexing: never allocates a B_MAX=256 gather tensor!
        c_state = zero_conv if r_idx == 0 else conv_pool[r_idx].float()
        rec_state = zero_rec if r_idx == 0 else rec_pool[r_idx].float()

        off = 0
        while off < slen:
            valid = min(chunk_size, slen - off)
            seg_qkv = qkv[s0 + off : s0 + off + valid]
            qkv_c, c_state = _causal_conv1d_single_seq_torch(seg_qkv, conv_weight, conv_bias, c_state)

            q_s = qkv_c[:, :key_dim].view(valid, n_kq, d_k)
            k_s = qkv_c[:, key_dim : 2 * key_dim].view(valid, n_kq, d_k)
            v_s = qkv_c[:, 2 * key_dim :].view(valid, n_v, d_v).float()
            if repeat_factor > 1:
                q_s = q_s.repeat_interleave(repeat_factor, dim=1)
                k_s = k_s.repeat_interleave(repeat_factor, dim=1)
            q_s = _l2_normalize_torch(q_s)
            k_s = _l2_normalize_torch(k_s)

            beta_s = torch.sigmoid(b[s0 + off : s0 + off + valid].float())
            g_s = -torch.exp(a_log.float()).unsqueeze(0) * F.softplus(
                a[s0 + off : s0 + off + valid].float() + dt_bias.float().unsqueeze(0)
            )
            o_chunk, rec_state = _chunked_gdn_single_seq_torch(
                q_s, k_s, v_s, g_s, beta_s, rec_state, chunk_size=chunk_size
            )
            out_buf[s0 + off : s0 + off + valid] = o_chunk.to(out_buf.dtype)

            off += valid
            # Periodic mid-loop snapshot at exact multiples of `snapshot_every` (multiple of 128)
            if snap_every > 0 and max_snaps > 0 and valid == chunk_size and (off % snap_every == 0):
                snap_k = (off // snap_every) - 1
                if snap_k < max_snaps:
                    snap_slot = int(snapshot_slots[i, snap_k].item())
                    if snap_slot > 0:
                        conv_pool[snap_slot].copy_(c_state.to(conv_pool.dtype))
                        rec_pool[snap_slot].copy_(rec_state.to(mark_torch_dtype).to(rec_pool.dtype))

        if not skip_i and w_idx > 0:
            conv_pool[w_idx].copy_(c_state.to(conv_pool.dtype))
            rec_pool[w_idx].copy_(rec_state.to(mark_torch_dtype).to(rec_pool.dtype))

    return out_buf, conv_pool, rec_pool


def jax_gdn_tree_level_step_while(
    qkv,
    b,
    a,
    conv_weight,
    a_log,
    dt_bias,
    conv_pool,
    rec_pool,
    seg_cu,
    seg_lens,
    n_segs,
    read_state_indices,
    write_state_indices,
    skip_writeback,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    snapshot_every: int = 0,
    snapshot_slots=None,
    mark_dtype: str = "fp32",
    out_init=None,
):
    """Standalone JAX `lax.while_loop` tree-level GDN with parent-indexed reads, leaf skip_writeback, and snapshots."""
    import jax
    import jax.numpy as jnp
    from jax import lax

    snap_every, md, _ = _validate_tree_level_args(snapshot_every, mark_dtype)
    if md == "fp32" and rec_pool.dtype != jnp.float32:
        raise ValueError(f"mark_dtype='fp32' requires float32 rec_pool, got {rec_pool.dtype}")
    mark_jnp_dtype = jnp.float32 if md == "fp32" else jnp.bfloat16

    CHUNK = 64
    key_dim = n_kq * d_k
    repeat_factor = n_v // n_kq
    scale = float(d_k ** -0.5)

    T, conv_dim = qkv.shape
    pad_tail = CHUNK + kernel_size
    qkv_p = jnp.pad(qkv.astype(jnp.float32), ((0, pad_tail), (0, 0)))
    b_p = jnp.pad(b.astype(jnp.float32), ((0, pad_tail), (0, 0)))
    a_p = jnp.pad(a.astype(jnp.float32), ((0, pad_tail), (0, 0)))
    w_c = conv_weight[:, 0, :].astype(jnp.float32)
    neg_exp_a = -jnp.exp(a_log.astype(jnp.float32))[None, :]
    dt_b = dt_bias.astype(jnp.float32)[None, :]

    zero_conv = jnp.zeros((kernel_size - 1, conv_dim), dtype=jnp.float32)
    zero_rec = jnp.zeros((n_v, d_k, d_v), dtype=jnp.float32)
    if out_init is None:
        out_buf = jnp.zeros((T + pad_tail, n_v, d_v), dtype=qkv.dtype)
    else:
        out_buf = jnp.pad(out_init.astype(qkv.dtype), ((0, pad_tail), (0, 0), (0, 0)))

    idx_c = jnp.arange(CHUNK)
    strict_lower = idx_c[:, None] > idx_c[None, :]
    lower_incl = idx_c[:, None] >= idx_c[None, :]
    eye_c = jnp.eye(CHUNK, dtype=jnp.float32)

    has_snaps = snap_every > 0 and snapshot_slots is not None and int(snapshot_slots.shape[1]) > 0
    max_snaps = int(snapshot_slots.shape[1]) if has_snaps else 0
    snap_slots_arr = snapshot_slots if has_snaps else jnp.zeros((seg_lens.shape[0], 1), dtype=jnp.int32)

    def _run_seg(seg_i, start, seq_len, init_c, init_r, ob, c_pool, r_pool):
        def cond_fn(carry):
            return carry[0] < seq_len

        def body_fn(carry):
            off, S, c_st, ob_cur, cp_cur, rp_cur = carry
            valid = jnp.minimum(seq_len - off, CHUNK)

            raw_x = lax.dynamic_slice(qkv_p, (start + off, 0), (CHUNK, conv_dim))
            x_full = jnp.concatenate([c_st, raw_x], axis=0)
            acc = jnp.zeros((CHUNK, conv_dim), dtype=jnp.float32)
            for kk in range(kernel_size):
                acc = acc + x_full[kk : kk + CHUNK] * w_c[:, kk][None, :]
            qkv_c = jax.nn.silu(acc)
            new_c = lax.dynamic_slice(x_full, (valid, 0), (kernel_size - 1, conv_dim))

            q_s = qkv_c[:, :key_dim].reshape(CHUNK, n_kq, d_k)
            k_s = qkv_c[:, key_dim : 2 * key_dim].reshape(CHUNK, n_kq, d_k)
            v_s = qkv_c[:, 2 * key_dim :].reshape(CHUNK, n_v, d_v)
            if repeat_factor > 1:
                q_s = jnp.repeat(q_s, repeat_factor, axis=1)
                k_s = jnp.repeat(k_s, repeat_factor, axis=1)
            q_s = q_s * jax.lax.rsqrt(jnp.sum(q_s * q_s, axis=-1, keepdims=True) + 1e-6) * scale
            k_s = k_s * jax.lax.rsqrt(jnp.sum(k_s * k_s, axis=-1, keepdims=True) + 1e-6)

            b_c = jax.nn.sigmoid(lax.dynamic_slice(b_p, (start + off, 0), (CHUNK, n_v)))
            a_c = lax.dynamic_slice(a_p, (start + off, 0), (CHUNK, n_v))
            g_c = neg_exp_a * jax.nn.softplus(a_c + dt_b)

            m_tok = (idx_c < valid).astype(jnp.float32)
            g_c = g_c * m_tok[:, None]
            b_c = b_c * m_tok[:, None]

            qh = jnp.swapaxes(q_s, 0, 1)
            kh = jnp.swapaxes(k_s, 0, 1)
            vh = jnp.swapaxes(v_s, 0, 1)
            gh = jnp.swapaxes(g_c, 0, 1)
            bh = jnp.swapaxes(b_c, 0, 1)

            g_cum = jnp.cumsum(gh, axis=-1)
            g_diff = jnp.minimum(g_cum[:, :, None] - g_cum[:, None, :], 0.0)
            d_strict = jnp.where(strict_lower[None], jnp.exp(g_diff), 0.0)
            d_incl = jnp.where(lower_incl[None], jnp.exp(g_diff), 0.0)

            k_beta = kh * bh[:, :, None]
            v_beta = vh * bh[:, :, None]
            A = eye_c[None] + jnp.einsum("hid,hjd->hij", k_beta, kh) * d_strict
            rhs = jnp.concatenate([v_beta, k_beta * jnp.exp(g_cum)[:, :, None]], axis=-1)
            sol = jax.scipy.linalg.solve_triangular(A, rhs, lower=True, unit_diagonal=True)
            U = sol[:, :, :d_v]
            W = sol[:, :, d_v:]

            v_new = U - jnp.einsum("hid,hdm->him", W, S)
            q_dec = qh * jnp.exp(g_cum)[:, :, None]
            o_inter = jnp.einsum("hid,hdm->him", q_dec, S)
            qk = jnp.einsum("hid,hjd->hij", qh, kh) * d_incl
            o_intra = jnp.einsum("hij,hjm->him", qk, v_new)
            o_chunk = jnp.swapaxes(o_inter + o_intra, 0, 1)

            g_end = g_cum[:, jnp.maximum(valid - 1, 0)]
            k_sc = kh * jnp.exp(jnp.minimum(g_end[:, None] - g_cum, 0.0))[:, :, None] * m_tok[None, :, None]
            S_new = S * jnp.exp(g_end)[:, None, None] + jnp.einsum("hid,him->hdm", k_sc, v_new * m_tok[None, :, None])

            prev_slice = lax.dynamic_slice(ob_cur, (start + off, 0, 0), (CHUNK, n_v, d_v))
            merged_chunk = jnp.where(idx_c[:, None, None] < valid, o_chunk.astype(ob_cur.dtype), prev_slice)
            ob_new = lax.dynamic_update_slice(ob_cur, merged_chunk, (start + off, 0, 0))

            next_off = off + valid
            if has_snaps:
                is_snap_boundary = (valid == CHUNK) & ((next_off % snap_every) == 0)
                snap_k = jnp.minimum(jnp.maximum((next_off // snap_every) - 1, 0), max_snaps - 1)
                snap_slot = snap_slots_arr[seg_i, snap_k]
                do_snap = is_snap_boundary & ((next_off // snap_every) <= max_snaps) & (snap_slot > 0)

                def _write_snap(pools):
                    cp, rp = pools
                    cp = cp.at[snap_slot].set(new_c.astype(cp.dtype))
                    rp = rp.at[snap_slot].set(S_new.astype(mark_jnp_dtype).astype(rp.dtype))
                    return (cp, rp)

                cp_cur, rp_cur = lax.cond(do_snap, _write_snap, lambda p: p, (cp_cur, rp_cur))

            return (next_off, S_new, new_c, ob_new, cp_cur, rp_cur)

        _, S_fin, c_fin, ob_fin, cp_fin, rp_fin = lax.while_loop(
            cond_fn, body_fn, (jnp.int32(0), init_r, init_c, ob, c_pool, r_pool)
        )
        return S_fin, c_fin, ob_fin, cp_fin, rp_fin

    n_active = n_segs[0] if getattr(n_segs, "ndim", 0) > 0 else jnp.int32(n_segs)

    def seg_cond(carry):
        return carry[0] < n_active

    def seg_body(carry):
        si, ob_cur, cp_cur, rp_cur = carry
        s0 = seg_cu[si]
        slen = seg_lens[si]
        r_idx = read_state_indices[si]
        w_idx = write_state_indices[si]
        skip_i = skip_writeback[si]

        init_c = jnp.where(r_idx > 0, cp_cur[r_idx].astype(jnp.float32), zero_conv)
        init_r = jnp.where(r_idx > 0, rp_cur[r_idx].astype(jnp.float32), zero_rec)

        S_f, c_f, ob_cur, cp_cur, rp_cur = _run_seg(si, s0, slen, init_c, init_r, ob_cur, cp_cur, rp_cur)

        do_write = (slen > 0) & (~skip_i) & (w_idx > 0)

        def _write_final(pools):
            cp, rp = pools
            cp = cp.at[w_idx].set(c_f.astype(cp.dtype))
            rp = rp.at[w_idx].set(S_f.astype(mark_jnp_dtype).astype(rp.dtype))
            return (cp, rp)

        cp_cur, rp_cur = lax.cond(do_write, _write_final, lambda p: p, (cp_cur, rp_cur))
        return (si + 1, ob_cur, cp_cur, rp_cur)

    _, out_buf, conv_pool_out, rec_pool_out = lax.while_loop(
        seg_cond, seg_body, (jnp.int32(0), out_buf, conv_pool, rec_pool)
    )
    return out_buf[:T], conv_pool_out, rec_pool_out


def _get_tpu_gdn_tree_level_op(
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    snapshot_every: int,
    mark_dtype: str,
    use_v3_state_indexed: bool,
    *,
    donate_pools: bool = False,
) -> Callable:
    key = (n_kq, n_v, d_k, d_v, kernel_size, snapshot_every, mark_dtype, use_v3_state_indexed, bool(donate_pools))
    if key in _TREE_OP_CACHE:
        return _TREE_OP_CACHE[key]
    with _TREE_OP_LOCK:
        if key in _TREE_OP_CACHE:
            return _TREE_OP_CACHE[key]

        import jax
        import jax.numpy as jnp
        from torch_tpu._internal import pallas

        if use_v3_state_indexed and snapshot_every == 0:
            from vllm_torchtpu.kernels.gdn.v3 import wrapper as gdn_v3_wrapper

            fn = gdn_v3_wrapper.fused_conv1d_gdn
            sig = inspect.signature(fn)
            params = set(sig.parameters)
            has_varkw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

            def _jax_tree_v3(
                qkv, b, a, conv_weight, a_log, dt_bias,
                conv_pool, rec_pool, seg_cu, seg_lens, n_segs,
                read_state_indices, write_state_indices, skip_writeback,
                snapshot_slots, out_init,
            ):
                del snapshot_slots
                from jax import lax

                if mark_dtype == "fp32" and rec_pool.dtype != jnp.float32:
                    raise ValueError(f"mark_dtype='fp32' requires float32 rec_pool, got {rec_pool.dtype}")

                n_active = n_segs[0] if getattr(n_segs, "ndim", 0) > 0 else jnp.int32(n_segs)
                out_base = out_init.astype(qkv.dtype)

                def _run_v3(pools):
                    cp_in, rp_in = pools
                    dist = jnp.array([0, 0, n_active], dtype=jnp.int32)
                    eff_write = jnp.where(skip_writeback, jnp.int32(0), write_state_indices)
                    cand: dict[str, Any] = {
                        "qkv": qkv, "b": b, "a": a,
                        "conv_weight": conv_weight, "conv_bias": None,
                        "a_log": a_log, "dt_bias": dt_bias,
                        "query_start_loc": seg_cu,
                        "distribution": dist,
                        "seq_lens": jnp.where((read_state_indices > 0) & (seg_lens > 0), seg_lens + 1, seg_lens),
                        "n_kq": n_kq, "n_v": n_v, "d_k": d_k, "d_v": d_v,
                        "kernel_size": kernel_size,
                        "prefill_only": True,
                        "zero_initialize_out": True,
                        "n_segs": n_segs,
                    }
                    kw = {k: v for k, v in cand.items() if (k in params or has_varkw)}
                    if "states" in params:
                        kw["states"] = (cp_in, rp_in)
                    else:
                        kw["conv_state"] = cp_in
                        kw["recurrent_state"] = rp_in
                    if "read_state_indices" in params:
                        kw["read_state_indices"] = read_state_indices
                        kw["write_state_indices"] = eff_write
                    else:
                        kw["initial_state_indices"] = read_state_indices
                        kw["output_state_indices"] = eff_write
                    if "skip_writeback" in params:
                        kw["skip_writeback"] = skip_writeback
                    (cp_out, rp_out), out = fn(**kw)
                    if mark_dtype == "bf16" and rp_out.dtype != jnp.bfloat16:
                        rp_out = rp_out.astype(jnp.bfloat16).astype(rp_in.dtype)
                    out_3d = out.reshape(qkv.shape[0], n_v, d_v).astype(qkv.dtype)
                    tok_idx = jnp.arange(qkv.shape[0], dtype=jnp.int32)
                    in_span = (tok_idx >= seg_cu[0]) & (tok_idx < seg_cu[n_active])
                    merged_out = jnp.where(in_span[:, None, None], out_3d, out_base)
                    return merged_out, cp_out, rp_out

                return lax.cond(
                    n_active > 0,
                    _run_v3,
                    lambda pools: (out_base, pools[0], pools[1]),
                    (conv_pool, rec_pool),
                )

            core_fn = _jax_tree_v3
            op_name = f"pallas::flide_gdn_tree_v3_{n_kq}_{n_v}_{d_k}_{d_v}_{kernel_size}_{mark_dtype}"
        else:
            fn = None
            def _jax_tree_while(
                qkv, b, a, conv_weight, a_log, dt_bias,
                conv_pool, rec_pool, seg_cu, seg_lens, n_segs,
                read_state_indices, write_state_indices, skip_writeback,
                snapshot_slots, out_init,
            ):
                return jax_gdn_tree_level_step_while(
                    qkv, b, a, conv_weight, a_log, dt_bias,
                    conv_pool, rec_pool, seg_cu, seg_lens, n_segs,
                    read_state_indices, write_state_indices, skip_writeback,
                    n_kq=n_kq, n_v=n_v, d_k=d_k, d_v=d_v, kernel_size=kernel_size,
                    snapshot_every=snapshot_every,
                    snapshot_slots=snapshot_slots if snapshot_every > 0 else None,
                    mark_dtype=mark_dtype,
                    out_init=out_init,
                )

            core_fn = _jax_tree_while
            op_name = f"pallas::flide_gdn_tree_while_{n_kq}_{n_v}_{d_k}_{d_v}_{kernel_size}_{snapshot_every}_{mark_dtype}"

        core_fn.__annotations__ = {
            "qkv": jax.Array,
            "b": jax.Array,
            "a": jax.Array,
            "conv_weight": jax.Array,
            "a_log": jax.Array,
            "dt_bias": jax.Array,
            "conv_pool": jax.Array,
            "rec_pool": jax.Array,
            "seg_cu": jax.Array,
            "seg_lens": jax.Array,
            "n_segs": jax.Array,
            "read_state_indices": jax.Array,
            "write_state_indices": jax.Array,
            "skip_writeback": jax.Array,
            "snapshot_slots": jax.Array,
            "out_init": jax.Array,
            "return": tuple[jax.Array, jax.Array, jax.Array],
        }
        jax_op_kw: dict[str, Any] = {}
        try:
            jax_op_params = inspect.signature(pallas.jax_op).parameters
        except (TypeError, ValueError):
            jax_op_params = {}
        if donate_pools and "donate_argnums" in jax_op_params:
            # Arg indices 6 (conv_pool) and 7 (rec_pool).
            # Only donate inside compiled graphs (never on eager calls where .copy_() reads the pool back),
            # and skip donation into lax.cond for already-jitted v3 kernels.
            is_jitted_v3 = fn is not None and (hasattr(fn, "lower") or hasattr(fn, "_fun"))
            if not is_jitted_v3:
                jax_op_kw["donate_argnums"] = (6, 7)
        if donate_pools:
            op_name = f"{op_name}_donated"
        op = pallas.jax_op(op_name, core_fn, **jax_op_kw)

        def _fake(qkv, b, a, conv_weight, a_log, dt_bias, conv_pool, rec_pool, *rest):
            del b, a, conv_weight, a_log, dt_bias, rest
            return (
                torch.empty(qkv.shape[0], n_v, d_v, dtype=qkv.dtype, device=qkv.device),
                torch.empty_like(conv_pool),
                torch.empty_like(rec_pool),
            )

        op.register_fake(_fake)
        _TREE_OP_CACHE[key] = op
        return op


def get_tpu_gdn_tree_level_op(
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    *,
    snapshot_every: int = 0,
    mark_dtype: str = "fp32",
    use_v3_state_indexed: bool | None = None,
    donate_pools: bool = False,
    backend: str | None = None,
    head_group: int | None = None,
) -> Callable:
    """Register and cache a TPU `pallas.jax_op` for tree-level GDN (`donate_pools=True` for compiled graphs only).

    Defaults to `flide_torchtpu`'s self-contained Mosaic Pallas kernel (`backend="pallas"`,
    zero `vllm_torchtpu` dependency). Pass `backend="while_ref"` for the pure-JAX
    `lax.while_loop` reference implementation, or `use_v3_state_indexed=True` to opt in
    to an upstream `vllm_torchtpu` state-indexed v3 kernel.
    """
    import os

    snap_every, md, _ = _validate_tree_level_args(snapshot_every, mark_dtype)
    if backend is not None:
        eff_backend = str(backend).strip().lower()
    elif use_v3_state_indexed is True:
        eff_backend = "v3"
    else:
        env_be = os.environ.get("FLIDE_TPU_GDN_TREE_BACKEND", "").strip().lower()
        eff_backend = env_be if env_be else "pallas"

    if eff_backend in ("pallas", "gdn_pallas", "native"):
        from .gdn_pallas.wrapper import get_tpu_gdn_pallas_op

        return get_tpu_gdn_pallas_op(
            n_kq,
            n_v,
            d_k,
            d_v,
            kernel_size,
            snapshot_every=snap_every,
            mark_dtype=md,
            donate_pools=donate_pools,
            head_group=head_group,
        )
    if eff_backend in ("while_ref", "while", "lax_while"):
        return _get_tpu_gdn_tree_level_op(
            n_kq, n_v, d_k, d_v, kernel_size, snap_every, md, False, donate_pools=donate_pools
        )
    if eff_backend == "v3":
        return _get_tpu_gdn_tree_level_op(
            n_kq, n_v, d_k, d_v, kernel_size, snap_every, md, True, donate_pools=donate_pools
        )
    raise ValueError(
        f"Unknown tree GDN backend {eff_backend!r}; expected 'pallas', 'while_ref', or 'v3'"
    )


def gdn_tree_level_step(
    qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_pool: torch.Tensor,
    rec_pool: torch.Tensor,
    seg_cu: torch.Tensor,
    seg_lens: torch.Tensor,
    n_segs: torch.Tensor | int,
    read_state_indices: torch.Tensor,
    write_state_indices: torch.Tensor,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    *,
    skip_writeback: torch.Tensor | None = None,
    snapshot_every: int = 0,
    snapshot_slots: torch.Tensor | None = None,
    mark_dtype: str = "fp32",
    out: torch.Tensor | None = None,
    v3_fn: Callable | None = None,
    tpu_op: Callable | None = None,
    backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one tree level of GDN with read-only parent slot indexing, leaf `skip_writeback`, and mid-loop snapshots.

    Eliminates the redundant `B_MAX=256` gather/copy by reading directly from parent slots
    in `(conv_pool, rec_pool)` and skipping state writeback for leaf segments (`skip_writeback=True`).
    On TPU, routes to `flide_torchtpu`'s self-contained `gdn_pallas` Mosaic kernel by default
    (pass `backend="while_ref"` for the pure-JAX `lax.while_loop` reference).
    """
    snap_every, md, _ = _validate_tree_level_args(snapshot_every, mark_dtype)
    if md == "fp32" and rec_pool.dtype != torch.float32:
        raise ValueError(f"mark_dtype='fp32' requires float32 rec_pool, got {rec_pool.dtype}")
    if skip_writeback is None:
        skip_wb = (write_state_indices <= 0)
    else:
        skip_wb = skip_writeback.to(dtype=torch.bool, device=qkv.device)

    # Optional direct hook when a caller injects a state-indexed upstream v3 kernel
    if v3_fn is not None and has_vllm_torchtpu_gdn_state_indexed(v3_fn) and snap_every == 0:
        n_active_val = int(n_segs.item()) if isinstance(n_segs, torch.Tensor) else int(n_segs)
        out_base = (
            torch.zeros(qkv.shape[0], n_v, d_v, dtype=qkv.dtype, device=qkv.device)
            if out is None
            else out
        )
        if n_active_val <= 0:
            return out_base, conv_pool, rec_pool
        sig = inspect.signature(v3_fn)
        params = set(sig.parameters)
        has_varkw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        n_active_t = (
            n_segs.to(device=qkv.device, dtype=torch.int32).reshape(1)
            if isinstance(n_segs, torch.Tensor)
            else torch.tensor([n_active_val], dtype=torch.int32, device=qkv.device)
        )
        dist_t = torch.tensor([0, 0, n_active_val], dtype=torch.int32, device=qkv.device)
        eff_write = torch.where(skip_wb, torch.zeros_like(write_state_indices), write_state_indices)
        cand: dict[str, Any] = {
            "qkv": qkv, "b": b, "a": a,
            "conv_weight": conv_weight, "conv_bias": conv_bias,
            "a_log": a_log, "dt_bias": dt_bias,
            "query_start_loc": seg_cu,
            "distribution": dist_t,
            "seq_lens": torch.where((read_state_indices > 0) & (seg_lens > 0), seg_lens + 1, seg_lens),
            "n_kq": n_kq, "n_v": n_v, "d_k": d_k, "d_v": d_v,
            "kernel_size": int(conv_weight.shape[-1]),
            "prefill_only": True,
            "zero_initialize_out": True,
            "n_segs": n_active_t,
        }
        kw = {k: v for k, v in cand.items() if (k in params or has_varkw)}
        if "states" in params:
            kw["states"] = (conv_pool, rec_pool)
        else:
            kw["conv_state"] = conv_pool
            kw["recurrent_state"] = rec_pool
        if "read_state_indices" in params:
            kw["read_state_indices"] = read_state_indices
            kw["write_state_indices"] = eff_write
        else:
            kw["initial_state_indices"] = read_state_indices
            kw["output_state_indices"] = eff_write
        if "skip_writeback" in params:
            kw["skip_writeback"] = skip_wb
        (cp_out, rp_out), y_out = v3_fn(**kw)
        if md == "bf16" and rp_out.dtype != torch.bfloat16:
            rp_out = rp_out.to(torch.bfloat16).to(rec_pool.dtype)
        if cp_out is not conv_pool:
            conv_pool.copy_(cp_out)
        if rp_out is not rec_pool:
            rec_pool.copy_(rp_out)
        y_3d = y_out.reshape(qkv.shape[0], n_v, d_v).to(out_base.dtype)
        tok_idx = torch.arange(qkv.shape[0], device=qkv.device, dtype=torch.int32)
        in_span = (tok_idx >= seg_cu[0]) & (tok_idx < seg_cu[n_active_val])
        merged = torch.where(in_span[:, None, None], y_3d, out_base)
        return merged, conv_pool, rec_pool

    if is_tpu_device(qkv.device):
        if conv_bias is not None:
            raise ValueError("TPU tree GDN kernels do not support non-None conv_bias")
        is_compiling = bool(getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)())
        op = tpu_op
        if op is None:
            op = get_tpu_gdn_tree_level_op(
                n_kq,
                n_v,
                d_k,
                d_v,
                int(conv_weight.shape[-1]),
                snapshot_every=snap_every,
                mark_dtype=md,
                donate_pools=is_compiling,
                backend=backend,
            )
        n_segs_t = (
            n_segs.to(device=qkv.device, dtype=torch.int32).reshape(1)
            if isinstance(n_segs, torch.Tensor)
            else torch.tensor([int(n_segs)], dtype=torch.int32, device=qkv.device)
        )
        snap_t = (
            snapshot_slots
            if snapshot_slots is not None
            else torch.zeros((int(seg_lens.shape[0]), 1), dtype=torch.int32, device=qkv.device)
        )
        out_in = torch.zeros(qkv.shape[0], n_v, d_v, dtype=qkv.dtype, device=qkv.device) if out is None else out
        out_y, cp_out, rp_out = op(
            qkv, b, a, conv_weight, a_log, dt_bias,
            conv_pool, rec_pool, seg_cu, seg_lens, n_segs_t,
            read_state_indices, write_state_indices, skip_wb, snap_t, out_in,
        )
        if cp_out is not conv_pool:
            conv_pool.copy_(cp_out)
        if rp_out is not rec_pool:
            rec_pool.copy_(rp_out)
        return out_y, conv_pool, rec_pool

    return _gdn_tree_level_step_cpu(
        qkv, b, a, conv_weight, conv_bias, a_log, dt_bias,
        conv_pool, rec_pool, seg_cu, seg_lens, n_segs,
        read_state_indices, write_state_indices,
        n_kq, n_v, d_k, d_v,
        skip_writeback=skip_wb,
        snapshot_every=snap_every,
        snapshot_slots=snapshot_slots,
        mark_dtype=md,
        out=out,
    )


def gdn_tree_forward(
    qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    levels: Sequence[GdnTreeLevelSpec],
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    *,
    conv_pool: torch.Tensor | None = None,
    rec_pool: torch.Tensor | None = None,
    mark_dtype: str = "fp32",
    v3_fn: Callable | None = None,
    tpu_op: Callable | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute a multi-level prefix tree (e.g. L0 root -> L1 docs -> L2 leaf branches) over shared state pools.

    When `conv_pool` / `rec_pool` are omitted, allocates minimal pools sized strictly to the
    highest referenced non-leaf/snapshot slot (`max_slot + 1`, slot 0 = zero/dump), never `B_MAX=256`.
    """
    _, md, mark_torch_dtype = _validate_tree_level_args(0, mark_dtype)
    if rec_pool is not None and md == "fp32" and rec_pool.dtype != torch.float32:
        raise ValueError(f"mark_dtype='fp32' requires float32 rec_pool, got {rec_pool.dtype}")
    T, conv_dim = qkv.shape
    K = int(conv_weight.shape[-1])

    if conv_pool is None or rec_pool is None:
        max_slot = 0
        for lvl in levels:
            if lvl.read_state_indices.numel() > 0:
                max_slot = max(max_slot, int(lvl.read_state_indices.max().item()))
            if lvl.write_state_indices.numel() > 0:
                if lvl.skip_writeback is not None:
                    active_w = lvl.write_state_indices[~lvl.skip_writeback.bool()]
                    if active_w.numel() > 0:
                        max_slot = max(max_slot, int(active_w.max().item()))
                else:
                    max_slot = max(max_slot, int(lvl.write_state_indices.max().item()))
            if lvl.snapshot_slots is not None and lvl.snapshot_slots.numel() > 0:
                max_slot = max(max_slot, int(lvl.snapshot_slots.max().item()))
        pool_size = max_slot + 1
        if conv_pool is None:
            conv_pool = torch.zeros(pool_size, K - 1, conv_dim, dtype=torch.float32, device=qkv.device)
        if rec_pool is None:
            rec_pool = torch.zeros(pool_size, n_v, d_k, d_v, dtype=mark_torch_dtype, device=qkv.device)

    out_buf = torch.zeros(T, n_v, d_v, dtype=qkv.dtype, device=qkv.device)
    for lvl in levels:
        out_buf, conv_pool, rec_pool = gdn_tree_level_step(
            qkv, b, a, conv_weight, conv_bias, a_log, dt_bias,
            conv_pool, rec_pool,
            lvl.seg_cu, lvl.seg_lens, lvl.n_segs,
            lvl.read_state_indices, lvl.write_state_indices,
            n_kq, n_v, d_k, d_v,
            skip_writeback=lvl.skip_writeback,
            snapshot_every=lvl.snapshot_every,
            snapshot_slots=lvl.snapshot_slots,
            mark_dtype=md,
            out=out_buf,
            v3_fn=v3_fn,
            tpu_op=tpu_op,
        )
    return out_buf, conv_pool, rec_pool
