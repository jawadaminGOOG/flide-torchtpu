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
  2. `lax_scan` (standalone zero-dep fallback): pure-JAX `jax.lax.scan` over 64-token chunks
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
            # Standalone zero-dep JAX lax.while_loop chunked GDN with solve_triangular (O(1) XLA compile!)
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
                    x_full = jnp.concatenate([c_state, raw_x], axis=0)  # [K-1 + CHUNK, D]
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
                    o_chunk = jnp.swapaxes(o_inter + o_intra, 0, 1)  # [CHUNK, H, Dv]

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

            def _jax_gdn_two_pass(
                qkv, b, a, conv_weight, a_log, dt_bias,
                prefix_cu, prefix_lens, n_prefixes,
                branch_cu, branch_lens, branch_h0, n_branches,
            ):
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

                # Pass 1: exact while_loop over active prefixes [0..n_prefixes)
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

                # Pass 2: exact while_loop over active branches [0..n_branches), reading parent state read-only!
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
        op = tpu_op
        if op is None:
            use_pallas = has_vllm_torchtpu_gdn() and conv_bias is None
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
