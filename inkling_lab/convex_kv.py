"""Clean-Room Zero-Breaker Hierarchical Convex KV Cache in Pure MLX.

First-principles convex geometry guarantees:
  1. Convex Hull Zero-Breaker Theorem:
     For any block of raw keys {k_1, ..., k_C} in R^D and any simplex weights
     w in Delta^{C-1} (w_i >= 0, sum_i w_i = 1), the convex summary key
         k_eff = sum_i w_i k_i  in  conv{k_1, ..., k_C}
     satisfies, for EVERY query q in R^D identically:
         <q, k_eff> = sum_i w_i <q, k_i> <= max_{i in block} <q, k_i>.
     Thus sup_q (<q, k_eff> - max_i <q, k_i>) <= 0 identically: no compressed
     slot can ever hallucinate an attention score exceeding the true block max.

  2. Dual-Slot Complementary Partitioning (NoPE & Post-RoPE):
     Each cold block of C_b tokens (default 32) is partitioned into 2 disjoint
     non-empty convex clusters (m_1 + m_2 = C_b, 16x compression), preventing
     salient/needle keys and background keys (or opposite-phase Post-RoPE keys)
     from cancelling each other while preserving exact mass conservation.

  3. Associative Semigroup Parent Compaction (128x-256x Cold Compression):
     Merging G consecutive leaf blocks (G=8 -> 128x, G=16 -> 256x) via the
     associative mass-weighted convex operator
         (k_a, v_a, m_a) (+) (k_b, v_b, m_b)
           = ((m_a k_a + m_b k_b)/(m_a+m_b), (m_a v_a + m_b v_b)/(m_a+m_b), m_a+m_b)
     preserves k_P in conv{raw keys in P} by transitivity of convex hulls at
     every hierarchy depth and conserves total attention mass M_1 + M_2 = G * C_b.

  4. Exact Selective Leaf Unpack (Zero Double Counting):
     Promoting cold leaf block IDs marks their parent dual-slots inactive via
     -inf log-mass mask, activates sibling leaf dual-slots, and promotes the
     targeted leaf block(s) to Tier-0 Raw from a compact k8v4/raw backing store.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Iterable, Literal

import mlx.core as mx
import numpy as np


# ---------------------------------------------------------------------------
# Compact group-wise k8v4 backing store helpers (general for any D % 2 == 0)
# ---------------------------------------------------------------------------


def _backing_group_size(head_dim: int) -> int:
    if head_dim >= 32 and head_dim % 32 == 0:
        return 32
    if head_dim >= 16 and head_dim % 16 == 0:
        return 16
    if head_dim >= 8 and head_dim % 8 == 0:
        return 8
    return head_dim


def _quantize_pack_general(x: mx.array, bits: int) -> tuple[mx.array, mx.array]:
    """Symmetric per-group quantization (8-bit int8 or packed 4-bit nibbles)."""
    B, H, L, D = x.shape
    gs = _backing_group_size(D)
    ng = D // gs
    xf = x.astype(mx.float32).reshape(B, H, L, ng, gs)
    qmax = 127.0 if bits == 8 else 7.0
    sc = mx.maximum(mx.max(mx.abs(xf), axis=-1, keepdims=True) / qmax, 1e-8)
    q = mx.clip(mx.round(xf / sc), -qmax, qmax).astype(mx.int32)
    sc_h = sc.squeeze(-1).astype(mx.float16)
    if bits == 8:
        return q.reshape(B, H, L, D).astype(mx.int8), sc_h
    if D % 2 != 0:
        raise ValueError(f"4-bit packing requires even head_dim, got {D}")
    q_u = (q + 8).reshape(B, H, L, D // 2, 2).astype(mx.uint8)
    packed = q_u[..., 0] | (q_u[..., 1] << 4)
    return packed, sc_h


def _dequantize_unpack_general(
    data: mx.array, scales: mx.array, bits: int, head_dim: int, dtype: mx.Dtype
) -> mx.array:
    B, H, L, ng = scales.shape
    gs = head_dim // ng
    sc = scales.astype(mx.float32)[..., None]
    if bits == 8:
        xf = data.astype(mx.float32).reshape(B, H, L, ng, gs) * sc
    else:
        lo = (data & 0x0F).astype(mx.int32) - 8
        hi = ((data >> 4) & 0x0F).astype(mx.int32) - 8
        unpacked = mx.stack([lo, hi], axis=-1).reshape(B, H, L, ng, gs).astype(mx.float32)
        xf = unpacked * sc
    return xf.reshape(B, H, L, head_dim).astype(dtype)


# ---------------------------------------------------------------------------
# 1. Structural Zero-Breaker Convex Leaf Compressor (NoPE & Post-RoPE)
# ---------------------------------------------------------------------------


def _canonicalize_dual_slots(
    k0: mx.array,
    v0: mx.array,
    m0: mx.array,
    k1: mx.array,
    v1: mx.array,
    m1: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    """Order dual slots canonically: slot 0 = higher L2 key norm (salient), slot 1 = background.

    Note: RoPE is an orthogonal transformation (||R(p) k||_2 == ||k||_2), so L2 norm ordering
    is invariant across rotary positions in Post-RoPE mode as well as in NoPE mode!
    """
    n0 = mx.sum(k0 * k0, axis=-1)
    n1 = mx.sum(k1 * k1, axis=-1)
    swap = (n1 > n0) | ((n1 == n0) & (m1 < m0))
    swap_d = swap[..., None]

    ks0 = mx.where(swap_d, k1, k0)
    ks1 = mx.where(swap_d, k0, k1)
    vs0 = mx.where(swap_d, v1, v0)
    vs1 = mx.where(swap_d, v0, v1)
    ms0 = mx.where(swap, m1, m0)
    ms1 = mx.where(swap, m0, m1)

    k_slots = mx.stack([ks0, ks1], axis=-2)  # (..., 2, D)
    v_slots = mx.stack([vs0, vs1], axis=-2)  # (..., 2, D)
    m_slots = mx.stack([ms0, ms1], axis=-1)  # (..., 2)
    return k_slots, v_slots, m_slots


def compress_convex_leaf(
    keys: mx.array,
    values: mx.array,
    *,
    block_size: int = 32,
    dual_slots: int = 2,
    rope_mode: Literal["nope", "post_rope"] = "nope",
    partition_mode: Literal["kmeans2", "sign_proj", "salience_norm"] = "kmeans2",
    kmeans_iters: int = 2,
    salient_frac: float = 0.25,
) -> tuple[mx.array, mx.array, mx.array]:
    """Compress cold blocks of `block_size` tokens into `dual_slots` convex summary slots.

    Args:
        keys: (B, H_kv, T, D) with T divisible by `block_size`, OR (B, H_kv, N_b, block_size, D).
        values: Same shape as `keys`.
        block_size: Number of raw tokens per leaf block (default 32 -> 16x compression with dual_slots=2).
        dual_slots: Number of convex summary slots per leaf block (1 or 2; default 2).
        rope_mode: "nope" (exact for NoPE global layers) or "post_rope" (direct convex hull over R(p_i) k_i).
        partition_mode: Complementary dual-slot partitioning rule:
            - "kmeans2": Farthest-point seeded 2-means (minimizes intra-cluster key variance,
              isolates salient/needle outliers AND opposite Post-RoPE arcs).
            - "sign_proj": Sign split along dominant principal key direction (2 power iterations).
            - "salience_norm": Top-norm salient tokens vs background tokens.
        kmeans_iters: Lloyd refinement steps for "kmeans2" (default 2).
        salient_frac: Fraction of tokens placed in salient slot for "salience_norm".

    Returns:
        leaf_k: (B, H_kv, N_blocks, dual_slots, D) in `keys.dtype`
        leaf_v: (B, H_kv, N_blocks, dual_slots, D) in `values.dtype`
        leaf_m: (B, H_kv, N_blocks, dual_slots) in `float32`, with sum(leaf_m, axis=-1) == block_size
    """
    if rope_mode not in ("nope", "post_rope"):
        raise ValueError(f"rope_mode must be nope or post_rope, got {rope_mode!r}")
    if dual_slots not in (1, 2):
        raise ValueError(f"dual_slots must be 1 or 2, got {dual_slots}")
    if block_size < dual_slots:
        raise ValueError(f"block_size ({block_size}) must be >= dual_slots ({dual_slots})")

    orig_k_dtype = keys.dtype
    orig_v_dtype = values.dtype

    if keys.ndim == 4:
        B, H, T, D = keys.shape
        if T % block_size != 0:
            raise ValueError(f"Sequence length T={T} must be divisible by block_size={block_size}")
        N_b = T // block_size
        k_blk = keys.reshape(B, H, N_b, block_size, D)
        v_blk = values.reshape(B, H, N_b, block_size, D)
    elif keys.ndim == 5:
        B, H, N_b, C_b, D = keys.shape
        if C_b != block_size:
            raise ValueError(f"Block dim {C_b} != block_size {block_size}")
        k_blk = keys
        v_blk = values
    else:
        raise ValueError(f"Expected 4D or 5D keys, got shape {keys.shape}")

    k_f = k_blk.astype(mx.float32)
    v_f = v_blk.astype(mx.float32)

    if dual_slots == 1:
        k_mean = mx.mean(k_f, axis=-2, keepdims=True).astype(orig_k_dtype)
        v_mean = mx.mean(v_f, axis=-2, keepdims=True).astype(orig_v_dtype)
        m_one = mx.full((B, H, N_b, 1), float(block_size), dtype=mx.float32)
        return k_mean, v_mean, m_one

    # Deterministic non-empty fallback split if all keys in a block are identical
    half_mask = (mx.arange(block_size) < (block_size // 2)).reshape(1, 1, 1, block_size)

    if partition_mode == "kmeans2":
        # Seed 0: token farthest from block mean (captures salient / needle outlier!)
        mu = mx.mean(k_f, axis=-2, keepdims=True)
        d_mu = mx.sum((k_f - mu) ** 2, axis=-1)  # (B, H, N_b, C_b)
        idx0 = mx.argmax(d_mu, axis=-1)  # (B, H, N_b)
        c0 = mx.take_along_axis(k_f, idx0[..., None, None], axis=-2)  # (B, H, N_b, 1, D)

        # Seed 1: token farthest from Seed 0 (captures opposite hemisphere / background anchor)
        d_c0 = mx.sum((k_f - c0) ** 2, axis=-1)
        idx1 = mx.argmax(d_c0, axis=-1)
        c1 = mx.take_along_axis(k_f, idx1[..., None, None], axis=-2)

        assign0 = half_mask
        iters = max(1, int(kmeans_iters))
        for _ in range(iters):
            dist0 = mx.sum((k_f - c0) ** 2, axis=-1)
            dist1 = mx.sum((k_f - c1) ** 2, axis=-1)
            assign0 = dist0 <= dist1
            cnt0 = mx.sum(assign0.astype(mx.float32), axis=-1, keepdims=True)
            is_degen = (cnt0 < 0.5) | (cnt0 > (block_size - 0.5))
            assign0 = mx.where(is_degen, half_mask, assign0)

            w0 = assign0.astype(mx.float32)
            w1 = 1.0 - w0
            m0 = mx.sum(w0, axis=-1, keepdims=True)
            m1 = mx.sum(w1, axis=-1, keepdims=True)
            c0 = mx.sum((w0 / m0)[..., None] * k_f, axis=-2, keepdims=True)
            c1 = mx.sum((w1 / m1)[..., None] * k_f, axis=-2, keepdims=True)

        w0 = assign0.astype(mx.float32)
        w1 = 1.0 - w0
        m0_k = mx.sum(w0, axis=-1, keepdims=True)
        m1_k = mx.sum(w1, axis=-1, keepdims=True)
        # Re-normalize strictly in float32 to guarantee simplex sum == 1
        p0 = (w0 / m0_k)[..., None]
        p1 = (w1 / m1_k)[..., None]
        k0 = mx.sum(p0 * k_f, axis=-2)
        k1 = mx.sum(p1 * k_f, axis=-2)
        v0 = mx.sum(p0 * v_f, axis=-2)
        v1 = mx.sum(p1 * v_f, axis=-2)
        m0 = m0_k.squeeze(-1)
        m1 = m1_k.squeeze(-1)

    elif partition_mode == "sign_proj":
        mu = mx.mean(k_f, axis=-2, keepdims=True)
        kc = k_f - mu
        d_mu = mx.sum(kc * kc, axis=-1)
        idx0 = mx.argmax(d_mu, axis=-1)
        u = mx.take_along_axis(kc, idx0[..., None, None], axis=-2)  # (B, H, N_b, 1, D)
        u_norm = mx.maximum(mx.sqrt(mx.sum(u * u, axis=-1, keepdims=True)), 1e-8)
        u = u / u_norm
        # 2 vectorized power-iteration steps along dominant block covariance direction
        for _ in range(2):
            proj = mx.sum(kc * u, axis=-1, keepdims=True)  # (B, H, N_b, C_b, 1)
            u_new = mx.sum(kc * proj, axis=-2, keepdims=True)
            u_n = mx.sqrt(mx.sum(u_new * u_new, axis=-1, keepdims=True))
            u = mx.where(u_n > 1e-8, u_new / mx.maximum(u_n, 1e-8), u)
        proj = mx.sum(kc * u, axis=-1)  # (B, H, N_b, C_b)
        assign0 = proj >= 0.0
        cnt0 = mx.sum(assign0.astype(mx.float32), axis=-1, keepdims=True)
        is_degen = (cnt0 < 0.5) | (cnt0 > (block_size - 0.5))
        assign0 = mx.where(is_degen, half_mask, assign0)

        w0 = assign0.astype(mx.float32)
        w1 = 1.0 - w0
        m0_k = mx.sum(w0, axis=-1, keepdims=True)
        m1_k = mx.sum(w1, axis=-1, keepdims=True)
        p0 = (w0 / m0_k)[..., None]
        p1 = (w1 / m1_k)[..., None]
        k0 = mx.sum(p0 * k_f, axis=-2)
        k1 = mx.sum(p1 * k_f, axis=-2)
        v0 = mx.sum(p0 * v_f, axis=-2)
        v1 = mx.sum(p1 * v_f, axis=-2)
        m0 = m0_k.squeeze(-1)
        m1 = m1_k.squeeze(-1)

    elif partition_mode == "salience_norm":
        norms2 = mx.sum(k_f * k_f, axis=-1)  # (B, H, N_b, C_b)
        k_sal = max(1, min(block_size - 1, int(round(block_size * salient_frac))))
        order = mx.argsort(norms2, axis=-1)  # ascending
        # Gather top k_sal (highest norm) and remaining (block_size - k_sal)
        bg_idx = order[..., : block_size - k_sal]
        sal_idx = order[..., block_size - k_sal :]

        k_sal_t = mx.take_along_axis(k_f, sal_idx[..., None], axis=-2)
        v_sal_t = mx.take_along_axis(v_f, sal_idx[..., None], axis=-2)
        k_bg_t = mx.take_along_axis(k_f, bg_idx[..., None], axis=-2)
        v_bg_t = mx.take_along_axis(v_f, bg_idx[..., None], axis=-2)

        k0 = mx.mean(k_sal_t, axis=-2)
        v0 = mx.mean(v_sal_t, axis=-2)
        k1 = mx.mean(k_bg_t, axis=-2)
        v1 = mx.mean(v_bg_t, axis=-2)
        m0 = mx.full((B, H, N_b), float(k_sal), dtype=mx.float32)
        m1 = mx.full((B, H, N_b), float(block_size - k_sal), dtype=mx.float32)

    else:
        raise ValueError(
            f"partition_mode must be kmeans2, sign_proj, or salience_norm, got {partition_mode!r}"
        )

    k_slots, v_slots, m_slots = _canonicalize_dual_slots(k0, v0, m0, k1, v1, m1)
    return k_slots.astype(orig_k_dtype), v_slots.astype(orig_v_dtype), m_slots


class ConvexLeafCompressor:
    """Stateful configuration wrapper for Structural Zero-Breaker Convex Leaf Compression."""

    def __init__(
        self,
        block_size: int = 32,
        dual_slots: int = 2,
        *,
        rope_mode: Literal["nope", "post_rope"] = "nope",
        partition_mode: Literal["kmeans2", "sign_proj", "salience_norm"] = "kmeans2",
        kmeans_iters: int = 2,
        salient_frac: float = 0.25,
    ):
        self.block_size = block_size
        self.dual_slots = dual_slots
        self.rope_mode = rope_mode
        self.partition_mode = partition_mode
        self.kmeans_iters = kmeans_iters
        self.salient_frac = salient_frac

    def compress(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        return compress_convex_leaf(
            keys,
            values,
            block_size=self.block_size,
            dual_slots=self.dual_slots,
            rope_mode=self.rope_mode,
            partition_mode=self.partition_mode,
            kmeans_iters=self.kmeans_iters,
            salient_frac=self.salient_frac,
        )

    def __call__(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        return self.compress(keys, values)


# ---------------------------------------------------------------------------
# 2. Associative Semigroup Parent Compactor (128x / 256x Cold Compression)
# ---------------------------------------------------------------------------


def semigroup_merge(
    k_a: mx.array,
    v_a: mx.array,
    m_a: mx.array,
    k_b: mx.array,
    v_b: mx.array,
    m_b: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    """Binary associative mass-weighted convex semigroup operator (+).

    For (k_a, v_a, m_a) and (k_b, v_b, m_b) with m_a, m_b >= 0:
      M = m_a + m_b
      k_out = (m_a / M) * k_a + (m_b / M) * k_b
      v_out = (m_a / M) * v_a + (m_b / M) * v_b
    Satisfies associativity ((A + B) + C == A + (B + C)) and convex hull transitivity.
    """
    ma = m_a.astype(mx.float32)
    mb = m_b.astype(mx.float32)
    m_out = ma + mb
    safe_m = mx.maximum(m_out, 1e-12)
    wa = (ma / safe_m)[..., None]
    wb = (mb / safe_m)[..., None]
    k_out = (wa * k_a.astype(mx.float32) + wb * k_b.astype(mx.float32)).astype(k_a.dtype)
    v_out = (wa * v_a.astype(mx.float32) + wb * v_b.astype(mx.float32)).astype(v_a.dtype)
    return k_out, v_out, m_out


def compact_semigroup_parents(
    leaf_k: mx.array,
    leaf_v: mx.array,
    leaf_m: mx.array,
    *,
    parent_group_size: int = 8,
) -> tuple[mx.array, mx.array, mx.array]:
    """Merge G consecutive cold leaf dual-slot blocks into 2 semigroup parent dual-slots.

    Args:
        leaf_k: (B, H_kv, N_leaves, S, D) with N_leaves divisible by `parent_group_size`.
        leaf_v: (B, H_kv, N_leaves, S, D)
        leaf_m: (B, H_kv, N_leaves, S) non-negative slot masses.
        parent_group_size: G consecutive leaf blocks per parent (8 -> 128x, 16 -> 256x for C_b=32, S=2).

    Returns:
        parent_k: (B, H_kv, N_parents, S, D) in `leaf_k.dtype`
        parent_v: (B, H_kv, N_parents, S, D) in `leaf_v.dtype`
        parent_m: (B, H_kv, N_parents, S) in `float32`, with M_s = sum_c m_{c,s}
    """
    B, H, N_l, S, D = leaf_k.shape
    G = int(parent_group_size)
    if G < 1:
        raise ValueError(f"parent_group_size must be >= 1, got {G}")
    if N_l % G != 0:
        raise ValueError(f"N_leaves ({N_l}) must be divisible by parent_group_size ({G})")
    N_p = N_l // G

    m_f = leaf_m.astype(mx.float32).reshape(B, H, N_p, G, S)
    M_p = mx.sum(m_f, axis=-2)  # (B, H, N_p, S)
    safe_M = mx.maximum(M_p, 1e-12)
    w = m_f / safe_M[..., None, :]  # (B, H, N_p, G, S), exact simplex over axis -2

    k_f = leaf_k.astype(mx.float32).reshape(B, H, N_p, G, S, D)
    v_f = leaf_v.astype(mx.float32).reshape(B, H, N_p, G, S, D)

    parent_k = mx.sum(w[..., None] * k_f, axis=-3).astype(leaf_k.dtype)
    parent_v = mx.sum(w[..., None] * v_f, axis=-3).astype(leaf_v.dtype)
    return parent_k, parent_v, M_p


# ---------------------------------------------------------------------------
# 4. Zero-Breaker Structural Audit
# ---------------------------------------------------------------------------


def audit_zero_breaker(
    queries: mx.array,
    raw_keys: mx.array,
    compressed_keys: mx.array,
    eps: float = 1e-4,
    *,
    dual_slots: int | None = None,
) -> dict[str, Any]:
    """Audit the Convex Hull Zero-Breaker theorem across arbitrary (B, H, Q, D) query batches.

    Computes exact float32 inner products:
        excess = <q, k_compressed> - max_{i in block} <q, k_raw_i>
    and verifies excess <= eps across every (batch, head, query, block, slot).

    Args:
        queries: (B, H_q, Q, D)
        raw_keys: (B, H_kv, N_blocks, C_b, D) or (B, H_kv, N_blocks * C_b, D)
        compressed_keys:
            - (B, H_kv, N_blocks, S_slots, D), OR
            - (B, H_kv, N_blocks, D) (S_slots=1), OR
            - (B, H_kv, N_blocks * S_slots, D) when `dual_slots` is provided.
        eps: Numerical floating-point tolerance (default 1e-4).
        dual_slots: Optional S_slots hint if `compressed_keys` is flattened 4D.

    Returns:
        dict with keys: total_checks, violations, violation_rate, max_excess, mean_excess, eps.
    """
    if queries.ndim != 4:
        raise ValueError(f"queries must be 4D (B, H_q, Q, D), got {queries.shape}")
    B, H_q, Q, D = queries.shape

    # Normalize compressed_keys to 5D: (B, H_kv, N_blocks, S_slots, D)
    if compressed_keys.ndim == 5:
        Bc, H_kv, N_b, S_slots, Dc = compressed_keys.shape
        comp_5d = compressed_keys
    elif compressed_keys.ndim == 4:
        Bc, H_kv, Lc, Dc = compressed_keys.shape
        if dual_slots is not None:
            if Lc % dual_slots != 0:
                raise ValueError(f"compressed_keys len {Lc} not divisible by dual_slots={dual_slots}")
            N_b = Lc // dual_slots
            S_slots = dual_slots
            comp_5d = compressed_keys.reshape(Bc, H_kv, N_b, S_slots, Dc)
        else:
            N_b = Lc
            S_slots = 1
            comp_5d = compressed_keys[:, :, :, None, :]
    else:
        raise ValueError(f"compressed_keys must be 4D or 5D, got {compressed_keys.shape}")

    # Normalize raw_keys to 5D: (B, H_kv, N_blocks, C_b, D)
    if raw_keys.ndim == 5:
        Br, H_r, Nr, C_b, Dr = raw_keys.shape
        raw_5d = raw_keys
    elif raw_keys.ndim == 4:
        Br, H_r, Tr, Dr = raw_keys.shape
        if Tr % N_b != 0:
            raise ValueError(f"raw_keys len {Tr} not divisible by N_blocks={N_b}")
        Nr = N_b
        C_b = Tr // N_b
        raw_5d = raw_keys.reshape(Br, H_r, N_b, C_b, Dr)
    else:
        raise ValueError(f"raw_keys must be 4D or 5D, got {raw_keys.shape}")

    if not (B == Bc == Br and H_kv == H_r and N_b == Nr and D == Dc == Dr):
        raise ValueError(
            f"Incompatible shapes: queries={queries.shape}, raw={raw_5d.shape}, comp={comp_5d.shape}"
        )
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} must be divisible by H_kv={H_kv}")

    g_q = H_q // H_kv
    # Reshape queries to (B, H_kv, g_q * Q, D) so GQA requires zero key replication!
    q_f = queries.astype(mx.float32).reshape(B, H_kv, g_q * Q, D)
    raw_flat = raw_5d.astype(mx.float32).reshape(B, H_kv, N_b * C_b, D)
    comp_flat = comp_5d.astype(mx.float32).reshape(B, H_kv, N_b * S_slots, D)

    # Batched GEMM over (B, H_kv):
    #   raw_scores:  (B, H_kv, g_q*Q, N_b, C_b) -> max over C_b -> (B, H_kv, g_q*Q, N_b, 1)
    #   comp_scores: (B, H_kv, g_q*Q, N_b, S_slots)
    # Use exact FP32 CPU GEMM (avoids Apple M5 NAX reduced-precision FP32 matmul rounding ~2e-4
    # on large-magnitude outlier inner products during mathematical invariant auditing).
    with mx.stream(mx.cpu):
        raw_scores = (q_f @ raw_flat.transpose(0, 1, 3, 2)).reshape(B, H_kv, g_q * Q, N_b, C_b)
        block_max = mx.max(raw_scores, axis=-1, keepdims=True)
        comp_scores = (q_f @ comp_flat.transpose(0, 1, 3, 2)).reshape(B, H_kv, g_q * Q, N_b, S_slots)
        excess = comp_scores - block_max
    total_checks = int(excess.size)
    if total_checks == 0:
        return {
            "total_checks": 0,
            "violations": 0,
            "violation_rate": 0.0,
            "max_excess": 0.0,
            "mean_excess": 0.0,
            "eps": float(eps),
        }

    violations_arr = mx.sum(excess > eps)
    max_excess_arr = mx.max(excess)
    mean_excess_arr = mx.mean(excess)
    mx.eval(violations_arr, max_excess_arr, mean_excess_arr)

    violations = int(violations_arr.item())
    max_excess = float(max_excess_arr.item())
    mean_excess = float(mean_excess_arr.item())

    return {
        "total_checks": total_checks,
        "violations": violations,
        "violation_rate": violations / total_checks,
        "max_excess": max_excess,
        "mean_excess": mean_excess,
        "eps": float(eps),
    }


# ---------------------------------------------------------------------------
# 3. ConvexHierarchicalKVCache (MLX-native hierarchical KV cache)
# ---------------------------------------------------------------------------


@dataclass
class _BackingBlock:
    """Compact cold raw block archive for exact selective Tier-0 unpack."""

    mode: str
    head_dim: int
    dtype: mx.Dtype
    # For mode == "raw": (k_raw, v_raw)
    # For mode == "k8v4": (kd, ks, vd, vs) as mx.array
    # For mode == "cpu_k8v4": (kd, ks, vd, vs) as np.ndarray
    # For mode == "cpu_raw": (k_raw, v_raw) as np.ndarray
    payload: tuple[Any, ...]

    @property
    def nbytes(self) -> int:
        return sum(int(x.nbytes) for x in self.payload)

    def unpack(self) -> tuple[mx.array, mx.array]:
        if self.mode == "raw":
            return self.payload[0], self.payload[1]
        if self.mode == "cpu_raw":
            return mx.array(self.payload[0], dtype=self.dtype), mx.array(self.payload[1], dtype=self.dtype)
        if self.mode == "k8v4":
            kd, ks, vd, vs = self.payload
        elif self.mode == "cpu_k8v4":
            kd = mx.array(self.payload[0])
            ks = mx.array(self.payload[1])
            vd = mx.array(self.payload[2])
            vs = mx.array(self.payload[3])
        else:
            raise ValueError(f"Unsupported backing mode {self.mode!r}")
        k = _dequantize_unpack_general(kd, ks, 8, self.head_dim, self.dtype)
        v = _dequantize_unpack_general(vd, vs, 4, self.head_dim, self.dtype)
        return k, v


def _pack_backing_block(
    k_blk: mx.array, v_blk: mx.array, mode: str
) -> _BackingBlock:
    head_dim = int(k_blk.shape[-1])
    dtype = k_blk.dtype
    if mode == "raw":
        return _BackingBlock(mode="raw", head_dim=head_dim, dtype=dtype, payload=(k_blk, v_blk))
    if mode == "cpu_raw":
        mx.eval(k_blk, v_blk)
        return _BackingBlock(
            mode="cpu_raw",
            head_dim=head_dim,
            dtype=dtype,
            payload=(np.array(k_blk.astype(mx.float16)), np.array(v_blk.astype(mx.float16))),
        )
    if mode in ("k8v4", "cpu_k8v4"):
        kd, ks = _quantize_pack_general(k_blk, 8)
        vd, vs = _quantize_pack_general(v_blk, 4)
        if mode == "cpu_k8v4":
            mx.eval(kd, ks, vd, vs)
            payload = (np.array(kd), np.array(ks), np.array(vd), np.array(vs))
        else:
            payload = (kd, ks, vd, vs)
        return _BackingBlock(mode=mode, head_dim=head_dim, dtype=dtype, payload=payload)
    raise ValueError(f"Unknown backing_store mode: {mode!r}")


class ConvexHierarchicalKVCache:
    """Zero-Breaker Hierarchical Convex KV Cache with Associative Semigroup Compaction & Selective Unpack.

    Memory hierarchy (active GPU SDPA layout):
      [ Sink (exact raw, default 64)
      | Cold Semigroup Parents (G=8 -> 128x or G=16 -> 256x; unpacked parents masked to -inf)
      | Unpacked Sibling Leaves (16x, from parents with promoted children)
      | Active Tail Leaves (16x, < G uncompacted cold leaf blocks)
      | Promoted Tier-0 Raw Blocks (exact/k8v4 unpacked needles, mass=1)
      | Recent Hot Sliding Tail (exact raw, default 256 + < block_size spill slack) ]

    Every active slot carries exact mass conservation:
        sum_{j} exp(log_mass[j]) == offset   (with exp(-inf) == 0 -> zero double counting!).
    """

    def __init__(
        self,
        *,
        sink_tokens: int = 64,
        recent_window: int = 256,
        block_size: int = 32,
        dual_slots: int = 2,
        parent_group_size: int = 8,
        rope_mode: Literal["nope", "post_rope"] = "nope",
        partition_mode: Literal["kmeans2", "sign_proj", "salience_norm"] = "kmeans2",
        backing_store: Literal["none", "k8v4", "cpu_k8v4", "raw", "cpu_raw"] = "k8v4",
        retain_leaf_archive: bool = True,
        kmeans_iters: int = 2,
    ):
        if sink_tokens < 0:
            raise ValueError(f"sink_tokens must be >= 0, got {sink_tokens}")
        if recent_window < 1:
            raise ValueError(f"recent_window must be >= 1, got {recent_window}")
        if block_size < dual_slots:
            raise ValueError(f"block_size ({block_size}) must be >= dual_slots ({dual_slots})")
        if parent_group_size < 1:
            raise ValueError(f"parent_group_size must be >= 1, got {parent_group_size}")
        if backing_store not in ("none", "k8v4", "cpu_k8v4", "raw", "cpu_raw"):
            raise ValueError(f"Unknown backing_store: {backing_store!r}")

        self.sink_tokens = int(sink_tokens)
        self.recent_window = int(recent_window)
        self.block_size = int(block_size)
        self.dual_slots = int(dual_slots)
        self.parent_group_size = int(parent_group_size)
        self.rope_mode = rope_mode
        self.partition_mode = partition_mode
        self.backing_store = backing_store
        self.retain_leaf_archive = bool(retain_leaf_archive)
        self.compressor = ConvexLeafCompressor(
            block_size=self.block_size,
            dual_slots=self.dual_slots,
            rope_mode=self.rope_mode,
            partition_mode=self.partition_mode,
            kmeans_iters=kmeans_iters,
        )

        # Logical & shape metadata
        self.offset: int = 0
        self._batch: int = 0
        self._h_kv: int = 0
        self._head_dim: int = 0
        self._dtype: mx.Dtype = mx.float16

        # Single contiguous active GPU arena for zero-copy single-step decode:
        #   [0 : _sink_len]                             = sink
        #   [_sink_len : _parent_end]                   = parents (num_parents * dual_slots)
        #   [_parent_end : _prefix_len]                 = unpacked siblings + active tail leaves + promoted raw
        #   [_prefix_len : _prefix_len + _recent_len]   = recent sliding raw tail
        #   [_prefix_len + _recent_len : _active_cap]   = preallocated zero-copy decode slack
        self._active_k: mx.array | None = None
        self._active_v: mx.array | None = None
        self._active_log_mass: mx.array | None = None
        self._active_pos: mx.array | None = None
        self._active_cap: int = 0
        self._sink_len: int = 0
        self._prefix_len: int = 0
        self._recent_len: int = 0

        # Parent mass array: (B, H_kv, num_parents, dual_slots) in float32
        # Parent K/V themselves live contiguously inside _active_k/_active_v at [_sink_len : _parent_end]!
        self._parent_m: mx.array | None = None
        self._num_parents: int = 0

        # Active uncompacted tail leaves (< parent_group_size): (B, H_kv, n_tail, dual_slots, D / 1)
        self._tail_leaf_k: mx.array | None = None
        self._tail_leaf_v: mx.array | None = None
        self._tail_leaf_m: mx.array | None = None
        self._num_cold_blocks: int = 0

        # Cold leaf archive (indexed by block_id -> (k_1blk, v_1blk, m_1blk) where shape is (B, H, 1, S, D))
        self._leaf_archive: list[tuple[mx.array, mx.array, mx.array]] = []
        # Optional cold raw backing store (indexed by block_id -> _BackingBlock)
        self._backing_blocks: list[_BackingBlock] = []

        # Selective promotion state
        self._promoted_blocks: set[int] = set()
        self._unpacked_parents: set[int] = set()
        self._promoted_cache: dict[int, tuple[mx.array, mx.array]] = {}

        # One-shot transient SDPA log_mass for single-shot large prefill (L > recent_window)
        self._transient_sdpa_log_mass: mx.array | None = None

    # ------------------------------------------------------------------
    # Reset & basic properties
    # ------------------------------------------------------------------

    def reset(self) -> None:
        self.offset = 0
        self._batch = 0
        self._h_kv = 0
        self._head_dim = 0
        self._active_k = None
        self._active_v = None
        self._active_log_mass = None
        self._active_pos = None
        self._active_cap = 0
        self._sink_len = 0
        self._prefix_len = 0
        self._recent_len = 0
        self._parent_m = None
        self._num_parents = 0
        self._tail_leaf_k = None
        self._tail_leaf_v = None
        self._tail_leaf_m = None
        self._num_cold_blocks = 0
        self._leaf_archive.clear()
        self._backing_blocks.clear()
        self._promoted_blocks.clear()
        self._unpacked_parents.clear()
        self._promoted_cache.clear()
        self._transient_sdpa_log_mass = None

    def empty(self) -> bool:
        return self.offset == 0

    def size(self) -> int:
        return self.offset

    def is_trimmable(self) -> bool:
        return True

    @property
    def num_cold_blocks(self) -> int:
        return self._num_cold_blocks

    @property
    def num_parents(self) -> int:
        return self._num_parents

    @property
    def promoted_blocks(self) -> list[int]:
        return sorted(self._promoted_blocks)

    @property
    def unpacked_parents(self) -> list[int]:
        return sorted(self._unpacked_parents)

    @property
    def active_slots(self) -> int:
        return self._prefix_len + self._recent_len

    @property
    def active_nbytes(self) -> int:
        """Exact active GPU KV cache byte footprint read by SDPA (K + V + log_mass + tiny mass metadata)."""
        if self._active_k is None or self.offset == 0:
            return 0
        # Active tensor allocation (contiguous arena holding sink, parents, siblings, tail, promoted, recent + small slack)
        total = int(self._active_k.nbytes + self._active_v.nbytes + self._active_log_mass.nbytes)
        if self._parent_m is not None:
            total += int(self._parent_m.nbytes)
        if self._tail_leaf_m is not None:
            total += int(self._tail_leaf_m.nbytes)
        return total

    @property
    def active_exact_nbytes(self) -> int:
        """Exact byte size of the live valid active slots (excluding preallocated decode slack)."""
        if self._active_k is None or self.offset == 0:
            return 0
        elem_bytes = int(self._active_k.dtype.size)
        s_act = self.active_slots
        # K + V in native dtype + log_mass in float32
        return self._batch * self._h_kv * s_act * (2 * self._head_dim * elem_bytes + 4)

    @property
    def archive_nbytes(self) -> int:
        """Byte footprint of cold leaf archive + cold k8v4/raw backing store (used only on selective unpack)."""
        leaf_bytes = sum(int(k.nbytes + v.nbytes + m.nbytes) for k, v, m in self._leaf_archive)
        backing_bytes = sum(b.nbytes for b in self._backing_blocks)
        return leaf_bytes + backing_bytes

    @property
    def nbytes(self) -> int:
        return self.active_nbytes

    @property
    def total_nbytes(self) -> int:
        return self.active_nbytes + self.archive_nbytes

    @property
    def raw_equivalent_nbytes(self) -> int:
        """Exact raw KV cache byte footprint for `offset` tokens in cache dtype."""
        if self.offset == 0 or self._active_k is None:
            return 0
        elem_bytes = int(self._active_k.dtype.size)
        return self._batch * self._h_kv * self.offset * self._head_dim * 2 * elem_bytes

    @property
    def compression_ratio(self) -> float:
        act = self.active_nbytes
        if act == 0 or self.offset == 0:
            return 1.0
        return float(self.raw_equivalent_nbytes) / float(act)

    # ------------------------------------------------------------------
    # Internal arena builders & cold compaction
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_log_mass(mass: mx.array) -> mx.array:
        m = mass.astype(mx.float32)
        return mx.where(m > 0.0, mx.log(mx.maximum(m, 1e-30)), mx.full(m.shape, -math.inf, dtype=mx.float32))

    def _get_sink_kv(self) -> tuple[mx.array | None, mx.array | None]:
        if self._active_k is None or self._sink_len == 0:
            return None, None
        return self._active_k[:, :, : self._sink_len, :], self._active_v[:, :, : self._sink_len, :]

    def _get_parent_kv(self) -> tuple[mx.array | None, mx.array | None]:
        if self._active_k is None or self._num_parents == 0:
            return None, None
        p_start = self._sink_len
        p_end = p_start + self._num_parents * self.dual_slots
        return self._active_k[:, :, p_start:p_end, :], self._active_v[:, :, p_start:p_end, :]

    def _get_recent_kv(self) -> tuple[mx.array | None, mx.array | None]:
        if self._active_k is None or self._recent_len == 0:
            return None, None
        r_start = self._prefix_len
        r_end = r_start + self._recent_len
        return self._active_k[:, :, r_start:r_end, :], self._active_v[:, :, r_start:r_end, :]

    def _rebuild_active_arena(
        self,
        sink_k: mx.array | None,
        sink_v: mx.array | None,
        parent_k: mx.array | None,
        parent_v: mx.array | None,
        recent_k: mx.array | None,
        recent_v: mx.array | None,
    ) -> None:
        """Assemble the contiguous active GPU arena:
        [sink | parents | unpacked_siblings | active_tail_leaves | promoted_raw | recent | decode_slack].
        """
        B, H, D, dtype = self._batch, self._h_kv, self._head_dim, self._dtype
        k_parts: list[mx.array] = []
        v_parts: list[mx.array] = []
        lm_parts: list[mx.array] = []

        # 1. Sink tokens (exact raw, log_mass = 0)
        if sink_k is not None and sink_k.shape[2] > 0:
            s_len = int(sink_k.shape[2])
            k_parts.append(sink_k)
            v_parts.append(sink_v)
            lm_parts.append(mx.zeros((B, H, s_len), dtype=mx.float32))
            self._sink_len = s_len
        else:
            self._sink_len = 0

        # 2. Cold Semigroup Parents (unpacked parents masked to -inf -> zero double counting!)
        if self._num_parents > 0 and parent_k is not None and self._parent_m is not None:
            p_slots = self._num_parents * self.dual_slots
            k_parts.append(parent_k)
            v_parts.append(parent_v)
            p_lm = self._safe_log_mass(self._parent_m)  # (B, H, N_p, S)
            if self._unpacked_parents:
                # Build boolean mask over parent indices: True if parent is unpacked -> -inf
                unpacked_flags = [p in self._unpacked_parents for p in range(self._num_parents)]
                u_mask = mx.array(unpacked_flags, dtype=mx.bool_).reshape(1, 1, self._num_parents, 1)
                p_lm = mx.where(u_mask, mx.full(p_lm.shape, -math.inf, dtype=mx.float32), p_lm)
            lm_parts.append(p_lm.reshape(B, H, p_slots))

        # 3. Unpacked Sibling Leaves (for each unpacked parent, activate non-promoted child leaves!)
        if self._unpacked_parents:
            G = self.parent_group_size
            sib_k_list: list[mx.array] = []
            sib_v_list: list[mx.array] = []
            sib_m_list: list[mx.array] = []
            for p_idx in sorted(self._unpacked_parents):
                b_start = p_idx * G
                b_end = min(self._num_cold_blocks, b_start + G)
                for b_id in range(b_start, b_end):
                    if b_id in self._promoted_blocks and self._has_backing(b_id):
                        # Promoted to Tier-0 Raw below -> do NOT emit leaf slot (zero double counting!)
                        continue
                    if b_id < len(self._leaf_archive):
                        lk, lv, lm = self._leaf_archive[b_id]
                        sib_k_list.append(lk.reshape(B, H, self.dual_slots, D))
                        sib_v_list.append(lv.reshape(B, H, self.dual_slots, D))
                        sib_m_list.append(lm.reshape(B, H, self.dual_slots))
            if sib_k_list:
                k_parts.append(mx.concatenate(sib_k_list, axis=2))
                v_parts.append(mx.concatenate(sib_v_list, axis=2))
                lm_parts.append(self._safe_log_mass(mx.concatenate(sib_m_list, axis=2)))

        # 4. Active Uncompacted Tail Leaves (cold blocks >= num_parents * G)
        tail_start_id = self._num_parents * self.parent_group_size
        n_tail = self._num_cold_blocks - tail_start_id
        if n_tail > 0 and self._tail_leaf_k is not None and self._tail_leaf_m is not None:
            t_slots = n_tail * self.dual_slots
            k_parts.append(self._tail_leaf_k.reshape(B, H, t_slots, D))
            v_parts.append(self._tail_leaf_v.reshape(B, H, t_slots, D))
            t_lm = self._safe_log_mass(self._tail_leaf_m)  # (B, H, n_tail, S)
            # If any tail block is promoted to Tier-0 Raw, mask its tail leaf slots to -inf!
            promoted_tail = [
                (tail_start_id + i) in self._promoted_blocks and self._has_backing(tail_start_id + i)
                for i in range(n_tail)
            ]
            if any(promoted_tail):
                pt_mask = mx.array(promoted_tail, dtype=mx.bool_).reshape(1, 1, n_tail, 1)
                t_lm = mx.where(pt_mask, mx.full(t_lm.shape, -math.inf, dtype=mx.float32), t_lm)
            lm_parts.append(t_lm.reshape(B, H, t_slots))

        # 5. Promoted Tier-0 Raw Blocks (exact/k8v4 unpacked needles, log_mass = 0)
        if self._promoted_blocks:
            for b_id in sorted(self._promoted_blocks):
                if not self._has_backing(b_id):
                    continue
                if b_id not in self._promoted_cache:
                    self._promoted_cache[b_id] = self._backing_blocks[b_id].unpack()
                pk, pv = self._promoted_cache[b_id]
                k_parts.append(pk)
                v_parts.append(pv)
                lm_parts.append(mx.zeros((B, H, int(pk.shape[2])), dtype=mx.float32))

        prefix_len = sum(int(p.shape[2]) for p in k_parts)
        self._prefix_len = prefix_len

        # 6. Recent raw tail + preallocated decode slack (so next block_size steps are O(1) slice writes!)
        rec_len = 0 if (recent_k is None) else int(recent_k.shape[2])
        self._recent_len = rec_len
        if rec_len > 0:
            k_parts.append(recent_k)
            v_parts.append(recent_v)
            lm_parts.append(mx.zeros((B, H, rec_len), dtype=mx.float32))

        # Slack ensures recent can grow up to (recent_window + block_size) before triggering a spill!
        min_recent_cap = self.recent_window + self.block_size
        slack = max(self.block_size, min_recent_cap - rec_len)
        k_parts.append(mx.zeros((B, H, slack, D), dtype=dtype))
        v_parts.append(mx.zeros((B, H, slack, D), dtype=dtype))
        lm_parts.append(mx.zeros((B, H, slack), dtype=mx.float32))

        self._active_k = mx.concatenate(k_parts, axis=2)
        self._active_v = mx.concatenate(v_parts, axis=2)
        self._active_log_mass = mx.concatenate(lm_parts, axis=2)
        self._active_cap = int(self._active_k.shape[2])
        self._active_pos = self._build_slot_positions_array(extra_slack=slack)

    def _has_backing(self, block_id: int) -> bool:
        return (block_id in self._promoted_cache) or (
            self.backing_store != "none" and 0 <= block_id < len(self._backing_blocks)
        )

    def _ingest_cold_blocks(
        self,
        cold_k: mx.array,
        cold_v: mx.array,
        parent_k: mx.array | None,
        parent_v: mx.array | None,
    ) -> tuple[mx.array | None, mx.array | None]:
        """Compress newly spilled raw cold blocks into leaf arena and compact full groups into semigroup parents."""
        B, H, T_cold, D = cold_k.shape
        C_b = self.block_size
        n_new = T_cold // C_b
        assert T_cold == n_new * C_b

        # 1. Optional cold backing store archival (vectorized across all n_new blocks!)
        if self.backing_store in ("k8v4", "cpu_k8v4"):
            kd_all, ks_all = _quantize_pack_general(cold_k, 8)
            vd_all, vs_all = _quantize_pack_general(cold_v, 4)
            if self.backing_store == "cpu_k8v4":
                mx.eval(kd_all, ks_all, vd_all, vs_all)
                kd_np, ks_np = np.array(kd_all), np.array(ks_all)
                vd_np, vs_np = np.array(vd_all), np.array(vs_all)
                for i in range(n_new):
                    s, e = i * C_b, (i + 1) * C_b
                    self._backing_blocks.append(
                        _BackingBlock(
                            mode="cpu_k8v4",
                            head_dim=D,
                            dtype=cold_k.dtype,
                            payload=(kd_np[:, :, s:e, :], ks_np[:, :, s:e, :], vd_np[:, :, s:e, :], vs_np[:, :, s:e, :]),
                        )
                    )
            else:
                for i in range(n_new):
                    s, e = i * C_b, (i + 1) * C_b
                    self._backing_blocks.append(
                        _BackingBlock(
                            mode="k8v4",
                            head_dim=D,
                            dtype=cold_k.dtype,
                            payload=(kd_all[:, :, s:e, :], ks_all[:, :, s:e, :], vd_all[:, :, s:e, :], vs_all[:, :, s:e, :]),
                        )
                    )
        elif self.backing_store == "cpu_raw":
            mx.eval(cold_k, cold_v)
            k_np = np.array(cold_k.astype(mx.float16))
            v_np = np.array(cold_v.astype(mx.float16))
            for i in range(n_new):
                s, e = i * C_b, (i + 1) * C_b
                self._backing_blocks.append(
                    _BackingBlock(mode="cpu_raw", head_dim=D, dtype=cold_k.dtype, payload=(k_np[:, :, s:e, :], v_np[:, :, s:e, :]))
                )
        elif self.backing_store == "raw":
            for i in range(n_new):
                s, e = i * C_b, (i + 1) * C_b
                self._backing_blocks.append(
                    _BackingBlock(mode="raw", head_dim=D, dtype=cold_k.dtype, payload=(cold_k[:, :, s:e, :], cold_v[:, :, s:e, :]))
                )

        # 2. Vectorized Convex Leaf Compression (NoPE or Post-RoPE)
        lk, lv, lm = self.compressor.compress(cold_k, cold_v)  # (B, H, n_new, S, D), (B, H, n_new, S)
        self._num_cold_blocks += n_new

        # 3. Archive per-block leaves (needed for sibling unpack when promoting inside a parent)
        if self.retain_leaf_archive:
            for i in range(n_new):
                self._leaf_archive.append(
                    (lk[:, :, i : i + 1, :, :], lv[:, :, i : i + 1, :, :], lm[:, :, i : i + 1, :])
                )

        # 4. Append to uncompacted tail leaves
        if self._tail_leaf_k is None:
            self._tail_leaf_k = lk
            self._tail_leaf_v = lv
            self._tail_leaf_m = lm
        else:
            self._tail_leaf_k = mx.concatenate([self._tail_leaf_k, lk], axis=2)
            self._tail_leaf_v = mx.concatenate([self._tail_leaf_v, lv], axis=2)
            self._tail_leaf_m = mx.concatenate([self._tail_leaf_m, lm], axis=2)

        # 5. Compact complete groups of `parent_group_size` tail leaves into Associative Semigroup Parents!
        G = self.parent_group_size
        n_tail_now = int(self._tail_leaf_k.shape[2])
        n_new_parents = n_tail_now // G
        if n_new_parents > 0:
            take = n_new_parents * G
            pk_new, pv_new, pm_new = compact_semigroup_parents(
                self._tail_leaf_k[:, :, :take, :, :],
                self._tail_leaf_v[:, :, :take, :, :],
                self._tail_leaf_m[:, :, :take, :],
                parent_group_size=G,
            )
            pk_flat = pk_new.reshape(B, H, n_new_parents * self.dual_slots, D)
            pv_flat = pv_new.reshape(B, H, n_new_parents * self.dual_slots, D)
            if parent_k is None:
                parent_k = pk_flat
                parent_v = pv_flat
                self._parent_m = pm_new
            else:
                parent_k = mx.concatenate([parent_k, pk_flat], axis=2)
                parent_v = mx.concatenate([parent_v, pv_flat], axis=2)
                self._parent_m = mx.concatenate([self._parent_m, pm_new], axis=2)
            self._num_parents += n_new_parents

            rem = n_tail_now - take
            if rem > 0:
                self._tail_leaf_k = self._tail_leaf_k[:, :, take:, :, :]
                self._tail_leaf_v = self._tail_leaf_v[:, :, take:, :, :]
                self._tail_leaf_m = self._tail_leaf_m[:, :, take:, :]
            else:
                self._tail_leaf_k = None
                self._tail_leaf_v = None
                self._tail_leaf_m = None

        return parent_k, parent_v

    # ------------------------------------------------------------------
    # Public Cache Update, Fetch, SDPA, Selective Unpack, Trim
    # ------------------------------------------------------------------

    def update(self, keys: mx.array, values: mx.array) -> None:
        """Ingest new `(keys, values)` of shape `(B, H_kv, L, D)` into the hierarchical cache."""
        B, H, L, D = keys.shape
        if L == 0:
            return

        if self._active_k is None:
            self._batch = B
            self._h_kv = H
            self._head_dim = D
            self._dtype = keys.dtype

        # Fast path: single-token or small decode step that fits cleanly in active recent slack without spilling!
        if (
            self._active_k is not None
            and self._sink_len >= self.sink_tokens
            and (self._recent_len + L) < (self.recent_window + self.block_size)
            and (self._prefix_len + self._recent_len + L) <= self._active_cap
        ):
            pos = self._prefix_len + self._recent_len
            self._active_k[:, :, pos : pos + L, :] = keys
            self._active_v[:, :, pos : pos + L, :] = values
            # Note: _active_log_mass[pos : pos + L] is already pre-initialized to 0.0!
            self._recent_len += L
            self.offset += L
            return

        # General path: fill sink (if incomplete), append to recent, spill full cold blocks, compact parents
        sink_k, sink_v = self._get_sink_kv()
        parent_k, parent_v = self._get_parent_kv()
        recent_k, recent_v = self._get_recent_kv()

        rem_k, rem_v = keys, values
        rem_L = L

        # 1. Fill attention sink prefix up to sink_tokens
        if self._sink_len < self.sink_tokens and rem_L > 0:
            need = self.sink_tokens - self._sink_len
            take = min(rem_L, need)
            sk_add = rem_k[:, :, :take, :]
            sv_add = rem_v[:, :, :take, :]
            sink_k = sk_add if sink_k is None else mx.concatenate([sink_k, sk_add], axis=2)
            sink_v = sv_add if sink_v is None else mx.concatenate([sink_v, sv_add], axis=2)
            self._sink_len += take
            rem_k = rem_k[:, :, take:, :]
            rem_v = rem_v[:, :, take:, :]
            rem_L -= take

        # 2. Append remaining tokens to recent tail
        if rem_L > 0:
            recent_k = rem_k if recent_k is None else mx.concatenate([recent_k, rem_k], axis=2)
            recent_v = rem_v if recent_v is None else mx.concatenate([recent_v, rem_v], axis=2)

        # 3. Spill overflow from recent into cold leaf / parent hierarchy in multiples of block_size
        rec_len = 0 if recent_k is None else int(recent_k.shape[2])
        if rec_len >= self.recent_window + self.block_size:
            n_spill_blocks = (rec_len - self.recent_window) // self.block_size
            spill_n = n_spill_blocks * self.block_size
            cold_k = recent_k[:, :, :spill_n, :]
            cold_v = recent_v[:, :, :spill_n, :]
            recent_k = recent_k[:, :, spill_n:, :]
            recent_v = recent_v[:, :, spill_n:, :]
            parent_k, parent_v = self._ingest_cold_blocks(cold_k, cold_v, parent_k, parent_v)

        self.offset += L
        self._rebuild_active_arena(sink_k, sink_v, parent_k, parent_v, recent_k, recent_v)

    def _build_slot_positions_array(self, *, extra_slack: int = 0) -> mx.array:
        """Build int32 token positions `(active_slots + extra_slack,)` matching the active GPU arena."""
        pos: list[int] = []
        # 1. Sink slots
        if self._sink_len > 0:
            pos.extend(range(0, self._sink_len))
        # 2. Cold Semigroup Parents (centroid position per parent)
        G = self.parent_group_size
        cb = self.block_size
        if self._num_parents > 0:
            half_p = (G * cb) // 2
            for p_idx in range(self._num_parents):
                center = self._sink_len + p_idx * G * cb + half_p
                pos.extend([center] * self.dual_slots)
        # 3. Unpacked Sibling Leaves
        if self._unpacked_parents:
            half_b = cb // 2
            for p_idx in sorted(self._unpacked_parents):
                b_start = p_idx * G
                b_end = min(self._num_cold_blocks, b_start + G)
                for b_id in range(b_start, b_end):
                    if b_id in self._promoted_blocks and self._has_backing(b_id):
                        continue
                    if b_id < len(self._leaf_archive):
                        center = self._sink_len + b_id * cb + half_b
                        pos.extend([center] * self.dual_slots)
        # 4. Active Uncompacted Tail Leaves
        tail_start_id = self._num_parents * G
        n_tail = self._num_cold_blocks - tail_start_id
        if n_tail > 0 and self._tail_leaf_k is not None:
            half_b = cb // 2
            for i in range(n_tail):
                b_id = tail_start_id + i
                center = self._sink_len + b_id * cb + half_b
                pos.extend([center] * self.dual_slots)
        # 5. Promoted Tier-0 Raw Blocks (exact token positions!)
        if self._promoted_blocks:
            for b_id in sorted(self._promoted_blocks):
                if not self._has_backing(b_id):
                    continue
                b_start_tok = self._sink_len + b_id * cb
                pos.extend(range(b_start_tok, b_start_tok + cb))
        # 6. Recent raw tail + pre-filled decode slack (exact consecutive token positions!)
        rec_total = self._recent_len + max(0, int(extra_slack))
        if rec_total > 0:
            rec_start = max(0, self.offset - self._recent_len)
            pos.extend(range(rec_start, rec_start + rec_total))
        return mx.array(pos, dtype=mx.int32)

    def slot_positions(self) -> mx.array:
        """Return O(1) cached int32 token positions `(active_slots,)` matching `fetch_with_log_mass()`."""
        s_act = self.active_slots
        if self._active_pos is not None and s_act <= int(self._active_pos.shape[0]):
            return self._active_pos[:s_act]
        return self._build_slot_positions_array(extra_slack=0)

    def fetch_with_log_mass(self) -> tuple[mx.array, mx.array, mx.array]:
        """Return active `(keys, values, log_mass)` for mass-aware attention.

        Shapes:
            keys:     (B, H_kv, S_active, D)
            values:   (B, H_kv, S_active, D)
            log_mass: (B, H_kv, S_active) in float32
        """
        if self._active_k is None or self.offset == 0:
            raise ValueError("Cannot fetch from an empty ConvexHierarchicalKVCache")
        s_act = self.active_slots
        return (
            self._active_k[:, :, :s_act, :],
            self._active_v[:, :, :s_act, :],
            self._active_log_mass[:, :, :s_act],
        )

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        """Standard mlx_lm KV cache interface: ingest `(keys, values)` and return `(k, v)` for SDPA.

        Causality handling:
          - For decode (`L == 1`) and chunked prefill (`L <= recent_window`): all `L` new tokens live
            raw at the tail of the active arena, while all preceding active slots are strictly `< prev`,
            so causal attention + log_mass over the returned compressed cache is 100% causal.
          - For single-shot large prefill (`L > recent_window`): immediately compresses the cold region
            in cache state so persistent VRAM stays compressed, while returning causally exact
            `[prev_active, keys]` (and storing one-shot transient log_mass for `sdpa()`) so every token
            in the large prefill attends causally without leaking future tokens inside compressed blocks!
        """
        B, H, L, D = keys.shape
        self._transient_sdpa_log_mass = None

        if L > self.recent_window:
            if self.offset > 0:
                prev_k, prev_v, prev_lm = self.fetch_with_log_mass()
                k_ret = mx.concatenate([prev_k, keys], axis=2)
                v_ret = mx.concatenate([prev_v, values], axis=2)
                lm_ret = mx.concatenate([prev_lm, mx.zeros((B, H, L), dtype=mx.float32)], axis=2)
            else:
                k_ret = keys
                v_ret = values
                lm_ret = mx.zeros((B, H, L), dtype=mx.float32)
            self.update(keys, values)
            self._transient_sdpa_log_mass = lm_ret
            return k_ret, v_ret

        self.update(keys, values)
        k_act, v_act, _ = self.fetch_with_log_mass()
        return k_act, v_act

    def make_mask(
        self,
        N: int,
        return_array: bool = False,
        window_size: int | None = None,
    ) -> mx.array | str | None:
        """mlx_lm compatible mask hook (note: mass-aware SDPA applies exact per-head log_mass in `sdpa()`)."""
        if N == 1:
            return None
        return "causal"

    def sdpa(
        self,
        queries: mx.array,
        *,
        scale: float | None = None,
        keys: mx.array | None = None,
        values: mx.array | None = None,
        log_mass: mx.array | None = None,
        mask: mx.array | str | None = None,
        sinks: mx.array | None = None,
    ) -> mx.array:
        """Mass-aware MLX fast Scaled Dot-Product Attention (`attn_logits + log(mass_j)`).

        Supports GQA (`H_q % H_kv == 0`), exact causal masking when `L_q > 1`, `-inf` deactivated
        parent slots (zero double counting), and optional attention sinks.
        """
        B, H_q, L_q, D = queries.shape
        if scale is None:
            scale = D ** -0.5

        if keys is None or values is None:
            k_use, v_use, lm_use = self.fetch_with_log_mass()
        else:
            k_use, v_use = keys, values
            if log_mass is not None:
                lm_use = log_mass
            elif (
                self._transient_sdpa_log_mass is not None
                and self._transient_sdpa_log_mass.shape[2] == k_use.shape[2]
            ):
                lm_use = self._transient_sdpa_log_mass
                self._transient_sdpa_log_mass = None
            else:
                _, _, lm_act = self.fetch_with_log_mass()
                if lm_act.shape[2] == k_use.shape[2]:
                    lm_use = lm_act
                else:
                    lm_use = mx.zeros((B, k_use.shape[1], k_use.shape[2]), dtype=mx.float32)

        H_kv = int(k_use.shape[1])
        S_k = int(k_use.shape[2])
        if H_q % H_kv != 0:
            raise ValueError(f"H_q={H_q} must be divisible by H_kv={H_kv}")

        # Expand per-KV-head log_mass to (B, H_q, 1, S_k) for mx.fast.scaled_dot_product_attention
        if H_q != H_kv:
            lm_q = mx.repeat(lm_use, H_q // H_kv, axis=1)[:, :, None, :]
        else:
            lm_q = lm_use[:, :, None, :]

        # Combine with causal or user-supplied mask
        if isinstance(mask, mx.array):
            if mask.dtype == mx.bool_:
                combined = mx.where(mask, lm_q, mx.full((), -math.inf, dtype=mx.float32))
            else:
                combined = lm_q + mask.astype(mx.float32)
        elif L_q > 1 and (mask == "causal" or mask is None):
            # Query i in [0..L_q-1] attends to all prefix slots (< S_k - L_q) and causal chunk slots <= (S_k - L_q) + i
            q_pos = mx.arange(S_k - L_q, S_k, dtype=mx.int32)[:, None]  # (L_q, 1)
            k_pos = mx.arange(S_k, dtype=mx.int32)[None, :]  # (1, S_k)
            allowed = (k_pos <= q_pos)[None, None, :, :]  # (1, 1, L_q, S_k)
            combined = mx.where(allowed, lm_q, mx.full((), -math.inf, dtype=mx.float32))
        else:
            combined = lm_q

        # Fast SDPA expects mask compatible with queries dtype (float16/bfloat16/float32)
        attn_mask = combined.astype(queries.dtype)
        return mx.fast.scaled_dot_product_attention(
            queries,
            k_use,
            v_use,
            scale=float(scale),
            mask=attn_mask,
            sinks=sinks,
        )

    def score_cold_blocks(
        self,
        queries: mx.array,
        *,
        top_k: int = 4,
        level: Literal["hierarchical", "leaf"] = "hierarchical",
        top_parents: int = 2,
    ) -> list[int]:
        """Score compressed cold blocks against `queries` (B, H_q, L_q, D) to select block IDs for unpack.

        Thanks to the Zero-Breaker convex hull property + dual-slot salient partitioning, blocks
        containing needle keys score cleanly without false-positive breakers.
        """
        if self._num_cold_blocks == 0 or top_k <= 0:
            return []
        B, H_q, L_q, D = queries.shape
        H_kv = self._h_kv
        g_q = H_q // H_kv
        q_f = queries.astype(mx.float32).reshape(B, H_kv, g_q * L_q, D)

        candidate_ids: list[int]
        G = self.parent_group_size
        compacted_blocks = self._num_parents * G

        if level == "hierarchical" and self._num_parents > 0:
            parent_k, _ = self._get_parent_kv()
            # parent_k: (B, H_kv, N_p * S, D)
            p_scores = (q_f @ parent_k.astype(mx.float32).transpose(0, 1, 3, 2)).reshape(
                B, H_kv, g_q * L_q, self._num_parents, self.dual_slots
            )
            # Max score over batch, heads, queries, and dual slots per parent
            p_max = mx.max(p_scores, axis=(0, 1, 2, 4))  # (N_p,)
            mx.eval(p_max)
            p_np = np.array(p_max)
            k_p = min(self._num_parents, max(1, int(top_parents)))
            top_p_ids = np.argsort(-p_np)[:k_p].tolist()
            candidate_ids = []
            for p_id in top_p_ids:
                candidate_ids.extend(range(p_id * G, min(compacted_blocks, (p_id + 1) * G)))
            # Always include any uncompacted tail leaf blocks as candidates too
            candidate_ids.extend(range(compacted_blocks, self._num_cold_blocks))
        else:
            candidate_ids = list(range(self._num_cold_blocks))

        if not candidate_ids:
            return []

        # Score candidate leaf blocks using leaf archive (or tail leaves if leaf archive disabled)
        leaf_k_list: list[mx.array] = []
        valid_ids: list[int] = []
        for b_id in candidate_ids:
            if b_id < len(self._leaf_archive):
                leaf_k_list.append(self._leaf_archive[b_id][0].reshape(B, H_kv, self.dual_slots, D))
                valid_ids.append(b_id)
            elif b_id >= compacted_blocks and self._tail_leaf_k is not None:
                t_idx = b_id - compacted_blocks
                leaf_k_list.append(
                    self._tail_leaf_k[:, :, t_idx : t_idx + 1, :, :].reshape(B, H_kv, self.dual_slots, D)
                )
                valid_ids.append(b_id)

        if not valid_ids:
            return []

        cand_k = mx.concatenate(leaf_k_list, axis=2).astype(mx.float32)  # (B, H_kv, len(valid)*S, D)
        l_scores = (q_f @ cand_k.transpose(0, 1, 3, 2)).reshape(
            B, H_kv, g_q * L_q, len(valid_ids), self.dual_slots
        )
        l_max = mx.max(l_scores, axis=(0, 1, 2, 4))  # (len(valid),)
        mx.eval(l_max)
        l_np = np.array(l_max)
        order = np.argsort(-l_np)[: min(len(valid_ids), int(top_k))]
        return [valid_ids[int(i)] for i in order]

    def promote_blocks(self, block_ids: Iterable[int]) -> list[int]:
        """Exact Selective Leaf Unpack for cold leaf `block_ids`.

        For each promoted block `b`:
          1. If `b` belongs to a compacted parent `p = b // parent_group_size`, marks parent `p`
             inactive (`-inf` log-mass mask -> zero double counting!) and activates all sibling
             leaves in `[p*G .. (p+1)*G - 1]` at 16x leaf resolution.
          2. Promotes targeted block `b` to Tier-0 Raw (`raw` / `k8v4` backing store, mass = 1.0).
          3. Rebuilds the active GPU arena with exact mass conservation (`sum(exp(log_mass)) == offset`).

        Returns sorted list of newly promoted block IDs.
        """
        newly_promoted: list[int] = []
        G = self.parent_group_size
        compacted_blocks = self._num_parents * G

        for raw_id in block_ids:
            b_id = int(raw_id)
            if b_id < 0 or b_id >= self._num_cold_blocks:
                continue
            if b_id in self._promoted_blocks:
                continue
            self._promoted_blocks.add(b_id)
            newly_promoted.append(b_id)
            if b_id < compacted_blocks:
                self._unpacked_parents.add(b_id // G)

        if not newly_promoted:
            return []

        sink_k, sink_v = self._get_sink_kv()
        parent_k, parent_v = self._get_parent_kv()
        recent_k, recent_v = self._get_recent_kv()
        self._rebuild_active_arena(sink_k, sink_v, parent_k, parent_v, recent_k, recent_v)
        return sorted(newly_promoted)

    def inject_promoted_raw_blocks(
        self, raw_blocks: dict[int, tuple[mx.array, mx.array]]
    ) -> list[int]:
        """Inject externally restored Tier-2 (e.g., NVMe k8v4) raw blocks and promote them into Tier-0."""
        valid_ids: list[int] = []
        for raw_id, (k_raw, v_raw) in raw_blocks.items():
            b_id = int(raw_id)
            if 0 <= b_id < self._num_cold_blocks:
                self._promoted_cache[b_id] = (
                    k_raw.astype(self._dtype),
                    v_raw.astype(self._dtype),
                )
                valid_ids.append(b_id)
        if not valid_ids:
            return []
        return self.promote_blocks(valid_ids)

    def demote_blocks(self, block_ids: Iterable[int] | None = None) -> list[int]:
        """Demote promoted cold blocks back to the compressed hierarchy (re-activating parents if empty)."""
        if not self._promoted_blocks:
            return []
        if block_ids is None:
            removed = sorted(self._promoted_blocks)
            self._promoted_blocks.clear()
            self._unpacked_parents.clear()
            self._promoted_cache.clear()
        else:
            removed = []
            G = self.parent_group_size
            for raw_id in block_ids:
                b_id = int(raw_id)
                if b_id in self._promoted_blocks:
                    self._promoted_blocks.remove(b_id)
                    self._promoted_cache.pop(b_id, None)
                    removed.append(b_id)
            if not removed:
                return []
            # Recompute which parents still have at least one promoted child
            compacted_blocks = self._num_parents * G
            self._unpacked_parents = {
                b // G for b in self._promoted_blocks if b < compacted_blocks
            }

        sink_k, sink_v = self._get_sink_kv()
        parent_k, parent_v = self._get_parent_kv()
        recent_k, recent_v = self._get_recent_kv()
        self._rebuild_active_arena(sink_k, sink_v, parent_k, parent_v, recent_k, recent_v)
        return sorted(removed)

    def broadcast_batch(
        self, batch_size: int, *, copy_backing: bool = True
    ) -> "ConvexHierarchicalKVCache":
        """Clone a B=1 cache into an independent B=`batch_size` batched cache for multi-lane decode."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if self._batch not in (0, 1):
            raise ValueError(f"broadcast_batch requires source batch in (0, 1), got {self._batch}")

        def _rep(arr: mx.array | None) -> mx.array | None:
            if arr is None:
                return None
            return mx.array(arr) if batch_size == 1 else mx.repeat(arr, batch_size, axis=0)

        out = ConvexHierarchicalKVCache(
            sink_tokens=self.sink_tokens,
            recent_window=self.recent_window,
            block_size=self.block_size,
            dual_slots=self.dual_slots,
            parent_group_size=self.parent_group_size,
            rope_mode=self.rope_mode,
            partition_mode=self.partition_mode,
            backing_store=self.backing_store,
            retain_leaf_archive=self.retain_leaf_archive,
            kmeans_iters=self.compressor.kmeans_iters,
        )
        out.offset = self.offset
        out._batch = 0 if self._batch == 0 else int(batch_size)
        out._h_kv = self._h_kv
        out._head_dim = self._head_dim
        out._dtype = self._dtype
        out._sink_len = self._sink_len
        out._recent_len = self._recent_len
        out._prefix_len = self._prefix_len
        out._active_cap = self._active_cap
        out._num_cold_blocks = self._num_cold_blocks
        out._num_parents = self._num_parents
        out._active_k = _rep(self._active_k)
        out._active_v = _rep(self._active_v)
        out._active_log_mass = _rep(self._active_log_mass)
        out._active_pos = None if self._active_pos is None else mx.array(self._active_pos)
        out._parent_m = _rep(self._parent_m)
        out._tail_leaf_k = _rep(self._tail_leaf_k)
        out._tail_leaf_v = _rep(self._tail_leaf_v)
        out._tail_leaf_m = _rep(self._tail_leaf_m)
        out._leaf_archive = [(_rep(k), _rep(v), _rep(m)) for (k, v, m) in self._leaf_archive]
        out._promoted_blocks = set(self._promoted_blocks)
        out._unpacked_parents = set(self._unpacked_parents)
        def _rep_payload_item(x: Any) -> Any:
            if x is None:
                return None
            if isinstance(x, mx.array):
                return mx.repeat(x, batch_size, axis=0)
            return np.repeat(x, batch_size, axis=0)

        # Always preserve already-promoted raw blocks so arena rebuilds never drop promoted evidence!
        out._promoted_cache = {
            bid: (_rep(k), _rep(v)) for bid, (k, v) in self._promoted_cache.items()
        }
        if copy_backing:
            out._backing_blocks = [
                _BackingBlock(
                    mode=blk.mode,
                    head_dim=blk.head_dim,
                    dtype=blk.dtype,
                    payload=tuple(_rep_payload_item(item) for item in blk.payload),
                )
                for blk in self._backing_blocks
            ]
        else:
            out._backing_blocks = []
            out.backing_store = "none"
        if out._active_k is not None:
            mx.eval(out._active_k, out._active_v, out._active_log_mass)
        return out

    def trim(self, n: int) -> int:
        """Trim `n` most recent tokens from the cache.

        - O(1) zero-copy exact rollback when `n <= recent_len` (covers speculative decode rejection!).
        - Full deep rollback across cold blocks when `backing_store != none` (or cold-block aligned
          rollback when `backing_store == none`).
        """
        n = min(self.offset, max(0, int(n)))
        if n == 0:
            return 0

        self._transient_sdpa_log_mass = None

        # Fast path: O(1) zero-copy rollback inside recent window
        if n <= self._recent_len:
            self._recent_len -= n
            self.offset -= n
            return n

        target = self.offset - n
        if target == 0:
            self.reset()
            return n

        # Deep rollback into sink only
        if target <= self.sink_tokens:
            sink_k, sink_v = self._get_sink_kv()
            new_sink_k = sink_k[:, :, :target, :]
            new_sink_v = sink_v[:, :, :target, :]
            self._parent_m = None
            self._num_parents = 0
            self._tail_leaf_k = None
            self._tail_leaf_v = None
            self._tail_leaf_m = None
            self._num_cold_blocks = 0
            self._leaf_archive.clear()
            self._backing_blocks.clear()
            self._promoted_blocks.clear()
            self._unpacked_parents.clear()
            self._promoted_cache.clear()
            self.offset = target
            self._rebuild_active_arena(new_sink_k, new_sink_v, None, None, None, None)
            return n

        # Deep rollback into cold region
        sink_k, sink_v = self._get_sink_kv()
        parent_k, parent_v = self._get_parent_kv()

        cold_needed = target - self.sink_tokens
        keep_blocks = cold_needed // self.block_size
        rem_tokens = cold_needed % self.block_size

        new_recent_k: mx.array | None = None
        new_recent_v: mx.array | None = None
        actual_target = target

        if rem_tokens > 0:
            if self.backing_store != "none" and 0 <= keep_blocks < len(self._backing_blocks):
                bk, bv = self._backing_blocks[keep_blocks].unpack()
                new_recent_k = bk[:, :, :rem_tokens, :]
                new_recent_v = bv[:, :, :rem_tokens, :]
            else:
                # Without raw backing store, align cleanly to cold block boundary
                actual_target = self.sink_tokens + keep_blocks * self.block_size

        trimmed_actual = self.offset - actual_target

        # Truncate cold metadata & parents to `keep_blocks`
        G = self.parent_group_size
        new_num_parents = keep_blocks // G
        if new_num_parents == 0:
            parent_k = None
            parent_v = None
            self._parent_m = None
        else:
            p_slots = new_num_parents * self.dual_slots
            parent_k = parent_k[:, :, :p_slots, :]
            parent_v = parent_v[:, :, :p_slots, :]
            self._parent_m = self._parent_m[:, :, :new_num_parents, :]
        self._num_parents = new_num_parents

        # Rebuild uncompacted tail leaves [new_num_parents * G .. keep_blocks - 1]
        tail_start = new_num_parents * G
        n_tail = keep_blocks - tail_start
        if n_tail > 0 and len(self._leaf_archive) >= keep_blocks:
            self._tail_leaf_k = mx.concatenate(
                [self._leaf_archive[b][0] for b in range(tail_start, keep_blocks)], axis=2
            )
            self._tail_leaf_v = mx.concatenate(
                [self._leaf_archive[b][1] for b in range(tail_start, keep_blocks)], axis=2
            )
            self._tail_leaf_m = mx.concatenate(
                [self._leaf_archive[b][2] for b in range(tail_start, keep_blocks)], axis=2
            )
        else:
            self._tail_leaf_k = None
            self._tail_leaf_v = None
            self._tail_leaf_m = None

        self._num_cold_blocks = keep_blocks
        del self._leaf_archive[keep_blocks:]
        del self._backing_blocks[keep_blocks:]
        self._promoted_blocks = {b for b in self._promoted_blocks if b < keep_blocks}
        self._promoted_cache = {b: v for b, v in self._promoted_cache.items() if b < keep_blocks}
        self._unpacked_parents = {
            b // G for b in self._promoted_blocks if b < new_num_parents * G
        }

        self.offset = actual_target
        self._rebuild_active_arena(sink_k, sink_v, parent_k, parent_v, new_recent_k, new_recent_v)
        return trimmed_actual


# ---------------------------------------------------------------------------
# mlx_lm Mass-Aware SDPA Integration Context Manager
# ---------------------------------------------------------------------------


def convex_scaled_dot_product_attention(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    cache: Any,
    scale: float,
    mask: Any,
    sinks: mx.array | None = None,
    *,
    fallback_sdpa: Any = None,
) -> mx.array:
    """Drop-in SDPA dispatcher routing ConvexHierarchicalKVCache to exact mass-aware attention."""
    if isinstance(cache, ConvexHierarchicalKVCache):
        return cache.sdpa(
            queries,
            scale=scale,
            keys=keys,
            values=values,
            mask=mask,
            sinks=sinks,
        )
    if fallback_sdpa is not None:
        return fallback_sdpa(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)
    return mx.fast.scaled_dot_product_attention(queries, keys, values, scale=scale, mask=mask, sinks=sinks)


@contextlib.contextmanager
def use_convex_sdpa(model: Any):
    """Context manager enabling per-layer mass-aware `log(mass)` SDPA on any mlx_lm model.

    Temporarily wraps `scaled_dot_product_attention` on the model module and restores it on exit.
    """
    import inspect

    mod = inspect.getmodule(type(model))
    patched: list[tuple[Any, str, Any]] = []
    seen_mods: set[int] = set()

    candidate_mods = []
    if mod is not None:
        candidate_mods.append(mod)
    if hasattr(model, "model"):
        inner_mod = inspect.getmodule(type(model.model))
        if inner_mod is not None:
            candidate_mods.append(inner_mod)
    if hasattr(model, "layers") and len(model.layers) > 0:
        layer_mod = inspect.getmodule(type(model.layers[0]))
        if layer_mod is not None:
            candidate_mods.append(layer_mod)

    for m in candidate_mods:
        if id(m) in seen_mods:
            continue
        seen_mods.add(id(m))
        orig = getattr(m, "scaled_dot_product_attention", None)
        if orig is not None:
            def _make_wrapper(orig_fn):
                def _wrapped(queries, keys, values, cache, scale, mask, sinks=None):
                    return convex_scaled_dot_product_attention(
                        queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks, fallback_sdpa=orig_fn
                    )
                return _wrapped

            setattr(m, "scaled_dot_product_attention", _make_wrapper(orig))
            patched.append((m, "scaled_dot_product_attention", orig))

    try:
        yield
    finally:
        for m, attr, orig in patched:
            setattr(m, attr, orig)


def promote_convex_blocks_for_query(
    caches: Sequence[Any],
    prompt_ids: Sequence[int],
    tokenizer: Any,
    query: str,
    *,
    top_k: int = 4,
    halo_blocks: int = 1,
) -> list[int]:
    """Use Track A ByteEngramIndex to locate cold KV blocks matching `query` and promote them to Tier-0 Raw.

    Supports both flat `list[ConvexHierarchicalKVCache]` and Inkling `list[CacheList(kv, conv)]`.
    Returns the sorted list of promoted block IDs.
    """
    from .photon_context import ByteEngramIndex

    convex_caches: list[ConvexHierarchicalKVCache] = []
    for entry in caches:
        if isinstance(entry, ConvexHierarchicalKVCache):
            convex_caches.append(entry)
        elif hasattr(entry, "caches"):
            for sub in entry.caches:
                if isinstance(sub, ConvexHierarchicalKVCache):
                    convex_caches.append(sub)
    if not convex_caches or not query or not query.strip():
        return []

    ref = convex_caches[0]
    n_cold = ref.num_cold_blocks
    if n_cold <= 0:
        return []
    cb = ref.block_size
    sink = ref.sink_tokens
    cold_texts = [
        tokenizer.decode(list(prompt_ids[sink + b * cb : sink + (b + 1) * cb]))
        for b in range(n_cold)
        if sink + (b + 1) * cb <= len(prompt_ids)
    ]
    if not cold_texts:
        return []
    engram = ByteEngramIndex(cold_texts)
    scores = engram.score_blocks(query)
    if not any(s > 0.0 for s in scores):
        return []
    ranked = [i for i in sorted(range(len(scores)), key=lambda idx: -scores[idx]) if scores[i] > 0.0]
    seed_bids = ranked[: max(1, int(top_k))]
    target_set: set[int] = set()
    halo = max(0, int(halo_blocks))
    for bid in seed_bids:
        for d in range(-halo, halo + 1):
            nb = bid + d
            if 0 <= nb < n_cold:
                target_set.add(nb)
    target_bids = sorted(target_set)
    for cc in convex_caches:
        cc.promote_blocks(target_bids)
    return target_bids


def broadcast_inkling_cache(
    caches: Sequence[Any],
    batch_size: int,
    *,
    copy_backing: bool = True,
    always_clone: bool = False,
) -> list[Any]:
    """Broadcast/clone a B=1 Inkling `list[CacheList(kv, ArraysCache(4))]` cleanly to B=`batch_size`."""
    from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, RotatingKVCache
    from .kv_cache import HadamardQuantKVCache, QuantRotatingKVCache

    if batch_size == 1 and not always_clone:
        return list(caches)

    def _rep(a: mx.array | None) -> mx.array | None:
        if a is None:
            return None
        return mx.array(a) if batch_size == 1 else mx.repeat(a, batch_size, axis=0)

    out_list: list[Any] = []
    for cl in caches:
        kv_src = cl.caches[0]
        conv_src = cl.caches[1]

        if isinstance(kv_src, ConvexHierarchicalKVCache):
            kv_new: Any = kv_src.broadcast_batch(batch_size, copy_backing=copy_backing)
        elif isinstance(kv_src, HadamardQuantKVCache):
            kv_new = HadamardQuantKVCache(
                kv_src.k_bits, kv_src.v_bits, rotate_k=kv_src.rotate_k, rotate_v=kv_src.rotate_v
            )
            kv_new.offset = kv_src.offset
            kv_new.k_data = _rep(kv_src.k_data)
            kv_new.k_scales = _rep(kv_src.k_scales)
            kv_new.v_data = _rep(kv_src.v_data)
            kv_new.v_scales = _rep(kv_src.v_scales)
        elif isinstance(kv_src, QuantRotatingKVCache):
            kv_new = QuantRotatingKVCache(
                max_size=kv_src.max_size,
                slack=kv_src.slack,
                k_bits=kv_src.k_bits,
                v_bits=kv_src.v_bits,
                rotate_k=kv_src.rotate_k,
                rotate_v=kv_src.rotate_v,
            )
            kv_new.offset = kv_src.offset
            kv_new.k_data = _rep(kv_src.k_data)
            kv_new.k_scales = _rep(kv_src.k_scales)
            kv_new.v_data = _rep(kv_src.v_data)
            kv_new.v_scales = _rep(kv_src.v_scales)
        elif isinstance(kv_src, RotatingKVCache):
            kv_new = RotatingKVCache(max_size=kv_src.max_size, keep=kv_src.keep)
            kv_new.offset = kv_src.offset
            kv_new._idx = kv_src._idx
            kv_new.keys = _rep(kv_src.keys)
            kv_new.values = _rep(kv_src.values)
        elif isinstance(kv_src, KVCache):
            kv_new = KVCache()
            kv_new.offset = kv_src.offset
            kv_new.keys = _rep(kv_src.keys)
            kv_new.values = _rep(kv_src.values)
        else:
            raise TypeError(f"Unsupported cache type for broadcast_inkling_cache: {type(kv_src)}")

        conv_new = ArraysCache(len(conv_src.cache))
        for ci, arr in enumerate(conv_src.cache):
            conv_new[ci] = _rep(arr)
        out_list.append(CacheList(kv_new, conv_new))
    return out_list


__all__ = [
    "ConvexLeafCompressor",
    "ConvexHierarchicalKVCache",
    "audit_zero_breaker",
    "broadcast_inkling_cache",
    "compact_semigroup_parents",
    "compress_convex_leaf",
    "convex_scaled_dot_product_attention",
    "promote_convex_blocks_for_query",
    "semigroup_merge",
    "use_convex_sdpa",
]
