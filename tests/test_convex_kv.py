"""Unit & integration tests for Clean-Room Zero-Breaker Hierarchical Convex KV Cache."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inkling_lab.convex_kv import (  # noqa: E402
    ConvexHierarchicalKVCache,
    ConvexLeafCompressor,
    audit_zero_breaker,
    compact_semigroup_parents,
    compress_convex_leaf,
    semigroup_merge,
)
from inkling_lab.kv_cache import (  # noqa: E402
    ConvexHierarchicalKVCache as ExportedConvexCache,
    HadamardQuantKVCache,
    QuantRotatingKVCache,
    SinkWindowQuantKVCache,
    make_kv_cache,
)


def _total_effective_mass(log_mass: mx.array) -> mx.array:
    """Compute sum_j exp(log_mass[j]) with exp(-inf) == 0 along sequence axis."""
    eff = mx.where(mx.isneginf(log_mass), mx.zeros_like(log_mass), mx.exp(log_mass))
    return mx.sum(eff, axis=-1)


def _manual_mass_sdpa_ref(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    log_mass: mx.array,
    scale: float,
    causal: bool = False,
) -> mx.array:
    B, H_q, L_q, D = q.shape
    H_kv = k.shape[1]
    S_k = k.shape[2]
    rep = H_q // H_kv
    k_rep = mx.repeat(k, rep, axis=1).astype(mx.float32)
    v_rep = mx.repeat(v, rep, axis=1).astype(mx.float32)
    lm_rep = mx.repeat(log_mass, rep, axis=1).astype(mx.float32)[:, :, None, :]

    logits = (q.astype(mx.float32) @ k_rep.transpose(0, 1, 3, 2)) * scale + lm_rep
    if causal and L_q > 1:
        q_pos = mx.arange(S_k - L_q, S_k, dtype=mx.int32)[:, None]
        k_pos = mx.arange(S_k, dtype=mx.int32)[None, :]
        allowed = (k_pos <= q_pos)[None, None, :, :]
        logits = mx.where(allowed, logits, mx.full((), -math.inf, dtype=mx.float32))
    probs = mx.softmax(logits, axis=-1)
    return (probs @ v_rep).astype(q.dtype)


# ---------------------------------------------------------------------------
# 1. Zero-Breaker Convex Hull Theorem (NoPE, Post-RoPE, Leaf & Semigroup Parent)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("partition_mode", ["kmeans2", "sign_proj", "salience_norm"])
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16])
def test_zero_breaker_nope_leaf_and_parents(partition_mode: str, dtype: mx.Dtype):
    mx.random.seed(123)
    B, H_q, H_kv, D = 2, 8, 2, 64
    C_b = 32
    N_blocks = 32  # 1024 tokens -> 4 parents (G=8) or 2 parents (G=16)
    Q = 32

    k_raw = mx.random.normal((B, H_kv, N_blocks * C_b, D)).astype(dtype)
    v_raw = mx.random.normal((B, H_kv, N_blocks * C_b, D)).astype(dtype)
    queries = mx.random.normal((B, H_q, Q, D)).astype(dtype)

    lk, lv, lm = compress_convex_leaf(
        k_raw,
        v_raw,
        block_size=C_b,
        dual_slots=2,
        rope_mode="nope",
        partition_mode=partition_mode,
    )
    assert lk.shape == (B, H_kv, N_blocks, 2, D)
    assert lv.shape == (B, H_kv, N_blocks, 2, D)
    assert lm.shape == (B, H_kv, N_blocks, 2)

    # Exact mass conservation: m_1 + m_2 == C_b
    mass_sum = mx.sum(lm, axis=-1)
    mx.eval(mass_sum)
    assert float(mx.max(mx.abs(mass_sum - C_b)).item()) < 1e-5
    assert float(mx.min(lm).item()) >= 1.0

    # Zero-breaker audit at Leaf tier (16x)
    res_leaf = audit_zero_breaker(queries, k_raw, lk, eps=1e-4)
    assert res_leaf["total_checks"] == B * H_q * Q * N_blocks * 2
    assert res_leaf["violations"] == 0
    assert res_leaf["violation_rate"] == 0.0
    assert res_leaf["max_excess"] <= 1e-4

    # Zero-breaker audit at Semigroup Parent tiers (G=8 -> 128x, G=16 -> 256x)
    for G in (8, 16):
        pk, pv, pm = compact_semigroup_parents(lk, lv, lm, parent_group_size=G)
        assert pk.shape == (B, H_kv, N_blocks // G, 2, D)
        p_mass_sum = mx.sum(pm, axis=-1)
        mx.eval(p_mass_sum)
        assert float(mx.max(mx.abs(p_mass_sum - G * C_b)).item()) < 1e-4

        res_p = audit_zero_breaker(queries, k_raw, pk, eps=1e-4)
        assert res_p["violations"] == 0
        assert res_p["max_excess"] <= 1e-4

    # Adversarial query test: query directly aligned with compressed keys!
    q_adv = mx.repeat(lk.reshape(B, H_kv, -1, D), H_q // H_kv, axis=1)
    res_adv = audit_zero_breaker(q_adv, k_raw, lk, eps=1e-4)
    assert res_adv["violations"] == 0
    assert res_adv["max_excess"] <= 1e-4


def test_zero_breaker_post_rope_leaf_and_parent():
    mx.random.seed(456)
    B, H_q, H_kv, D = 1, 14, 2, 64
    C_b = 32
    N_blocks = 32
    Q = 32

    rope = nn.RoPE(D, traditional=False, base=1_000_000.0)
    k_pre = mx.random.normal((B, H_kv, N_blocks * C_b, D)).astype(mx.float16)
    v_raw = mx.random.normal((B, H_kv, N_blocks * C_b, D)).astype(mx.float16)
    k_post = rope(k_pre)
    q_post = rope(mx.random.normal((B, H_q, Q, D)).astype(mx.float16), offset=N_blocks * C_b)

    comp = ConvexLeafCompressor(block_size=C_b, dual_slots=2, rope_mode="post_rope")
    lk, lv, lm = comp(k_post, v_raw)
    pk, pv, pm = compact_semigroup_parents(lk, lv, lm, parent_group_size=8)

    r_leaf = audit_zero_breaker(q_post, k_post, lk, eps=1e-4)
    r_parent = audit_zero_breaker(q_post, k_post, pk, eps=1e-4)
    assert r_leaf["violations"] == 0
    assert r_parent["violations"] == 0
    assert r_leaf["max_excess"] <= 1e-4
    assert r_parent["max_excess"] <= 1e-4


def test_degenerate_identical_block_and_needle_isolation():
    B, H, C_b, D = 1, 2, 32, 32
    # 1. All identical keys -> no NaNs, exact mass conservation, 0 excess
    k_const = mx.ones((B, H, C_b, D), dtype=mx.float32) * 0.75
    v_const = mx.ones((B, H, C_b, D), dtype=mx.float32) * -0.25
    lk, lv, lm = compress_convex_leaf(k_const, v_const, block_size=C_b, dual_slots=2)
    mx.eval(lk, lv, lm)
    assert not bool(mx.any(mx.isnan(lk)).item())
    assert not bool(mx.any(mx.isnan(lv)).item())
    assert float(mx.max(mx.abs(mx.sum(lm, axis=-1) - C_b)).item()) < 1e-5
    q = mx.random.normal((B, H, 16, D))
    r = audit_zero_breaker(q, k_const, lk, eps=1e-4)
    assert r["violations"] == 0

    # 2. Needle isolation: 31 near-zero background tokens + 1 strong salient needle token!
    mx.random.seed(7)
    bg_k = mx.random.normal((B, H, C_b, D)) * 0.05
    bg_v = mx.zeros((B, H, C_b, D))
    needle_k = mx.ones((B, H, 1, D)) * 5.0
    needle_v = mx.ones((B, H, 1, D)) * 9.0
    k_mix = mx.concatenate([bg_k[:, :, :15, :], needle_k, bg_k[:, :, 16:, :]], axis=2)
    v_mix = mx.concatenate([bg_v[:, :, :15, :], needle_v, bg_v[:, :, 16:, :]], axis=2)

    lk_n, lv_n, lm_n = compress_convex_leaf(k_mix, v_mix, block_size=C_b, dual_slots=2, partition_mode="kmeans2")
    mx.eval(lk_n, lv_n, lm_n)
    # Slot 0 (higher norm) must isolate the single needle token cleanly without background dilution!
    assert float(mx.max(mx.abs(lm_n[:, :, 0, 0] - 1.0)).item()) < 1e-5
    assert float(mx.max(mx.abs(lm_n[:, :, 0, 1] - 31.0)).item()) < 1e-5
    assert float(mx.max(mx.abs(lv_n[:, :, 0, 0, :] - 9.0)).item()) < 1e-4


# ---------------------------------------------------------------------------
# 2. Associative Semigroup Operator Algebra
# ---------------------------------------------------------------------------


def test_semigroup_associativity_and_recursive_compaction():
    mx.random.seed(99)
    shape = (1, 4, 2, 64)
    ka, va, ma = mx.random.normal(shape), mx.random.normal(shape), mx.array([[[[3.0, 29.0]]] * 4])
    kb, vb, mb = mx.random.normal(shape), mx.random.normal(shape), mx.array([[[[11.0, 21.0]]] * 4])
    kc, vc, mc = mx.random.normal(shape), mx.random.normal(shape), mx.array([[[[7.0, 25.0]]] * 4])

    # ((A + B) + C) == (A + (B + C))
    kab, vab, mab = semigroup_merge(ka, va, ma, kb, vb, mb)
    k_lhs, v_lhs, m_lhs = semigroup_merge(kab, vab, mab, kc, vc, mc)

    kbc, vbc, mbc = semigroup_merge(kb, vb, mb, kc, vc, mc)
    k_rhs, v_rhs, m_rhs = semigroup_merge(ka, va, ma, kbc, vbc, mbc)

    mx.eval(k_lhs, v_lhs, m_lhs, k_rhs, v_rhs, m_rhs)
    assert float(mx.max(mx.abs(k_lhs - k_rhs)).item()) < 1e-5
    assert float(mx.max(mx.abs(v_lhs - v_rhs)).item()) < 1e-5
    assert float(mx.max(mx.abs(m_lhs - m_rhs)).item()) < 1e-5

    # Verify compact_semigroup_parents matches pairwise binary semigroup reduction
    B, H, D = 1, 2, 32
    k_raw = mx.random.normal((B, H, 8 * 32, D))
    v_raw = mx.random.normal((B, H, 8 * 32, D))
    lk, lv, lm = compress_convex_leaf(k_raw, v_raw, block_size=32, dual_slots=2)
    pk, pv, pm = compact_semigroup_parents(lk, lv, lm, parent_group_size=8)

    acc_k, acc_v, acc_m = lk[:, :, 0, :, :], lv[:, :, 0, :, :], lm[:, :, 0, :]
    for i in range(1, 8):
        acc_k, acc_v, acc_m = semigroup_merge(
            acc_k, acc_v, acc_m, lk[:, :, i, :, :], lv[:, :, i, :, :], lm[:, :, i, :]
        )
    mx.eval(pk, pv, pm, acc_k, acc_v, acc_m)
    assert float(mx.max(mx.abs(pk[:, :, 0, :, :] - acc_k)).item()) < 1e-5
    assert float(mx.max(mx.abs(pv[:, :, 0, :, :] - acc_v)).item()) < 1e-5
    assert float(mx.max(mx.abs(pm[:, :, 0, :] - acc_m)).item()) < 1e-5


# ---------------------------------------------------------------------------
# 3. ConvexHierarchicalKVCache: Mass Conservation, Selective Unpack, Trim, SDPA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backing_store", ["raw", "k8v4", "cpu_k8v4", "none"])
def test_selective_leaf_unpack_zero_double_counting(backing_store: str):
    mx.random.seed(2026)
    B, H_kv, D = 1, 4, 64
    T = 1536  # 64 sink + 1216 cold (38 blocks = 4 parents of G=8 + 6 tail leaves) + 256 recent

    cache = ConvexHierarchicalKVCache(
        sink_tokens=64,
        recent_window=256,
        block_size=32,
        dual_slots=2,
        parent_group_size=8,
        rope_mode="nope",
        backing_store=backing_store,
    )
    k = mx.random.normal((B, H_kv, T, D)).astype(mx.float16)
    v = mx.random.normal((B, H_kv, T, D)).astype(mx.float16)

    # Chunked ingest (chunk=128)
    for pos in range(0, T, 128):
        cache.update(k[:, :, pos : pos + 128, :], v[:, :, pos : pos + 128, :])

    assert cache.offset == T
    assert cache.num_cold_blocks == 38
    assert cache.num_parents == 4
    assert cache.compression_ratio > 3.0

    # Mass conservation BEFORE unpack
    k0, v0, lm0 = cache.fetch_with_log_mass()
    tot0 = _total_effective_mass(lm0)
    mx.eval(tot0)
    assert float(mx.max(mx.abs(tot0 - T)).item()) < 1e-3

    # Promote block 10 (inside parent 1: blocks 8..15) AND tail block 35 (outside parents)
    promoted = cache.promote_blocks([10, 35])
    assert promoted == [10, 35]
    assert cache.unpacked_parents == [1]

    k1, v1, lm1 = cache.fetch_with_log_mass()
    # Parent 1 slots MUST be marked -inf (zero double counting!)
    p1_start = cache.sink_tokens + 1 * 2
    p1_lm = lm1[:, :, p1_start : p1_start + 2]
    # Parent 0 slots MUST remain finite & positive!
    p0_start = cache.sink_tokens + 0 * 2
    p0_lm = lm1[:, :, p0_start : p0_start + 2]
    tot1 = _total_effective_mass(lm1)
    mx.eval(p1_lm, p0_lm, tot1)

    assert bool(mx.all(mx.isneginf(p1_lm)).item()), "Promoted parent slot must be -inf!"
    assert bool(mx.all(mx.isfinite(p0_lm)).item()), "Intact parent slot must stay finite!"
    assert float(mx.max(mx.abs(tot1 - T)).item()) < 1e-3, "Exact mass conservation violated after promote!"

    # Demote block 10 -> parent 1 must re-activate cleanly!
    demoted = cache.demote_blocks([10])
    assert demoted == [10]
    assert cache.unpacked_parents == []
    _, _, lm2 = cache.fetch_with_log_mass()
    p1_lm_restored = lm2[:, :, p1_start : p1_start + 2]
    tot2 = _total_effective_mass(lm2)
    mx.eval(p1_lm_restored, tot2)
    assert bool(mx.all(mx.isfinite(p1_lm_restored)).item())
    assert float(mx.max(mx.abs(tot2 - T)).item()) < 1e-3

    # Clear remaining promotions and verify active_slots returns to baseline
    cache.demote_blocks(None)
    assert cache.promoted_blocks == []
    assert cache.active_slots == k0.shape[2]


def test_sdpa_matches_manual_reference_decode_and_causal_chunk():
    mx.random.seed(77)
    B, H_q, H_kv, D = 1, 16, 4, 64
    scale = D ** -0.5

    cache = ConvexHierarchicalKVCache(
        sink_tokens=32,
        recent_window=64,
        block_size=16,
        dual_slots=2,
        parent_group_size=4,
        backing_store="raw",
    )
    k = mx.random.normal((B, H_kv, 320, D)).astype(mx.float16)
    v = mx.random.normal((B, H_kv, 320, D)).astype(mx.float16)
    cache.update(k, v)
    # Promote 1 block so -inf masked parent + sibling leaves + promoted raw are ALL exercised in SDPA!
    cache.promote_blocks([5])

    # 1. Single-token decode SDPA (L_q = 1)
    q1 = mx.random.normal((B, H_q, 1, D)).astype(mx.float16)
    k_act, v_act, lm_act = cache.fetch_with_log_mass()
    out_fast = cache.sdpa(q1, scale=scale)
    out_ref = _manual_mass_sdpa_ref(q1, k_act, v_act, lm_act, scale=scale, causal=False)
    mx.eval(out_fast, out_ref)
    assert not bool(mx.any(mx.isnan(out_fast)).item())
    assert float(mx.max(mx.abs(out_fast.astype(mx.float32) - out_ref.astype(mx.float32))).item()) < 5e-3

    # 2. Multi-token chunk update_and_fetch + causal SDPA (L_q = 16 <= recent_window)
    k_chunk = mx.random.normal((B, H_kv, 16, D)).astype(mx.float16)
    v_chunk = mx.random.normal((B, H_kv, 16, D)).astype(mx.float16)
    q_chunk = mx.random.normal((B, H_q, 16, D)).astype(mx.float16)
    k_ret, v_ret = cache.update_and_fetch(k_chunk, v_chunk)
    _, _, lm_now = cache.fetch_with_log_mass()
    out_chunk = cache.sdpa(q_chunk, scale=scale, keys=k_ret, values=v_ret, mask="causal")
    out_chunk_ref = _manual_mass_sdpa_ref(q_chunk, k_ret, v_ret, lm_now, scale=scale, causal=True)
    mx.eval(out_chunk, out_chunk_ref)
    assert not bool(mx.any(mx.isnan(out_chunk)).item())
    assert float(mx.max(mx.abs(out_chunk.astype(mx.float32) - out_chunk_ref.astype(mx.float32))).item()) < 5e-3

    # 3. Single-shot large prefill (L_q = 512 > recent_window=64) must match exact causal FP16 attention!
    cache2 = ConvexHierarchicalKVCache(
        sink_tokens=32, recent_window=64, block_size=16, dual_slots=2, parent_group_size=4
    )
    k_big = mx.random.normal((B, H_kv, 512, D)).astype(mx.float16)
    v_big = mx.random.normal((B, H_kv, 512, D)).astype(mx.float16)
    q_big = mx.random.normal((B, H_q, 512, D)).astype(mx.float16)
    k_r, v_r = cache2.update_and_fetch(k_big, v_big)
    out_big = cache2.sdpa(q_big, scale=scale, keys=k_r, values=v_r, mask="causal")
    out_exact = mx.fast.scaled_dot_product_attention(q_big, k_big, v_big, scale=scale, mask="causal")
    mx.eval(out_big, out_exact)
    assert float(mx.max(mx.abs(out_big.astype(mx.float32) - out_exact.astype(mx.float32))).item()) < 5e-3
    # And persistent cache state is ALREADY compressed!
    assert cache2.active_slots < 200
    assert cache2.offset == 512


def test_trim_fast_and_deep_and_reset():
    mx.random.seed(11)
    B, H, D = 1, 2, 64
    cache = ConvexHierarchicalKVCache(
        sink_tokens=32,
        recent_window=64,
        block_size=16,
        dual_slots=2,
        parent_group_size=4,
        backing_store="raw",
    )
    k = mx.random.normal((B, H, 400, D)).astype(mx.float16)
    v = mx.random.normal((B, H, 400, D)).astype(mx.float16)
    cache.update(k, v)
    assert cache.offset == 400

    # Fast-path speculative rollback inside recent window (n=10)
    trimmed = cache.trim(10)
    assert trimmed == 10
    assert cache.offset == 390
    _, _, lm = cache.fetch_with_log_mass()
    mx.eval(lm)
    assert float(mx.max(mx.abs(_total_effective_mass(lm) - 390)).item()) < 1e-3

    # Deep rollback across cold parent/leaf boundary -> target = 150
    trimmed2 = cache.trim(240)
    assert trimmed2 == 240
    assert cache.offset == 150
    _, _, lm2 = cache.fetch_with_log_mass()
    mx.eval(lm2)
    assert float(mx.max(mx.abs(_total_effective_mass(lm2) - 150)).item()) < 1e-3

    # Deep rollback into sink -> target = 20
    trimmed3 = cache.trim(130)
    assert trimmed3 == 130
    assert cache.offset == 20
    assert cache.num_cold_blocks == 0
    assert cache.num_parents == 0

    # Reset
    cache.reset()
    assert cache.empty()
    assert cache.offset == 0
    assert cache.active_nbytes == 0


def test_score_cold_blocks_finds_injected_needle():
    mx.random.seed(42)
    B, H_q, H_kv, D = 1, 8, 2, 64
    T = 2048
    k = mx.random.normal((B, H_kv, T, D)).astype(mx.float16) * 0.5
    v = mx.random.normal((B, H_kv, T, D)).astype(mx.float16) * 0.5

    # Inject a distinct needle key at logical position 740 -> cold block (740 - 64) // 32 = 21
    needle_pos = 740
    expected_block = (needle_pos - 64) // 32
    needle_vec = mx.zeros((1, 1, 1, D), dtype=mx.float16)
    needle_vec = mx.array(np.eye(1, D, k=3, dtype=np.float16)).reshape(1, 1, 1, D) * 12.0
    k[:, :, needle_pos : needle_pos + 1, :] = needle_vec

    cache = ConvexHierarchicalKVCache(
        sink_tokens=64, recent_window=256, block_size=32, dual_slots=2, parent_group_size=8, backing_store="k8v4"
    )
    cache.update(k, v)
    q = mx.broadcast_to(needle_vec, (B, H_q, 1, D))

    hits_leaf = cache.score_cold_blocks(q, top_k=3, level="leaf")
    hits_hier = cache.score_cold_blocks(q, top_k=3, level="hierarchical", top_parents=2)
    assert expected_block in hits_leaf
    assert expected_block in hits_hier


# ---------------------------------------------------------------------------
# 4. Export & kv_mode="convex" factory in inkling_lab/kv_cache.py
# ---------------------------------------------------------------------------


def test_kv_cache_exports_and_factory_preserve_existing_caches():
    assert ExportedConvexCache is ConvexHierarchicalKVCache

    c_default = make_kv_cache("convex")
    assert isinstance(c_default, ConvexHierarchicalKVCache)
    assert c_default.rope_mode == "nope"

    c_rope = make_kv_cache("convex_rope", parent_group_size=16)
    assert isinstance(c_rope, ConvexHierarchicalKVCache)
    assert c_rope.rope_mode == "post_rope"
    assert c_rope.parent_group_size == 16

    # Verify existing caches still work identically
    c_k8v4 = make_kv_cache("k8v4")
    assert isinstance(c_k8v4, HadamardQuantKVCache)
    c_rot = make_kv_cache("rotating_k8v4", max_size=128)
    assert isinstance(c_rot, QuantRotatingKVCache)
    c_sink = make_kv_cache("sink_window", window=128, sink_keep=16)
    assert isinstance(c_sink, SinkWindowQuantKVCache)
