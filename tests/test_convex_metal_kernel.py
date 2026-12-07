"""Tests for Vía 6: Fused Metal Kernel (`convex_relative_decode_attention`) vs `_attention_reference`."""

from __future__ import annotations

import math
import pytest
import mlx.core as mx

from inkling_lab.convex_kv import ConvexHierarchicalKVCache
from inkling_lab.kernels import convex_relative_decode_attention
from inkling_lab.layers import _attention_reference, _positions


@pytest.mark.parametrize("dtype,tol", [(mx.float32, 5e-4), (mx.float16, 1e-3), (mx.bfloat16, 1.5e-2)])
@pytest.mark.parametrize("B,L", [(1, 1), (4, 1), (8, 1), (2, 8)])
def test_convex_metal_kernel_matches_reference_exact(dtype, tol, B, L):
    mx.random.seed(42 + B * 10 + L)
    Hq, Hkv, D, R = 24, 8, 128, 128
    S_cap, S = 896, 768
    q_start = 16384

    q = (mx.random.normal((B, Hq, L, D)) * 0.5).astype(dtype)
    k_arena = (mx.random.normal((B, Hkv, S_cap, D)) * 0.5).astype(dtype)
    v_arena = (mx.random.normal((B, Hkv, S_cap, D)) * 0.5).astype(dtype)
    # Realistic log_mass: sinks=0, parents=log(256), some unpacked parents=-inf, promoted=0, recent=0
    lm_vals = [0.0] * 64 + [math.log(256.0)] * 128 + [0.0] * (S - 192)
    for unpacked in (70, 71, 84, 85, 110, 111):
        lm_vals[unpacked] = -math.inf
    lm_row = mx.array(lm_vals + [0.0] * (S_cap - S), dtype=mx.float32)
    lm_arena = mx.broadcast_to(lm_row[None, None, :], (B, Hkv, S_cap))
    lm_arena = mx.array(lm_arena)

    # Realistic positions: sink 0..63, coarse cold centroids, recent ending at q_start + L - 1
    pos_list = list(range(64)) + [64 + i * 120 for i in range(S - 64 - 64)] + list(range(q_start + L - 64, q_start + L))
    key_pos = mx.array(pos_list, dtype=mx.int32)
    rel = (mx.random.normal((B, L, Hq, R)) * 0.3).astype(dtype)
    sinks = (mx.random.normal((B, L, Hq)) * 0.2).astype(mx.float32)
    scale = D ** -0.5

    ref = _attention_reference(
        q,
        k_arena[:, :, :S, :],
        v_arena[:, :, :S, :],
        rel,
        sinks,
        scale=scale,
        window=0,
        query_positions=_positions(q_start, L),
        key_positions=key_pos,
        log_mass=lm_arena[:, :, :S],
    )
    got = convex_relative_decode_attention(
        q,
        k_arena,
        v_arena,
        lm_arena,
        key_pos,
        rel,
        sinks,
        scale=scale,
        q_start_pos=q_start,
        num_slots=S,
        window=0,
    )
    mx.eval(ref, got)
    assert got.shape == ref.shape == (B, L, Hq, D)
    assert got.dtype == dtype
    max_diff = float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item())
    mean_diff = float(mx.mean(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item())
    assert max_diff < tol, f"dtype={dtype} B={B} L={L}: max_diff={max_diff} >= tol={tol} (mean={mean_diff})"
    if dtype == mx.bfloat16:
        assert mean_diff < 1e-3


def test_convex_metal_kernel_with_real_convex_cache_and_cached_slot_positions():
    mx.random.seed(99)
    B, Hq, Hkv, D, R = 4, 24, 8, 128, 128
    cache = ConvexHierarchicalKVCache(
        sink_tokens=64,
        recent_window=256,
        block_size=32,
        dual_slots=2,
        parent_group_size=8,
        rope_mode="nope",
        backing_store="k8v4",
    )
    # Fill 2048 tokens -> creates sinks, parents, leaves, recent tail
    for _ in range(8):
        k = (mx.random.normal((B, Hkv, 256, D)) * 0.4).astype(mx.float16)
        v = (mx.random.normal((B, Hkv, 256, D)) * 0.4).astype(mx.float16)
        cache.update(k, v)
    cache.promote_blocks([10, 11])

    # Run 5 single-token decode steps (verifying O(1) cached slot_positions matches exact rebuild every step!)
    for step in range(5):
        ks = (mx.random.normal((B, Hkv, 1, D)) * 0.4).astype(mx.float16)
        vs = (mx.random.normal((B, Hkv, 1, D)) * 0.4).astype(mx.float16)
        cache.update(ks, vs)
        pos_cached = cache.slot_positions()
        pos_fresh = cache._build_slot_positions_array(extra_slack=0)
        mx.eval(pos_cached, pos_fresh)
        assert pos_cached.shape == pos_fresh.shape
        assert int(mx.max(mx.abs(pos_cached - pos_fresh)).item()) == 0

        q = (mx.random.normal((B, Hq, 1, D)) * 0.4).astype(mx.float16)
        rel = (mx.random.normal((B, 1, Hq, R)) * 0.2).astype(mx.float16)
        sinks = (mx.random.normal((B, 1, Hq)) * 0.1).astype(mx.float32)
        k_a, v_a, lm_a = cache.fetch_with_log_mass()

        ref = _attention_reference(
            q, k_a, v_a, rel, sinks,
            scale=D ** -0.5, window=0,
            query_positions=_positions(cache.offset - 1, 1),
            key_positions=pos_cached,
            log_mass=lm_a,
        )
        got = convex_relative_decode_attention(
            q, cache._active_k, cache._active_v, cache._active_log_mass,
            pos_cached, rel, sinks,
            scale=D ** -0.5, q_start_pos=cache.offset - 1, num_slots=cache.active_slots,
        )
        mx.eval(ref, got)
        max_diff = float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item())
        assert max_diff < 1e-3, f"step {step}: max_diff={max_diff}"

    # Verify fast trim preserves cached slot_positions exactness!
    cache.trim(3)
    p_c = cache.slot_positions()
    p_f = cache._build_slot_positions_array(extra_slack=0)
    mx.eval(p_c, p_f)
    assert int(mx.max(mx.abs(p_c - p_f)).item()) == 0


def test_convex_metal_kernel_all_masked_sink_only_and_window():
    mx.random.seed(7)
    B, Hq, Hkv, L, S, D, R = 2, 16, 4, 1, 64, 64, 32
    q = mx.random.normal((B, Hq, L, D)).astype(mx.float16)
    k = mx.random.normal((B, Hkv, S, D)).astype(mx.float16)
    v = mx.random.normal((B, Hkv, S, D)).astype(mx.float16)
    # All slots masked to -inf -> output must be exact 0.0 (no NaN!)
    lm_inf = mx.full((B, Hkv, S), -math.inf, dtype=mx.float32)
    key_pos = mx.arange(S, dtype=mx.int32)
    rel = mx.zeros((B, L, Hq, R), dtype=mx.float16)
    sinks = mx.ones((B, L, Hq), dtype=mx.float32)

    got = convex_relative_decode_attention(
        q, k, v, lm_inf, key_pos, rel, sinks, scale=D ** -0.5, q_start_pos=100, num_slots=S
    )
    mx.eval(got)
    assert bool(mx.all(mx.isfinite(got)).item())
    assert float(mx.max(mx.abs(got)).item()) == 0.0
