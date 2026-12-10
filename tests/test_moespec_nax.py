"""CPU + Apple M5 Max GPU parity and speed regression tests for `inkling_lab.moespec_nax`."""

from __future__ import annotations

from pathlib import Path
import sys
import time

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import mlx.core as mx
from mlx import nn
import pytest

from inkling_lab.moespec import apply_moespec_budget
from inkling_lab.moespec_nax import (
    MoESpecNAXConfig,
    apply_moespec_budget_compact,
    can_use_nax_u4,
    is_m5_nax_u4_supported,
    moespec_compact_remap_switch_glu,
    moespec_nax_u4_switch_glu,
    moespec_stock_switch_glu,
    moespec_switch_glu,
    patch_qwen_moe_moespec_nax,
)


class _DummyQuantSwitchLinear(nn.Module):
    """Minimal quantized 4-bit G64 affine SwitchLinear for parity & patching tests."""

    def __init__(self, in_dims: int, out_dims: int, num_experts: int, dtype=mx.bfloat16):
        super().__init__()
        self.group_size = 64
        self.bits = 4
        self.mode = "affine"
        w = mx.random.normal((num_experts, out_dims, in_dims), dtype=mx.float16).astype(dtype) * 0.02
        wq, sc, bi = mx.quantize(w, group_size=64, bits=4, mode="affine")
        self.weight = wq
        self.scales = sc
        self.biases = bi

    def __call__(self, x, indices, sorted_indices=False):
        return mx.gather_qmm(
            x, self.weight, self.scales, self.biases,
            rhs_indices=indices, transpose=True,
            group_size=self.group_size, bits=self.bits, mode=self.mode,
            sorted_indices=sorted_indices,
        )


class _DummySwitchGLU(nn.Module):
    def __init__(self, in_dims: int, hidden_dims: int, num_experts: int, dtype=mx.bfloat16):
        super().__init__()
        self.gate_proj = _DummyQuantSwitchLinear(in_dims, hidden_dims, num_experts, dtype=dtype)
        self.up_proj = _DummyQuantSwitchLinear(in_dims, hidden_dims, num_experts, dtype=dtype)
        self.down_proj = _DummyQuantSwitchLinear(hidden_dims, in_dims, num_experts, dtype=dtype)

    def __call__(self, x, indices):
        x4 = mx.expand_dims(x, (-2, -3))
        xg = self.gate_proj(x4, indices, sorted_indices=False)
        xu = self.up_proj(x4, indices, sorted_indices=False)
        h = (xg * mx.sigmoid(xg)) * xu
        return self.down_proj(h, indices, sorted_indices=False).squeeze(-2)


class _DummySparseMoeBlock(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, num_experts: int, top_k: int = 8, dtype=mx.bfloat16):
        super().__init__()
        self.top_k = top_k
        self.norm_topk_prob = True
        self.gate = nn.Linear(dim, num_experts, bias=False)
        self.gate.weight = self.gate.weight.astype(dtype)
        self.switch_mlp = _DummySwitchGLU(dim, hidden_dim, num_experts, dtype=dtype)
        self.shared_expert = nn.Linear(dim, dim, bias=False)
        self.shared_expert.weight = (self.shared_expert.weight * 0.02).astype(dtype)
        self.shared_expert_gate = nn.Linear(dim, 1, bias=False)
        self.shared_expert_gate.weight = self.shared_expert_gate.weight.astype(dtype)

    def __call__(self, x):
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        inds = mx.stop_gradient(mx.argpartition(-gates, kth=self.top_k - 1, axis=-1)[..., : self.top_k])
        scores = mx.take_along_axis(gates, inds, axis=-1)
        scores = scores / scores.sum(axis=-1, keepdims=True)
        y = self.switch_mlp(x, inds)
        y = (y * scores[..., None]).sum(axis=-2)
        return y + mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)


class _DummyModel(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = layers


class _DummyLayer(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp


# ---------------------------------------------------------------------------
# 1. CPU Unit Tests (always restore mx.default_device()!)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ranking", ["prob_sum", "freq_count"])
@pytest.mark.parametrize("policy", ["substitution", "truncation"])
def test_compact_budget_matches_canonical_moespec_cpu(ranking: str, policy: str):
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(123)
        logits = mx.random.normal((2, 16, 64))
        scores = mx.softmax(logits, axis=-1)

        ref_idx, ref_w, _ = apply_moespec_budget(
            scores, scores, top_k=4, budget=12, ranking=ranking, policy=policy, min_tokens=8
        )
        g_idx, l_idx, cmp_w, shortlist, budgeted = apply_moespec_budget_compact(
            scores, scores, top_k=4, budget=12, ranking=ranking, policy=policy, min_tokens=8
        )
        mx.eval(ref_idx, ref_w, g_idx, l_idx, cmp_w, shortlist)

        assert budgeted is True
        assert shortlist.shape == (12,)
        assert mx.array_equal(shortlist[l_idx], g_idx).item()
        assert len(set(g_idx.reshape(-1).tolist())) <= 12

        # Exact per-token set & weighted sum parity with canonical apply_moespec_budget
        # (argpartition tie-order within top-k may permute slots, so sort by expert ID)
        for b in range(2):
            for t in range(16):
                r_pairs = sorted(zip(ref_idx[b, t].tolist(), ref_w[b, t].tolist()))
                c_pairs = sorted(zip(g_idx[b, t].tolist(), cmp_w[b, t].tolist()))
                assert [p[0] for p in r_pairs] == [p[0] for p in c_pairs]
                for (_, rw), (_, cw) in zip(r_pairs, c_pairs):
                    assert abs(rw - cw) < 1e-5
    finally:
        mx.set_default_device(prev)


def test_compact_budget_inactive_below_min_tokens_cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(7)
        scores = mx.softmax(mx.random.normal((1, 4, 64)), axis=-1)
        g_idx, l_idx, w, shortlist, budgeted = apply_moespec_budget_compact(
            scores, scores, top_k=4, budget=12, min_tokens=8
        )
        mx.eval(g_idx, l_idx, w)
        assert budgeted is False
        assert shortlist is None
        assert mx.array_equal(g_idx, l_idx).item()
    finally:
        mx.set_default_device(prev)


def test_cpu_fallback_and_reversible_patch():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        assert is_m5_nax_u4_supported() is False
        assert can_use_nax_u4(dtype=mx.bfloat16, in_dims=128, hidden_dims=64, num_active_experts=8) is False

        mx.random.seed(9)
        mlp = _DummySparseMoeBlock(dim=128, hidden_dim=64, num_experts=32, top_k=4, dtype=mx.float32)
        orig_cls = type(mlp)
        model = _DummyModel([_DummyLayer(mlp)])
        x = mx.random.normal((1, 16, 128), dtype=mx.float32)

        cfg = MoESpecNAXConfig(budget=12, min_tokens=8, backend="auto")
        stats: dict = {}
        with patch_qwen_moe_moespec_nax(model, cfg, stats=stats):
            y = model.layers[0].mlp(x)
            mx.eval(y)
            assert y.shape == (1, 16, 128)
            assert stats["layers_patched"] == 1
            assert stats["calls"] == 1
            assert stats["backends"].get("stock_mlx", 0) == 1

        # Original class must be cleanly restored
        assert type(mlp) is orig_cls

        # Also check restoration when an exception occurs inside the context
        with pytest.raises(RuntimeError):
            with patch_qwen_moe_moespec_nax(model, cfg):
                assert type(mlp) is not orig_cls
                raise RuntimeError("boom")
        assert type(mlp) is orig_cls
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# 2. Apple M5 Max GPU Parity & Speed Regression Tests
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU unavailable")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("L,B", [(8, 16), (16, 20), (24, 24), (32, 24)])
def test_gpu_nax_u4_parity_vs_stock_and_remap(dtype, L: int, B: int):
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        if not is_m5_nax_u4_supported():
            pytest.skip("Metal 4 NAX uint4b_format not supported on this GPU")

        mx.random.seed(42 + L + B)
        E, k, D, I = 64, 8, 256, 128
        switch_mlp = _DummySwitchGLU(D, I, E, dtype=dtype)
        x = mx.random.normal((1, L, D)).astype(dtype)
        # Include skewed routing so some experts get cnt > 16 and some get cnt == 0!
        bias = mx.linspace(2.5, -2.5, E)
        scores = mx.softmax(mx.random.normal((1, L, E)) + bias[None, None, :], axis=-1)
        g_idx, l_idx, rw, shortlist, budgeted = apply_moespec_budget_compact(
            scores, scores, top_k=k, budget=B, min_tokens=8
        )
        assert budgeted is True

        y_nax, b_nax = moespec_switch_glu(
            x, switch_mlp, g_idx, rw, shortlist=shortlist, local_idx=l_idx, backend="metal4_nax_u4"
        )
        y_rmp, b_rmp = moespec_switch_glu(
            x, switch_mlp, g_idx, rw, shortlist=shortlist, local_idx=l_idx, backend="compact_remap"
        )
        y_stk, b_stk = moespec_switch_glu(
            x, switch_mlp, g_idx, rw, shortlist=shortlist, local_idx=l_idx, backend="stock_mlx"
        )
        mx.eval(y_nax, y_rmp, y_stk)

        assert b_nax == "metal4_nax_u4"
        assert b_rmp == "compact_remap"
        assert b_stk == "stock_mlx"
        assert y_nax.shape == x.shape and y_nax.dtype == dtype
        assert not mx.any(mx.isnan(y_nax)).item()

        diff_nax_stk = float(mx.max(mx.abs(y_nax.astype(mx.float32) - y_stk.astype(mx.float32))).item())
        diff_rmp_stk = float(mx.max(mx.abs(y_rmp.astype(mx.float32) - y_stk.astype(mx.float32))).item())
        tol = 0.02 if dtype == mx.bfloat16 else 0.01
        assert diff_nax_stk < tol, f"NAX vs stock maxdiff={diff_nax_stk} >= {tol}"
        assert diff_rmp_stk < tol, f"Remap vs stock maxdiff={diff_rmp_stk} >= {tol}"
    finally:
        mx.clear_cache()
        mx.set_default_device(prev)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU unavailable")
def test_gpu_nax_u4_batched_and_patched_block():
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        if not is_m5_nax_u4_supported():
            pytest.skip("Metal 4 NAX uint4b_format not supported on this GPU")

        mx.random.seed(99)
        mlp = _DummySparseMoeBlock(dim=256, hidden_dim=128, num_experts=64, top_k=8, dtype=mx.bfloat16)
        model = _DummyModel([_DummyLayer(mlp)])
        x = mx.random.normal((2, 16, 256)).astype(mx.bfloat16)  # M = 32 across batch=2

        stats_nax: dict = {}
        with patch_qwen_moe_moespec_nax(
            model, MoESpecNAXConfig(budget=24, min_tokens=8, backend="metal4_nax_u4"), stats=stats_nax
        ):
            y_nax = model.layers[0].mlp(x)
            mx.eval(y_nax)

        stats_stk: dict = {}
        with patch_qwen_moe_moespec_nax(
            model, MoESpecNAXConfig(budget=24, min_tokens=8, backend="stock_mlx"), stats=stats_stk
        ):
            y_stk = model.layers[0].mlp(x)
            mx.eval(y_stk)

        assert stats_nax["backends"].get("metal4_nax_u4", 0) == 1
        assert stats_stk["backends"].get("stock_mlx", 0) == 1
        diff = float(mx.max(mx.abs(y_nax.astype(mx.float32) - y_stk.astype(mx.float32))).item())
        assert diff < 0.025, f"Patched block NAX vs stock diff={diff}"
    finally:
        mx.clear_cache()
        mx.set_default_device(prev)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU unavailable")
def test_gpu_nax_u4_speed_beats_stock_qwen4_dims():
    """Verify Metal 4 NAX beats stock MLX at Qwen4 dimensions (256E, D=2048, I=512, L=32, B=24)."""
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        if not is_m5_nax_u4_supported():
            pytest.skip("Metal 4 NAX uint4b_format not supported on this GPU")

        mx.random.seed(2026)
        E, k, D, I, L, B = 256, 8, 2048, 512, 32, 24
        # 4 distinct layers (~1.9 GB GPU RAM -> safe < 24 GB prod budget, evicts L2/SLC)
        n_dist, n_visits = 4, 20
        layers = [_DummySwitchGLU(D, I, E, dtype=mx.bfloat16) for _ in range(n_dist)]
        mx.eval(*[p for lyr in layers for p in (lyr.gate_proj.weight, lyr.up_proj.weight, lyr.down_proj.weight)])

        x0 = mx.random.normal((1, L, D)).astype(mx.bfloat16)
        shortlist = mx.arange(0, E, E // B, dtype=mx.uint32)[:B]
        logits = mx.random.normal((1, L, B))
        l_idx = mx.argpartition(-logits, kth=k - 1, axis=-1)[..., :k].astype(mx.uint32)
        g_idx = shortlist[l_idx]
        rw = mx.softmax(mx.take_along_axis(logits, l_idx, axis=-1), axis=-1)
        mx.eval(x0, shortlist, l_idx, g_idx, rw)

        def run(backend: str):
            x = x0
            for i in range(n_visits):
                y, _ = moespec_switch_glu(
                    x, layers[i % n_dist], g_idx, rw,
                    shortlist=shortlist, local_idx=l_idx, backend=backend,
                )
                x = x + y
            return x

        for _ in range(3):
            mx.eval(run("stock_mlx"))
            mx.eval(run("metal4_nax_u4"))
        mx.synchronize()

        t_stk, t_nax = [], []
        for _ in range(8):
            t0 = time.perf_counter()
            mx.eval(run("stock_mlx"))
            t_stk.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            mx.eval(run("metal4_nax_u4"))
            t_nax.append((time.perf_counter() - t0) * 1000.0)
        t_stk.sort()
        t_nax.sort()
        speedup = t_stk[len(t_stk) // 2] / t_nax[len(t_nax) // 2]
        assert speedup >= 1.5, f"Expected >= 1.5x speedup at L=32 B=24, got {speedup:.2f}x ({t_stk[4]:.2f} vs {t_nax[4]:.2f} ms)"
    finally:
        mx.clear_cache()
        mx.set_default_device(prev)
