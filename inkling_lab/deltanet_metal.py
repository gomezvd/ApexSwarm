"""Apple M5 Max Metal 4 NAX + Fused GatedDeltaNet Fast-Verify Engine (`L = 8..48`).

Breaks MLX 0.32.2's low-M dense quantized-matmul cliff (`M = 8..48`), fuses
GatedDeltaNet's non-GEMM pipeline (`conv1d + silu + l2norm + g/beta`, vectorized
low-register recurrent scan, fused `RMSNormGated + gsum`), fuses FullAttn
(`qkv3 + gate_pad_gsum + o_proj`), fuses `SharedExpert` split-SG NAX + MoE
epilogue, and provides zero-drift speculative rollback (`rewind_deltanet_cache`).

All Metal kernels are lazy-compiled on first GPU call and automatically fall back
to standard MLX/CPU paths whenever `mx.default_device() != mx.gpu`, `M` is outside
`[nax_min_tokens, nax_max_tokens]`, or hardware preconditions are not met.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

try:
    import mlx.core as mx
except Exception:  # pragma: no cover - non-MLX portability guard
    mx = None  # type: ignore[assignment]

from inkling_lab.moespec_nax import (
    MoESpecNAXConfig,
    apply_moespec_budget_compact,
    ensure_mlx_lm_gather_qmm_compat,
    is_m5_nax_u4_supported,
    moespec_nax_fused_route_and_glu,
    moespec_switch_glu,
)


# ---------------------------------------------------------------------------
# Configuration & Speculative Rewind Structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FastVerifyConfig:
    """Unified configuration for full-model Qwen3.5/3.6/4 fast speculative verify."""

    # Routed MoE-Spec + NAX
    budget: int = 24
    min_tokens: int = 8
    ranking: str = "prob_sum"
    policy: str = "substitution"
    moe_backend: str = "auto"  # "auto" | "metal4_nax_u4" | "metal4_nax_u2" | "compact_remap" | "stock_mlx"

    # Non-MoE Metal 4 NAX & Fused GDN optimizations
    enable_gdn_metal: bool = True
    enable_full_attn_nax: bool = True
    enable_shared_expert_nax: bool = True
    enable_fused_norms: bool = True
    enable_lm_head_nax: bool = True
    nax_min_tokens: int = 8
    nax_max_tokens: int = 48

    # Optional zero-copy GatedDeltaNet checkpoint recording for exact speculative rewind
    record_deltanet_rewind: bool = False


@dataclass
class DeltaNetRewindEntry:
    """Zero-copy snapshot of one linear-attention layer's pre-verify state & step inputs."""

    layer_idx: int
    num_tokens: int
    conv_kernel_size: int
    prev_conv: Any | None
    prev_ssm: Any | None
    qkv: Any
    q: Any
    k: Any
    v: Any
    g: Any
    beta: Any


@dataclass
class DeltaNetRewindBuffer:
    """Per-verify-call checkpoint buffer enabling O(k) bit-exact SSM & conv rollback."""

    entries: dict[int, DeltaNetRewindEntry] = field(default_factory=dict)
    last_num_tokens: int = 0

    def clear(self) -> None:
        self.entries.clear()
        self.last_num_tokens = 0


# ---------------------------------------------------------------------------
# Metal 4 NAX & Fused GatedDeltaNet Kernel Sources (lazy-compiled on GPU)
# ---------------------------------------------------------------------------

_NAX_HEADER = """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""

_PAD_GSUM_SRC = """
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint g = threadgroup_position_in_grid.x * 4 + sg;
    const uint row = threadgroup_position_in_grid.y;
    if (g >= K_GROUPS || row >= M_PAD) return;
    const uint k0 = g * 64 + lane * 2;
    if (row < M_ROWS) {
        const device T* src = x + size_t(row) * K_IN + k0;
        device T* dst = x_pad + size_t(row) * K_IN + k0;
        T v0 = src[0];
        T v1 = src[1];
        dst[0] = v0;
        dst[1] = v1;
        float s = simd_sum(float(v0) + float(v1));
        if (lane == 0) x_gsum[size_t(row) * K_GROUPS + g] = s;
    } else {
        device T* dst = x_pad + size_t(row) * K_IN + k0;
        dst[0] = T(0);
        dst[1] = T(0);
        if (lane == 0) x_gsum[size_t(row) * K_GROUPS + g] = 0.0f;
    }
"""

_RMSNORM_PAD_GSUM_SRC = """
    const uint row = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr uint K_GROUPS = D_MODEL / 64;
    constexpr uint G_PER_SG = K_GROUPS / NSG;

    const size_t rbase = size_t(row) * D_MODEL;
    if (row >= M_ROWS) {
        #pragma unroll
        for (uint gl = 0; gl < G_PER_SG; ++gl) {
            uint g = sg * G_PER_SG + gl;
            uint c = g * 64 + lane * 2;
            y_norm[rbase + c] = T(0);
            y_norm[rbase + c + 1] = T(0);
            if (lane == 0) y_gsum[size_t(row) * K_GROUPS + g] = 0.0f;
        }
        return;
    }

    threadgroup float sm_sq[8];
    float vals[G_PER_SG * 2];
    float sq = 0.0f;
    #pragma unroll
    for (uint gl = 0; gl < G_PER_SG; ++gl) {
        uint g = sg * G_PER_SG + gl;
        uint c = g * 64 + lane * 2;
        float v0 = float(x[rbase + c]);
        float v1 = float(x[rbase + c + 1]);
        vals[gl * 2] = v0;
        vals[gl * 2 + 1] = v1;
        sq += v0 * v0 + v1 * v1;
    }
    float sq_sg = simd_sum(sq);
    if (lane == 0) sm_sq[sg] = sq_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_sq = 0.0f;
    #pragma unroll
    for (uint s = 0; s < NSG; ++s) tot_sq += sm_sq[s];
    float rms_inv = rsqrt(tot_sq * (1.0f / float(D_MODEL)) + eps_buf[0]);

    #pragma unroll
    for (uint gl = 0; gl < G_PER_SG; ++gl) {
        uint g = sg * G_PER_SG + gl;
        uint c = g * 64 + lane * 2;
        T n0 = T(vals[gl * 2] * rms_inv * float(w[c]));
        T n1 = T(vals[gl * 2 + 1] * rms_inv * float(w[c + 1]));
        y_norm[rbase + c] = n0;
        y_norm[rbase + c + 1] = n1;
        float gs = simd_sum(float(n0) + float(n1));
        if (lane == 0) y_gsum[size_t(row) * K_GROUPS + g] = gs;
    }
"""

_ADD_RMSNORM_PAD_GSUM_SRC = """
    const uint row = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr uint K_GROUPS = D_MODEL / 64;
    constexpr uint G_PER_SG = K_GROUPS / NSG;

    const size_t rbase = size_t(row) * D_MODEL;
    if (row >= M_ROWS) {
        #pragma unroll
        for (uint gl = 0; gl < G_PER_SG; ++gl) {
            uint g = sg * G_PER_SG + gl;
            uint c = g * 64 + lane * 2;
            y_norm[rbase + c] = T(0);
            y_norm[rbase + c + 1] = T(0);
            if (lane == 0) y_gsum[size_t(row) * K_GROUPS + g] = 0.0f;
        }
        return;
    }

    threadgroup float sm_sq[8];
    float h_vals[G_PER_SG * 2];
    float sq = 0.0f;
    #pragma unroll
    for (uint gl = 0; gl < G_PER_SG; ++gl) {
        uint g = sg * G_PER_SG + gl;
        uint c = g * 64 + lane * 2;
        float h0 = float(x[rbase + c]) + float(r[rbase + c]);
        float h1 = float(x[rbase + c + 1]) + float(r[rbase + c + 1]);
        h_vals[gl * 2] = h0;
        h_vals[gl * 2 + 1] = h1;
        h_out[rbase + c] = T(h0);
        h_out[rbase + c + 1] = T(h1);
        sq += h0 * h0 + h1 * h1;
    }
    float sq_sg = simd_sum(sq);
    if (lane == 0) sm_sq[sg] = sq_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_sq = 0.0f;
    #pragma unroll
    for (uint s = 0; s < NSG; ++s) tot_sq += sm_sq[s];
    float rms_inv = rsqrt(tot_sq * (1.0f / float(D_MODEL)) + eps_buf[0]);

    #pragma unroll
    for (uint gl = 0; gl < G_PER_SG; ++gl) {
        uint g = sg * G_PER_SG + gl;
        uint c = g * 64 + lane * 2;
        T n0 = T(h_vals[gl * 2] * rms_inv * float(w[c]));
        T n1 = T(h_vals[gl * 2 + 1] * rms_inv * float(w[c + 1]));
        y_norm[rbase + c] = n0;
        y_norm[rbase + c + 1] = n1;
        float gs = simd_sum(float(n0) + float(n1));
        if (lane == 0) y_gsum[size_t(row) * K_GROUPS + g] = gs;
    }
"""

_NAX_DENSE_U4_SRC = """
    constexpr int BM = 16;
    constexpr int BN = 32;
    constexpr int BK = 64;
    constexpr int K_GROUPS = K_IN / 64;

    const uint sg = simdgroup_index_in_threadgroup;
    const int sg_m = int(sg / SG_N);
    const int sg_n = int(sg % SG_N);
    const int n_base = (int(threadgroup_position_in_grid.x) * SG_N + sg_n) * BN;
    const int m_base = (int(threadgroup_position_in_grid.y) * SG_M + sg_m) * BM;
    if (n_base >= N_OUT || m_base >= M_ROWS) return;
    const int m_cnt = min(BM, M_ROWS - m_base);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;

    using TLeft = tensor<device T, dextents<int32_t, 2>, tensor_inline>;
    using TRight = tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline>;

    device T* x_ptr = const_cast<device T*>(x) + size_t(m_base) * K_IN;
    const device float* xgs_ptr = x_gsum + size_t(m_base) * K_GROUPS;
    device unsigned char* w_ptr = reinterpret_cast<device unsigned char*>(
        const_cast<device uint32_t*>(w)) + size_t(n_base) * (K_IN / 2);
    const device T* s_ptr = s + size_t(n_base) * K_GROUPS;
    const device T* b_ptr = b + size_t(n_base) * K_GROUPS;

    auto acc = op.template get_destination_cooperative_tensor<TLeft, TRight, float>();
    auto tmp = op.template get_destination_cooperative_tensor<TLeft, TRight, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (int g = 0; g < K_GROUPS; ++g) {
        auto tA = TLeft(x_ptr + g * BK, dextents<int32_t, 2>(BK, BM), array<int32_t, 2>{1, K_IN});
        auto tB = TRight(w_ptr + g * (BK / 2), dextents<int32_t, 2>(BK, BN), array<int32_t, 2>{1, K_IN});
        op.run(tA, tB, tmp);
        #pragma unroll
        for (uint16_t i = 0; i < tmp.get_capacity(); ++i) {
            if (tmp.is_valid_element(i)) {
                auto c = tmp.get_multidimensional_index(i);
                float xs = xgs_ptr[c[1] * K_GROUPS + g];
                size_t sidx = size_t(c[0]) * K_GROUPS + g;
                acc[i] = fma(tmp[i], float(s_ptr[sidx]), fma(xs, float(b_ptr[sidx]), acc[i]));
            }
        }
    }

    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto c = acc.get_multidimensional_index(i);
            if (c[1] < m_cnt) {
                y[size_t(m_base + c[1]) * N_OUT + (n_base + c[0])] = T(acc[i]);
            }
        }
    }
"""

_NAX_GDN_IN4_U4_SRC = """
    constexpr int BM = 16;
    constexpr int BN = 32;
    constexpr int BK = 64;
    constexpr int K_GROUPS = K_IN / 64;
    constexpr int N_TOT = N0 + N1 + N2 + N3;

    const uint sg = simdgroup_index_in_threadgroup;
    const int sg_m = int(sg / SG_N);
    const int sg_n = int(sg % SG_N);
    const int n_glob = (int(threadgroup_position_in_grid.x) * SG_N + sg_n) * BN;
    const int m_base = (int(threadgroup_position_in_grid.y) * SG_M + sg_m) * BM;
    if (n_glob >= N_TOT || m_base >= M_ROWS) return;
    const int m_cnt = min(BM, M_ROWS - m_base);

    const device uint32_t* w_sel;
    const device T* s_sel;
    const device T* b_sel;
    device T* y_sel;
    int n_loc, n_out_sel;
    if (n_glob < N0) {
        w_sel = w0; s_sel = s0; b_sel = b0; y_sel = y0; n_loc = n_glob; n_out_sel = N0;
    } else if (n_glob < N0 + N1) {
        w_sel = w1; s_sel = s1; b_sel = b1; y_sel = y1; n_loc = n_glob - N0; n_out_sel = N1;
    } else if (n_glob < N0 + N1 + N2) {
        w_sel = w2; s_sel = s2; b_sel = b2; y_sel = y2; n_loc = n_glob - N0 - N1; n_out_sel = N2;
    } else {
        w_sel = w3; s_sel = s3; b_sel = b3; y_sel = y3; n_loc = n_glob - N0 - N1 - N2; n_out_sel = N3;
    }

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;

    using TLeft = tensor<device T, dextents<int32_t, 2>, tensor_inline>;
    using TRight = tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline>;

    device T* x_ptr = const_cast<device T*>(x) + size_t(m_base) * K_IN;
    const device float* xgs_ptr = x_gsum + size_t(m_base) * K_GROUPS;
    device unsigned char* w_ptr = reinterpret_cast<device unsigned char*>(
        const_cast<device uint32_t*>(w_sel)) + size_t(n_loc) * (K_IN / 2);
    const device T* s_ptr = s_sel + size_t(n_loc) * K_GROUPS;
    const device T* b_ptr = b_sel + size_t(n_loc) * K_GROUPS;

    auto acc = op.template get_destination_cooperative_tensor<TLeft, TRight, float>();
    auto tmp = op.template get_destination_cooperative_tensor<TLeft, TRight, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (int g = 0; g < K_GROUPS; ++g) {
        auto tA = TLeft(x_ptr + g * BK, dextents<int32_t, 2>(BK, BM), array<int32_t, 2>{1, K_IN});
        auto tB = TRight(w_ptr + g * (BK / 2), dextents<int32_t, 2>(BK, BN), array<int32_t, 2>{1, K_IN});
        op.run(tA, tB, tmp);
        #pragma unroll
        for (uint16_t i = 0; i < tmp.get_capacity(); ++i) {
            if (tmp.is_valid_element(i)) {
                auto c = tmp.get_multidimensional_index(i);
                float xs = xgs_ptr[c[1] * K_GROUPS + g];
                size_t sidx = size_t(c[0]) * K_GROUPS + g;
                acc[i] = fma(tmp[i], float(s_ptr[sidx]), fma(xs, float(b_ptr[sidx]), acc[i]));
            }
        }
    }

    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto c = acc.get_multidimensional_index(i);
            if (c[1] < m_cnt) {
                y_sel[size_t(m_base + c[1]) * n_out_sel + (n_loc + c[0])] = T(acc[i]);
            }
        }
    }
"""

_NAX_FA_QKV3_U4_SRC = """
    constexpr int BM = 16;
    constexpr int BN = 32;
    constexpr int BK = 64;
    constexpr int K_GROUPS = K_IN / 64;
    constexpr int N_TOT = N0 + N1 + N2;

    const uint sg = simdgroup_index_in_threadgroup;
    const int sg_m = int(sg / SG_N);
    const int sg_n = int(sg % SG_N);
    const int n_glob = (int(threadgroup_position_in_grid.x) * SG_N + sg_n) * BN;
    const int m_base = (int(threadgroup_position_in_grid.y) * SG_M + sg_m) * BM;
    if (n_glob >= N_TOT || m_base >= M_ROWS) return;
    const int m_cnt = min(BM, M_ROWS - m_base);

    const device uint32_t* w_sel;
    const device T* s_sel;
    const device T* b_sel;
    device T* y_sel;
    int n_loc, n_out_sel;
    if (n_glob < N0) {
        w_sel = w0; s_sel = s0; b_sel = b0; y_sel = y0; n_loc = n_glob; n_out_sel = N0;
    } else if (n_glob < N0 + N1) {
        w_sel = w1; s_sel = s1; b_sel = b1; y_sel = y1; n_loc = n_glob - N0; n_out_sel = N1;
    } else {
        w_sel = w2; s_sel = s2; b_sel = b2; y_sel = y2; n_loc = n_glob - N0 - N1; n_out_sel = N2;
    }

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;

    using TLeft = tensor<device T, dextents<int32_t, 2>, tensor_inline>;
    using TRight = tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline>;

    device T* x_ptr = const_cast<device T*>(x) + size_t(m_base) * K_IN;
    const device float* xgs_ptr = x_gsum + size_t(m_base) * K_GROUPS;
    device unsigned char* w_ptr = reinterpret_cast<device unsigned char*>(
        const_cast<device uint32_t*>(w_sel)) + size_t(n_loc) * (K_IN / 2);
    const device T* s_ptr = s_sel + size_t(n_loc) * K_GROUPS;
    const device T* b_ptr = b_sel + size_t(n_loc) * K_GROUPS;

    auto acc = op.template get_destination_cooperative_tensor<TLeft, TRight, float>();
    auto tmp = op.template get_destination_cooperative_tensor<TLeft, TRight, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (int g = 0; g < K_GROUPS; ++g) {
        auto tA = TLeft(x_ptr + g * BK, dextents<int32_t, 2>(BK, BM), array<int32_t, 2>{1, K_IN});
        auto tB = TRight(w_ptr + g * (BK / 2), dextents<int32_t, 2>(BK, BN), array<int32_t, 2>{1, K_IN});
        op.run(tA, tB, tmp);
        #pragma unroll
        for (uint16_t i = 0; i < tmp.get_capacity(); ++i) {
            if (tmp.is_valid_element(i)) {
                auto c = tmp.get_multidimensional_index(i);
                float xs = xgs_ptr[c[1] * K_GROUPS + g];
                size_t sidx = size_t(c[0]) * K_GROUPS + g;
                acc[i] = fma(tmp[i], float(s_ptr[sidx]), fma(xs, float(b_ptr[sidx]), acc[i]));
            }
        }
    }

    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto c = acc.get_multidimensional_index(i);
            if (c[1] < m_cnt) {
                y_sel[size_t(m_base + c[1]) * n_out_sel + (n_loc + c[0])] = T(acc[i]);
            }
        }
    }
"""

_NAX_SHARED_GU_SILU_GSUM_SRC = """
    constexpr int BM = 16;
    constexpr int BN_SG = 32;
    constexpr int BN_TG = 64;
    constexpr int BK = 64;
    constexpr int K_GROUPS = K_IN / 64;

    const int grp_out = int(threadgroup_position_in_grid.x);
    const int n_base_tg = grp_out * BN_TG;
    const int m_base = int(threadgroup_position_in_grid.y) * BM;
    if (n_base_tg >= N_OUT) return;
    const int m_cnt = max(0, min(BM, M_ROWS - m_base));

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint is_up = sg >> 1;
    const int sg_col_off = int(sg & 1) * BN_SG;
    const int n_base_sg = n_base_tg + sg_col_off;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN_SG, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;

    using TLeft = tensor<device T, dextents<int32_t, 2>, tensor_inline>;
    using TRight = tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline>;

    device T* x_ptr = const_cast<device T*>(x) + size_t(m_base) * K_IN;
    const device float* xgs_ptr = x_gsum + size_t(m_base) * K_GROUPS;
    device unsigned char* w_ptr = reinterpret_cast<device unsigned char*>(
        const_cast<device uint32_t*>(is_up ? uw : gw)) + size_t(n_base_sg) * (K_IN / 2);
    const device T* s_ptr = (is_up ? us : gs) + size_t(n_base_sg) * K_GROUPS;
    const device T* b_ptr = (is_up ? ub : gb) + size_t(n_base_sg) * K_GROUPS;

    auto acc = op.template get_destination_cooperative_tensor<TLeft, TRight, float>();
    auto tmp = op.template get_destination_cooperative_tensor<TLeft, TRight, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (int g = 0; g < K_GROUPS; ++g) {
        auto tA = TLeft(x_ptr + g * BK, dextents<int32_t, 2>(BK, BM), array<int32_t, 2>{1, K_IN});
        auto tB = TRight(w_ptr + g * (BK / 2), dextents<int32_t, 2>(BK, BN_SG), array<int32_t, 2>{1, K_IN});
        op.run(tA, tB, tmp);
        #pragma unroll
        for (uint16_t i = 0; i < tmp.get_capacity(); ++i) {
            if (tmp.is_valid_element(i)) {
                auto c = tmp.get_multidimensional_index(i);
                float xs = xgs_ptr[c[1] * K_GROUPS + g];
                size_t sidx = size_t(c[0]) * K_GROUPS + g;
                acc[i] = fma(tmp[i], float(s_ptr[sidx]), fma(xs, float(b_ptr[sidx]), acc[i]));
            }
        }
    }

    threadgroup float sm_G[BM * BN_TG];
    threadgroup float sm_U[BM * BN_TG];
    threadgroup float* dst_sm = is_up ? sm_U : sm_G;
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto c = acc.get_multidimensional_index(i);
            dst_sm[c[1] * BN_TG + sg_col_off + c[0]] = acc[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int r = int(sg); r < BM; r += 4) {
        device T* hp = h_out + size_t(m_base + r) * N_OUT + n_base_tg + lane * 2;
        if (r < m_cnt) {
            int idx0 = r * BN_TG + int(lane) * 2;
            float g0 = sm_G[idx0], g1 = sm_G[idx0 + 1];
            float u0 = sm_U[idx0], u1 = sm_U[idx0 + 1];
            T h0 = T((g0 / (1.0f + exp(-g0))) * u0);
            T h1 = T((g1 / (1.0f + exp(-g1))) * u1);
            hp[0] = h0;
            hp[1] = h1;
            float gsum = simd_sum(float(h0) + float(h1));
            if (lane == 0) h_gsum[size_t(m_base + r) * (N_OUT / 64) + grp_out] = gsum;
        } else {
            hp[0] = T(0);
            hp[1] = T(0);
            if (lane == 0) h_gsum[size_t(m_base + r) * (N_OUT / 64) + grp_out] = 0.0f;
        }
    }
"""

_NAX_SHARED_DOWN_GATED_SRC = """
    constexpr int BM = 16;
    constexpr int BN = 32;
    constexpr int BK = 64;
    constexpr int K_GROUPS = K_IN / 64;

    const uint sg = simdgroup_index_in_threadgroup;
    const int sg_m = int(sg / SG_N);
    const int sg_n = int(sg % SG_N);
    const int n_base = (int(threadgroup_position_in_grid.x) * SG_N + sg_n) * BN;
    const int m_base = (int(threadgroup_position_in_grid.y) * SG_M + sg_m) * BM;
    if (n_base >= N_OUT || m_base >= M_ROWS) return;
    const int m_cnt = min(BM, M_ROWS - m_base);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;

    using TLeft = tensor<device T, dextents<int32_t, 2>, tensor_inline>;
    using TRight = tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline>;

    device T* h_ptr = const_cast<device T*>(h) + size_t(m_base) * K_IN;
    const device float* hgs_ptr = h_gsum + size_t(m_base) * K_GROUPS;
    device unsigned char* w_ptr = reinterpret_cast<device unsigned char*>(
        const_cast<device uint32_t*>(w)) + size_t(n_base) * (K_IN / 2);
    const device T* s_ptr = s + size_t(n_base) * K_GROUPS;
    const device T* b_ptr = b + size_t(n_base) * K_GROUPS;

    auto acc = op.template get_destination_cooperative_tensor<TLeft, TRight, float>();
    auto tmp = op.template get_destination_cooperative_tensor<TLeft, TRight, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (int g = 0; g < K_GROUPS; ++g) {
        auto tA = TLeft(h_ptr + g * BK, dextents<int32_t, 2>(BK, BM), array<int32_t, 2>{1, K_IN});
        auto tB = TRight(w_ptr + g * (BK / 2), dextents<int32_t, 2>(BK, BN), array<int32_t, 2>{1, K_IN});
        op.run(tA, tB, tmp);
        #pragma unroll
        for (uint16_t i = 0; i < tmp.get_capacity(); ++i) {
            if (tmp.is_valid_element(i)) {
                auto c = tmp.get_multidimensional_index(i);
                float hs = hgs_ptr[c[1] * K_GROUPS + g];
                size_t sidx = size_t(c[0]) * K_GROUPS + g;
                acc[i] = fma(tmp[i], float(s_ptr[sidx]), fma(hs, float(b_ptr[sidx]), acc[i]));
            }
        }
    }

    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto c = acc.get_multidimensional_index(i);
            if (c[1] < m_cnt) {
                int row = m_base + c[1];
                float gl = float(gate_logits[row]);
                float sig = 1.0f / (1.0f + exp(-gl));
                y[size_t(row) * N_OUT + (n_base + c[0])] = T(acc[i] * sig);
            }
        }
    }
"""

_GDN_PRE_CONV_NORM_GBETA_SRC = """
    // Fuses causal Conv1d(K=4) + SiLU + Q/K L2-norm + new_conv_state + g + beta!
    // Each SG (32 lanes, 4 chans/lane) owns 1 head of 128 channels at token t.
    // Total heads = 2*HK + HV (e.g. 16 + 16 + 32 = 64 => conv_dim = 8192).
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint head = threadgroup_position_in_grid.x * 4 + sg;
    const int t = int(threadgroup_position_in_grid.y);
    constexpr uint TOTAL_HEADS = 2 * HK + HV;
    constexpr uint CONV_DIM = TOTAL_HEADS * 128;
    if (head >= TOTAL_HEADS || t >= L_TOK) return;

    const uint c_base = head * 128 + lane * 4;
    float vals[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint c = c_base + i;
        const device T* wp = conv_w + size_t(c) * 4;
        float acc = 0.0f;
        #pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
            int src_t = t - 3 + tap;
            float x_val = (src_t < 0)
                ? float(conv_state[size_t(src_t + 3) * CONV_DIM + c])
                : float(qkv[size_t(src_t) * CONV_DIM + c]);
            acc = fma(x_val, float(wp[tap]), acc);
        }
        vals[i] = acc / (1.0f + exp(-acc));
    }

    if (L_TOK >= 3) {
        int keep_idx = t - (L_TOK - 3);
        if (keep_idx >= 0) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint c = c_base + i;
                new_conv[size_t(keep_idx) * CONV_DIM + c] = qkv[size_t(t) * CONV_DIM + c];
            }
        }
    } else if (t == 0) {
        for (int ki = 0; ki < 3; ++ki) {
            int src_pos = L_TOK + ki;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint c = c_base + i;
                new_conv[size_t(ki) * CONV_DIM + c] = (src_pos < 3)
                    ? conv_state[size_t(src_pos) * CONV_DIM + c]
                    : qkv[size_t(src_pos - 3) * CONV_DIM + c];
            }
        }
    }

    if (head < HK) {
        float sq = simd_sum(vals[0]*vals[0] + vals[1]*vals[1] + vals[2]*vals[2] + vals[3]*vals[3]);
        float sc = rsqrt(sq + 1e-6f) * 0.08838834764831845f; // 128^-0.5
        device T* dst = q_out + (size_t(t) * HK + head) * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = T(vals[i] * sc);
    } else if (head < 2 * HK) {
        uint kh = head - HK;
        float sq = simd_sum(vals[0]*vals[0] + vals[1]*vals[1] + vals[2]*vals[2] + vals[3]*vals[3]);
        float sc = rsqrt(sq + 1e-6f);
        device T* dst = k_out + (size_t(t) * HK + kh) * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = T(vals[i] * sc);
    } else {
        uint vh = head - 2 * HK;
        device T* dst = v_out + (size_t(t) * HV + vh) * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = T(vals[i]);
        if (lane == 0) {
            size_t idx = size_t(t) * HV + vh;
            float bv = float(b_in[idx]);
            beta_out[idx] = T(1.0f / (1.0f + exp(-bv)));
            float av = float(a_in[idx]) + float(dt_bias[vh]);
            float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
            float a_exp = exp(float(A_log[vh]));
            g_out[idx] = exp(-a_exp * sp);
        }
    }
"""

_GDN_REC_LOWREG_SRC = """
    // Vectorized float4 low-register GatedDeltaNet scan (Dk=128, Dv % 8 == 0).
    // Supports STATE_ONLY=1 for ultra-fast bit-exact speculative rollback!
    const uint hv = threadgroup_position_in_grid.z;
    const uint hk = hv / (HV / HK);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row_in_sg = lane >> 2;
    const uint lane_in_row = lane & 3;
    const uint dv_idx = (threadgroup_position_in_grid.y * NSG + sg) * 8 + row_in_sg;

    const device float4* i_st4 = reinterpret_cast<const device float4*>(
        state_in + (size_t(hv) * DV + dv_idx) * 128 + lane_in_row * 32);
    float4 st[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) st[i] = i_st4[i];

    const device T* q_ptr = q + size_t(hk) * 128 + lane_in_row * 32;
    const device T* k_ptr = k + size_t(hk) * 128 + lane_in_row * 32;
    const device T* v_ptr = v + size_t(hv) * DV + dv_idx;
    device T* y_ptr = y + size_t(hv) * DV + dv_idx;
    const device float* g_ptr = g + hv;
    const device T* b_ptr = beta + hv;

    const int l_tok = int(l_tok_arr[0]);
    for (int t = 0; t < l_tok; ++t) {
        float gt = *g_ptr;
        float bt = float(*b_ptr);
        float4 kv_acc = float4(0.0f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float4 kv = float4(
                float(k_ptr[i*4]), float(k_ptr[i*4+1]),
                float(k_ptr[i*4+2]), float(k_ptr[i*4+3]));
            st[i] = st[i] * gt;
            kv_acc = fma(st[i], kv, kv_acc);
        }
        float kv_mem = (kv_acc.x + kv_acc.y) + (kv_acc.z + kv_acc.w);
        kv_mem += simd_shuffle_xor(kv_mem, 1);
        kv_mem += simd_shuffle_xor(kv_mem, 2);

        float delta = (float(*v_ptr) - kv_mem) * bt;

        if (STATE_ONLY == 0) {
            float4 out_acc = float4(0.0f);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float4 kv = float4(
                    float(k_ptr[i*4]), float(k_ptr[i*4+1]),
                    float(k_ptr[i*4+2]), float(k_ptr[i*4+3]));
                float4 qv = float4(
                    float(q_ptr[i*4]), float(q_ptr[i*4+1]),
                    float(q_ptr[i*4+2]), float(q_ptr[i*4+3]));
                st[i] = fma(kv, delta, st[i]);
                out_acc = fma(st[i], qv, out_acc);
            }
            float out_val = (out_acc.x + out_acc.y) + (out_acc.z + out_acc.w);
            out_val += simd_shuffle_xor(out_val, 1);
            out_val += simd_shuffle_xor(out_val, 2);
            if (lane_in_row == 0) *y_ptr = T(out_val);
            q_ptr += HK * 128;
            y_ptr += HV * DV;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float4 kv = float4(
                    float(k_ptr[i*4]), float(k_ptr[i*4+1]),
                    float(k_ptr[i*4+2]), float(k_ptr[i*4+3]));
                st[i] = fma(kv, delta, st[i]);
            }
        }
        k_ptr += HK * 128;
        v_ptr += HV * DV;
        g_ptr += HV;
        b_ptr += HV;
    }

    device float4* o_st4 = reinterpret_cast<device float4*>(
        state_out + (size_t(hv) * DV + dv_idx) * 128 + lane_in_row * 32);
    #pragma unroll
    for (int i = 0; i < 8; ++i) o_st4[i] = st[i];
"""

_GDN_RMSNORM_GATED_PAD_GSUM_SRC = """
    // Fuses RMSNormGated(x, z, w, eps) + M_PAD zero-padding + out_gsum [M_PAD, HV*2]!
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint hv = threadgroup_position_in_grid.x * 4 + sg;
    const uint t = threadgroup_position_in_grid.y;
    if (hv >= HV || t >= M_PAD) return;

    const size_t base = (size_t(t) * HV + hv) * 128 + lane * 4;
    if (t >= L_TOK) {
        y[base] = T(0); y[base+1] = T(0); y[base+2] = T(0); y[base+3] = T(0);
        if (lane == 0) y_gsum[size_t(t) * (HV * 2) + hv * 2] = 0.0f;
        if (lane == 16) y_gsum[size_t(t) * (HV * 2) + hv * 2 + 1] = 0.0f;
        return;
    }

    float x0 = float(x[base]), x1 = float(x[base+1]), x2 = float(x[base+2]), x3 = float(x[base+3]);
    float sq = simd_sum(x0*x0 + x1*x1 + x2*x2 + x3*x3);
    float rms_inv = rsqrt(sq * (1.0f / 128.0f) + eps_buf[0]);
    uint woff = lane * 4;
    float z0 = float(z[base]), z1 = float(z[base+1]), z2 = float(z[base+2]), z3 = float(z[base+3]);
    T r0 = T((x0 * rms_inv * float(w[woff]))   * (z0 / (1.0f + exp(-z0))));
    T r1 = T((x1 * rms_inv * float(w[woff+1])) * (z1 / (1.0f + exp(-z1))));
    T r2 = T((x2 * rms_inv * float(w[woff+2])) * (z2 / (1.0f + exp(-z2))));
    T r3 = T((x3 * rms_inv * float(w[woff+3])) * (z3 / (1.0f + exp(-z3))));
    y[base] = r0; y[base+1] = r1; y[base+2] = r2; y[base+3] = r3;

    float gs = float(r0) + float(r1) + float(r2) + float(r3);
    gs += simd_shuffle_xor(gs, 1);
    gs += simd_shuffle_xor(gs, 2);
    gs += simd_shuffle_xor(gs, 4);
    gs += simd_shuffle_xor(gs, 8);
    if (lane == 0) y_gsum[size_t(t) * (HV * 2) + hv * 2] = gs;
    if (lane == 16) y_gsum[size_t(t) * (HV * 2) + hv * 2 + 1] = gs;
"""

_FA_GATE_PAD_GSUM_SRC = """
    // Fuses FullAttn (output * sigmoid(gate)) + M_PAD zero-padding + o_proj gsum!
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint g = threadgroup_position_in_grid.x * 4 + sg;
    const uint row = threadgroup_position_in_grid.y;
    if (g >= K_GROUPS || row >= M_PAD) return;
    const size_t off = size_t(row) * K_IN + g * 64 + lane * 2;
    if (row < M_ROWS) {
        float a0 = float(x[off]), a1 = float(x[off + 1]);
        float g0 = float(gate[off]), g1 = float(gate[off + 1]);
        T r0 = T(a0 / (1.0f + exp(-g0)));
        T r1 = T(a1 / (1.0f + exp(-g1)));
        y[off] = r0;
        y[off + 1] = r1;
        float gs = simd_sum(float(r0) + float(r1));
        if (lane == 0) y_gsum[size_t(row) * K_GROUPS + g] = gs;
    } else {
        y[off] = T(0);
        y[off + 1] = T(0);
        if (lane == 0) y_gsum[size_t(row) * K_GROUPS + g] = 0.0f;
    }
"""

_GDN_KERNELS: dict[str, Any] = {}
_EPS_CACHE: dict[float, Any] = {}


def _eps_arr(eps: float) -> Any:
    arr = _EPS_CACHE.get(eps)
    if arr is None:
        arr = mx.array([eps], dtype=mx.float32)
        _EPS_CACHE[eps] = arr
    return arr


def _get_kernels() -> dict[str, Any]:
    if mx is None:
        raise RuntimeError("MLX is required for Metal 4 DeltaNet kernels")
    if not _GDN_KERNELS:
        _GDN_KERNELS["pad_gsum"] = mx.fast.metal_kernel(
            name="apex_v3_pad_gsum",
            input_names=["x"],
            output_names=["x_pad", "x_gsum"],
            source=_PAD_GSUM_SRC,
            ensure_row_contiguous=True,
        )
        _GDN_KERNELS["rmsnorm_pad_gsum"] = mx.fast.metal_kernel(
            name="apex_v3_rmsnorm_pad_gsum",
            input_names=["x", "w", "eps_buf"],
            output_names=["y_norm", "y_gsum"],
            source=_RMSNORM_PAD_GSUM_SRC,
            ensure_row_contiguous=True,
        )
        _GDN_KERNELS["add_rmsnorm_pad_gsum"] = mx.fast.metal_kernel(
            name="apex_v3_add_rmsnorm_pad_gsum",
            input_names=["x", "r", "w", "eps_buf"],
            output_names=["h_out", "y_norm", "y_gsum"],
            source=_ADD_RMSNORM_PAD_GSUM_SRC,
            ensure_row_contiguous=True,
        )
        _GDN_KERNELS["dense_u4"] = mx.fast.metal_kernel(
            name="apex_v3_dense_nax_u4",
            input_names=["x", "x_gsum", "w", "s", "b"],
            output_names=["y"],
            header=_NAX_HEADER,
            source=_NAX_DENSE_U4_SRC,
            ensure_row_contiguous=True,
        )
        _GDN_KERNELS["gdn_in4_u4"] = mx.fast.metal_kernel(
            name="apex_v3_gdn_in4_nax_u4",
            input_names=[
                "x", "x_gsum",
                "w0", "s0", "b0",
                "w1", "s1", "b1",
                "w2", "s2", "b2",
                "w3", "s3", "b3",
            ],
            output_names=["y0", "y1", "y2", "y3"],
            header=_NAX_HEADER,
            source=_NAX_GDN_IN4_U4_SRC,
            ensure_row_contiguous=True,
        )
        _GDN_KERNELS["fa_qkv3_u4"] = mx.fast.metal_kernel(
            name="apex_v3_fa_qkv3_nax_u4",
            input_names=[
                "x", "x_gsum",
                "w0", "s0", "b0",
                "w1", "s1", "b1",
                "w2", "s2", "b2",
            ],
            output_names=["y0", "y1", "y2"],
            header=_NAX_HEADER,
            source=_NAX_FA_QKV3_U4_SRC,
            ensure_row_contiguous=True,
        )
        _GDN_KERNELS["shared_gu_u4"] = mx.fast.metal_kernel(
            name="apex_v3_shared_gu_silu_gsum_u4",
            input_names=["x", "x_gsum", "gw", "gs", "gb", "uw", "us", "ub"],
            output_names=["h_out", "h_gsum"],
            header=_NAX_HEADER,
            source=_NAX_SHARED_GU_SILU_GSUM_SRC,
            ensure_row_contiguous=True,
        )
        _GDN_KERNELS["shared_down_u4"] = mx.fast.metal_kernel(
            name="apex_v3_shared_down_gated_u4",
            input_names=["h", "h_gsum", "w", "s", "b", "gate_logits"],
            output_names=["y"],
            header=_NAX_HEADER,
            source=_NAX_SHARED_DOWN_GATED_SRC,
            ensure_row_contiguous=True,
        )
        _GDN_KERNELS["gdn_pre"] = mx.fast.metal_kernel(
            name="apex_v3_gdn_conv_silu_qknorm_gbeta",
            input_names=["qkv", "conv_state", "conv_w", "a_in", "b_in", "A_log", "dt_bias"],
            output_names=["q_out", "k_out", "v_out", "new_conv", "g_out", "beta_out"],
            source=_GDN_PRE_CONV_NORM_GBETA_SRC,
            ensure_row_contiguous=True,
        )
        _GDN_KERNELS["gdn_rec"] = mx.fast.metal_kernel(
            name="apex_v3_gdn_rec_lowreg",
            input_names=["q", "k", "v", "g", "beta", "state_in", "l_tok_arr"],
            output_names=["y", "state_out"],
            source=_GDN_REC_LOWREG_SRC,
            ensure_row_contiguous=True,
        )
        _GDN_KERNELS["gdn_norm_gsum"] = mx.fast.metal_kernel(
            name="apex_v3_gdn_rmsnorm_gated_pad_gsum",
            input_names=["x", "z", "w", "eps_buf"],
            output_names=["y", "y_gsum"],
            source=_GDN_RMSNORM_GATED_PAD_GSUM_SRC,
            ensure_row_contiguous=True,
        )
        _GDN_KERNELS["fa_gate_gsum"] = mx.fast.metal_kernel(
            name="apex_v3_fa_gate_pad_gsum",
            input_names=["x", "gate"],
            output_names=["y", "y_gsum"],
            source=_FA_GATE_PAD_GSUM_SRC,
            ensure_row_contiguous=True,
        )
    return _GDN_KERNELS


# ---------------------------------------------------------------------------
# Preconditions & Clean Primitive Wrappers
# ---------------------------------------------------------------------------

def _is_u4_g64_linear(mod: Any, dtype: Any) -> bool:
    if mod is None or "weight" not in mod or "scales" not in mod or "biases" not in mod:
        return False
    if "bias" in mod:
        return False
    if int(getattr(mod, "bits", 0)) != 4 or int(getattr(mod, "group_size", 0)) != 64:
        return False
    if str(getattr(mod, "mode", "")) != "affine":
        return False
    if mod["scales"].dtype != dtype or mod["biases"].dtype != dtype:
        return False
    n_out = int(mod["weight"].shape[0])
    k_in = int(mod["weight"].shape[1]) * 8
    return (n_out >= 32 and n_out % 32 == 0) and (k_in >= 64 and k_in % 64 == 0)


def _pad16(m: int) -> int:
    return ((m + 15) // 16) * 16


def _select_dense_sg(m: int, n_out: int) -> tuple[int, int, int]:
    """Return empirically tuned `(SG_M, SG_N, grid_y)` for M5 Max NAX u4."""
    m_pad = _pad16(m)
    if m_pad == 16:
        sg_n = 4 if n_out >= 4096 else (2 if n_out >= 1024 else 1)
        if n_out % (32 * sg_n) != 0:
            sg_n = 1
        return 1, sg_n, 1
    # For M in 17..48:
    # Wide projections (N >= 8192) prefer SG_M=1, SG_N=4, GY=m_pad//16;
    # Medium projections (N == 2048, e.g. out_proj/o_proj/shared_down) prefer SG_M=2, SG_N=1 when m_pad==32!
    if m_pad == 32 and n_out <= 2048:
        return 2, 1, 1
    sg_n = 4 if n_out >= 4096 else (2 if n_out >= 1024 else 1)
    if n_out % (32 * sg_n) != 0:
        sg_n = 1
    return 1, sg_n, m_pad // 16


def pad_and_gsum_metal(x_2d: Any) -> tuple[Any, Any]:
    """Pad `x_2d [M, K]` to `[M_PAD, K]` (multiple of 16) and compute 64-elem group sums."""
    M, K = int(x_2d.shape[0]), int(x_2d.shape[1])
    M_pad = _pad16(M)
    k_groups = K // 64
    ker = _get_kernels()
    return ker["pad_gsum"](
        inputs=[x_2d],
        template=[("T", x_2d.dtype), ("K_IN", K), ("K_GROUPS", k_groups), ("M_ROWS", M), ("M_PAD", M_pad)],
        grid=(128 * ((k_groups + 3) // 4), M_pad, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M_pad, K), (M_pad, k_groups)],
        output_dtypes=[x_2d.dtype, mx.float32],
    )


def rmsnorm_pad_gsum_metal(x_2d: Any, weight: Any, eps: float) -> tuple[Any, Any]:
    """Fused RMSNorm + NAX-16 zero-padding + 64-elem group sums."""
    M, D = int(x_2d.shape[0]), int(x_2d.shape[1])
    M_pad = _pad16(M)
    k_groups = D // 64
    nsg = 8 if (k_groups >= 8 and k_groups % 8 == 0) else (4 if (k_groups >= 4 and k_groups % 4 == 0) else 1)
    ker = _get_kernels()
    return ker["rmsnorm_pad_gsum"](
        inputs=[x_2d, weight, _eps_arr(eps)],
        template=[("T", x_2d.dtype), ("D_MODEL", D), ("M_ROWS", M), ("NSG", nsg)],
        grid=(32 * nsg * M_pad, 1, 1),
        threadgroup=(32 * nsg, 1, 1),
        output_shapes=[(M_pad, D), (M_pad, k_groups)],
        output_dtypes=[x_2d.dtype, mx.float32],
    )


def add_rmsnorm_pad_gsum_metal(x_2d: Any, r_2d: Any, weight: Any, eps: float) -> tuple[Any, Any, Any]:
    """Fused residual add (`h = x + r`) + RMSNorm + NAX-16 zero-padding + 64-elem group sums."""
    M, D = int(x_2d.shape[0]), int(x_2d.shape[1])
    M_pad = _pad16(M)
    k_groups = D // 64
    nsg = 8 if (k_groups >= 8 and k_groups % 8 == 0) else (4 if (k_groups >= 4 and k_groups % 4 == 0) else 1)
    ker = _get_kernels()
    return ker["add_rmsnorm_pad_gsum"](
        inputs=[x_2d, r_2d, weight, _eps_arr(eps)],
        template=[("T", x_2d.dtype), ("D_MODEL", D), ("M_ROWS", M), ("NSG", nsg)],
        grid=(32 * nsg * M_pad, 1, 1),
        threadgroup=(32 * nsg, 1, 1),
        output_shapes=[(M, D), (M_pad, D), (M_pad, k_groups)],
        output_dtypes=[x_2d.dtype, x_2d.dtype, mx.float32],
    )


def dense_nax_u4_linear(x_pad: Any, x_gsum: Any, lin: Any, M: int) -> Any:
    """Execute 4-bit G64 affine QuantizedLinear using Metal 4 hardware `uint4b_format` NAX."""
    w, s, b = lin["weight"], lin["scales"], lin["biases"]
    N_out = int(w.shape[0])
    K_in = int(w.shape[1]) * 8
    sg_m, sg_n, gy = _select_dense_sg(M, N_out)
    ker = _get_kernels()
    return ker["dense_u4"](
        inputs=[x_pad, x_gsum, w, s, b],
        template=[
            ("T", x_pad.dtype),
            ("K_IN", K_in),
            ("N_OUT", N_out),
            ("M_ROWS", M),
            ("SG_M", sg_m),
            ("SG_N", sg_n),
        ],
        grid=(32 * sg_m * sg_n * ((N_out + 32 * sg_n - 1) // (32 * sg_n)), gy, 1),
        threadgroup=(32 * sg_m * sg_n, 1, 1),
        output_shapes=[(M, N_out)],
        output_dtypes=[x_pad.dtype],
    )[0]


def gdn_in4_nax_u4(
    x_pad: Any,
    x_gsum: Any,
    p_qkv: Any,
    p_z: Any,
    p_b: Any,
    p_a: Any,
    M: int,
) -> tuple[Any, Any, Any, Any]:
    """Fused 4-way GatedDeltaNet input projection (`qkv + z + b + a`) in 1 Metal 4 NAX launch."""
    N0 = int(p_qkv["weight"].shape[0])
    N1 = int(p_z["weight"].shape[0])
    N2 = int(p_b["weight"].shape[0])
    N3 = int(p_a["weight"].shape[0])
    K_in = int(p_qkv["weight"].shape[1]) * 8
    N_tot = N0 + N1 + N2 + N3
    m_pad = _pad16(M)
    sg_m, sg_n, gy = 1, 4, m_pad // 16
    ker = _get_kernels()
    return ker["gdn_in4_u4"](
        inputs=[
            x_pad, x_gsum,
            p_qkv["weight"], p_qkv["scales"], p_qkv["biases"],
            p_z["weight"], p_z["scales"], p_z["biases"],
            p_b["weight"], p_b["scales"], p_b["biases"],
            p_a["weight"], p_a["scales"], p_a["biases"],
        ],
        template=[
            ("T", x_pad.dtype),
            ("K_IN", K_in),
            ("N0", N0), ("N1", N1), ("N2", N2), ("N3", N3),
            ("M_ROWS", M), ("SG_M", sg_m), ("SG_N", sg_n),
        ],
        grid=(32 * sg_m * sg_n * ((N_tot + 32 * sg_n - 1) // (32 * sg_n)), gy, 1),
        threadgroup=(32 * sg_m * sg_n, 1, 1),
        output_shapes=[(M, N0), (M, N1), (M, N2), (M, N3)],
        output_dtypes=[x_pad.dtype] * 4,
    )


def fa_qkv3_nax_u4(x_pad: Any, x_gsum: Any, p_q: Any, p_k: Any, p_v: Any, M: int) -> tuple[Any, Any, Any]:
    """Fused 3-way FullAttn QKV projection (`q_proj + k_proj + v_proj`) in 1 Metal 4 NAX launch."""
    N0 = int(p_q["weight"].shape[0])
    N1 = int(p_k["weight"].shape[0])
    N2 = int(p_v["weight"].shape[0])
    K_in = int(p_q["weight"].shape[1]) * 8
    N_tot = N0 + N1 + N2
    m_pad = _pad16(M)
    sg_m = 1
    sg_n = 2 if M <= 16 else 4
    gy = m_pad // 16
    ker = _get_kernels()
    return ker["fa_qkv3_u4"](
        inputs=[
            x_pad, x_gsum,
            p_q["weight"], p_q["scales"], p_q["biases"],
            p_k["weight"], p_k["scales"], p_k["biases"],
            p_v["weight"], p_v["scales"], p_v["biases"],
        ],
        template=[
            ("T", x_pad.dtype),
            ("K_IN", K_in),
            ("N0", N0), ("N1", N1), ("N2", N2),
            ("M_ROWS", M), ("SG_M", sg_m), ("SG_N", sg_n),
        ],
        grid=(32 * sg_m * sg_n * ((N_tot + 32 * sg_n - 1) // (32 * sg_n)), gy, 1),
        threadgroup=(32 * sg_m * sg_n, 1, 1),
        output_shapes=[(M, N0), (M, N1), (M, N2)],
        output_dtypes=[x_pad.dtype] * 3,
    )


def shared_expert_nax_u4(
    x_pad: Any,
    x_gsum: Any,
    shared_expert: Any,
    gate_logits_1d: Any,
    M: int,
) -> Any:
    """Fused split-SG Metal 4 NAX u4 SharedExpert (`gate+up+silu+h_gsum` + `down * sigmoid(gate)`)."""
    gp = shared_expert.gate_proj
    up = shared_expert.up_proj
    dp = shared_expert.down_proj
    K_in = int(gp["weight"].shape[1]) * 8
    I = int(gp["weight"].shape[0])
    D_out = int(dp["weight"].shape[0])
    M_pad = _pad16(M)
    dtype = x_pad.dtype
    ker = _get_kernels()
    h_pad, h_gsum = ker["shared_gu_u4"](
        inputs=[
            x_pad, x_gsum,
            gp["weight"], gp["scales"], gp["biases"],
            up["weight"], up["scales"], up["biases"],
        ],
        template=[("T", dtype), ("K_IN", K_in), ("N_OUT", I), ("M_ROWS", M)],
        grid=(128 * (I // 64), M_pad // 16, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M_pad, I), (M_pad, I // 64)],
        output_dtypes=[dtype, mx.float32],
    )
    sg_m, sg_n, gy = _select_dense_sg(M, D_out)
    return ker["shared_down_u4"](
        inputs=[h_pad, h_gsum, dp["weight"], dp["scales"], dp["biases"], gate_logits_1d],
        template=[
            ("T", dtype),
            ("K_IN", I),
            ("N_OUT", D_out),
            ("M_ROWS", M),
            ("SG_M", sg_m),
            ("SG_N", sg_n),
        ],
        grid=(32 * sg_m * sg_n * ((D_out + 32 * sg_n - 1) // (32 * sg_n)), gy, 1),
        threadgroup=(32 * sg_m * sg_n, 1, 1),
        output_shapes=[(M, D_out)],
        output_dtypes=[dtype],
    )[0]


def gdn_pre_conv_silu_norm_gbeta_metal(
    qkv_2d: Any,
    conv_state: Any,
    conv_w: Any,
    a_2d: Any,
    b_2d: Any,
    A_log: Any,
    dt_bias: Any,
    *,
    num_k_heads: int,
    num_v_heads: int,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Fused 1-kernel causal conv1d(K=4) + SiLU + Q/K L2-norm + new_conv_state + g + beta."""
    L = int(qkv_2d.shape[0])
    dtype = qkv_2d.dtype
    total_heads = 2 * num_k_heads + num_v_heads
    conv_dim = total_heads * 128
    ker = _get_kernels()
    return ker["gdn_pre"](
        inputs=[qkv_2d, conv_state, conv_w, a_2d, b_2d, A_log, dt_bias],
        template=[
            ("T", dtype),
            ("HK", num_k_heads),
            ("HV", num_v_heads),
            ("L_TOK", L),
        ],
        grid=(128 * ((total_heads + 3) // 4), L, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[
            (1, L, num_k_heads, 128),
            (1, L, num_k_heads, 128),
            (1, L, num_v_heads, 128),
            (1, 3, conv_dim),
            (1, L, num_v_heads),
            (1, L, num_v_heads),
        ],
        output_dtypes=[dtype, dtype, dtype, dtype, mx.float32, dtype],
    )


def gdn_recurrent_fast_metal(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    state_in: Any,
    *,
    num_steps: int | None = None,
    state_only: bool = False,
) -> tuple[Any, Any]:
    """Vectorized float4 low-register GatedDeltaNet recurrent scan (forward or state-only rewind)."""
    _, T_full, Hk, Dk = q.shape
    Hv, Dv = int(v.shape[2]), int(v.shape[3])
    L = int(T_full if num_steps is None else num_steps)
    if Dk != 128 or (Dv % 8) != 0 or (Hv % Hk) != 0:
        raise ValueError(f"gdn_recurrent_fast_metal requires Dk=128, Dv%8==0, Hv%Hk==0; got Dk={Dk}, Dv={Dv}, Hk={Hk}, Hv={Hv}")
    row_groups = Dv // 8
    if state_only:
        nsg = 2 if (row_groups % 2 == 0) else 1
    else:
        nsg = 4 if (L <= 16 and row_groups % 4 == 0) else 1
    ker = _get_kernels()
    out_y_shape = (1, 1, 1, 1) if state_only else (1, L, Hv, Dv)
    l_tok_arr = mx.array([L], dtype=mx.int32)
    return ker["gdn_rec"](
        inputs=[q, k, v, g, beta, state_in, l_tok_arr],
        template=[
            ("T", q.dtype),
            ("HK", int(Hk)),
            ("HV", Hv),
            ("DV", Dv),
            ("NSG", nsg),
            ("STATE_ONLY", 1 if state_only else 0),
        ],
        grid=(32, row_groups, Hv),
        threadgroup=(32, nsg, 1),
        output_shapes=[out_y_shape, (1, Hv, Dv, 128)],
        output_dtypes=[q.dtype, mx.float32],
    )


def gdn_rmsnorm_gated_pad_gsum_metal(
    y: Any,
    z: Any,
    norm_weight: Any,
    eps: float,
) -> tuple[Any, Any]:
    """Fused RMSNormGated(y, z, weight, eps) + M_PAD zero-padding + out_proj gsum."""
    L = int(y.shape[1])
    Hv = int(y.shape[2])
    M_pad = _pad16(L)
    dtype = y.dtype
    ker = _get_kernels()
    return ker["gdn_norm_gsum"](
        inputs=[y, z, norm_weight, _eps_arr(eps)],
        template=[("T", dtype), ("HV", Hv), ("L_TOK", L), ("M_PAD", M_pad)],
        grid=(128 * ((Hv + 3) // 4), M_pad, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M_pad, Hv * 128), (M_pad, Hv * 2)],
        output_dtypes=[dtype, mx.float32],
    )


def fa_gate_pad_gsum_metal(output_2d: Any, gate_2d: Any) -> tuple[Any, Any]:
    """Fused FullAttn `output * sigmoid(gate)` + M_PAD zero-padding + o_proj gsum."""
    M, K = int(output_2d.shape[0]), int(output_2d.shape[1])
    M_pad = _pad16(M)
    k_groups = K // 64
    ker = _get_kernels()
    return ker["fa_gate_gsum"](
        inputs=[output_2d, gate_2d],
        template=[("T", output_2d.dtype), ("K_IN", K), ("K_GROUPS", k_groups), ("M_ROWS", M), ("M_PAD", M_pad)],
        grid=(128 * ((k_groups + 3) // 4), M_pad, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M_pad, K), (M_pad, k_groups)],
        output_dtypes=[output_2d.dtype, mx.float32],
    )


# ---------------------------------------------------------------------------
# Exact Zero-Drift Speculative Rewind Helper (`rewind_deltanet_cache`)
# ---------------------------------------------------------------------------

def rewind_deltanet_cache(
    cache: list[Any],
    rewind_buffer: DeltaNetRewindBuffer,
    accept_len: int,
    *,
    trim_kv_cache: bool = True,
) -> dict[str, Any]:
    """Roll back hybrid GatedDeltaNet + FullAttn prompt cache to exact `accept_len in [0..L]`.

    Guarantees 100% bit-exact `conv_state` and `ssm_state` parity with having run only
    the first `accept_len` tokens from the pre-verify state:
      - `accept_len == L` (full draft accept): O(1), 0.000 ms, drops buffer.
      - `accept_len == 0` (full rejection): O(1), 0.000 ms, restores pre-verify state.
      - `1 <= accept_len < L`: exact conv window slice + state-only `accept_len`-step
        GatedDeltaNet replay (~0.5 ms across 30 layers at k=8, ZERO projection overhead!).
    """
    if mx is None:
        raise RuntimeError("MLX is required for rewind_deltanet_cache")

    L = int(rewind_buffer.last_num_tokens)
    if accept_len < 0 or accept_len > L:
        raise ValueError(f"accept_len={accept_len} out of valid range [0, {L}]")

    trimmed = L - accept_len
    if trimmed == 0:
        rewind_buffer.clear()
        return {"rewound": False, "accept_len": accept_len, "trimmed": 0, "linear_layers_rewound": 0, "kv_layers_trimmed": 0}

    linear_rewound = 0
    kv_trimmed = 0
    use_gpu_kernel = (mx.default_device() == mx.gpu and mx.metal.is_available())

    for layer_idx, c in enumerate(cache):
        if c is None:
            continue
        entry = rewind_buffer.entries.get(layer_idx)
        if entry is not None:
            n_keep = entry.conv_kernel_size - 1
            if accept_len == 0:
                c[0] = entry.prev_conv
                c[1] = entry.prev_ssm
            else:
                qkv_3d = entry.qkv if entry.qkv.ndim == 3 else entry.qkv[None, ...]
                if accept_len >= n_keep:
                    c[0] = mx.contiguous(qkv_3d[:, accept_len - n_keep : accept_len, :])
                else:
                    prev_conv = entry.prev_conv
                    if prev_conv is None:
                        prev_conv = mx.zeros((qkv_3d.shape[0], n_keep, qkv_3d.shape[2]), dtype=qkv_3d.dtype)
                    c[0] = mx.contiguous(
                        mx.concatenate([prev_conv[:, accept_len:, :], qkv_3d[:, :accept_len, :]], axis=1)
                    )

                prev_ssm = entry.prev_ssm
                if prev_ssm is None:
                    B = int(entry.q.shape[0])
                    Hv, Dv = int(entry.v.shape[2]), int(entry.v.shape[3])
                    Dk = int(entry.k.shape[3])
                    prev_ssm = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)

                if (
                    use_gpu_kernel
                    and int(entry.q.shape[0]) == 1
                    and int(entry.k.shape[3]) == 128
                    and int(entry.v.shape[3]) % 8 == 0
                    and prev_ssm.dtype == mx.float32
                    and entry.g.dtype == mx.float32
                ):
                    _, new_ssm = gdn_recurrent_fast_metal(
                        entry.q,
                        entry.k,
                        entry.v,
                        entry.g,
                        entry.beta,
                        prev_ssm,
                        num_steps=accept_len,
                        state_only=True,
                    )
                else:
                    from mlx_lm.models.gated_delta import gated_delta_ops
                    _, new_ssm = gated_delta_ops(
                        entry.q[:, :accept_len],
                        entry.k[:, :accept_len],
                        entry.v[:, :accept_len],
                        entry.g[:, :accept_len],
                        entry.beta[:, :accept_len],
                        prev_ssm,
                    )
                c[1] = new_ssm

            if getattr(c, "lengths", None) is not None:
                c.lengths = c.lengths + trimmed
            if getattr(c, "left_padding", None) is not None:
                c.left_padding = c.left_padding + trimmed
            linear_rewound += 1
        elif trim_kv_cache and hasattr(c, "trim"):
            c.trim(trimmed)
            kv_trimmed += 1

    _eval_arrs = [c[idx_a] for c in cache if c is not None and not hasattr(c, "trim") for idx_a in (0, 1) if c[idx_a] is not None]
    if _eval_arrs:
        mx.eval(*_eval_arrs)
    rewind_buffer.clear()
    return {
        "rewound": True,
        "accept_len": accept_len,
        "trimmed": trimmed,
        "linear_layers_rewound": linear_rewound,
        "kv_layers_trimmed": kv_trimmed,
    }


# ---------------------------------------------------------------------------
# Unified Reversible Model Patcher (`patch_qwen_v3_fast_verify`)
# ---------------------------------------------------------------------------

def _can_use_gdn_fast(gdn: Any, dtype: Any) -> bool:
    if not is_m5_nax_u4_supported():
        return False
    if dtype not in (mx.bfloat16, mx.float16):
        return False
    if getattr(gdn, "sharding_group", None) is not None:
        return False
    if not (
        hasattr(gdn, "in_proj_qkv")
        and hasattr(gdn, "in_proj_z")
        and hasattr(gdn, "in_proj_b")
        and hasattr(gdn, "in_proj_a")
        and hasattr(gdn, "out_proj")
    ):
        return False
    if int(getattr(gdn, "conv_kernel_size", 0)) != 4:
        return False
    if int(getattr(gdn, "head_k_dim", 0)) != 128 or int(getattr(gdn, "head_v_dim", 0)) != 128:
        return False
    return (
        _is_u4_g64_linear(gdn.in_proj_qkv, dtype)
        and _is_u4_g64_linear(gdn.in_proj_z, dtype)
        and _is_u4_g64_linear(gdn.in_proj_b, dtype)
        and _is_u4_g64_linear(gdn.in_proj_a, dtype)
        and _is_u4_g64_linear(gdn.out_proj, dtype)
    )


def _can_use_fa_fast(fa: Any, dtype: Any) -> bool:
    if not is_m5_nax_u4_supported():
        return False
    if dtype not in (mx.bfloat16, mx.float16):
        return False
    return (
        _is_u4_g64_linear(getattr(fa, "q_proj", None), dtype)
        and _is_u4_g64_linear(getattr(fa, "k_proj", None), dtype)
        and _is_u4_g64_linear(getattr(fa, "v_proj", None), dtype)
        and _is_u4_g64_linear(getattr(fa, "o_proj", None), dtype)
    )


def _can_use_shared_fast(mlp: Any, dtype: Any) -> bool:
    if not is_m5_nax_u4_supported():
        return False
    if dtype not in (mx.bfloat16, mx.float16):
        return False
    se = getattr(mlp, "shared_expert", None)
    seg = getattr(mlp, "shared_expert_gate", None)
    if se is None or seg is None:
        return False
    gp = getattr(se, "gate_proj", None)
    up = getattr(se, "up_proj", None)
    dp = getattr(se, "down_proj", None)
    if not (_is_u4_g64_linear(gp, dtype) and _is_u4_g64_linear(up, dtype) and _is_u4_g64_linear(dp, dtype)):
        return False
    inter = int(gp["weight"].shape[0])
    return inter >= 64 and (inter % 64) == 0


def _run_gdn_fast(
    gdn: Any,
    x_pad: Any,
    x_gsum: Any,
    L: int,
    cache: Any | None,
    *,
    layer_idx: int,
    rewind_buffer: DeltaNetRewindBuffer | None,
    record_rewind: bool,
) -> Any:
    dtype = x_pad.dtype
    qkv, z, b, a = gdn_in4_nax_u4(
        x_pad, x_gsum,
        gdn.in_proj_qkv, gdn.in_proj_z, gdn.in_proj_b, gdn.in_proj_a,
        L,
    )
    prev_conv = cache[0] if (cache is not None and cache[0] is not None) else None
    conv_state = prev_conv if prev_conv is not None else mx.zeros((1, 3, gdn.conv_dim), dtype=dtype)

    q, k, v, new_conv, g, beta = gdn_pre_conv_silu_norm_gbeta_metal(
        qkv, conv_state, gdn.conv1d.weight, a, b, gdn.A_log, gdn.dt_bias,
        num_k_heads=gdn.num_k_heads, num_v_heads=gdn.num_v_heads,
    )

    prev_ssm = cache[1] if (cache is not None and cache[1] is not None) else None
    ssm_in = (
        prev_ssm
        if prev_ssm is not None
        else mx.zeros((1, gdn.num_v_heads, gdn.head_v_dim, gdn.head_k_dim), dtype=mx.float32)
    )

    if record_rewind and rewind_buffer is not None and cache is not None:
        rewind_buffer.entries[layer_idx] = DeltaNetRewindEntry(
            layer_idx=layer_idx,
            num_tokens=L,
            conv_kernel_size=int(gdn.conv_kernel_size),
            prev_conv=prev_conv,
            prev_ssm=prev_ssm,
            qkv=qkv,
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
        )
        rewind_buffer.last_num_tokens = L

    y_rec, new_ssm = gdn_recurrent_fast_metal(q, k, v, g, beta, ssm_in, num_steps=L, state_only=False)

    if cache is not None:
        cache[0] = new_conv
        cache[1] = new_ssm
        cache.advance(L)

    norm_pad, norm_gsum = gdn_rmsnorm_gated_pad_gsum_metal(
        y_rec, z, gdn.norm.weight, float(gdn.norm.eps),
    )
    return dense_nax_u4_linear(norm_pad, norm_gsum, gdn.out_proj, L)


def _run_fa_fast(
    fa: Any,
    x_pad: Any,
    x_gsum: Any,
    L: int,
    mask: Any | None,
    cache: Any | None,
) -> Any:
    from mlx_lm.models.base import scaled_dot_product_attention

    q_out, k_out, v_out = fa_qkv3_nax_u4(x_pad, x_gsum, fa.q_proj, fa.k_proj, fa.v_proj, L)
    queries, gate = mx.split(
        q_out.reshape(1, L, fa.num_attention_heads, -1), 2, axis=-1
    )
    gate_2d = gate.reshape(L, -1)

    queries = fa.q_norm(queries).transpose(0, 2, 1, 3)
    keys = fa.k_norm(k_out.reshape(1, L, fa.num_key_value_heads, -1)).transpose(0, 2, 1, 3)
    values = v_out.reshape(1, L, fa.num_key_value_heads, -1).transpose(0, 2, 1, 3)

    if cache is not None:
        queries = fa.rope(queries, offset=cache.offset)
        keys = fa.rope(keys, offset=cache.offset)
        keys, values = cache.update_and_fetch(keys, values)
    else:
        queries = fa.rope(queries)
        keys = fa.rope(keys)

    out = scaled_dot_product_attention(queries, keys, values, cache=cache, scale=fa.scale, mask=mask)
    out_2d = out.transpose(0, 2, 1, 3).reshape(L, -1)
    gated_pad, gated_gsum = fa_gate_pad_gsum_metal(out_2d, gate_2d)
    return dense_nax_u4_linear(gated_pad, gated_gsum, fa.o_proj, L)


def _run_gdn_fallback_with_rewind(
    gdn: Any,
    inputs: Any,
    mask: Any | None,
    cache: Any | None,
    *,
    layer_idx: int,
    rewind_buffer: DeltaNetRewindBuffer | None,
    record_rewind: bool,
    orig_call: Any,
) -> Any:
    """Run stock GatedDeltaNet while optionally recording exact rewind entry (CPU / AR / prefill)."""
    if not (record_rewind and rewind_buffer is not None and cache is not None and mask is None):
        return orig_call(gdn, inputs, mask, cache)

    from mlx_lm.models.gated_delta import compute_g, gated_delta_update, normalize_qk
    import mlx.nn as nn

    B, S, _ = inputs.shape
    prev_conv = cache[0] if cache[0] is not None else None
    prev_ssm = cache[1] if cache[1] is not None else None

    qkv = gdn.in_proj_qkv(inputs)
    z = gdn.in_proj_z(inputs).reshape(B, S, gdn.num_v_heads, gdn.head_v_dim)
    b = gdn.in_proj_b(inputs)
    a = gdn.in_proj_a(inputs)

    conv_state = prev_conv if prev_conv is not None else mx.zeros(
        (B, gdn.conv_kernel_size - 1, gdn.conv_dim), dtype=inputs.dtype
    )
    conv_input = mx.concatenate([conv_state, qkv], axis=1)
    n_keep = gdn.conv_kernel_size - 1
    cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
    conv_out = nn.silu(gdn.conv1d(conv_input))

    q, k, v = [
        t.reshape(B, S, h, d)
        for t, h, d in zip(
            mx.split(conv_out, [gdn.key_dim, 2 * gdn.key_dim], -1),
            [gdn.num_k_heads, gdn.num_k_heads, gdn.num_v_heads],
            [gdn.head_k_dim, gdn.head_k_dim, gdn.head_v_dim],
        )
    ]
    q, k = normalize_qk(q, k, inv_scale=gdn.head_k_dim**-0.5, eps=1e-6)
    beta = mx.sigmoid(b)
    g = compute_g(gdn.A_log, a, gdn.dt_bias)

    rewind_buffer.entries[layer_idx] = DeltaNetRewindEntry(
        layer_idx=layer_idx,
        num_tokens=int(S),
        conv_kernel_size=int(gdn.conv_kernel_size),
        prev_conv=prev_conv,
        prev_ssm=prev_ssm,
        qkv=qkv,
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
    )
    rewind_buffer.last_num_tokens = int(S)

    out, state = gated_delta_update(
        q, k, v, a, b, gdn.A_log, gdn.dt_bias, prev_ssm, None, use_kernel=not gdn.training
    )
    cache[1] = state
    cache.advance(S)
    out = gdn.norm(out, z)
    return gdn.out_proj(out.reshape(B, S, -1))


@contextmanager
def patch_qwen_v3_fast_verify(
    model: Any,
    cfg: FastVerifyConfig | None = None,
    *,
    stats: dict[str, Any] | None = None,
    rewind_buffer: DeltaNetRewindBuffer | None = None,
) -> Iterator[dict[str, Any]]:
    """Reversibly attach full V3 fast-verify acceleration to Qwen3.5/3.6/4 MoE models.

    Combines:
      1. `moespec_nax` (fused 1-kernel router+budget+bucket + Metal 4 NAX u4/u2 routed MoE)
      2. Fused Metal 4 NAX GatedDeltaNet (`in4 + conv/silu/qknorm/g/beta + lowreg_gd + RMSNormGated+gsum + out_proj`)
      3. Fused Metal 4 NAX FullAttn (`qkv3 + gate_pad_gsum + o_proj`)
      4. Fused split-SG Metal 4 NAX `SharedExpert` + fused `reduce_k + shared + residual` epilogue
      5. Fused `RMSNorm + pad_gsum` and `Add + RMSNorm + pad_gsum`
      6. Optional Metal 4 NAX `lm_head` at `M <= 16`
      7. Optional zero-copy `DeltaNetRewindBuffer` recording for bit-exact speculative rollback!
    """
    cfg = cfg if cfg is not None else FastVerifyConfig()
    telemetry: dict[str, Any] = stats if stats is not None else {}
    telemetry.setdefault("layers_patched", 0)
    telemetry.setdefault("gdn_fast_calls", 0)
    telemetry.setdefault("gdn_fallback_calls", 0)
    telemetry.setdefault("fa_fast_calls", 0)
    telemetry.setdefault("fa_fallback_calls", 0)
    telemetry.setdefault("shared_fast_calls", 0)
    telemetry.setdefault("lm_head_fast_calls", 0)
    telemetry.setdefault("moe_backends", {})

    if mx is None:
        yield telemetry
        return

    ensure_mlx_lm_gather_qmm_compat()

    lang = getattr(model, "language_model", model)
    inner = getattr(lang, "model", lang)
    layers = getattr(inner, "layers", [])

    patched: list[tuple[Any, Any]] = []

    for layer_idx, layer in enumerate(layers):
        orig_layer_cls = type(layer)
        is_linear = bool(getattr(layer, "is_linear", False))
        orig_gdn_call = type(layer.linear_attn).__call__ if (is_linear and hasattr(layer, "linear_attn")) else None

        def _make_layer_call(l_idx: int, linear_flag: bool, gdn_orig_call: Any):
            def _fast_layer_call(
                self: Any,
                x: Any,
                mask: Any | None = None,
                cache: Any | None = None,
            ) -> Any:
                if l_idx == 0 and cfg.record_deltanet_rewind and rewind_buffer is not None:
                    rewind_buffer.clear()

                B, L, D = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
                use_nax_range = (
                    B == 1
                    and cfg.nax_min_tokens <= L <= cfg.nax_max_tokens
                    and is_m5_nax_u4_supported()
                    and x.dtype in (mx.bfloat16, mx.float16)
                    and (D % 64) == 0
                )

                # --- Stage 1: input_layernorm + Attention / GatedDeltaNet ---
                if linear_flag:
                    gdn = self.linear_attn
                    if (
                        use_nax_range
                        and cfg.enable_gdn_metal
                        and mask is None
                        and (cache is None or getattr(cache, "lengths", None) is None)
                        and _can_use_gdn_fast(gdn, x.dtype)
                    ):
                        x_2d = x.reshape(L, D)
                        if cfg.enable_fused_norms and hasattr(self, "input_layernorm"):
                            xn_pad, xn_gsum = rmsnorm_pad_gsum_metal(
                                x_2d, self.input_layernorm.weight, float(self.input_layernorm.eps),
                            )
                        else:
                            xn = self.input_layernorm(x).reshape(L, D)
                            xn_pad, xn_gsum = pad_and_gsum_metal(xn)
                        r_2d = _run_gdn_fast(
                            gdn, xn_pad, xn_gsum, L, cache,
                            layer_idx=l_idx,
                            rewind_buffer=rewind_buffer,
                            record_rewind=cfg.record_deltanet_rewind,
                        )
                        telemetry["gdn_fast_calls"] += 1
                    else:
                        r = _run_gdn_fallback_with_rewind(
                            gdn, self.input_layernorm(x), mask, cache,
                            layer_idx=l_idx,
                            rewind_buffer=rewind_buffer,
                            record_rewind=cfg.record_deltanet_rewind,
                            orig_call=gdn_orig_call,
                        )
                        r_2d = r.reshape(B * L, D)
                        telemetry["gdn_fallback_calls"] += 1
                else:
                    fa = self.self_attn
                    if (
                        use_nax_range
                        and cfg.enable_full_attn_nax
                        and _can_use_fa_fast(fa, x.dtype)
                    ):
                        x_2d = x.reshape(L, D)
                        if cfg.enable_fused_norms and hasattr(self, "input_layernorm"):
                            xn_pad, xn_gsum = rmsnorm_pad_gsum_metal(
                                x_2d, self.input_layernorm.weight, float(self.input_layernorm.eps),
                            )
                        else:
                            xn = self.input_layernorm(x).reshape(L, D)
                            xn_pad, xn_gsum = pad_and_gsum_metal(xn)
                        r_2d = _run_fa_fast(fa, xn_pad, xn_gsum, L, mask, cache)
                        telemetry["fa_fast_calls"] += 1
                    else:
                        r_2d = self.self_attn(self.input_layernorm(x), mask, cache).reshape(B * L, D)
                        telemetry["fa_fallback_calls"] += 1

                # --- Stage 2: residual add + post_attention_layernorm + MLP ---
                mlp = self.mlp
                has_moe = hasattr(mlp, "gate") and hasattr(mlp, "switch_mlp")
                if (
                    use_nax_range
                    and has_moe
                    and getattr(mlp, "sharding_group", None) is None
                ):
                    x_2d = x.reshape(L, D)
                    if cfg.enable_fused_norms and hasattr(self, "post_attention_layernorm"):
                        h_2d, hn_pad, hn_gsum = add_rmsnorm_pad_gsum_metal(
                            x_2d, r_2d, self.post_attention_layernorm.weight, float(self.post_attention_layernorm.eps),
                        )
                    else:
                        h_2d = x_2d + r_2d
                        hn_2d = self.post_attention_layernorm(h_2d.reshape(1, L, D)).reshape(L, D)
                        hn_pad, hn_gsum = pad_and_gsum_metal(hn_2d)

                    hn_exact = hn_pad[:L] if int(hn_pad.shape[0]) != L else hn_pad
                    hn_3d = hn_exact.reshape(1, L, D)
                    gate_logits = mlp.gate(hn_3d)

                    has_shared = hasattr(mlp, "shared_expert") and hasattr(mlp, "shared_expert_gate")
                    shared_y_2d = None
                    if has_shared:
                        if cfg.enable_shared_expert_nax and _can_use_shared_fast(mlp, x.dtype):
                            sg_logits = mlp.shared_expert_gate(hn_exact).reshape(L)
                            shared_y_2d = shared_expert_nax_u4(
                                hn_pad, hn_gsum, mlp.shared_expert, sg_logits, L,
                            )
                            telemetry["shared_fast_calls"] += 1
                        else:
                            shared_y_2d = (
                                mx.sigmoid(mlp.shared_expert_gate(hn_3d)) * mlp.shared_expert(hn_3d)
                            ).reshape(L, D)

                    fused_out = None
                    if (
                        cfg.policy == "substitution"
                        and cfg.budget > 0
                        and L >= cfg.min_tokens
                        and L <= 64
                        and int(gate_logits.shape[-1]) == 256
                    ):
                        fused_out = moespec_nax_fused_route_and_glu(
                            hn_3d,
                            gate_logits,
                            mlp.switch_mlp,
                            top_k=mlp.top_k,
                            budget=max(int(mlp.top_k), min(int(cfg.budget), 256)),
                            ranking=cfg.ranking,
                            norm_topk_prob=bool(getattr(mlp, "norm_topk_prob", True)),
                            backend=cfg.moe_backend,
                            shared_y=shared_y_2d,
                            residual=h_2d,
                        )
                    if fused_out is not None:
                        out_3d, used = fused_out
                        telemetry["moe_backends"][used] = telemetry["moe_backends"].get(used, 0) + 1
                        return out_3d

                    # Fallback MoE path (non-256 experts, truncation policy, or budget disabled)
                    gates = mx.softmax(gate_logits, axis=-1, precise=True)
                    global_idx, local_idx, scores, shortlist, budgeted = apply_moespec_budget_compact(
                        gates,
                        gates,
                        top_k=mlp.top_k,
                        budget=cfg.budget,
                        route_scale=1.0,
                        norm_topk_prob=bool(getattr(mlp, "norm_topk_prob", True)),
                        ranking=cfg.ranking,
                        policy=cfg.policy,
                        min_tokens=cfg.min_tokens,
                    )
                    y_moe, used = moespec_switch_glu(
                        hn_3d,
                        mlp.switch_mlp,
                        global_idx,
                        scores,
                        shortlist=shortlist if budgeted else None,
                        local_idx=local_idx if budgeted else None,
                        backend=cfg.moe_backend,
                    )
                    telemetry["moe_backends"][used] = telemetry["moe_backends"].get(used, 0) + 1
                    h_3d = h_2d.reshape(1, L, D)
                    if shared_y_2d is not None:
                        return h_3d + y_moe + shared_y_2d.reshape(1, L, D)
                    return h_3d + y_moe

                # Non-NAX fallback (M < nax_min_tokens AR decode, long prefill, CPU, or dense MLP)
                h = x + r_2d.reshape(B, L, D)
                hn = self.post_attention_layernorm(h)
                if has_moe:
                    gates = mx.softmax(mlp.gate(hn), axis=-1, precise=True)
                    global_idx, local_idx, scores, shortlist, budgeted = apply_moespec_budget_compact(
                        gates,
                        gates,
                        top_k=mlp.top_k,
                        budget=cfg.budget,
                        route_scale=1.0,
                        norm_topk_prob=bool(getattr(mlp, "norm_topk_prob", True)),
                        ranking=cfg.ranking,
                        policy=cfg.policy,
                        min_tokens=cfg.min_tokens,
                    )
                    y_moe, used = moespec_switch_glu(
                        hn,
                        mlp.switch_mlp,
                        global_idx,
                        scores,
                        shortlist=shortlist if budgeted else None,
                        local_idx=local_idx if budgeted else None,
                        backend=cfg.moe_backend,
                    )
                    telemetry["moe_backends"][used] = telemetry["moe_backends"].get(used, 0) + 1
                    if hasattr(mlp, "shared_expert") and hasattr(mlp, "shared_expert_gate"):
                        y_moe = y_moe + mx.sigmoid(mlp.shared_expert_gate(hn)) * mlp.shared_expert(hn)
                    return h + y_moe
                return h + mlp(hn)

            return _fast_layer_call

        sub_cls = type(
            f"{orig_layer_cls.__name__}V3FastVerify",
            (orig_layer_cls,),
            {"__call__": _make_layer_call(layer_idx, is_linear, orig_gdn_call)},
        )
        layer.__class__ = sub_cls
        patched.append((layer, orig_layer_cls))

    # Optional NAX u4 lm_head patch (empirical win at M in [nax_min_tokens..16])
    lm_head = getattr(lang, "lm_head", None)
    if cfg.enable_lm_head_nax and lm_head is not None and "scales" in lm_head:
        orig_lm_cls = type(lm_head)
        orig_lm_call = orig_lm_cls.__call__

        def _fast_lm_call(self: Any, x: Any) -> Any:
            D = int(x.shape[-1])
            M = int(x.size // D)
            if (
                cfg.nax_min_tokens <= M <= 16
                and is_m5_nax_u4_supported()
                and x.dtype in (mx.bfloat16, mx.float16)
                and _is_u4_g64_linear(self, x.dtype)
            ):
                x_pad, x_gsum = pad_and_gsum_metal(x.reshape(M, D))
                out = dense_nax_u4_linear(x_pad, x_gsum, self, M)
                telemetry["lm_head_fast_calls"] += 1
                return out.reshape(*x.shape[:-1], int(self["weight"].shape[0]))
            return orig_lm_call(self, x)

        sub_lm = type(f"{orig_lm_cls.__name__}V3FastVerify", (orig_lm_cls,), {"__call__": _fast_lm_call})
        lm_head.__class__ = sub_lm
        patched.append((lm_head, orig_lm_cls))

    telemetry["layers_patched"] = len(layers)
    try:
        yield telemetry
    finally:
        for obj, orig_cls in patched:
            obj.__class__ = orig_cls
