"""Low-M Apple M5 Max Metal 4 NAX Grouped MoE-Spec Acceleration (`M = 8..32`).

Breaks MLX 0.32.2's `M * k / E >= 4` (`M >= 128` for `E = 256`) grouped-NAX dispatch
wall for 256-expert MoE speculative verification (`Qwen4-35B-A3B`, `Qwen3.6-35B-A3B`)
at single-stream block sizes `L in {8, 16, 24, 32}` and MoE-Spec budgets `B in {16..32}`.

Three-tier hardware-aware dispatch (`moespec_switch_glu`):
  1. `metal4_nax_u4` (Apple M5 Max Metal 4 NAX, empirical winner: 2.0x-2.48x faster
     than stock MLX on 40-layer cold-DRAM and 2.7x-4.6x faster than `pad128`/`remap`):
     - Direct-indirect reads of packed affine 4-bit G64 weights via Metal 4 hardware
       `mpp::tensor_ops::matmul2d` (`bfloat`/`half` x `uint4b_format` -> `float`)
       with ZERO weight-copy overhead and ZERO software nibble unpacking.
     - Split-simdgroup fused `gate_proj + up_proj + SiLU + h_gsum` (`BN=64`, 4 SGs
       running optimal `16x32` single-SG NAX tiles) eliminating the extra `h_gsum`
       kernel dispatch and cutting cooperative-tensor register pressure by 33%.
     - Affine group-scale/bias correction in registers via precomputed 64-element
       activation group sums:
         `X @ (Q * s + b)^T = (X @ Q^T) * s + row_sum(X) * b`
     - Fused router-weighted scatter `down_proj` (`16x32` single-SG NAX) + `reduce_k`.
  2. `compact_remap` (pure MLX GPU fallback):
     - Remaps global `[0..E-1]` expert indices to local `[0..B-1]` and slices
       `W[shortlist]`, lowering `E_eff = B` so `M * k / B >= 4` triggers MLX's
       native grouped `gather_qmm` without `pad128` dummy tokens.
  3. `stock_mlx` (CPU / M1-M4 / unsupported quant / AR `M < min_tokens` fallback):
     - Clean, bit-exact standard `mx.gather_qmm` path.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from typing import Any, Iterator

try:
    import mlx.core as mx
except Exception:  # pragma: no cover - non-MLX portability guard
    mx = None  # type: ignore[assignment]


_ROUTER_EPS = 1e-20
_MAX_NAX_BUDGET = 128
_NAX_PROBED: bool | None = None
_NAX_U2_PROBED: bool | None = None


@dataclass(frozen=True)
class MoESpecNAXConfig:
    """Configuration for MoE-Spec + Low-M Metal 4 NAX MoE verification."""

    budget: int = 24              # Max unique routed experts per layer (0 disables)
    min_tokens: int = 8           # Activate NAX / MoE-Spec at M = B*L >= min_tokens
    ranking: str = "prob_sum"     # "prob_sum" | "freq_count"
    policy: str = "substitution"  # "substitution" | "truncation"
    backend: str = "auto"         # "auto" | "metal4_nax_u4" | "metal4_nax_u2" | "compact_remap" | "stock_mlx"


def ensure_mlx_lm_gather_qmm_compat() -> bool:
    """Guard against mlx_lm passing `global_scale=None` on MLX 0.32.2 builds lacking that kwarg."""
    if mx is None:
        return False
    try:
        from mlx_lm.models import switch_layers
    except Exception:
        return False
    cls = getattr(switch_layers, "QuantizedSwitchLinear", None)
    if cls is None or getattr(cls, "_apex_gscale_compat", False):
        return False
    orig_call = cls.__call__

    def _compat_call(self, x, indices, sorted_indices=False):
        if getattr(self, "global_scale", None) is not None:
            return orig_call(self, x, indices, sorted_indices=sorted_indices)
        out = mx.gather_qmm(
            x,
            self["weight"],
            self["scales"],
            self.get("biases"),
            rhs_indices=indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            sorted_indices=sorted_indices,
        )
        if "bias" in self:
            out = out + mx.expand_dims(self["bias"][indices], -2)
        return out

    cls.__call__ = _compat_call
    cls._apex_gscale_compat = True
    return True


def get_default_moespec_nax_backend() -> str:
    raw = os.environ.get("APEX_MOESPEC_NAX_BACKEND", "auto").strip().lower()
    if raw in ("auto", "metal4_nax_u4", "metal4_nax_u2", "compact_remap", "stock_mlx"):
        return raw
    return "auto"


# ---------------------------------------------------------------------------
# Metal 4 Hardware uint4b_format NAX Kernels (lazy-compiled on first GPU call)
# ---------------------------------------------------------------------------

_NAX_HEADER = """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""

_BUCKET_SRC = """
    uint tid = thread_position_in_threadgroup.x;
    threadgroup uint counts[128];
    threadgroup uint cursors[128];
    for (uint e = tid; e < B_MAX; e += 32) {
        counts[e] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint i = 0; i < MK; ++i) {
            uint e = local_idx[i];
            if (e < B_MAX) counts[e] += 1;
        }
        uint acc = 0;
        for (uint e = 0; e < B_MAX; ++e) {
            cursors[e] = acc;
            expert_offsets[e] = acc;
            acc += counts[e];
        }
        expert_offsets[B_MAX] = acc;
        for (uint i = 0; i < MK; ++i) {
            uint e = local_idx[i];
            uint dst = cursors[e]++;
            sorted_tok[dst] = i / K_TOP;
            sorted_slot[dst] = i % K_TOP;
            sorted_w[dst] = router_w[i];
        }
    }
"""

_GATHER_X_GSUM_SRC = """
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint g = threadgroup_position_in_grid.x * 4 + sg;
    const uint row = threadgroup_position_in_grid.y;
    if (g >= K_GROUPS) return;
    const uint tok = sorted_tok[row];
    const uint k0 = g * 64 + lane * 2;
    const device T* src = x + size_t(tok) * K_IN + k0;
    device T* dst = x_sorted + size_t(row) * K_IN + k0;
    T v0 = src[0];
    T v1 = src[1];
    dst[0] = v0;
    dst[1] = v1;
    float s = simd_sum(float(v0) + float(v1));
    if (lane == 0) {
        x_gsum[size_t(row) * K_GROUPS + g] = s;
    }
"""

_NAX_GU_SILU_GSUM_SRC = """
    constexpr int BM = 16;
    constexpr int BN_SG = 32;
    constexpr int BN_TG = 64;
    constexpr int BK = 64;
    constexpr int K_GROUPS = K_IN / 64;

    const int grp_out = int(threadgroup_position_in_grid.x);
    const int n_base_tg = grp_out * BN_TG;
    const int e_local = int(threadgroup_position_in_grid.y);

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint is_up = sg >> 1;
    const int sg_col_off = int(sg & 1) * BN_SG;
    const int n_base_sg = n_base_tg + sg_col_off;

    const int start = int(expert_offsets[e_local]);
    const int end = int(expert_offsets[e_local + 1]);
    const int cnt = end - start;
    if (cnt <= 0 || n_base_tg >= N_OUT) return;

    const int e_global = int(shortlist[e_local]);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN_SG, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;

    using TLeft = tensor<device T, dextents<int32_t, 2>, tensor_inline>;
    using TRight = tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline>;

    const size_t expert_w_bytes = (size_t(e_global) * N_OUT + n_base_sg) * (K_IN / 2);
    const size_t expert_s_off = (size_t(e_global) * N_OUT + n_base_sg) * K_GROUPS;

    device unsigned char* w_ptr = reinterpret_cast<device unsigned char*>(
        const_cast<device uint32_t*>(is_up ? u_w : g_w)) + expert_w_bytes;
    const device T* s_ptr = (is_up ? u_s : g_s) + expert_s_off;
    const device T* b_ptr = (is_up ? u_b : g_b) + expert_s_off;

    threadgroup float sm_G[BM * BN_TG];
    threadgroup float sm_U[BM * BN_TG];

    for (int m0 = 0; m0 < cnt; m0 += BM) {
        const int m_cnt = min(BM, cnt - m0);
        device T* x_ptr = const_cast<device T*>(x_sorted) + size_t(start + m0) * K_IN;
        const device float* xgs_ptr = x_gsum + size_t(start + m0) * K_GROUPS;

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

        threadgroup float* sm_dst = (is_up ? sm_U : sm_G) + sg_col_off;
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto c = acc.get_multidimensional_index(i);
                sm_dst[c[1] * BN_TG + c[0]] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int m = int(sg); m < m_cnt; m += 4) {
            int row = start + m0 + m;
            int col0 = int(lane) * 2;
            int idx0 = m * BN_TG + col0;
            float g0 = sm_G[idx0];
            float u0 = sm_U[idx0];
            float g1 = sm_G[idx0 + 1];
            float u1 = sm_U[idx0 + 1];
            T h0 = T((g0 / (1.0f + exp(-g0))) * u0);
            T h1 = T((g1 / (1.0f + exp(-g1))) * u1);
            device T* hp = h_out + size_t(row) * N_OUT + n_base_tg + col0;
            hp[0] = h0;
            hp[1] = h1;
            float gsum = simd_sum(float(h0) + float(h1));
            if (lane == 0) {
                h_gsum[size_t(row) * (N_OUT / 64) + grp_out] = gsum;
            }
        }
        if (m0 + BM < cnt) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"""

_NAX_DOWN_WEIGHTED_SRC = """
    constexpr int BM = 16;
    constexpr int BN = 32;
    constexpr int BK = 64;
    constexpr int K_GROUPS = K_IN / 64;

    const int n_base = int(threadgroup_position_in_grid.x) * BN;
    const int e_local = int(threadgroup_position_in_grid.y);

    const int start = int(expert_offsets[e_local]);
    const int end = int(expert_offsets[e_local + 1]);
    const int cnt = end - start;
    if (cnt <= 0 || n_base >= N_OUT) return;

    const int e_global = int(shortlist[e_local]);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;

    using TLeft = tensor<device T, dextents<int32_t, 2>, tensor_inline>;
    using TRight = tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline>;

    const size_t expert_w_bytes = (size_t(e_global) * N_OUT + n_base) * (K_IN / 2);
    const size_t expert_s_off = (size_t(e_global) * N_OUT + n_base) * K_GROUPS;

    device unsigned char* wd_ptr = reinterpret_cast<device unsigned char*>(
        const_cast<device uint32_t*>(d_w)) + expert_w_bytes;
    const device T* sd_ptr = d_s + expert_s_off;
    const device T* bd_ptr = d_b + expert_s_off;

    for (int m0 = 0; m0 < cnt; m0 += BM) {
        const int m_cnt = min(BM, cnt - m0);
        device T* h_ptr = const_cast<device T*>(h_in) + size_t(start + m0) * K_IN;
        const device float* hgs_ptr = h_gsum + size_t(start + m0) * K_GROUPS;

        auto acc = op.template get_destination_cooperative_tensor<TLeft, TRight, float>();
        auto tmp = op.template get_destination_cooperative_tensor<TLeft, TRight, float>();

        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }

        for (int g = 0; g < K_GROUPS; ++g) {
            auto tA = TLeft(h_ptr + g * BK, dextents<int32_t, 2>(BK, BM), array<int32_t, 2>{1, K_IN});
            auto tB = TRight(wd_ptr + g * (BK / 2), dextents<int32_t, 2>(BK, BN), array<int32_t, 2>{1, K_IN});
            op.run(tA, tB, tmp);

            #pragma unroll
            for (uint16_t i = 0; i < tmp.get_capacity(); ++i) {
                if (tmp.is_valid_element(i)) {
                    auto c = tmp.get_multidimensional_index(i);
                    float hs = hgs_ptr[c[1] * K_GROUPS + g];
                    size_t sidx = size_t(c[0]) * K_GROUPS + g;
                    acc[i] = fma(tmp[i], float(sd_ptr[sidx]), fma(hs, float(bd_ptr[sidx]), acc[i]));
                }
            }
        }

        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto c = acc.get_multidimensional_index(i);
                if (c[1] < m_cnt) {
                    uint sidx = uint(start + m0 + c[1]);
                    uint tok = sorted_tok[sidx];
                    uint slot = sorted_slot[sidx];
                    float rw = sorted_w[sidx];
                    out_slots[(size_t(tok) * K_TOP + slot) * N_OUT + (n_base + c[0])] = T(acc[i] * rw);
                }
            }
        }
    }
"""

_REDUCE_K_SRC = """
    const uint d = thread_position_in_grid.x;
    const uint tok = thread_position_in_grid.y;
    if (d >= D_OUT) return;
    const size_t base = size_t(tok) * K_TOP * D_OUT + d;
    float s = 0.0f;
    #pragma unroll
    for (uint slot = 0; slot < K_TOP; ++slot) {
        s += float(out_slots[base + size_t(slot) * D_OUT]);
    }
    y_out[size_t(tok) * D_OUT + d] = T(s);
"""

_REDUCE_K_ADD_SHARED_SRC = """
    const uint d = thread_position_in_grid.x;
    const uint tok = thread_position_in_grid.y;
    if (d >= D_OUT) return;
    const size_t base = size_t(tok) * K_TOP * D_OUT + d;
    const size_t off = size_t(tok) * D_OUT + d;
    float s = float(shared_y[off]);
    #pragma unroll
    for (uint slot = 0; slot < K_TOP; ++slot) {
        s += float(out_slots[base + size_t(slot) * D_OUT]);
    }
    y_out[off] = T(s);
"""

_REDUCE_K_ADD_SHARED_RESID_SRC = """
    const uint d = thread_position_in_grid.x;
    const uint tok = thread_position_in_grid.y;
    if (d >= D_OUT) return;
    const size_t base = size_t(tok) * K_TOP * D_OUT + d;
    const size_t off = size_t(tok) * D_OUT + d;
    float s = float(shared_y[off]) + float(resid[off]);
    #pragma unroll
    for (uint slot = 0; slot < K_TOP; ++slot) {
        s += float(out_slots[base + size_t(slot) * D_OUT]);
    }
    y_out[off] = T(s);
"""

_NAX_U2_GU_SILU_GSUM_SRC = """
    constexpr int BM = 16;
    constexpr int BN_SG = 32;
    constexpr int BN_TG = 64;
    constexpr int BK = 64;
    constexpr int K_GROUPS = K_IN / 64;

    const int grp_out = int(threadgroup_position_in_grid.x);
    const int n_base_tg = grp_out * BN_TG;
    const int e_local = int(threadgroup_position_in_grid.y);

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint is_up = sg >> 1;
    const int sg_col_off = int(sg & 1) * BN_SG;
    const int n_base_sg = n_base_tg + sg_col_off;

    const int start = int(expert_offsets[e_local]);
    const int end = int(expert_offsets[e_local + 1]);
    const int cnt = end - start;
    if (cnt <= 0 || n_base_tg >= N_OUT) return;

    const int e_global = int(shortlist[e_local]);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN_SG, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;

    using TLeft = tensor<device T, dextents<int32_t, 2>, tensor_inline>;
    using TRight = tensor<device uint2b_format, dextents<int32_t, 2>, tensor_inline>;

    const size_t expert_w_bytes = (size_t(e_global) * N_OUT + n_base_sg) * (K_IN / 4);
    const size_t expert_s_off = (size_t(e_global) * N_OUT + n_base_sg) * K_GROUPS;

    device unsigned char* w_ptr = reinterpret_cast<device unsigned char*>(
        const_cast<device uint32_t*>(is_up ? u_w : g_w)) + expert_w_bytes;
    const device T* s_ptr = (is_up ? u_s : g_s) + expert_s_off;
    const device T* b_ptr = (is_up ? u_b : g_b) + expert_s_off;

    threadgroup float sm_G[BM * BN_TG];
    threadgroup float sm_U[BM * BN_TG];

    for (int m0 = 0; m0 < cnt; m0 += BM) {
        const int m_cnt = min(BM, cnt - m0);
        device T* x_ptr = const_cast<device T*>(x_sorted) + size_t(start + m0) * K_IN;
        const device float* xgs_ptr = x_gsum + size_t(start + m0) * K_GROUPS;

        auto acc = op.template get_destination_cooperative_tensor<TLeft, TRight, float>();
        auto tmp = op.template get_destination_cooperative_tensor<TLeft, TRight, float>();

        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }

        for (int g = 0; g < K_GROUPS; ++g) {
            auto tA = TLeft(x_ptr + g * BK, dextents<int32_t, 2>(BK, BM), array<int32_t, 2>{1, K_IN});
            auto tB = TRight(w_ptr + g * (BK / 4), dextents<int32_t, 2>(BK, BN_SG), array<int32_t, 2>{1, K_IN});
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

        threadgroup float* dst_sm = is_up ? sm_U : sm_G;
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto c = acc.get_multidimensional_index(i);
                dst_sm[c[1] * BN_TG + sg_col_off + c[0]] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int r = int(sg); r < m_cnt; r += 4) {
            int row = start + m0 + r;
            int col0 = int(lane) * 2;
            int idx0 = r * BN_TG + col0;
            float g0 = sm_G[idx0];
            float g1 = sm_G[idx0 + 1];
            float u0 = sm_U[idx0];
            float u1 = sm_U[idx0 + 1];
            T h0 = T((g0 / (1.0f + exp(-g0))) * u0);
            T h1 = T((g1 / (1.0f + exp(-g1))) * u1);
            device T* hp = h_out + size_t(row) * N_OUT + n_base_tg + col0;
            hp[0] = h0;
            hp[1] = h1;
            float gsum = simd_sum(float(h0) + float(h1));
            if (lane == 0) {
                h_gsum[size_t(row) * (N_OUT / 64) + grp_out] = gsum;
            }
        }
        if (m0 + BM < cnt) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"""

_NAX_U2_DOWN_WEIGHTED_SRC = """
    constexpr int BM = 16;
    constexpr int BN = 32;
    constexpr int BK = 64;
    constexpr int K_GROUPS = K_IN / 64;

    const uint sg = simdgroup_index_in_threadgroup;
    const int n_base = (int(threadgroup_position_in_grid.x) * SG_N + int(sg)) * BN;
    const int e_local = int(threadgroup_position_in_grid.y);

    const int start = int(expert_offsets[e_local]);
    const int end = int(expert_offsets[e_local + 1]);
    const int cnt = end - start;
    if (cnt <= 0 || n_base >= N_OUT) return;

    const int e_global = int(shortlist[e_local]);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;

    using TLeft = tensor<device T, dextents<int32_t, 2>, tensor_inline>;
    using TRight = tensor<device uint2b_format, dextents<int32_t, 2>, tensor_inline>;

    const size_t expert_w_bytes = (size_t(e_global) * N_OUT + n_base) * (K_IN / 4);
    const size_t expert_s_off = (size_t(e_global) * N_OUT + n_base) * K_GROUPS;

    device unsigned char* wd_ptr = reinterpret_cast<device unsigned char*>(
        const_cast<device uint32_t*>(d_w)) + expert_w_bytes;
    const device T* sd_ptr = d_s + expert_s_off;
    const device T* bd_ptr = d_b + expert_s_off;

    for (int m0 = 0; m0 < cnt; m0 += BM) {
        const int m_cnt = min(BM, cnt - m0);
        device T* h_ptr = const_cast<device T*>(h_in) + size_t(start + m0) * K_IN;
        const device float* hgs_ptr = h_gsum + size_t(start + m0) * K_GROUPS;

        auto acc = op.template get_destination_cooperative_tensor<TLeft, TRight, float>();
        auto tmp = op.template get_destination_cooperative_tensor<TLeft, TRight, float>();

        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }

        for (int g = 0; g < K_GROUPS; ++g) {
            auto tA = TLeft(h_ptr + g * BK, dextents<int32_t, 2>(BK, BM), array<int32_t, 2>{1, K_IN});
            auto tB = TRight(wd_ptr + g * (BK / 4), dextents<int32_t, 2>(BK, BN), array<int32_t, 2>{1, K_IN});
            op.run(tA, tB, tmp);

            #pragma unroll
            for (uint16_t i = 0; i < tmp.get_capacity(); ++i) {
                if (tmp.is_valid_element(i)) {
                    auto c = tmp.get_multidimensional_index(i);
                    float hs = hgs_ptr[c[1] * K_GROUPS + g];
                    size_t sidx = size_t(c[0]) * K_GROUPS + g;
                    acc[i] = fma(tmp[i], float(sd_ptr[sidx]), fma(hs, float(bd_ptr[sidx]), acc[i]));
                }
            }
        }

        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto c = acc.get_multidimensional_index(i);
                if (c[1] < m_cnt) {
                    uint sidx = uint(start + m0 + c[1]);
                    uint tok = sorted_tok[sidx];
                    uint slot = sorted_slot[sidx];
                    float rw = sorted_w[sidx];
                    out_slots[(size_t(tok) * K_TOP + slot) * N_OUT + (n_base + c[0])] = T(acc[i] * rw);
                }
            }
        }
    }
"""

_RBB_SGPAR_256_SRC = """
    const uint tid = thread_position_in_threadgroup.x; // 0..255
    const uint sg = simdgroup_index_in_threadgroup;    // 0..7
    const uint lane = thread_index_in_simdgroup;       // 0..31

    threadgroup float sm_sg_votes[8 * 256];
    threadgroup float sm_sg_psum[8 * 256];
    threadgroup float sm_max[M_TOK];
    threadgroup float sm_inv_sum[M_TOK];
    threadgroup float sm_red[8];
    threadgroup uint  sm_shortlist[B_EFF];
    threadgroup uint  sm_counts[B_EFF];
    threadgroup uint  sm_cursors[B_EFF];
    threadgroup uint  sm_loc_idx[M_TOK * K_TOP];
    threadgroup float sm_loc_w[M_TOK * K_TOP];

    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        sm_sg_votes[sg * 256 + lane * 8 + j] = 0.0f;
        sm_sg_psum[sg * 256 + lane * 8 + j] = 0.0f;
    }

    for (uint m = sg; m < M_TOK; m += 8) {
        const device T* row = gate_logits + size_t(m) * 256 + lane * 8;
        float vals[8];
        float lmax = -1e30f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            float v = float(row[j]);
            vals[j] = v;
            lmax = max(lmax, v);
        }
        float rmax = simd_max(lmax);
        float lsum = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            vals[j] = exp(vals[j] - rmax);
            lsum += vals[j];
        }
        float rsum = simd_sum(lsum);
        float rinv = 1.0f / rsum;
        if (lane == 0) {
            sm_max[m] = rmax;
            sm_inv_sum[m] = rinv;
        }
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            vals[j] *= rinv;
            sm_sg_psum[sg * 256 + lane * 8 + j] += vals[j];
        }
        for (uint k = 0; k < K_TOP; ++k) {
            float bm = -1.0f;
            uint bj = 0;
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                if (vals[j] > bm) { bm = vals[j]; bj = j; }
            }
            float gbest = simd_max(bm);
            uint cand = (bm == gbest) ? (lane * 8 + bj) : 999u;
            uint win = simd_min(cand);
            if (win >= lane * 8 && win < lane * 8 + 8) {
                uint wj = win - lane * 8;
                if (RANK_FREQ == 1) {
                    sm_sg_votes[sg * 256 + win] += 1.0f;
                } else {
                    sm_sg_votes[sg * 256 + win] += vals[wj];
                }
                vals[wj] = -1.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float v_tot = 0.0f;
    float p_tot = 0.0f;
    #pragma unroll
    for (uint s = 0; s < 8; ++s) {
        v_tot += sm_sg_votes[s * 256 + tid];
        p_tot += sm_sg_psum[s * 256 + tid];
    }
    float v_cur = v_tot + (1e-6f / float(M_TOK)) * p_tot;

    for (uint b = 0; b < B_EFF; ++b) {
        float m_sg = simd_max(v_cur);
        if (lane == 0) sm_red[sg] = m_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float best_v = max(max(max(sm_red[0], sm_red[1]), max(sm_red[2], sm_red[3])),
                           max(max(sm_red[4], sm_red[5]), max(sm_red[6], sm_red[7])));
        uint cand = (v_cur == best_v) ? tid : 999u;
        uint c_sg = simd_min(cand);
        if (lane == 0) sm_red[sg] = as_type<float>(c_sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint win = min(min(min(as_type<uint>(sm_red[0]), as_type<uint>(sm_red[1])),
                           min(as_type<uint>(sm_red[2]), as_type<uint>(sm_red[3]))),
                       min(min(as_type<uint>(sm_red[4]), as_type<uint>(sm_red[5])),
                           min(as_type<uint>(sm_red[6]), as_type<uint>(sm_red[7]))));
        if (tid == win) {
            sm_shortlist[b] = win;
            shortlist[b] = win;
            v_cur = -1e30f;
        }
    }
    if (tid < B_EFF) sm_counts[tid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < M_TOK) {
        uint m = tid;
        float rmax = sm_max[m];
        float rinv = sm_inv_sum[m];
        float sp[B_EFF];
        for (uint b = 0; b < B_EFF; ++b) {
            uint ge = sm_shortlist[b];
            sp[b] = exp(float(gate_logits[size_t(m) * 256 + ge]) - rmax) * rinv;
        }
        float wsum = 0.0f;
        for (uint k = 0; k < K_TOP; ++k) {
            float best = -1.0f;
            uint best_b = 0;
            for (uint b = 0; b < B_EFF; ++b) {
                if (sp[b] > best) { best = sp[b]; best_b = b; }
            }
            sm_loc_idx[m * K_TOP + k] = best_b;
            sm_loc_w[m * K_TOP + k] = best;
            wsum += best;
            sp[best_b] = -1.0f;
        }
        float inv_w = (NORM_TOPK == 1) ? (1.0f / (wsum + 1e-20f)) : 1.0f;
        for (uint k = 0; k < K_TOP; ++k) {
            sm_loc_w[m * K_TOP + k] *= inv_w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        for (uint i = 0; i < M_TOK * K_TOP; ++i) {
            sm_counts[sm_loc_idx[i]] += 1u;
        }
        uint acc = 0u;
        for (uint b = 0; b < B_EFF; ++b) {
            sm_cursors[b] = acc;
            expert_offsets[b] = acc;
            acc += sm_counts[b];
        }
        expert_offsets[B_EFF] = acc;
        for (uint i = 0; i < M_TOK * K_TOP; ++i) {
            uint e = sm_loc_idx[i];
            uint dst = sm_cursors[e]++;
            sorted_tok[dst] = i / K_TOP;
            sorted_slot[dst] = i % K_TOP;
            sorted_w[dst] = sm_loc_w[i];
        }
    }
"""

_KERNELS: dict[str, Any] = {}


def _get_nax_kernels() -> dict[str, Any]:
    if mx is None:
        raise RuntimeError("MLX is required for Metal 4 NAX kernels")
    if not _KERNELS:
        _KERNELS["bucket"] = mx.fast.metal_kernel(
            name="apex_moespec_nax_bucket",
            input_names=["local_idx", "router_w"],
            output_names=["expert_offsets", "sorted_tok", "sorted_slot", "sorted_w"],
            source=_BUCKET_SRC,
            ensure_row_contiguous=True,
        )
        _KERNELS["gather_x"] = mx.fast.metal_kernel(
            name="apex_moespec_nax_gather_x_gsum",
            input_names=["x", "sorted_tok"],
            output_names=["x_sorted", "x_gsum"],
            source=_GATHER_X_GSUM_SRC,
            ensure_row_contiguous=True,
        )
        _KERNELS["gate_up"] = mx.fast.metal_kernel(
            name="apex_moespec_nax_u4_gate_up_silu_gsum",
            input_names=[
                "x_sorted", "x_gsum",
                "g_w", "g_s", "g_b",
                "u_w", "u_s", "u_b",
                "shortlist", "expert_offsets",
            ],
            output_names=["h_out", "h_gsum"],
            header=_NAX_HEADER,
            source=_NAX_GU_SILU_GSUM_SRC,
            ensure_row_contiguous=True,
        )
        _KERNELS["down"] = mx.fast.metal_kernel(
            name="apex_moespec_nax_u4_down_weighted",
            input_names=[
                "h_in", "h_gsum",
                "d_w", "d_s", "d_b",
                "shortlist", "expert_offsets",
                "sorted_tok", "sorted_slot", "sorted_w",
            ],
            output_names=["out_slots"],
            header=_NAX_HEADER,
            source=_NAX_DOWN_WEIGHTED_SRC,
            ensure_row_contiguous=True,
        )
        _KERNELS["reduce_k"] = mx.fast.metal_kernel(
            name="apex_moespec_nax_reduce_k",
            input_names=["out_slots"],
            output_names=["y_out"],
            source=_REDUCE_K_SRC,
            ensure_row_contiguous=True,
        )
        _KERNELS["reduce_k_add_shared"] = mx.fast.metal_kernel(
            name="apex_moespec_nax_reduce_k_add_shared",
            input_names=["out_slots", "shared_y"],
            output_names=["y_out"],
            source=_REDUCE_K_ADD_SHARED_SRC,
            ensure_row_contiguous=True,
        )
        _KERNELS["reduce_k_add_shared_resid"] = mx.fast.metal_kernel(
            name="apex_moespec_nax_reduce_k_add_shared_resid",
            input_names=["out_slots", "shared_y", "resid"],
            output_names=["y_out"],
            source=_REDUCE_K_ADD_SHARED_RESID_SRC,
            ensure_row_contiguous=True,
        )
        _KERNELS["rbb_256"] = mx.fast.metal_kernel(
            name="apex_moespec_rbb_sgpar_256",
            input_names=["gate_logits"],
            output_names=["shortlist", "expert_offsets", "sorted_tok", "sorted_slot", "sorted_w"],
            source=_RBB_SGPAR_256_SRC,
            ensure_row_contiguous=True,
        )
        _KERNELS["gate_up_u2"] = mx.fast.metal_kernel(
            name="apex_moespec_nax_u2_gate_up_silu_gsum",
            input_names=[
                "x_sorted", "x_gsum",
                "g_w", "g_s", "g_b",
                "u_w", "u_s", "u_b",
                "shortlist", "expert_offsets",
            ],
            output_names=["h_out", "h_gsum"],
            header=_NAX_HEADER,
            source=_NAX_U2_GU_SILU_GSUM_SRC,
            ensure_row_contiguous=True,
        )
        _KERNELS["down_u2"] = mx.fast.metal_kernel(
            name="apex_moespec_nax_u2_down_weighted",
            input_names=[
                "h_in", "h_gsum",
                "d_w", "d_s", "d_b",
                "shortlist", "expert_offsets",
                "sorted_tok", "sorted_slot", "sorted_w",
            ],
            output_names=["out_slots"],
            header=_NAX_HEADER,
            source=_NAX_U2_DOWN_WEIGHTED_SRC,
            ensure_row_contiguous=True,
        )
    return _KERNELS


def is_m5_nax_u4_supported() -> bool:
    """Return True if the active device supports Metal 4 NAX `uint4b_format` kernels.

    Always returns False when `mx.default_device() != mx.gpu` (safe under CPU tests).
    """
    global _NAX_PROBED
    if mx is None:
        return False
    if mx.default_device() != mx.gpu:
        return False
    if _NAX_PROBED is not None:
        return _NAX_PROBED
    try:
        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        arch = str(info.get("architecture", "")).lower()
        name = str(info.get("device_name", "")).lower()
        # Apple M5 family uses applegpu_g17*; allow runtime probe on g17+ / M5+
        if not ("g17" in arch or "g18" in arch or "m5" in name or "m6" in name):
            _NAX_PROBED = False
            return False
        probe = mx.fast.metal_kernel(
            name="apex_moespec_nax_u4_probe",
            input_names=["A", "W"],
            output_names=["C"],
            header=_NAX_HEADER,
            source="""
                auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device bfloat*>(A), dextents<int32_t, 2>(64, 16));
                auto tB = tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline>(
                    reinterpret_cast<device unsigned char*>(const_cast<device uint32_t*>(W)),
                    dextents<int32_t, 2>(64, 32));
                auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
                    C, dextents<int32_t, 2>(32, 16));
                constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false,
                    matmul2d_descriptor::mode::multiply);
                matmul2d<desc, execution_simdgroup> op;
                op.run(tA, tB, tC);
            """,
            ensure_row_contiguous=True,
        )
        a = mx.zeros((16, 64), dtype=mx.bfloat16)
        w = mx.zeros((32, 8), dtype=mx.uint32)
        c = probe(
            inputs=[a, w],
            grid=(32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(16, 32)],
            output_dtypes=[mx.float32],
        )[0]
        mx.eval(c)
        _NAX_PROBED = True
    except Exception:
        _NAX_PROBED = False
    return _NAX_PROBED


def can_use_nax_u4(
    *,
    dtype: Any,
    in_dims: int,
    hidden_dims: int,
    num_active_experts: int,
    bits: int = 4,
    group_size: int = 64,
    mode: str = "affine",
    has_biases: bool = True,
    has_linear_bias: bool = False,
) -> bool:
    """Check whether inputs/weights satisfy Metal 4 NAX `uint4b_format` kernel preconditions."""
    if mx is None or not is_m5_nax_u4_supported():
        return False
    if dtype not in (mx.bfloat16, mx.float16):
        return False
    if bits != 4 or group_size != 64 or mode != "affine" or not has_biases or has_linear_bias:
        return False
    if num_active_experts <= 0 or num_active_experts > _MAX_NAX_BUDGET:
        return False
    if in_dims < 64 or (in_dims % 64) != 0:
        return False
    if hidden_dims < 64 or (hidden_dims % 64) != 0:
        return False
    return True


def is_m5_nax_u2_supported() -> bool:
    """Return True if the active device supports Metal 4 NAX `uint2b_format` kernels.

    Always returns False when `mx.default_device() != mx.gpu` (safe under CPU tests).
    """
    global _NAX_U2_PROBED
    if mx is None:
        return False
    if mx.default_device() != mx.gpu:
        return False
    if _NAX_U2_PROBED is not None:
        return _NAX_U2_PROBED
    if not is_m5_nax_u4_supported():
        _NAX_U2_PROBED = False
        return False
    try:
        probe = mx.fast.metal_kernel(
            name="apex_moespec_nax_u2_probe",
            input_names=["A", "W"],
            output_names=["C"],
            header=_NAX_HEADER,
            source="""
                auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device bfloat*>(A), dextents<int32_t, 2>(64, 16));
                auto tB = tensor<device uint2b_format, dextents<int32_t, 2>, tensor_inline>(
                    reinterpret_cast<device unsigned char*>(const_cast<device uint32_t*>(W)),
                    dextents<int32_t, 2>(64, 32));
                auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
                    C, dextents<int32_t, 2>(32, 16));
                constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false,
                    matmul2d_descriptor::mode::multiply);
                matmul2d<desc, execution_simdgroup> op;
                op.run(tA, tB, tC);
            """,
            ensure_row_contiguous=True,
        )
        a = mx.zeros((16, 64), dtype=mx.bfloat16)
        w = mx.zeros((32, 4), dtype=mx.uint32)
        c = probe(
            inputs=[a, w],
            grid=(32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(16, 32)],
            output_dtypes=[mx.float32],
        )[0]
        mx.eval(c)
        _NAX_U2_PROBED = True
    except Exception:
        _NAX_U2_PROBED = False
    return _NAX_U2_PROBED


def can_use_nax_u2(
    *,
    dtype: Any,
    in_dims: int,
    hidden_dims: int,
    num_active_experts: int,
    bits: int = 2,
    group_size: int = 64,
    mode: str = "affine",
    has_biases: bool = True,
    has_linear_bias: bool = False,
) -> bool:
    """Check whether inputs/weights satisfy Metal 4 NAX `uint2b_format` kernel preconditions."""
    if mx is None or not is_m5_nax_u2_supported():
        return False
    if dtype not in (mx.bfloat16, mx.float16):
        return False
    if bits != 2 or group_size != 64 or mode != "affine" or not has_biases or has_linear_bias:
        return False
    if num_active_experts <= 0 or num_active_experts > _MAX_NAX_BUDGET:
        return False
    if in_dims < 64 or (in_dims % 64) != 0:
        return False
    if hidden_dims < 64 or (hidden_dims % 64) != 0:
        return False
    return True


def quantize_routed_experts_to_u2(
    model: Any,
    *,
    group_size: int = 64,
    mode: str = "affine",
) -> dict[str, Any]:
    """In-memory layer-by-layer re-quantization of routed `switch_mlp` experts to 2-bit affine.

    NEVER modifies files on disk. Keeps Attention, GatedDeltaNet, SharedExpert, routers,
    and `lm_head` untouched at their original precision while shrinking routed expert weights
    layer-by-layer to stay well within GPU RAM budgets.
    """
    if mx is None:
        raise RuntimeError("MLX is required for quantize_routed_experts_to_u2")
    layers = getattr(getattr(getattr(model, "language_model", model), "model", model), "layers", [])
    before_gb = mx.get_active_memory() / 1e9 if hasattr(mx, "get_active_memory") else 0.0
    quantized_layers = 0
    for idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        sm = getattr(mlp, "switch_mlp", None)
        if sm is None:
            continue
        changed = False
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            proj = getattr(sm, proj_name, None)
            if proj is None or "weight" not in proj:
                continue
            if "scales" in proj:
                if int(getattr(proj, "bits", 4)) == 2 and int(getattr(proj, "group_size", 64)) == group_size:
                    continue
                w_dq = mx.dequantize(
                    proj["weight"],
                    proj["scales"],
                    proj.get("biases"),
                    group_size=int(getattr(proj, "group_size", 64)),
                    bits=int(getattr(proj, "bits", 4)),
                    mode=str(getattr(proj, "mode", "affine")),
                )
            else:
                w_dq = proj["weight"]
            wq, sc, bi = mx.quantize(w_dq, group_size=group_size, bits=2, mode=mode)
            proj["weight"] = wq
            proj["scales"] = sc
            proj["biases"] = bi
            proj.bits = 2
            proj.group_size = group_size
            proj.mode = mode
            mx.eval(wq, sc, bi)
            changed = True
        if changed:
            quantized_layers += 1
        if (idx + 1) % 8 == 0:
            mx.clear_cache()
    mx.clear_cache()
    after_gb = mx.get_active_memory() / 1e9 if hasattr(mx, "get_active_memory") else 0.0
    peak_gb = mx.get_peak_memory() / 1e9 if hasattr(mx, "get_peak_memory") else 0.0
    return {
        "layers_quantized": quantized_layers,
        "group_size": group_size,
        "bits": 2,
        "mode": mode,
        "before_active_gb": round(before_gb, 3),
        "after_active_gb": round(after_gb, 3),
        "peak_gpu_gb": round(peak_gb, 3),
    }


# ---------------------------------------------------------------------------
# Compact Local-Index MoE-Spec Budgeting (matches inkling_lab/moespec.py)
# ---------------------------------------------------------------------------

def apply_moespec_budget_compact(
    scores: Any,
    selection_scores: Any,
    *,
    top_k: int,
    budget: int,
    route_scale: float = 1.0,
    norm_topk_prob: bool = True,
    ranking: str = "prob_sum",
    policy: str = "substitution",
    min_tokens: int = 8,
) -> tuple[Any, Any, Any, Any, bool]:
    """Zero-CPU-sync MoE-Spec budgeting returning BOTH global and compact `[0..B-1]` indices.

    Returns `(global_idx, local_idx, weights, shortlist, budgeted)`:
      - When active (`budgeted=True`): `shortlist` has shape `[B_eff]` (uint32),
        `local_idx` has shape `[B_batch, L, k]` in `[0..B_eff-1]`, and
        `shortlist[local_idx] == global_idx` identically!
      - When inactive (`budgeted=False`): `shortlist` is `None`, `local_idx` equals
        `global_idx`, and outputs are bit-exact unbudgeted top-k routing.
    """
    if mx is None:
        raise RuntimeError("MLX is required for apply_moespec_budget_compact")

    scores_f32 = scores.astype(mx.float32)
    sel_f32 = selection_scores.astype(mx.float32)
    B_batch, L, E = scores_f32.shape
    k = min(int(top_k), int(E))
    M = int(B_batch) * int(L)

    if budget <= 0 or budget >= E or M < min_tokens:
        idx = mx.stop_gradient(mx.argpartition(-sel_f32, kth=k - 1, axis=-1)[..., :k])
        w = mx.take_along_axis(scores_f32, idx, axis=-1)
        if norm_topk_prob:
            w = w / (w.sum(axis=-1, keepdims=True) + _ROUTER_EPS)
        return idx, idx, w * route_scale, None, False

    B_eff = max(k, min(int(budget), int(E)))

    # 1. Rank experts across the block [B_batch, L] purely on GPU (exact parity with moespec.py)
    nat_idx = mx.stop_gradient(mx.argpartition(-sel_f32, kth=k - 1, axis=-1)[..., :k])
    nat_w = mx.take_along_axis(scores_f32, nat_idx, axis=-1)
    vote_vals = mx.ones_like(nat_w).reshape(-1) if ranking == "freq_count" else nat_w.reshape(-1)

    expert_votes = mx.zeros((E,), dtype=mx.float32)
    expert_votes = expert_votes.at[nat_idx.reshape(-1)].add(vote_vals)
    expert_votes = expert_votes + 1e-6 * scores_f32.mean(axis=(0, 1))

    shortlist = mx.stop_gradient(mx.argpartition(-expert_votes, kth=B_eff - 1)[:B_eff]).astype(mx.uint32)

    if policy == "truncation":
        allowed_mask = mx.zeros((E,), dtype=mx.float32)
        allowed_mask = allowed_mask.at[shortlist].add(mx.ones((B_eff,), dtype=mx.float32))
        allowed_bool = allowed_mask > 0.5

        global_to_local = mx.zeros((E,), dtype=mx.uint32)
        global_to_local = global_to_local.at[shortlist].add(mx.arange(B_eff, dtype=mx.uint32))

        in_budget = allowed_bool[nat_idx]
        kept_w = mx.where(in_budget, nat_w, mx.zeros_like(nat_w))
        kept_sum = kept_w.sum(axis=-1, keepdims=True)
        any_kept = kept_sum > 1e-12

        sel_short = mx.take(sel_f32, shortlist, axis=-1)  # [B_batch, L, B_eff]
        sc_short = mx.take(scores_f32, shortlist, axis=-1)
        fb_local = mx.stop_gradient(mx.argmax(sel_short, axis=-1, keepdims=True)).astype(mx.uint32)
        fb_w = mx.maximum(mx.take_along_axis(sc_short, fb_local, axis=-1), mx.array(1e-6, dtype=mx.float32))

        nat_local = global_to_local[nat_idx]
        zero_local = mx.zeros_like(nat_local)
        out_local = mx.where(in_budget, nat_local, zero_local)
        slot0_mask = mx.arange(k)[None, None, :] == 0
        out_local = mx.where(any_kept, out_local, mx.where(slot0_mask, fb_local, zero_local))
        out_w = mx.where(any_kept, kept_w, mx.where(slot0_mask, fb_w, mx.zeros_like(kept_w)))
        if norm_topk_prob:
            out_w = out_w / (out_w.sum(axis=-1, keepdims=True) + _ROUTER_EPS)
        out_global = shortlist[out_local]
        return out_global, out_local, out_w * route_scale, shortlist, True

    # Default & empirically best policy: "substitution" directly over shortlist [B_batch, L, B_eff]!
    sel_short = mx.take(sel_f32, shortlist, axis=-1)
    sc_short = mx.take(scores_f32, shortlist, axis=-1)
    local_idx = mx.stop_gradient(mx.argpartition(-sel_short, kth=k - 1, axis=-1)[..., :k]).astype(mx.uint32)
    sub_w = mx.take_along_axis(sc_short, local_idx, axis=-1)
    if norm_topk_prob:
        sub_w = sub_w / (sub_w.sum(axis=-1, keepdims=True) + _ROUTER_EPS)
    global_idx = shortlist[local_idx]
    return global_idx, local_idx, sub_w * route_scale, shortlist, True


# ---------------------------------------------------------------------------
# Execution Backends: Metal 4 NAX u4 | Compact-Remap NAX | Stock MLX
# ---------------------------------------------------------------------------

def _gather_sort(x: Any, indices: Any) -> tuple[Any, Any, Any]:
    *_, k_top = indices.shape
    flat = indices.reshape(-1)
    order = mx.argsort(flat)
    inv_order = mx.argsort(order)
    return x.flatten(0, -3)[order // k_top], flat[order], inv_order


def _scatter_unsort(x: Any, inv_order: Any, shape: tuple[int, ...]) -> Any:
    return mx.unflatten(x[inv_order], 0, shape)


def moespec_nax_u4_switch_glu(
    x: Any,
    g_w: Any, g_s: Any, g_b: Any,
    u_w: Any, u_s: Any, u_b: Any,
    d_w: Any, d_s: Any, d_b: Any,
    shortlist: Any,
    local_idx: Any,
    router_weights: Any,
) -> Any:
    """Execute quantized 4-bit G64 affine SwitchGLU via M5 Max Metal 4 hardware NAX.

    Shapes:
      x: [..., D] (bfloat16 or float16)
      g_w/u_w: [E, I, D//8] (uint32), g_s/g_b/u_s/u_b: [E, I, D//64] (same dtype as x)
      d_w: [E, D, I//8] (uint32), d_s/d_b: [E, D, I//64] (same dtype as x)
      shortlist: [B_eff] (uint32)
      local_idx: [..., k] (uint32, values in 0..B_eff-1)
      router_weights: [..., k] (float32 or x.dtype)
    Returns:
      y: [..., D] (same dtype & leading shape as x)
    """
    orig_shape = x.shape
    D = int(orig_shape[-1])
    I = int(g_w.shape[1])
    k = int(local_idx.shape[-1])
    M = int(x.size // D)
    B = int(shortlist.shape[0])
    MK = M * k
    BM = 16
    dtype = x.dtype

    x_2d = x.reshape(M, D)
    li_flat = local_idx.reshape(MK).astype(mx.uint32)
    rw_flat = router_weights.reshape(MK).astype(mx.float32)
    sl_u32 = shortlist.astype(mx.uint32)

    ker = _get_nax_kernels()
    offsets, s_tok, s_slot, s_w = ker["bucket"](
        inputs=[li_flat, rw_flat],
        template=[("B_MAX", B), ("MK", MK), ("K_TOP", k)],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(B + 1,), (MK,), (MK,), (MK,)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.float32],
    )
    x_sorted, x_gsum = ker["gather_x"](
        inputs=[x_2d, s_tok],
        template=[("T", dtype), ("K_IN", D), ("K_GROUPS", D // 64)],
        grid=(((D // 64 + 3) // 4) * 128, MK, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(MK + BM, D), (MK + BM, D // 64)],
        output_dtypes=[dtype, mx.float32],
    )
    h, h_gsum = ker["gate_up"](
        inputs=[x_sorted, x_gsum, g_w, g_s, g_b, u_w, u_s, u_b, sl_u32, offsets],
        template=[("T", dtype), ("K_IN", D), ("N_OUT", I)],
        grid=((I // 64) * 128, B, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(MK + BM, I), (MK + BM, I // 64)],
        output_dtypes=[dtype, mx.float32],
    )
    out_slots = ker["down"](
        inputs=[h, h_gsum, d_w, d_s, d_b, sl_u32, offsets, s_tok, s_slot, s_w],
        template=[("T", dtype), ("K_IN", I), ("N_OUT", D), ("K_TOP", k)],
        grid=((D // 32) * 32, B, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(M, k, D)],
        output_dtypes=[dtype],
    )[0]
    y_2d = ker["reduce_k"](
        inputs=[out_slots],
        template=[("T", dtype), ("D_OUT", D), ("K_TOP", k)],
        grid=(D, M, 1),
        threadgroup=(min(256, D), 1, 1),
        output_shapes=[(M, D)],
        output_dtypes=[dtype],
    )[0]
    return y_2d.reshape(orig_shape)


def moespec_nax_u2_switch_glu(
    x: Any,
    g_w: Any, g_s: Any, g_b: Any,
    u_w: Any, u_s: Any, u_b: Any,
    d_w: Any, d_s: Any, d_b: Any,
    shortlist: Any,
    local_idx: Any,
    router_weights: Any,
) -> Any:
    """Execute quantized 2-bit G64 affine SwitchGLU via M5 Max Metal 4 hardware `uint2b_format` NAX."""
    orig_shape = x.shape
    D = int(orig_shape[-1])
    I = int(g_w.shape[1])
    k = int(local_idx.shape[-1])
    M = int(x.size // D)
    B = int(shortlist.shape[0])
    MK = M * k
    BM = 16
    dtype = x.dtype

    x_2d = x.reshape(M, D)
    li_flat = local_idx.reshape(MK).astype(mx.uint32)
    rw_flat = router_weights.reshape(MK).astype(mx.float32)
    sl_u32 = shortlist.astype(mx.uint32)

    ker = _get_nax_kernels()
    offsets, s_tok, s_slot, s_w = ker["bucket"](
        inputs=[li_flat, rw_flat],
        template=[("B_MAX", B), ("MK", MK), ("K_TOP", k)],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(B + 1,), (MK,), (MK,), (MK,)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.float32],
    )
    return _moespec_nax_run_prebucketed(
        x_2d, orig_shape, D, I, k, M, B, dtype,
        g_w, g_s, g_b, u_w, u_s, u_b, d_w, d_s, d_b,
        sl_u32, offsets, s_tok, s_slot, s_w,
        bits=2,
    )


def moespec_router_budget_bucket_metal(
    gate_logits: Any,
    *,
    top_k: int,
    budget: int,
    ranking: str = "prob_sum",
    norm_topk_prob: bool = True,
) -> tuple[Any, Any, Any, Any, Any]:
    """Fused 1-kernel Metal softmax + MoE-Spec substitution budgeting + CSR bucketing for E=256.

    Replaces ~20 MLX routing/argpartition/gather ops + separate `bucket` launch with a single
    8-simdgroup Metal kernel (`shortlist`, `expert_offsets`, `sorted_tok`, `sorted_slot`, `sorted_w`).
    """
    E = int(gate_logits.shape[-1])
    M = int(gate_logits.size // E)
    if E != 256 or M <= 0 or M > 64 or budget < top_k or budget > 64:
        raise ValueError(f"Unsupported fused RBB shape: M={M}, E={E}, budget={budget}, top_k={top_k}")
    MK = M * top_k
    gl_2d = gate_logits.reshape(M, 256)
    ker = _get_nax_kernels()
    return ker["rbb_256"](
        inputs=[gl_2d],
        template=[
            ("T", gl_2d.dtype),
            ("M_TOK", M),
            ("B_EFF", budget),
            ("K_TOP", top_k),
            ("RANK_FREQ", 1 if ranking == "freq_count" else 0),
            ("NORM_TOPK", 1 if norm_topk_prob else 0),
        ],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(budget,), (budget + 1,), (MK,), (MK,), (MK,)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.uint32, mx.float32],
    )


def _moespec_nax_run_prebucketed(
    x_2d: Any,
    orig_shape: tuple[int, ...],
    D: int,
    I: int,
    k: int,
    M: int,
    B: int,
    dtype: Any,
    g_w: Any, g_s: Any, g_b: Any,
    u_w: Any, u_s: Any, u_b: Any,
    d_w: Any, d_s: Any, d_b: Any,
    sl_u32: Any,
    offsets: Any,
    s_tok: Any,
    s_slot: Any,
    s_w: Any,
    *,
    bits: int = 4,
    shared_y: Any | None = None,
    residual: Any | None = None,
) -> Any:
    MK = M * k
    BM = 16
    ker = _get_nax_kernels()
    x_sorted, x_gsum = ker["gather_x"](
        inputs=[x_2d, s_tok],
        template=[("T", dtype), ("K_IN", D), ("K_GROUPS", D // 64)],
        grid=(((D // 64 + 3) // 4) * 128, MK, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(MK + BM, D), (MK + BM, D // 64)],
        output_dtypes=[dtype, mx.float32],
    )
    gu_key = "gate_up_u2" if bits == 2 else "gate_up"
    h, h_gsum = ker[gu_key](
        inputs=[x_sorted, x_gsum, g_w, g_s, g_b, u_w, u_s, u_b, sl_u32, offsets],
        template=[("T", dtype), ("K_IN", D), ("N_OUT", I)],
        grid=((I // 64) * 128, B, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(MK + BM, I), (MK + BM, I // 64)],
        output_dtypes=[dtype, mx.float32],
    )
    if bits == 2:
        sg_n = 2 if (D % 64 == 0) else 1
        out_slots = ker["down_u2"](
            inputs=[h, h_gsum, d_w, d_s, d_b, sl_u32, offsets, s_tok, s_slot, s_w],
            template=[("T", dtype), ("K_IN", I), ("N_OUT", D), ("K_TOP", k), ("SG_N", sg_n)],
            grid=((D // (32 * sg_n)) * 32 * sg_n, B, 1),
            threadgroup=(32 * sg_n, 1, 1),
            output_shapes=[(M, k, D)],
            output_dtypes=[dtype],
        )[0]
    else:
        out_slots = ker["down"](
            inputs=[h, h_gsum, d_w, d_s, d_b, sl_u32, offsets, s_tok, s_slot, s_w],
            template=[("T", dtype), ("K_IN", I), ("N_OUT", D), ("K_TOP", k)],
            grid=((D // 32) * 32, B, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(M, k, D)],
            output_dtypes=[dtype],
        )[0]
    if shared_y is not None and residual is not None:
        y_2d = ker["reduce_k_add_shared_resid"](
            inputs=[out_slots, shared_y.reshape(M, D), residual.reshape(M, D)],
            template=[("T", dtype), ("D_OUT", D), ("K_TOP", k)],
            grid=(D, M, 1),
            threadgroup=(min(256, D), 1, 1),
            output_shapes=[(M, D)],
            output_dtypes=[dtype],
        )[0]
    elif shared_y is not None:
        y_2d = ker["reduce_k_add_shared"](
            inputs=[out_slots, shared_y.reshape(M, D)],
            template=[("T", dtype), ("D_OUT", D), ("K_TOP", k)],
            grid=(D, M, 1),
            threadgroup=(min(256, D), 1, 1),
            output_shapes=[(M, D)],
            output_dtypes=[dtype],
        )[0]
    else:
        y_2d = ker["reduce_k"](
            inputs=[out_slots],
            template=[("T", dtype), ("D_OUT", D), ("K_TOP", k)],
            grid=(D, M, 1),
            threadgroup=(min(256, D), 1, 1),
            output_shapes=[(M, D)],
            output_dtypes=[dtype],
        )[0]
    return y_2d.reshape(orig_shape)


def moespec_nax_fused_route_and_glu(
    x: Any,
    gate_logits: Any,
    switch_mlp: Any,
    *,
    top_k: int,
    budget: int,
    ranking: str = "prob_sum",
    norm_topk_prob: bool = True,
    backend: str = "auto",
    shared_y: Any | None = None,
    residual: Any | None = None,
) -> tuple[Any, str] | None:
    """Single-entry fast path: fused 1-kernel router+budget+bucket + Metal 4 NAX u4/u2 + fused epilogue.

    Returns `(y, backend_used)` if preconditions are met, or `None` so the caller can fall back cleanly.
    """
    if mx is None or mx.default_device() != mx.gpu:
        return None
    E = int(gate_logits.shape[-1])
    D = int(x.shape[-1])
    M = int(x.size // D)
    if E != 256 or M <= 0 or M > 64 or budget < top_k or budget > 64:
        return None
    gp = getattr(switch_mlp, "gate_proj", None)
    up = getattr(switch_mlp, "up_proj", None)
    dp = getattr(switch_mlp, "down_proj", None)
    if gp is None or up is None or dp is None or "scales" not in gp or "scales" not in up or "scales" not in dp:
        return None
    g_w, g_s, g_b = gp["weight"], gp["scales"], gp.get("biases")
    u_w, u_s, u_b = up["weight"], up["scales"], up.get("biases")
    d_w, d_s, d_b = dp["weight"], dp["scales"], dp.get("biases")
    if g_s.dtype != x.dtype or u_s.dtype != x.dtype or d_s.dtype != x.dtype:
        return None
    bits = int(getattr(gp, "bits", 4))
    group_size = int(getattr(gp, "group_size", 64))
    mode = str(getattr(gp, "mode", "affine"))
    has_lin_bias = ("bias" in gp) or ("bias" in up) or ("bias" in dp)
    I = int(g_w.shape[1])
    req = backend if backend != "auto" else get_default_moespec_nax_backend()

    use_bits: int | None = None
    if req in ("auto", "metal4_nax_u4") and can_use_nax_u4(
        dtype=x.dtype, in_dims=D, hidden_dims=I, num_active_experts=budget,
        bits=bits, group_size=group_size, mode=mode,
        has_biases=(g_b is not None and u_b is not None and d_b is not None),
        has_linear_bias=has_lin_bias,
    ):
        use_bits = 4
    elif req in ("auto", "metal4_nax_u2") and can_use_nax_u2(
        dtype=x.dtype, in_dims=D, hidden_dims=I, num_active_experts=budget,
        bits=bits, group_size=group_size, mode=mode,
        has_biases=(g_b is not None and u_b is not None and d_b is not None),
        has_linear_bias=has_lin_bias,
    ):
        use_bits = 2
    if use_bits is None:
        return None

    sl, offsets, s_tok, s_slot, s_w = moespec_router_budget_bucket_metal(
        gate_logits,
        top_k=top_k,
        budget=budget,
        ranking=ranking,
        norm_topk_prob=norm_topk_prob,
    )
    y = _moespec_nax_run_prebucketed(
        x.reshape(M, D), x.shape, D, I, top_k, M, budget, x.dtype,
        g_w, g_s, g_b, u_w, u_s, u_b, d_w, d_s, d_b,
        sl, offsets, s_tok, s_slot, s_w,
        bits=use_bits,
        shared_y=shared_y,
        residual=residual,
    )
    return y, ("metal4_nax_u2" if use_bits == 2 else "metal4_nax_u4")


def moespec_compact_remap_switch_glu(
    x: Any,
    g_w: Any, g_s: Any, g_b: Any,
    u_w: Any, u_s: Any, u_b: Any,
    d_w: Any, d_s: Any, d_b: Any,
    shortlist: Any,
    local_idx: Any,
    router_weights: Any,
    *,
    group_size: int = 64,
    bits: int = 4,
    mode: str = "affine",
) -> Any:
    """Compact active-expert remapping (`E_eff = B`) using native MLX `gather_qmm`."""
    sl = shortlist.astype(mx.uint32)
    cg_w, cg_s = g_w[sl], g_s[sl]
    cg_b = g_b[sl] if g_b is not None else None
    cu_w, cu_s = u_w[sl], u_s[sl]
    cu_b = u_b[sl] if u_b is not None else None
    cd_w, cd_s = d_w[sl], d_s[sl]
    cd_b = d_b[sl] if d_b is not None else None

    x4 = mx.expand_dims(x, (-2, -3))
    do_sort = local_idx.size >= 64
    if do_sort:
        xs, idxs, inv = _gather_sort(x4, local_idx)
    else:
        xs, idxs, inv = x4, local_idx, None

    xg = mx.gather_qmm(
        xs, cg_w, cg_s, cg_b, rhs_indices=idxs, transpose=True,
        group_size=group_size, bits=bits, mode=mode, sorted_indices=do_sort,
    )
    xu = mx.gather_qmm(
        xs, cu_w, cu_s, cu_b, rhs_indices=idxs, transpose=True,
        group_size=group_size, bits=bits, mode=mode, sorted_indices=do_sort,
    )
    h = (xg * mx.sigmoid(xg)) * xu
    yd = mx.gather_qmm(
        h, cd_w, cd_s, cd_b, rhs_indices=idxs, transpose=True,
        group_size=group_size, bits=bits, mode=mode, sorted_indices=do_sort,
    )
    if do_sort:
        yd = _scatter_unsort(yd, inv, local_idx.shape)
    y = yd.squeeze(-2)
    return (y * router_weights.astype(y.dtype)[..., None]).sum(axis=-2)


def moespec_stock_switch_glu(
    x: Any,
    g_w: Any, g_s: Any, g_b: Any,
    u_w: Any, u_s: Any, u_b: Any,
    d_w: Any, d_s: Any, d_b: Any,
    global_idx: Any,
    router_weights: Any,
    *,
    group_size: int = 64,
    bits: int = 4,
    mode: str = "affine",
) -> Any:
    """Standard MLX `gather_qmm` SwitchGLU (bit-exact reference / CPU fallback)."""
    x4 = mx.expand_dims(x, (-2, -3))
    do_sort = global_idx.size >= 64
    if do_sort:
        xs, idxs, inv = _gather_sort(x4, global_idx)
    else:
        xs, idxs, inv = x4, global_idx, None

    xg = mx.gather_qmm(
        xs, g_w, g_s, g_b, rhs_indices=idxs, transpose=True,
        group_size=group_size, bits=bits, mode=mode, sorted_indices=do_sort,
    )
    xu = mx.gather_qmm(
        xs, u_w, u_s, u_b, rhs_indices=idxs, transpose=True,
        group_size=group_size, bits=bits, mode=mode, sorted_indices=do_sort,
    )
    h = (xg * mx.sigmoid(xg)) * xu
    yd = mx.gather_qmm(
        h, d_w, d_s, d_b, rhs_indices=idxs, transpose=True,
        group_size=group_size, bits=bits, mode=mode, sorted_indices=do_sort,
    )
    if do_sort:
        yd = _scatter_unsort(yd, inv, global_idx.shape)
    y = yd.squeeze(-2)
    return (y * router_weights.astype(y.dtype)[..., None]).sum(axis=-2)


def moespec_switch_glu(
    x: Any,
    switch_mlp: Any,
    global_idx: Any,
    router_weights: Any,
    *,
    shortlist: Any | None = None,
    local_idx: Any | None = None,
    backend: str = "auto",
) -> tuple[Any, str]:
    """Dispatch quantized SwitchGLU to the empirically fastest safe backend.

    Returns `(y, backend_used)` where `backend_used` is one of:
      `"metal4_nax_u4"`, `"compact_remap"`, `"stock_mlx"`, `"module_fallback"`.
    """
    gp = getattr(switch_mlp, "gate_proj", None)
    up = getattr(switch_mlp, "up_proj", None)
    dp = getattr(switch_mlp, "down_proj", None)

    is_quant = (
        gp is not None and up is not None and dp is not None
        and "scales" in gp and "scales" in up and "scales" in dp
    )
    if not is_quant:
        y = switch_mlp(x, global_idx)
        return (y * router_weights.astype(y.dtype)[..., None]).sum(axis=-2), "module_fallback"

    g_w, g_s, g_b = gp["weight"], gp["scales"], gp.get("biases")
    u_w, u_s, u_b = up["weight"], up["scales"], up.get("biases")
    d_w, d_s, d_b = dp["weight"], dp["scales"], dp.get("biases")
    bits = int(getattr(gp, "bits", 4))
    group_size = int(getattr(gp, "group_size", 64))
    mode = str(getattr(gp, "mode", "affine"))
    has_lin_bias = ("bias" in gp) or ("bias" in up) or ("bias" in dp)

    D = int(x.shape[-1])
    I = int(g_w.shape[1])
    M = int(x.size // D)
    k = int(global_idx.shape[-1])

    req = backend if backend != "auto" else get_default_moespec_nax_backend()

    if (
        shortlist is not None
        and local_idx is not None
        and req in ("auto", "metal4_nax_u4")
        and can_use_nax_u4(
            dtype=x.dtype,
            in_dims=D,
            hidden_dims=I,
            num_active_experts=int(shortlist.shape[0]),
            bits=bits,
            group_size=group_size,
            mode=mode,
            has_biases=(g_b is not None and u_b is not None and d_b is not None),
            has_linear_bias=has_lin_bias,
        )
    ):
        # Ensure scales/biases share x.dtype (bfloat16 or float16)
        if g_s.dtype == x.dtype and u_s.dtype == x.dtype and d_s.dtype == x.dtype:
            y = moespec_nax_u4_switch_glu(
                x, g_w, g_s, g_b, u_w, u_s, u_b, d_w, d_s, d_b,
                shortlist, local_idx, router_weights,
            )
            return y, "metal4_nax_u4"

    if (
        shortlist is not None
        and local_idx is not None
        and req in ("auto", "metal4_nax_u2")
        and can_use_nax_u2(
            dtype=x.dtype,
            in_dims=D,
            hidden_dims=I,
            num_active_experts=int(shortlist.shape[0]),
            bits=bits,
            group_size=group_size,
            mode=mode,
            has_biases=(g_b is not None and u_b is not None and d_b is not None),
            has_linear_bias=has_lin_bias,
        )
    ):
        if g_s.dtype == x.dtype and u_s.dtype == x.dtype and d_s.dtype == x.dtype:
            y = moespec_nax_u2_switch_glu(
                x, g_w, g_s, g_b, u_w, u_s, u_b, d_w, d_s, d_b,
                shortlist, local_idx, router_weights,
            )
            return y, "metal4_nax_u2"

    if (
        shortlist is not None
        and local_idx is not None
        and not has_lin_bias
        and req == "compact_remap"
    ):
        y = moespec_compact_remap_switch_glu(
            x, g_w, g_s, g_b, u_w, u_s, u_b, d_w, d_s, d_b,
            shortlist, local_idx, router_weights,
            group_size=group_size, bits=bits, mode=mode,
        )
        return y, "compact_remap"

    if not has_lin_bias and req == "stock_mlx":
        y = moespec_stock_switch_glu(
            x, g_w, g_s, g_b, u_w, u_s, u_b, d_w, d_s, d_b,
            global_idx, router_weights,
            group_size=group_size, bits=bits, mode=mode,
        )
        return y, "stock_mlx"

    # Default clean module path (handles optional bias / non-affine modes / CPU cleanly)
    y = switch_mlp(x, global_idx)
    return (y * router_weights.astype(y.dtype)[..., None]).sum(axis=-2), "stock_mlx"


# ---------------------------------------------------------------------------
# Reversible Model Patcher (Qwen3.5 / Qwen3.6 / Qwen4 SparseMoeBlock)
# ---------------------------------------------------------------------------

@contextmanager
def patch_qwen_moe_moespec_nax(
    model: Any,
    cfg: MoESpecNAXConfig,
    *,
    stats: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Reversibly attach MoE-Spec + Low-M Metal 4 NAX to Qwen3.5/3.6/4 SparseMoeBlock layers."""
    telemetry: dict[str, Any] = stats if stats is not None else {}
    telemetry.setdefault("layers_patched", 0)
    telemetry.setdefault("calls", 0)
    telemetry.setdefault("backends", {})

    if mx is None:
        yield telemetry
        return

    patched: list[tuple[Any, Any]] = []
    layers = getattr(getattr(getattr(model, "language_model", model), "model", model), "layers", [])
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is None or not hasattr(mlp, "gate") or not hasattr(mlp, "switch_mlp"):
            continue
        orig_cls = type(mlp)

        def _make_call():
            def _patched_call(self: Any, x: Any) -> Any:
                if getattr(self, "sharding_group", None) is not None:
                    from mlx.nn.layers.distributed import sum_gradients
                    x = sum_gradients(self.sharding_group)(x)

                gate_logits = self.gate(x)
                M_tok = int(x.size // x.shape[-1])
                has_shared = hasattr(self, "shared_expert") and hasattr(self, "shared_expert_gate")
                fused_res = None
                if (
                    cfg.policy == "substitution"
                    and cfg.budget > 0
                    and M_tok >= cfg.min_tokens
                    and M_tok <= 64
                    and int(gate_logits.shape[-1]) == 256
                ):
                    shared_y = (
                        mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
                        if has_shared
                        else None
                    )
                    fused_res = moespec_nax_fused_route_and_glu(
                        x,
                        gate_logits,
                        self.switch_mlp,
                        top_k=self.top_k,
                        budget=max(int(self.top_k), min(int(cfg.budget), 256)),
                        ranking=cfg.ranking,
                        norm_topk_prob=bool(getattr(self, "norm_topk_prob", True)),
                        backend=cfg.backend,
                        shared_y=shared_y,
                    )
                if fused_res is not None:
                    y, used = fused_res
                    telemetry["calls"] += 1
                    telemetry["backends"][used] = telemetry["backends"].get(used, 0) + 1
                else:
                    gates = mx.softmax(gate_logits, axis=-1, precise=True)
                    global_idx, local_idx, scores, shortlist, budgeted = apply_moespec_budget_compact(
                        gates,
                        gates,
                        top_k=self.top_k,
                        budget=cfg.budget,
                        route_scale=1.0,
                        norm_topk_prob=bool(getattr(self, "norm_topk_prob", True)),
                        ranking=cfg.ranking,
                        policy=cfg.policy,
                        min_tokens=cfg.min_tokens,
                    )
                    y, used = moespec_switch_glu(
                        x,
                        self.switch_mlp,
                        global_idx,
                        scores,
                        shortlist=shortlist if budgeted else None,
                        local_idx=local_idx if budgeted else None,
                        backend=cfg.backend,
                    )
                    telemetry["calls"] += 1
                    telemetry["backends"][used] = telemetry["backends"].get(used, 0) + 1
                    if has_shared:
                        shared_y = mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
                        y = y + shared_y

                if getattr(self, "sharding_group", None) is not None:
                    y = mx.distributed.all_sum(y, group=self.sharding_group)
                return y

            return _patched_call

        sub_cls = type(f"{orig_cls.__name__}MoESpecNAX", (orig_cls,), {"__call__": _make_call()})
        mlp.__class__ = sub_cls
        patched.append((mlp, orig_cls))

    telemetry["layers_patched"] = len(patched)
    try:
        yield telemetry
    finally:
        for mlp, orig_cls in patched:
            mlp.__class__ = orig_cls
