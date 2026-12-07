"""Custom Metal kernels for Inkling-2-Mini on Apple Silicon (M5 Max / MLX).

Includes:
1. depth_attention: fused Attention Residuals (AttnRes) & cross-pass MessageInput.
2. relative_attention: prefill flash attention (L > 8) with relative position bias + sink.
3. relative_decode_attention: FlashDecoding kernel (L <= 16) with on-the-fly relative bias,
   sink logit, sliding window, and zero mask allocation (handles rotated ring buffers too!).
4. relative_decode_attention_qkv: quantized global KV FlashDecoding (K8/K4 + V4/V8 per-group-32).
"""

from __future__ import annotations

import mlx.core as mx
from mlx_lm.kernels._common import row_threads, scalar

__all__ = [
    "depth_attention",
    "relative_attention",
    "relative_decode_attention",
    "relative_decode_attention_qkv",
]


_DEPTH_ATTENTION_SOURCE = """
    constexpr int N = K + 1;
    uint row = threadgroup_position_in_grid.x;
    uint rows = threadgroups_per_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    float acc[N * Q];
    for (int i = 0; i < N * Q; i++) {
        acc[i] = 0.0f;
    }
    for (int d = tid; d < D; d += TG) {
        float x[N];
        for (int i = 0; i < K; i++) {
            x[i] = blocks[(size_t(i) * rows + row) * D + d];
        }
        x[K] = partial[size_t(row) * D + d];
        for (int j = 0; j < Q; j++) {
            float qv = queries[j * D + d];
            for (int i = 0; i < N; i++) {
                acc[i * Q + j] += x[i] * qv;
            }
        }
    }

    threadgroup float buf[N * Q][TG / 32];
    for (int i = 0; i < N * Q; i++) {
        float v = simd_sum(acc[i]);
        if (lane == 0) {
            buf[i][sg] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w[N * Q];
    for (int i = 0; i < N * Q; i++) {
        float t = 0.0f;
        for (int s = 0; s < TG / 32; s++) {
            t += buf[i][s];
        }
        w[i] = t * scale;
    }
    for (int j = 0; j < Q; j++) {
        float m = -INFINITY;
        for (int i = 0; i < N; i++) {
            m = max(m, w[i * Q + j]);
        }
        float z = 0.0f;
        for (int i = 0; i < N; i++) {
            w[i * Q + j] = metal::exp(w[i * Q + j] - m);
            z += w[i * Q + j];
        }
        for (int i = 0; i < N; i++) {
            w[i * Q + j] /= z;
        }
    }

    for (int d = tid; d < D; d += TG) {
        float x[N];
        for (int i = 0; i < K; i++) {
            x[i] = blocks[(size_t(i) * rows + row) * D + d];
        }
        x[K] = partial[size_t(row) * D + d];
        for (int j = 0; j < Q; j++) {
            float o = 0.0f;
            for (int i = 0; i < N; i++) {
                o += w[i * Q + j] * x[i];
            }
            out[(size_t(row) * Q + j) * D + d] = o;
        }
    }
"""

_depth_attention_kernel = mx.fast.metal_kernel(
    name="inkling_depth_attention",
    input_names=["blocks", "partial", "queries", "scale"],
    output_names=["out"],
    source=_DEPTH_ATTENTION_SOURCE,
)


def depth_attention(
    blocks: mx.array, partial: mx.array, queries: mx.array, *, scale: float
) -> mx.array:
    D = partial.shape[-1]
    Q = queries.shape[0]
    TG = row_threads(D)
    return _depth_attention_kernel(
        inputs=[blocks, partial, queries, scalar(scale)],
        template=[("K", blocks.shape[0]), ("D", D), ("Q", Q), ("TG", TG)],
        grid=(partial.size // D * TG, 1, 1),
        threadgroup=(TG, 1, 1),
        output_shapes=[partial.shape[:-1] + (Q, D)],
        output_dtypes=[mx.float32],
    )[0]


# ---------------------------------------------------------------------------
# Prefill Relative Flash Attention (L > 8)
# ---------------------------------------------------------------------------
_BQ = 32
_TG = 128

_RELATIVE_ATTENTION_SOURCE = """
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int BK = 16;
    constexpr int LDK = BK + 8;
    constexpr int LDV = D + 8;
    const int L = sizes[0];
    const int S = sizes[1];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int batch = threadgroup_position_in_grid.z;
    const int head = threadgroup_position_in_grid.y;
    const int kv_head = head / (HQ / HKV);
    const int q0 = threadgroup_position_in_grid.x * BQ;
    const int start = key_start[batch];
    const float qscale = scale * LOG2E;

    const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
    const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const int row = q0 + int(sg) * 8 + fm;
    const bool row_ok = row < L;
    const int diag = S - L + row;

    threadgroup half Ks[D * LDK];
    threadgroup half Vs[BK * LDV];

    simdgroup_half8x8 q_frag[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        half2 qv = half2(0.0h);
        if (row_ok) {
            const device T* qp = q + batch * q_strides[0] + head * q_strides[1]
                + row * q_strides[2] + db * 8 + fn;
            qv = half2(float(qp[0]), float(qp[1]));
        }
        q_frag[db].thread_elements()[0] = qv.x;
        q_frag[db].thread_elements()[1] = qv.y;
    }
    simdgroup_float8x8 acc[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float row_max = row_ok ? float(sinks[(batch * L + row) * HQ + head]) * LOG2E : 0.0f;
    float row_sum = 1.0f;
    const int bias_row = batch * L + (row_ok ? row : 0);
    const device T* bias = rel + (size_t(bias_row) * HQ + head) * R;

    const int first_diag = S - L + q0;
    const int last_diag = S - L + min(q0 + BQ, L) - 1;
    int first_key = WINDOW > 0 ? max(0, first_diag - WINDOW + 1) : 0;
    first_key = max(first_key, start);
    const device T* k_head = k + batch * k_strides[0] + kv_head * k_strides[1];
    const device T* v_head = v + batch * v_strides[0] + kv_head * v_strides[1];

    for (int k0 = first_key / BK * BK; k0 <= last_diag; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = tid; c < BK * D / 8; c += TG) {
            const int r = c / (D / 8);
            const int col = (c % (D / 8)) * 8;
            const int key = k0 + r;
            vec<T, 4> kv[2] = {vec<T, 4>(0), vec<T, 4>(0)};
            vec<T, 4> vv[2] = {vec<T, 4>(0), vec<T, 4>(0)};
            if (key < S) {
                auto kp = (const device vec<T, 4>*)(k_head + key * k_strides[2] + col);
                auto vp = (const device vec<T, 4>*)(v_head + key * v_strides[2] + col);
                kv[0] = kp[0];
                kv[1] = kp[1];
                vv[0] = vp[0];
                vv[1] = vp[1];
            }
            for (int j = 0; j < 8; ++j) {
                Ks[(col + j) * LDK + r] = half(float(kv[j / 4][j % 4]));
                Vs[r * LDV + col + j] = half(float(vv[j / 4][j % 4]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q0 + int(sg) * 8 >= L) {
            continue;
        }

        simdgroup_float8x8 scores[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            scores[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int db = 0; db < D / 8; ++db) {
                simdgroup_half8x8 k_frag;
                simdgroup_load(k_frag, Ks + db * 8 * LDK + kb * 8, LDK);
                simdgroup_multiply_accumulate(scores[kb], q_frag[db], k_frag, scores[kb]);
            }
        }

        float tile_max = -INFINITY;
        for (int kb = 0; kb < BK / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const int key = k0 + kb * 8 + fn + e;
                const int d = diag - key;
                const bool visible = row_ok && d >= 0 && key >= start
                    && (WINDOW == 0 || d < WINDOW);
                float s = -INFINITY;
                if (visible) {
                    s = scores[kb].thread_elements()[e] * qscale;
                    if (d < R) {
                        s += float(bias[d]) * LOG2E;
                    }
                }
                scores[kb].thread_elements()[e] = s;
                tile_max = max(tile_max, s);
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));
        const float new_max = max(row_max, tile_max);
        const float factor = fast::exp2(row_max - new_max);
        float tile_sum = 0.0f;
        simdgroup_half8x8 probs[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const float p = fast::exp2(scores[kb].thread_elements()[e] - new_max);
                probs[kb].thread_elements()[e] = half(p);
                tile_sum += p;
            }
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 8);
        row_sum = row_sum * factor + tile_sum;
        row_max = new_max;
        for (int db = 0; db < D / 8; ++db) {
            acc[db].thread_elements()[0] *= factor;
            acc[db].thread_elements()[1] *= factor;
            for (int kb = 0; kb < BK / 8; ++kb) {
                simdgroup_half8x8 v_frag;
                simdgroup_load(v_frag, Vs + kb * 8 * LDV + db * 8, LDV);
                simdgroup_multiply_accumulate(acc[db], probs[kb], v_frag, acc[db]);
            }
        }
    }

    if (row_ok) {
        device T* op = out + (size_t(batch * L + row) * HQ + head) * D;
        for (int db = 0; db < D / 8; ++db) {
            op[db * 8 + fn] = T(acc[db].thread_elements()[0] / row_sum);
            op[db * 8 + fn + 1] = T(acc[db].thread_elements()[1] / row_sum);
        }
    }
"""

_relative_attention_kernel = mx.fast.metal_kernel(
    name="inkling_relative_attention",
    input_names=["q", "k", "v", "rel", "sinks", "key_start", "sizes", "scale"],
    output_names=["out"],
    source=_RELATIVE_ATTENTION_SOURCE,
    ensure_row_contiguous=False,
)


def relative_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    rel: mx.array,
    sinks: mx.array,
    *,
    scale: float,
    window: int,
    key_start: mx.array,
) -> mx.array:
    B, Hq, L, D = q.shape
    Hkv, S = k.shape[1], k.shape[2]
    return _relative_attention_kernel(
        inputs=[
            q,
            k,
            v,
            mx.contiguous(rel),
            mx.contiguous(sinks.astype(mx.float32)),
            mx.contiguous(key_start.astype(mx.int32)),
            mx.array([L, S], dtype=mx.int32),
            scalar(scale),
        ],
        template=[
            ("T", q.dtype),
            ("D", D),
            ("HQ", Hq),
            ("HKV", Hkv),
            ("R", rel.shape[-1]),
            ("WINDOW", window),
            ("BQ", _BQ),
            ("TG", _TG),
        ],
        grid=((L + _BQ - 1) // _BQ * _TG, Hq, B),
        threadgroup=(_TG, 1, 1),
        output_shapes=[(B, L, Hq, D)],
        output_dtypes=[q.dtype],
    )[0]


# ---------------------------------------------------------------------------
# Ultra-Fast FlashDecoding Relative Attention (L=1..16, BF16 KV, zero mask alloc)
# Grid: (L * NSG * 32, HQ, B) -> 1 threadgroup (NSG=4 simdgroups = 128 threads) per (query_row, head, batch)
# Each simdgroup handles D=128 (4 elems per lane) across stride-NSG keys!
# Handles rotated ring buffers via rot_idx parameter!
# ---------------------------------------------------------------------------
_DECODE_NSG = 4
_DECODE_TG = _DECODE_NSG * 32

_RELATIVE_DECODE_SOURCE = """
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int ELEMS = D / 32; // 4 for D=128
    const int L = params[0];
    const int S = params[1];
    const int end_pos = params[2];
    const int rot_idx = params[3]; // >=0 if rotated ring buffer of size S, -1 if linear

    const int q_idx = threadgroup_position_in_grid.x;
    const int head = threadgroup_position_in_grid.y;
    const int batch = threadgroup_position_in_grid.z;
    const int kv_head = head / (HQ / HKV);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const int q_pos = end_pos - L + q_idx;
    const float qscale = scale * LOG2E;

    // Load query vector (4 elements per lane) into registers
    const device T* qp = q + batch * q_strides[0] + head * q_strides[1] + q_idx * q_strides[2];
    float qv[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        qv[e] = float(qp[lane * ELEMS + e]) * qscale;
    }

    const device T* bias = rel + (size_t(batch * L + q_idx) * HQ + head) * R;
    const device T* k_head = k + batch * k_strides[0] + kv_head * k_strides[1];
    const device T* v_head = v + batch * v_strides[0] + kv_head * v_strides[1];

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    float acc[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        acc[e] = 0.0f;
    }

    // Iterate over keys strided by NSG
    for (int k_slot = int(sg); k_slot < S; k_slot += NSG) {
        int logical_k = (rot_idx >= 0) ? ((k_slot - rot_idx + S) % S) : k_slot;
        int key_pos = (end_pos - S) + logical_k;
        int dist = q_pos - key_pos;
        if (dist < 0 || key_pos < 0 || (WINDOW > 0 && dist >= WINDOW)) {
            continue;
        }
        const device T* kp = k_head + size_t(k_slot) * k_strides[2] + lane * ELEMS;
        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            dot += qv[e] * float(kp[e]);
        }
        float score = simd_sum(dot);
        if (dist < R) {
            score += float(bias[dist]) * LOG2E;
        }

        float new_m = max(m_sg, score);
        float alpha = (m_sg == -INFINITY) ? 0.0f : fast::exp2(m_sg - new_m);
        float p = fast::exp2(score - new_m);
        l_sg = l_sg * alpha + p;
        m_sg = new_m;

        const device T* vp = v_head + size_t(k_slot) * v_strides[2] + lane * ELEMS;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            acc[e] = acc[e] * alpha + p * float(vp[e]);
        }
    }

    // Reduce across NSG simdgroups + include sink logit
    threadgroup float sm_max[NSG];
    threadgroup float sm_sum[NSG];
    threadgroup float sm_acc[NSG][D];

    if (lane == 0) {
        sm_max[sg] = m_sg;
        sm_sum[sg] = l_sg;
    }
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        sm_acc[sg][lane * ELEMS + e] = acc[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float sink_logit = float(sinks[(batch * L + q_idx) * HQ + head]) * LOG2E;
        float g_max = sink_logit;
        for (int s = 0; s < NSG; ++s) {
            g_max = max(g_max, sm_max[s]);
        }
        float g_sum = fast::exp2(sink_logit - g_max);
        float out_v[ELEMS];
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            out_v[e] = 0.0f;
        }
        for (int s = 0; s < NSG; ++s) {
            if (sm_max[s] > -INFINITY) {
                float w = fast::exp2(sm_max[s] - g_max);
                g_sum += sm_sum[s] * w;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    out_v[e] += sm_acc[s][lane * ELEMS + e] * w;
                }
            }
        }
        float inv_sum = 1.0f / g_sum;
        device T* op = out + (size_t(batch * L + q_idx) * HQ + head) * D;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            op[lane * ELEMS + e] = T(out_v[e] * inv_sum);
        }
    }
"""

_relative_decode_kernel = mx.fast.metal_kernel(
    name="inkling_relative_decode_attn",
    input_names=["q", "k", "v", "rel", "sinks", "params", "scale"],
    output_names=["out"],
    source=_RELATIVE_DECODE_SOURCE,
    ensure_row_contiguous=False,
)


def relative_decode_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    rel: mx.array,
    sinks: mx.array,
    *,
    scale: float,
    window: int,
    end_pos: int,
    rot_idx: int = -1,
) -> mx.array:
    """Fast FlashDecoding kernel for L <= 16 with on-the-fly relative bias and sink."""
    B, Hq, L, D = q.shape
    Hkv, S = k.shape[1], k.shape[2]
    return _relative_decode_kernel(
        inputs=[
            q,
            k,
            v,
            mx.contiguous(rel),
            mx.contiguous(sinks.astype(mx.float32)),
            mx.array([L, S, end_pos, rot_idx], dtype=mx.int32),
            scalar(scale),
        ],
        template=[
            ("T", q.dtype),
            ("D", D),
            ("HQ", Hq),
            ("HKV", Hkv),
            ("R", rel.shape[-1]),
            ("WINDOW", window),
            ("NSG", _DECODE_NSG),
        ],
        grid=(L * _DECODE_TG, Hq, B),
        threadgroup=(_DECODE_TG, 1, 1),
        output_shapes=[(B, L, Hq, D)],
        output_dtypes=[q.dtype],
    )[0]


# ---------------------------------------------------------------------------
# Quantized Global KV FlashDecoding Kernel (K_BITS in {4, 8}, V_BITS in {4, 8}, group_size=32)
# Symmetric per-32-element quantization:
#   int8 stored as int8[B, Hkv, S, D], scale as half[B, Hkv, S, D/32]
#   int4 packed 2-per-byte as uint8[B, Hkv, S, D/2] (signed nibble stored +8 -> [0..15]), scale as half[B, Hkv, S, D/32]
# ---------------------------------------------------------------------------
_QKV_DECODE_SOURCE = """
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int ELEMS = D / 32; // 4 elements per lane (all 4 in the same 32-elem group! group = lane / 8)
    constexpr int NG = D / 32;    // 4 groups for D=128
    const int L = params[0];
    const int S = params[1];
    const int end_pos = params[2];
    const int ring_head = params[3]; // -1 for linear [0..S-1]; >=0 for circular ring (or recent ring head when SINK_KEEP>0)

    const int q_idx = threadgroup_position_in_grid.x;
    const int head = threadgroup_position_in_grid.y;
    const int batch = threadgroup_position_in_grid.z;
    const int kv_head = head / (HQ / HKV);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int grp = lane / 8; // 0..3 for D=128, group_size=32

    const int q_pos = end_pos - L + q_idx;
    const float qscale = scale * LOG2E;

    const device T* qp = q + batch * q_strides[0] + head * q_strides[1] + q_idx * q_strides[2];
    float qv[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        qv[e] = float(qp[lane * ELEMS + e]) * qscale;
    }

    const device T* bias = rel + (size_t(batch * L + q_idx) * HQ + head) * R;
    const size_t kv_base_row = (size_t(batch) * HKV + kv_head) * size_t(S_CAP);

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    float acc[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        acc[e] = 0.0f;
    }

    for (int k_slot = int(sg); k_slot < S; k_slot += NSG) {
        int k_pos;
        if (ring_head < 0) {
            k_pos = k_slot;
        } else if (SINK_KEEP == 0) {
            int age = k_slot - ring_head;
            if (age < 0) age += S;
            k_pos = (end_pos - S) + age;
        } else {
            if (k_slot < SINK_KEEP) {
                k_pos = k_slot;
            } else {
                int r_len = S - SINK_KEEP;
                int r_idx = k_slot - SINK_KEEP;
                int age = r_idx - ring_head;
                if (age < 0) age += r_len;
                k_pos = (end_pos - r_len) + age;
            }
        }
        int dist = q_pos - k_pos;
        if (dist < 0 || (WINDOW > 0 && dist >= WINDOW)) continue;
        size_t row = kv_base_row + size_t(k_slot);
        float ks = float(k_scales[row * NG + grp]);
        float dot = 0.0f;
        if (K_BITS == 8) {
            const device int8_t* kp = (const device int8_t*)k_data + row * D + lane * ELEMS;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                dot += qv[e] * (float(kp[e]) * ks);
            }
        } else {
            // 4-bit packed: 2 nibbles per byte -> 2 bytes for 4 elems
            const device uchar* kp = (const device uchar*)k_data + row * (D / 2) + lane * 2;
            uchar b0 = kp[0];
            uchar b1 = kp[1];
            dot += qv[0] * (float(int(b0 & 0x0F) - 8) * ks);
            dot += qv[1] * (float(int(b0 >> 4) - 8) * ks);
            dot += qv[2] * (float(int(b1 & 0x0F) - 8) * ks);
            dot += qv[3] * (float(int(b1 >> 4) - 8) * ks);
        }
        float score = simd_sum(dot);
        if (dist < R) {
            score += float(bias[dist]) * LOG2E;
        }

        float new_m = max(m_sg, score);
        float alpha = (m_sg == -INFINITY) ? 0.0f : fast::exp2(m_sg - new_m);
        float p = fast::exp2(score - new_m);
        l_sg = l_sg * alpha + p;
        m_sg = new_m;

        float vs = float(v_scales[row * NG + grp]) * p;
        if (V_BITS == 8) {
            const device int8_t* vp = (const device int8_t*)v_data + row * D + lane * ELEMS;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                acc[e] = acc[e] * alpha + float(vp[e]) * vs;
            }
        } else {
            const device uchar* vp = (const device uchar*)v_data + row * (D / 2) + lane * 2;
            uchar b0 = vp[0];
            uchar b1 = vp[1];
            acc[0] = acc[0] * alpha + float(int(b0 & 0x0F) - 8) * vs;
            acc[1] = acc[1] * alpha + float(int(b0 >> 4) - 8) * vs;
            acc[2] = acc[2] * alpha + float(int(b1 & 0x0F) - 8) * vs;
            acc[3] = acc[3] * alpha + float(int(b1 >> 4) - 8) * vs;
        }
    }

    threadgroup float sm_max[NSG];
    threadgroup float sm_sum[NSG];
    threadgroup float sm_acc[NSG][D];
    if (lane == 0) {
        sm_max[sg] = m_sg;
        sm_sum[sg] = l_sg;
    }
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        sm_acc[sg][lane * ELEMS + e] = acc[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float sink_logit = float(sinks[(batch * L + q_idx) * HQ + head]) * LOG2E;
        float g_max = sink_logit;
        for (int s = 0; s < NSG; ++s) {
            g_max = max(g_max, sm_max[s]);
        }
        float g_sum = fast::exp2(sink_logit - g_max);
        float out_v[ELEMS];
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            out_v[e] = 0.0f;
        }
        for (int s = 0; s < NSG; ++s) {
            if (sm_max[s] > -INFINITY) {
                float w = fast::exp2(sm_max[s] - g_max);
                g_sum += sm_sum[s] * w;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    out_v[e] += sm_acc[s][lane * ELEMS + e] * w;
                }
            }
        }
        float inv_sum = 1.0f / g_sum;
        device T* op = out + (size_t(batch * L + q_idx) * HQ + head) * D;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            op[lane * ELEMS + e] = T(out_v[e] * inv_sum);
        }
    }
"""

_qkv_decode_kernel = mx.fast.metal_kernel(
    name="inkling_qkv_decode_attn",
    input_names=["q", "k_data", "k_scales", "v_data", "v_scales", "rel", "sinks", "params", "scale"],
    output_names=["out"],
    source=_QKV_DECODE_SOURCE,
    ensure_row_contiguous=False,
)


def relative_decode_attention_qkv(
    q: mx.array,
    k_data: mx.array,
    k_scales: mx.array,
    v_data: mx.array,
    v_scales: mx.array,
    rel: mx.array,
    sinks: mx.array,
    *,
    scale: float,
    end_pos: int,
    k_bits: int,
    v_bits: int,
    s_cap: int,
    num_slots: int | None = None,
    window: int = 0,
    ring_head: int = -1,
    sink_keep: int = 0,
) -> mx.array:
    B, Hq, L, D = q.shape
    Hkv = k_scales.shape[1]
    S = end_pos if num_slots is None else num_slots
    return _qkv_decode_kernel(
        inputs=[
            q,
            k_data,
            k_scales,
            v_data,
            v_scales,
            mx.contiguous(rel),
            mx.contiguous(sinks.astype(mx.float32)),
            mx.array([L, S, end_pos, ring_head], dtype=mx.int32),
            scalar(scale),
        ],
        template=[
            ("T", q.dtype),
            ("D", D),
            ("HQ", Hq),
            ("HKV", Hkv),
            ("R", rel.shape[-1]),
            ("NSG", _DECODE_NSG),
            ("K_BITS", k_bits),
            ("V_BITS", v_bits),
            ("S_CAP", s_cap),
            ("WINDOW", window),
            ("SINK_KEEP", sink_keep),
        ],
        grid=(L * _DECODE_TG, Hq, B),
        threadgroup=(_DECODE_TG, 1, 1),
        output_shapes=[(B, L, Hq, D)],
        output_dtypes=[q.dtype],
    )[0]


# ---------------------------------------------------------------------------
# Fused L>=1 Sliding Attention Prepare Kernel (for both L=1 decode & L<=16 verify!):
# Does k_sconv (4-tap) + v_sconv (4-tap) + q_l2_clip + k_l2_clip + v_rms_norm + r_l2_clip
# AND outputs updated k_state [B,3,1024] and v_state [B,3,1024] in ONE single Metal dispatch!
# Grid: ( 64 * 32, B, L ) -> 64 simdgroups per (batch, token t):
#   sg_id in [0..23]:  Q head h = sg_id       (D=128, 4 elems/lane -> ScaledL2Clip -> [B,HQ,L,D])
#   sg_id in [24..31]: K head h = sg_id - 24  (D=128, 4 elems/lane -> 4-tap conv + L2Clip -> [B,HKV,L,D] + state)
#   sg_id in [32..39]: V head h = sg_id - 32  (D=128, 4 elems/lane -> 4-tap conv + RMSNorm -> [B,HKV,L,D] + state)
#   sg_id in [40..63]: R head h = sg_id - 40  (D_REL=16, lanes 0..15 -> ScaledL2Clip -> [B,L,HQ,D_REL])
# ---------------------------------------------------------------------------
_FUSED_SLIDING_PREP_SOURCE = """
    constexpr float INV_SQRT_5 = 0.44721359549995793f;
    constexpr int D = 128;
    constexpr int D_REL = 16;
    constexpr int HQ = 24;
    constexpr int HKV = 8;
    constexpr int Q_C = HQ * D;     // 3072
    constexpr int KV_C = HKV * D;   // 1024
    constexpr int R_C = HQ * D_REL; // 384

    const uint sg_id = threadgroup_position_in_grid.x;
    const uint batch = threadgroup_position_in_grid.y;
    const int t = int(threadgroup_position_in_grid.z);
    const uint lane = thread_index_in_simdgroup;

    if (sg_id < HQ) {
        // Q head: ScaledL2Clip -> q_out[batch, h, t, :]
        const uint h = sg_id;
        const device T* qp = q_in + (size_t(batch) * L_DIM + size_t(t)) * Q_C + h * D;
        const device T* sp = q_scale + h * D;
        float vals[4];
        float ss = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            float v = float(qp[lane * 4 + e]) * float(sp[lane * 4 + e]);
            vals[e] = v;
            ss += v * v;
        }
        float norm = metal::sqrt(simd_sum(ss));
        float mult = min(qk_thresh / (norm + 1e-6f), 1.0f);
        device T* qo = q_out + ((size_t(batch) * HQ + h) * L_DIM + size_t(t)) * D;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            qo[lane * 4 + e] = T(vals[e] * mult);
        }
    } else if (sg_id < HQ + HKV) {
        // K head: 4-tap sconv + L2Clip -> k_out[batch, h, t, :] + state update at t == L_DIM - 1
        const uint h = sg_id - HQ;
        const uint c_base = h * D + lane * 4;
        const device T* k_base = k_in + size_t(batch) * L_DIM * KV_C + c_base;
        const device T* st_base = k_state + size_t(batch) * 3 * KV_C + c_base;

        // Gather the 4 pointers for t-3, t-2, t-1, t
        const device T* p0 = (t - 3 < 0) ? (st_base + size_t(t) * KV_C)     : (k_base + size_t(t - 3) * KV_C);
        const device T* p1 = (t - 2 < 0) ? (st_base + size_t(t + 1) * KV_C) : (k_base + size_t(t - 2) * KV_C);
        const device T* p2 = (t - 1 < 0) ? (st_base + size_t(t + 2) * KV_C) : (k_base + size_t(t - 1) * KV_C);
        const device T* p3 = k_base + size_t(t) * KV_C;

        float vals[4];
        float ss = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            uint c = c_base + e;
            T x0 = p0[e];
            T x1 = p1[e];
            T x2 = p2[e];
            T x3 = p3[e];
            if (t == L_DIM - 1) {
                device T* nst = new_k_state + size_t(batch) * 3 * KV_C + c_base;
                nst[0 * KV_C + e] = x1;
                nst[1 * KV_C + e] = x2;
                nst[2 * KV_C + e] = x3;
            }
            float conv = float(x0) * float(wk[0 * KV_C + c])
                       + float(x1) * float(wk[1 * KV_C + c])
                       + float(x2) * float(wk[2 * KV_C + c])
                       + float(x3) * float(wk[3 * KV_C + c]);
            float v = float(T((conv + float(x3)) * INV_SQRT_5));
            vals[e] = v;
            ss += v * v;
        }
        float norm = metal::sqrt(simd_sum(ss));
        float mult = min(qk_thresh / (norm + 1e-6f), 1.0f);
        device T* ko = k_out + ((size_t(batch) * HKV + h) * L_DIM + size_t(t)) * D;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            ko[lane * 4 + e] = T(vals[e] * mult);
        }
    } else if (sg_id < HQ + 2 * HKV) {
        // V head: 4-tap sconv + unweighted RMSNorm -> v_out[batch, h, t, :] + state update at t == L_DIM - 1
        const uint h = sg_id - (HQ + HKV);
        const uint c_base = h * D + lane * 4;
        const device T* v_base = v_in + size_t(batch) * L_DIM * KV_C + c_base;
        const device T* st_base = v_state + size_t(batch) * 3 * KV_C + c_base;

        const device T* p0 = (t - 3 < 0) ? (st_base + size_t(t) * KV_C)     : (v_base + size_t(t - 3) * KV_C);
        const device T* p1 = (t - 2 < 0) ? (st_base + size_t(t + 1) * KV_C) : (v_base + size_t(t - 2) * KV_C);
        const device T* p2 = (t - 1 < 0) ? (st_base + size_t(t + 2) * KV_C) : (v_base + size_t(t - 1) * KV_C);
        const device T* p3 = v_base + size_t(t) * KV_C;

        float vals[4];
        float ss = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            uint c = c_base + e;
            T x0 = p0[e];
            T x1 = p1[e];
            T x2 = p2[e];
            T x3 = p3[e];
            if (t == L_DIM - 1) {
                device T* nst = new_v_state + size_t(batch) * 3 * KV_C + c_base;
                nst[0 * KV_C + e] = x1;
                nst[1 * KV_C + e] = x2;
                nst[2 * KV_C + e] = x3;
            }
            float conv = float(x0) * float(wv[0 * KV_C + c])
                       + float(x1) * float(wv[1 * KV_C + c])
                       + float(x2) * float(wv[2 * KV_C + c])
                       + float(x3) * float(wv[3 * KV_C + c]);
            float v = float(T((conv + float(x3)) * INV_SQRT_5));
            vals[e] = v;
            ss += v * v;
        }
        float inv_rms = metal::rsqrt(simd_sum(ss) / float(D) + eps);
        device T* vo = v_out + ((size_t(batch) * HKV + h) * L_DIM + size_t(t)) * D;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            vo[lane * 4 + e] = T(vals[e] * inv_rms);
        }
    } else {
        // R head: ScaledL2Clip over D_REL=16 (lanes 0..15) -> r_out[batch, t, h, :]
        const uint h = sg_id - (HQ + 2 * HKV);
        float v = 0.0f;
        if (lane < D_REL) {
            const device T* rp = r_in + (size_t(batch) * L_DIM + size_t(t)) * R_C + h * D_REL;
            const device T* sp = r_scale + h * D_REL;
            v = float(rp[lane]) * float(sp[lane]);
        }
        float norm = metal::sqrt(simd_sum(v * v));
        float mult = min(rel_thresh / (norm + 1e-6f), 1.0f);
        if (lane < D_REL) {
            device T* ro = r_out + ((size_t(batch) * L_DIM + size_t(t)) * HQ + h) * D_REL;
            ro[lane] = T(v * mult);
        }
    }
"""

_fused_sliding_prep_kernel = mx.fast.metal_kernel(
    name="inkling_fused_sliding_prep_v2",
    input_names=[
        "q_in", "k_in", "v_in", "r_in",
        "k_state", "v_state", "wk", "wv",
        "q_scale", "r_scale", "qk_thresh", "rel_thresh", "eps",
    ],
    output_names=["q_out", "k_out", "v_out", "r_out", "new_k_state", "new_v_state"],
    source=_FUSED_SLIDING_PREP_SOURCE,
)


def fused_sliding_qkv_prepare(
    q_in: mx.array,
    k_in: mx.array,
    v_in: mx.array,
    r_in: mx.array,
    k_state: mx.array,
    v_state: mx.array,
    wk: mx.array,
    wv: mx.array,
    q_scale: mx.array,
    r_scale: mx.array,
    *,
    qk_thresh: float,
    rel_thresh: float,
    eps: float,
):
    """Fused L>=1 sliding prepare: 4-tap k/v sconv + q/k/r L2Clip + v RMSNorm + state update."""
    B, L = q_in.shape[0], q_in.shape[1]
    dtype = q_in.dtype
    return _fused_sliding_prep_kernel(
        inputs=[
            q_in, k_in, v_in, r_in,
            k_state, v_state, wk, wv,
            q_scale, r_scale,
            scalar(qk_thresh), scalar(rel_thresh), scalar(eps),
        ],
        template=[("T", dtype), ("L_DIM", L)],
        grid=(64 * 32, B, L),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (B, 24, L, 128),
            (B, 8, L, 128),
            (B, 8, L, 128),
            (B, L, 24, 16),
            (B, 3, 1024),
            (B, 3, 1024),
        ],
        output_dtypes=[dtype] * 6,
    )


# ---------------------------------------------------------------------------
# Fused L>=1 4-Tap Depthwise ShortConvolution Kernel (post_attn & post_mlp convs):
# Replaces ~6 MLX slice/concat/mul/add dispatches per layer with 1 Metal dispatch!
# Grid: (C, B, L), threadgroup (64, 1, 1) — each thread handles 1 channel at (b, t).
# ---------------------------------------------------------------------------
_FUSED_SCONV4_SOURCE = """
    constexpr float INV_SQRT_5 = 0.44721359549995793f;
    const uint c = thread_position_in_grid.x;
    const uint batch = thread_position_in_grid.y;
    const int t = int(thread_position_in_grid.z);
    if (c >= C_DIM) return;

    const device T* x_base = x_in + size_t(batch) * L_DIM * C_DIM + c;
    const device T* st_base = state_in + size_t(batch) * 3 * C_DIM + c;

    T x0 = (t - 3 < 0) ? st_base[size_t(t) * C_DIM]     : x_base[size_t(t - 3) * C_DIM];
    T x1 = (t - 2 < 0) ? st_base[size_t(t + 1) * C_DIM] : x_base[size_t(t - 2) * C_DIM];
    T x2 = (t - 1 < 0) ? st_base[size_t(t + 2) * C_DIM] : x_base[size_t(t - 1) * C_DIM];
    T x3 = x_base[size_t(t) * C_DIM];

    if (t == L_DIM - 1) {
        device T* nst = new_state + size_t(batch) * 3 * C_DIM + c;
        nst[0 * C_DIM] = x1;
        nst[1 * C_DIM] = x2;
        nst[2 * C_DIM] = x3;
    }

    float conv = float(x0) * float(w[0 * C_DIM + c])
               + float(x1) * float(w[1 * C_DIM + c])
               + float(x2) * float(w[2 * C_DIM + c])
               + float(x3) * float(w[3 * C_DIM + c]);
    y_out[(size_t(batch) * L_DIM + size_t(t)) * C_DIM + c] = T((conv + float(x3)) * INV_SQRT_5);
"""

_fused_sconv4_kernel = mx.fast.metal_kernel(
    name="inkling_fused_sconv4",
    input_names=["x_in", "state_in", "w"],
    output_names=["y_out", "new_state"],
    source=_FUSED_SCONV4_SOURCE,
)


def fused_sconv4_step(x_in: mx.array, state_in: mx.array, w: mx.array) -> tuple[mx.array, mx.array]:
    """Single-dispatch 4-tap depthwise ShortConvolution for any L >= 1 (typically L <= 16)."""
    B, L, C = x_in.shape
    dtype = x_in.dtype
    tg_x = 64
    grid_x = ((C + tg_x - 1) // tg_x) * tg_x
    return _fused_sconv4_kernel(
        inputs=[x_in, state_in, w],
        template=[("T", dtype), ("L_DIM", L), ("C_DIM", C)],
        grid=(grid_x, B, L),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(B, L, C), (B, 3, C)],
        output_dtypes=[dtype, dtype],
    )


# ---------------------------------------------------------------------------
# Fused L>=1 FullAttention Prepare Kernel (DynamicShortConvolution + L2Clip + RMSNorm + tau scaling):
# Replaces ~20 dispatches per global visit (x8 visits = 160 dispatches/step!) with 1 Metal dispatch!
# Note DynamicShortConvolution lag order: lag=0 -> x_t (x3), lag=1 -> x_{t-1} (x2), lag=2 -> x_{t-2} (x1), lag=3 -> x_{t-3} (x0).
# Scale factor = 1 / sqrt(2*K + 1) = 1 / 3.0.
# Grid: (64 * 32, B, L), threadgroup (32, 1, 1).
# ---------------------------------------------------------------------------
_FUSED_FULL_PREP_SOURCE = """
    constexpr float INV_SQRT_9 = 0.3333333333333333f;
    constexpr int D = 128;
    constexpr int D_REL = 16;
    constexpr int HQ = 24;
    constexpr int HKV = 8;
    constexpr int Q_C = HQ * D;     // 3072
    constexpr int KV_C = HKV * D;   // 1024
    constexpr int R_C = HQ * D_REL; // 384

    const uint sg_id = threadgroup_position_in_grid.x;
    const uint batch = threadgroup_position_in_grid.y;
    const int t = int(threadgroup_position_in_grid.z);
    const uint lane = thread_index_in_simdgroup;

    if (sg_id < HQ) {
        const uint h = sg_id;
        const device T* qp = q_in + (size_t(batch) * L_DIM + size_t(t)) * Q_C + h * D;
        const device T* sp = q_scale + h * D;
        float vals[4];
        float ss = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            float v = float(qp[lane * 4 + e]) * float(sp[lane * 4 + e]);
            vals[e] = v;
            ss += v * v;
        }
        float norm = metal::sqrt(simd_sum(ss));
        float mult = min(qk_thresh / (norm + 1e-6f), 1.0f);
        float tv = tau[batch * L_DIM + t];
        device T* qo = q_out + ((size_t(batch) * HQ + h) * L_DIM + size_t(t)) * D;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            float clipped = float(T(vals[e] * mult));
            qo[lane * 4 + e] = T(clipped * tv);
        }
    } else if (sg_id < HQ + HKV) {
        const uint h = sg_id - HQ;
        const uint c_base = h * D + lane * 4;
        const device T* k_base = k_in + size_t(batch) * L_DIM * KV_C + c_base;
        const device T* st_base = k_state + size_t(batch) * 3 * KV_C + c_base;
        const device T* dp = k_dyn + ((size_t(batch) * L_DIM + size_t(t)) * HKV + h) * 4;
        float dw0 = float(dp[0]);
        float dw1 = float(dp[1]);
        float dw2 = float(dp[2]);
        float dw3 = float(dp[3]);

        const device T* p0 = (t - 3 < 0) ? (st_base + size_t(t) * KV_C)     : (k_base + size_t(t - 3) * KV_C);
        const device T* p1 = (t - 2 < 0) ? (st_base + size_t(t + 1) * KV_C) : (k_base + size_t(t - 2) * KV_C);
        const device T* p2 = (t - 1 < 0) ? (st_base + size_t(t + 2) * KV_C) : (k_base + size_t(t - 1) * KV_C);
        const device T* p3 = k_base + size_t(t) * KV_C;

        float vals[4];
        float ss = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            uint c = c_base + e;
            T x0 = p0[e];
            T x1 = p1[e];
            T x2 = p2[e];
            T x3 = p3[e];
            if (t == L_DIM - 1) {
                device T* nst = new_k_state + size_t(batch) * 3 * KV_C + c_base;
                nst[0 * KV_C + e] = x1;
                nst[1 * KV_C + e] = x2;
                nst[2 * KV_C + e] = x3;
            }
            // lag 0 -> x3, lag 1 -> x2, lag 2 -> x1, lag 3 -> x0
            float conv = float(x3) * (float(wk[0 * KV_C + c]) + dw0)
                       + float(x2) * (float(wk[1 * KV_C + c]) + dw1)
                       + float(x1) * (float(wk[2 * KV_C + c]) + dw2)
                       + float(x0) * (float(wk[3 * KV_C + c]) + dw3);
            float v = float(T((conv + float(x3)) * INV_SQRT_9));
            vals[e] = v;
            ss += v * v;
        }
        float norm = metal::sqrt(simd_sum(ss));
        float mult = min(qk_thresh / (norm + 1e-6f), 1.0f);
        device T* ko = k_out + ((size_t(batch) * HKV + h) * L_DIM + size_t(t)) * D;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            ko[lane * 4 + e] = T(vals[e] * mult);
        }
    } else if (sg_id < HQ + 2 * HKV) {
        const uint h = sg_id - (HQ + HKV);
        const uint c_base = h * D + lane * 4;
        const device T* v_base = v_in + size_t(batch) * L_DIM * KV_C + c_base;
        const device T* st_base = v_state + size_t(batch) * 3 * KV_C + c_base;
        const device T* dp = v_dyn + ((size_t(batch) * L_DIM + size_t(t)) * HKV + h) * 4;
        float dw0 = float(dp[0]);
        float dw1 = float(dp[1]);
        float dw2 = float(dp[2]);
        float dw3 = float(dp[3]);

        const device T* p0 = (t - 3 < 0) ? (st_base + size_t(t) * KV_C)     : (v_base + size_t(t - 3) * KV_C);
        const device T* p1 = (t - 2 < 0) ? (st_base + size_t(t + 1) * KV_C) : (v_base + size_t(t - 2) * KV_C);
        const device T* p2 = (t - 1 < 0) ? (st_base + size_t(t + 2) * KV_C) : (v_base + size_t(t - 1) * KV_C);
        const device T* p3 = v_base + size_t(t) * KV_C;

        float vals[4];
        float ss = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            uint c = c_base + e;
            T x0 = p0[e];
            T x1 = p1[e];
            T x2 = p2[e];
            T x3 = p3[e];
            if (t == L_DIM - 1) {
                device T* nst = new_v_state + size_t(batch) * 3 * KV_C + c_base;
                nst[0 * KV_C + e] = x1;
                nst[1 * KV_C + e] = x2;
                nst[2 * KV_C + e] = x3;
            }
            float conv = float(x3) * (float(wv[0 * KV_C + c]) + dw0)
                       + float(x2) * (float(wv[1 * KV_C + c]) + dw1)
                       + float(x1) * (float(wv[2 * KV_C + c]) + dw2)
                       + float(x0) * (float(wv[3 * KV_C + c]) + dw3);
            float v = float(T((conv + float(x3)) * INV_SQRT_9));
            vals[e] = v;
            ss += v * v;
        }
        float inv_rms = metal::rsqrt(simd_sum(ss) / float(D) + eps);
        device T* vo = v_out + ((size_t(batch) * HKV + h) * L_DIM + size_t(t)) * D;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            vo[lane * 4 + e] = T(vals[e] * inv_rms);
        }
    } else {
        const uint h = sg_id - (HQ + 2 * HKV);
        float v = 0.0f;
        if (lane < D_REL) {
            const device T* rp = r_in + (size_t(batch) * L_DIM + size_t(t)) * R_C + h * D_REL;
            const device T* sp = r_scale + h * D_REL;
            v = float(rp[lane]) * float(sp[lane]);
        }
        float norm = metal::sqrt(simd_sum(v * v));
        float mult = min(rel_thresh / (norm + 1e-6f), 1.0f);
        float tv = tau[batch * L_DIM + t];
        if (lane < D_REL) {
            device T* ro = r_out + ((size_t(batch) * L_DIM + size_t(t)) * HQ + h) * D_REL;
            float clipped = float(T(v * mult));
            ro[lane] = T(clipped * tv);
        }
    }
"""

_fused_full_prep_kernel = mx.fast.metal_kernel(
    name="inkling_fused_full_prep",
    input_names=[
        "q_in", "k_in", "v_in", "r_in",
        "k_dyn", "v_dyn",
        "k_state", "v_state", "wk", "wv",
        "q_scale", "r_scale", "tau",
        "qk_thresh", "rel_thresh", "eps",
    ],
    output_names=["q_out", "k_out", "v_out", "r_out", "new_k_state", "new_v_state"],
    source=_FUSED_FULL_PREP_SOURCE,
)


def fused_full_qkv_prepare(
    q_in: mx.array,
    k_in: mx.array,
    v_in: mx.array,
    r_in: mx.array,
    k_dyn: mx.array,
    v_dyn: mx.array,
    k_state: mx.array,
    v_state: mx.array,
    wk: mx.array,
    wv: mx.array,
    q_scale: mx.array,
    r_scale: mx.array,
    tau: mx.array,
    *,
    qk_thresh: float,
    rel_thresh: float,
    eps: float,
):
    """Fused L>=1 FullAttention prepare: DynamicShortConv + q/k/r L2Clip + v RMSNorm + tau scaling + state update."""
    B, L = q_in.shape[0], q_in.shape[1]
    dtype = q_in.dtype
    if tau.ndim == 1:
        tau_2d = mx.broadcast_to(tau[None, :], (B, L))
    else:
        tau_2d = tau.reshape(B, L)
    return _fused_full_prep_kernel(
        inputs=[
            q_in, k_in, v_in, r_in,
            k_dyn, v_dyn,
            k_state, v_state, wk, wv,
            q_scale, r_scale, mx.contiguous(tau_2d.astype(mx.float32)),
            scalar(qk_thresh), scalar(rel_thresh), scalar(eps),
        ],
        template=[("T", dtype), ("L_DIM", L)],
        grid=(64 * 32, B, L),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (B, 24, L, 128),
            (B, 8, L, 128),
            (B, 8, L, 128),
            (B, L, 24, 16),
            (B, 3, 1024),
            (B, 3, 1024),
        ],
        output_dtypes=[dtype] * 6,
    )


# ---------------------------------------------------------------------------
# Batched Heterogeneous + Shared-Prefix Quantized FlashDecoding Kernel:
# Supports B = 1..64 concurrent lanes in ONE Metal dispatch, each with its own:
#   - pool slot_id (zero-copy slot allocation for continuous batching)
#   - private length S_priv, logical end_pos, circular ring_head (-1 for global)
#   - read-only shared prefix length p_len (for 20x-64x swarm KV memory savings!)
# ---------------------------------------------------------------------------
_QKV_BATCHED_DECODE_SOURCE = """
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int ELEMS = D / 32;
    constexpr int NG = D / 32;

    const int q_idx = threadgroup_position_in_grid.x;
    const int head = threadgroup_position_in_grid.y;
    const int batch = threadgroup_position_in_grid.z;
    const int kv_head = head / (HQ / HKV);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int grp = lane / 8;

    const int L = L_DIM;
    const int slot = lane_meta[batch * 5 + 0];
    const int S_priv = lane_meta[batch * 5 + 1];
    const int end_pos = lane_meta[batch * 5 + 2];
    const int ring_head = lane_meta[batch * 5 + 3];
    const int p_len = lane_meta[batch * 5 + 4];

    const int q_pos = end_pos - L + q_idx;
    const float qscale = scale * LOG2E;

    const device T* qp = q + batch * q_strides[0] + head * q_strides[1] + q_idx * q_strides[2];
    float qv[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        qv[e] = float(qp[lane * ELEMS + e]) * qscale;
    }

    const device T* bias = rel + (size_t(batch * L + q_idx) * HQ + head) * R;
    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    float acc[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        acc[e] = 0.0f;
    }

    // Pass A: Read-only Shared Prefix (for global layers when p_len > 0)
    if (WINDOW == 0 && p_len > 0) {
        const size_t p_base = size_t(kv_head) * size_t(P_CAP);
        for (int k_pos = int(sg); k_pos < p_len; k_pos += NSG) {
            int dist = q_pos - k_pos;
            if (dist < 0) continue;
            size_t row = p_base + size_t(k_pos);
            float ks = float(pk_scales[row * NG + grp]);
            float dot = 0.0f;
            if (K_BITS == 8) {
                const device int8_t* kp = (const device int8_t*)pk_data + row * D + lane * ELEMS;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) dot += qv[e] * (float(kp[e]) * ks);
            } else {
                const device uchar* kp = (const device uchar*)pk_data + row * (D / 2) + lane * 2;
                uchar b0 = kp[0], b1 = kp[1];
                dot += qv[0] * (float(int(b0 & 0x0F) - 8) * ks);
                dot += qv[1] * (float(int(b0 >> 4) - 8) * ks);
                dot += qv[2] * (float(int(b1 & 0x0F) - 8) * ks);
                dot += qv[3] * (float(int(b1 >> 4) - 8) * ks);
            }
            float score = simd_sum(dot);
            if (dist < R) score += float(bias[dist]) * LOG2E;

            float new_m = max(m_sg, score);
            float alpha = (m_sg == -INFINITY) ? 0.0f : fast::exp2(m_sg - new_m);
            float p = fast::exp2(score - new_m);
            l_sg = l_sg * alpha + p;
            m_sg = new_m;

            float vs = float(pv_scales[row * NG + grp]) * p;
            if (V_BITS == 8) {
                const device int8_t* vp = (const device int8_t*)pv_data + row * D + lane * ELEMS;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) acc[e] = acc[e] * alpha + float(vp[e]) * vs;
            } else {
                const device uchar* vp = (const device uchar*)pv_data + row * (D / 2) + lane * 2;
                uchar b0 = vp[0], b1 = vp[1];
                acc[0] = acc[0] * alpha + float(int(b0 & 0x0F) - 8) * vs;
                acc[1] = acc[1] * alpha + float(int(b0 >> 4) - 8) * vs;
                acc[2] = acc[2] * alpha + float(int(b1 & 0x0F) - 8) * vs;
                acc[3] = acc[3] * alpha + float(int(b1 >> 4) - 8) * vs;
            }
        }
    }

    // Pass B: Per-lane private suffix (Global) or circular ring (Sliding)
    const size_t kv_base = (size_t(slot) * HKV + kv_head) * size_t(S_CAP);
    for (int k_slot = int(sg); k_slot < S_priv; k_slot += NSG) {
        int k_pos;
        if (ring_head < 0) {
            k_pos = p_len + k_slot;
        } else {
            int age = k_slot - ring_head;
            if (age < 0) age += S_priv;
            k_pos = (end_pos - S_priv) + age;
        }
        int dist = q_pos - k_pos;
        if (dist < 0 || (WINDOW > 0 && dist >= WINDOW)) continue;
        size_t row = kv_base + size_t(k_slot);
        float ks = float(k_scales[row * NG + grp]);
        float dot = 0.0f;
        if (K_BITS == 8) {
            const device int8_t* kp = (const device int8_t*)k_data + row * D + lane * ELEMS;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) dot += qv[e] * (float(kp[e]) * ks);
        } else {
            const device uchar* kp = (const device uchar*)k_data + row * (D / 2) + lane * 2;
            uchar b0 = kp[0], b1 = kp[1];
            dot += qv[0] * (float(int(b0 & 0x0F) - 8) * ks);
            dot += qv[1] * (float(int(b0 >> 4) - 8) * ks);
            dot += qv[2] * (float(int(b1 & 0x0F) - 8) * ks);
            dot += qv[3] * (float(int(b1 >> 4) - 8) * ks);
        }
        float score = simd_sum(dot);
        if (dist < R) score += float(bias[dist]) * LOG2E;

        float new_m = max(m_sg, score);
        float alpha = (m_sg == -INFINITY) ? 0.0f : fast::exp2(m_sg - new_m);
        float p = fast::exp2(score - new_m);
        l_sg = l_sg * alpha + p;
        m_sg = new_m;

        float vs = float(v_scales[row * NG + grp]) * p;
        if (V_BITS == 8) {
            const device int8_t* vp = (const device int8_t*)v_data + row * D + lane * ELEMS;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) acc[e] = acc[e] * alpha + float(vp[e]) * vs;
        } else {
            const device uchar* vp = (const device uchar*)v_data + row * (D / 2) + lane * 2;
            uchar b0 = vp[0], b1 = vp[1];
            acc[0] = acc[0] * alpha + float(int(b0 & 0x0F) - 8) * vs;
            acc[1] = acc[1] * alpha + float(int(b0 >> 4) - 8) * vs;
            acc[2] = acc[2] * alpha + float(int(b1 & 0x0F) - 8) * vs;
            acc[3] = acc[3] * alpha + float(int(b1 >> 4) - 8) * vs;
        }
    }

    threadgroup float sm_max[NSG];
    threadgroup float sm_sum[NSG];
    threadgroup float sm_acc[NSG][D];
    if (lane == 0) {
        sm_max[sg] = m_sg;
        sm_sum[sg] = l_sg;
    }
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        sm_acc[sg][lane * ELEMS + e] = acc[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float sink_logit = float(sinks[(batch * L + q_idx) * HQ + head]) * LOG2E;
        float g_max = sink_logit;
        for (int s = 0; s < NSG; ++s) g_max = max(g_max, sm_max[s]);
        float g_sum = fast::exp2(sink_logit - g_max);
        float out_v[ELEMS];
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) out_v[e] = 0.0f;
        for (int s = 0; s < NSG; ++s) {
            if (sm_max[s] > -INFINITY) {
                float w = fast::exp2(sm_max[s] - g_max);
                g_sum += sm_sum[s] * w;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) out_v[e] += sm_acc[s][lane * ELEMS + e] * w;
            }
        }
        float inv_sum = 1.0f / g_sum;
        device T* op = out + (size_t(batch * L + q_idx) * HQ + head) * D;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) op[lane * ELEMS + e] = T(out_v[e] * inv_sum);
    }
"""

_qkv_batched_decode_kernel = mx.fast.metal_kernel(
    name="inkling_qkv_batched_decode_attn",
    input_names=[
        "q",
        "k_data", "k_scales", "v_data", "v_scales",
        "pk_data", "pk_scales", "pv_data", "pv_scales",
        "rel", "sinks", "lane_meta", "scale",
    ],
    output_names=["out"],
    source=_QKV_BATCHED_DECODE_SOURCE,
    ensure_row_contiguous=False,
)


def relative_decode_attention_qkv_batched(
    q: mx.array,
    k_pool: mx.array,
    k_scales: mx.array,
    v_pool: mx.array,
    v_scales: mx.array,
    pk_data: mx.array,
    pk_scales: mx.array,
    pv_data: mx.array,
    pv_scales: mx.array,
    rel: mx.array,
    sinks: mx.array,
    lane_meta: mx.array,
    *,
    scale: float,
    k_bits: int,
    v_bits: int,
    s_cap: int,
    p_cap: int,
    window: int = 0,
) -> mx.array:
    B, Hq, L, D = q.shape
    Hkv = k_scales.shape[1]
    return _qkv_batched_decode_kernel(
        inputs=[
            q,
            k_pool, k_scales, v_pool, v_scales,
            pk_data, pk_scales, pv_data, pv_scales,
            mx.contiguous(rel),
            mx.contiguous(sinks.astype(mx.float32)),
            mx.contiguous(lane_meta.astype(mx.int32)),
            scalar(scale),
        ],
        template=[
            ("T", q.dtype),
            ("D", D),
            ("HQ", Hq),
            ("HKV", Hkv),
            ("R", rel.shape[-1]),
            ("NSG", _DECODE_NSG),
            ("K_BITS", k_bits),
            ("V_BITS", v_bits),
            ("S_CAP", s_cap),
            ("P_CAP", p_cap),
            ("WINDOW", window),
            ("L_DIM", L),
        ],
        grid=(L * _DECODE_TG, Hq, B),
        threadgroup=(_DECODE_TG, 1, 1),
        output_shapes=[(B, L, Hq, D)],
        output_dtypes=[q.dtype],
    )[0]


# ---------------------------------------------------------------------------
# Vía 6: Fused Zero-Breaker ConvexKV FlashDecoding Metal Kernel
# Single-pass online softmax fusing:
#   dot(q, k) * scale + position_bias[dist] + log_mass + sinks
# Directly indexes preallocated ConvexHierarchicalKVCache arenas via strides
# (zero slice copies, skips -inf unpacked parent slots with zero K/V DRAM reads).
# Grid: (L * (NSG * 32), HQ, B)  |  Output: (B, L, HQ, D)
# ---------------------------------------------------------------------------
_CONVEX_DECODE_SOURCE = """
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int ELEMS = D / 32;
    const int L = params[0];
    const int S = params[1];
    const int q_start_pos = params[2];

    const int q_idx = threadgroup_position_in_grid.x;
    const int head = threadgroup_position_in_grid.y;
    const int batch = threadgroup_position_in_grid.z;
    const int kv_head = head / (HQ / HKV);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const int q_pos = q_start_pos + q_idx;
    const float qscale = scale * LOG2E;

    const device T* qp = q + size_t(batch) * q_strides[0] + size_t(head) * q_strides[1] + size_t(q_idx) * q_strides[2];
    float qv[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        qv[e] = float(qp[lane * ELEMS + e]) * qscale;
    }

    const device T* bias = rel + (size_t(batch * L + q_idx) * HQ + head) * R;
    const size_t k_base = size_t(batch) * k_strides[0] + size_t(kv_head) * k_strides[1];
    const size_t v_base = size_t(batch) * v_strides[0] + size_t(kv_head) * v_strides[1];
    const size_t lm_base = size_t(batch) * log_mass_strides[0] + size_t(kv_head) * log_mass_strides[1];
    const size_t k_s2 = k_strides[2];
    const size_t v_s2 = v_strides[2];
    const size_t lm_s2 = log_mass_strides[2];

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    float acc[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        acc[e] = 0.0f;
    }

    for (int k_slot = int(sg); k_slot < S; k_slot += NSG) {
        int k_pos = key_pos[k_slot];
        int dist = q_pos - k_pos;
        if (k_pos < 0 || dist < 0 || (WINDOW > 0 && dist >= WINDOW)) continue;
        float lm = float(log_mass[lm_base + size_t(k_slot) * lm_s2]);
        if (!isfinite(lm)) continue;

        const device T* kp = k + k_base + size_t(k_slot) * k_s2 + lane * ELEMS;
        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            dot += qv[e] * float(kp[e]);
        }
        float score = simd_sum(dot) + lm * LOG2E;
        if (dist < R) {
            score += float(bias[dist]) * LOG2E;
        }

        float new_m = max(m_sg, score);
        float alpha = (m_sg == -INFINITY) ? 0.0f : fast::exp2(m_sg - new_m);
        float p = fast::exp2(score - new_m);
        l_sg = l_sg * alpha + p;
        m_sg = new_m;

        const device T* vp = v + v_base + size_t(k_slot) * v_s2 + lane * ELEMS;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            acc[e] = acc[e] * alpha + float(vp[e]) * p;
        }
    }

    threadgroup float sm_max[NSG];
    threadgroup float sm_sum[NSG];
    threadgroup float sm_acc[NSG][D];
    if (lane == 0) {
        sm_max[sg] = m_sg;
        sm_sum[sg] = l_sg;
    }
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        sm_acc[sg][lane * ELEMS + e] = acc[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float sink_logit = float(sinks[(batch * L + q_idx) * HQ + head]) * LOG2E;
        float g_max = sink_logit;
        for (int s = 0; s < NSG; ++s) {
            g_max = max(g_max, sm_max[s]);
        }
        float g_sum = fast::exp2(sink_logit - g_max);
        float out_v[ELEMS];
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            out_v[e] = 0.0f;
        }
        for (int s = 0; s < NSG; ++s) {
            if (sm_max[s] > -INFINITY) {
                float w = fast::exp2(sm_max[s] - g_max);
                g_sum += sm_sum[s] * w;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    out_v[e] += sm_acc[s][lane * ELEMS + e] * w;
                }
            }
        }
        float inv_sum = 1.0f / g_sum;
        device T* op = out + (size_t(batch * L + q_idx) * HQ + head) * D;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            op[lane * ELEMS + e] = T(out_v[e] * inv_sum);
        }
    }
"""

_convex_decode_kernel = mx.fast.metal_kernel(
    name="inkling_convex_decode_attn",
    input_names=["q", "k", "v", "log_mass", "key_pos", "rel", "sinks", "params", "scale"],
    output_names=["out"],
    source=_CONVEX_DECODE_SOURCE,
    ensure_row_contiguous=False,
)


def convex_relative_decode_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    log_mass: mx.array,
    key_pos: mx.array,
    rel: mx.array,
    sinks: mx.array,
    *,
    scale: float,
    q_start_pos: int,
    num_slots: int | None = None,
    window: int = 0,
    nsg: int | None = None,
) -> mx.array:
    """Fused Metal FlashDecoding kernel for ConvexHierarchicalKVCache (log_mass + relative bias + sinks)."""
    B, Hq, L, D = q.shape
    Hkv = k.shape[1]
    S = int(k.shape[2]) if num_slots is None else int(num_slots)
    if nsg is None:
        # Use 8 simdgroups for B==1 long arenas to saturate M5 GPU bandwidth; 4 for larger batches
        nsg = 8 if (B == 1 and L <= 2 and S >= 512) else _DECODE_NSG
    tg = int(nsg) * 32
    return _convex_decode_kernel(
        inputs=[
            q,
            k,
            v,
            log_mass.astype(mx.float32) if log_mass.dtype != mx.float32 else log_mass,
            mx.contiguous(key_pos.astype(mx.int32)),
            mx.contiguous(rel),
            mx.contiguous(sinks.astype(mx.float32)),
            mx.array([L, S, int(q_start_pos)], dtype=mx.int32),
            scalar(scale),
        ],
        template=[
            ("T", q.dtype),
            ("D", D),
            ("HQ", Hq),
            ("HKV", Hkv),
            ("R", rel.shape[-1]),
            ("WINDOW", int(window)),
            ("NSG", int(nsg)),
        ],
        grid=(L * tg, Hq, B),
        threadgroup=(tg, 1, 1),
        output_shapes=[(B, L, Hq, D)],
        output_dtypes=[q.dtype],
    )[0]
