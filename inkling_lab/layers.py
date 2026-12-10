"""Optimized Inkling-2-Mini layers with fused Metal attention, batched MessageGates, QKVRG fusion, and exact speculative rollback."""

from __future__ import annotations

import math
import os
from functools import partial
from typing import Any

import mlx.core as mx
from mlx import nn

try:
    from mlx_lm.kernels import expert_routing
except ImportError:
    expert_routing = None  # Fallback for mlx_lm <= 0.31.x
from mlx_lm.models.cache import BatchRotatingKVCache, RotatingKVCache
from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort

from .config import TextArgs
from .kernels import (
    depth_attention,
    fused_full_qkv_prepare,
    fused_sconv4_step,
    fused_sliding_qkv_prepare,
    relative_attention,
    convex_relative_decode_attention,
    relative_decode_attention,
)
from .kv_cache import (
    ConvexHierarchicalKVCache,
    HadamardQuantKVCache,
    PooledQuantKVCache,
    QuantRotatingKVCache,
    SinkWindowQuantKVCache,
)

_ROUTER_SCORE_EPS = 1e-20
_INV_SQRT_5 = 5.0 ** -0.5


def _detect_m5_nax() -> bool:
    if not mx.metal.is_available():
        return False
    try:
        info = mx.device_info()
        dev_name = str(info.get("device_name", ""))
        arch = str(info.get("architecture", ""))
        if any(tag in dev_name for tag in ("M5", "M6", "M7")):
            return True
        if arch.startswith("applegpu_g"):
            digits = "".join(ch for ch in arch[10:] if ch.isdigit())
            if digits and int(digits) >= 17:
                return True
    except Exception:
        pass
    return False


_IS_M5_NAX: bool = _detect_m5_nax()


def _use_kernels() -> bool:
    return mx.default_device() == mx.gpu and mx.metal.is_available()


def unweighted_rms_norm(x: mx.array, eps: float = 1e-6) -> mx.array:
    return mx.fast.rms_norm(x, None, eps)


@partial(mx.compile, shapeless=True)
def _l2_clip(hidden_states: mx.array, scale: mx.array, threshold: float) -> mx.array:
    states = hidden_states.astype(mx.float32) * scale
    norm = mx.sqrt((states * states).sum(axis=-1, keepdims=True))
    scaled = states * mx.minimum(threshold / (norm + 1e-6), 1.0)
    return scaled.astype(hidden_states.dtype)


@partial(mx.compile, shapeless=True)
def _softcapped_swiglu(
    gate: mx.array, up: mx.array, gate_softcap: float, up_softcap: float
) -> mx.array:
    input_dtype = gate.dtype
    gate, up = gate.astype(mx.float32), up.astype(mx.float32)
    gate_capped = mx.tanh(gate / gate_softcap) * gate_softcap
    up_capped = mx.tanh(up / up_softcap) * up_softcap
    return (gate_capped * mx.sigmoid(gate) * up_capped).astype(input_dtype)


@partial(mx.compile, shapeless=True)
def _softcapped_swiglu_scaled(
    gate: mx.array,
    up: mx.array,
    scale: mx.array,
    gate_softcap: float,
    up_softcap: float,
) -> mx.array:
    input_dtype = gate.dtype
    gate = gate.astype(mx.float32) * scale
    up = up.astype(mx.float32) * scale
    gate_capped = mx.tanh(gate / gate_softcap) * gate_softcap
    up_capped = mx.tanh(up / up_softcap) * up_softcap
    return (gate_capped * mx.sigmoid(gate) * up_capped).astype(input_dtype)


@mx.compile
def _fast_sconv4_step(x_new: mx.array, state: mx.array, w: mx.array) -> tuple[mx.array, mx.array]:
    # x_new: [B, 1, C], state: [B, 3, C], w: [4, C] (bf16)
    y = state[:, 0:1, :] * w[0] + state[:, 1:2, :] * w[1] + state[:, 2:3, :] * w[2] + x_new * w[3]
    out = (y.astype(mx.float32) + x_new.astype(mx.float32)) * _INV_SQRT_5
    window = mx.concatenate([state, x_new], axis=1)
    return out.astype(x_new.dtype), window


@mx.compile
def _fused_mg_batched(h_in: mx.array, m_in: mx.array, wd: mx.array, wu: mx.array) -> mx.array:
    """Fused batched BF16 MessageGate for 3 QKV gates.
    h_in: [B, L, G, D] f32, m_in: [B, L, G, D] f32, wd: [G, rank, 2D] bf16, wu: [G, 2D, rank] bf16.
    """
    hn = mx.fast.rms_norm(h_in, None, 1e-6)
    mn = mx.fast.rms_norm(m_in, None, 1e-6)
    st = mx.concatenate([hn, mn], axis=-1).astype(mx.bfloat16)
    low = st[..., None, :] @ wd.swapaxes(-1, -2)
    fg = (low @ wu.swapaxes(-1, -2)).squeeze(-2).astype(mx.float32)
    f, g = mx.split(fg, 2, axis=-1)
    return (1.0 - mx.tanh(f)) * h_in + mx.tanh(g) * m_in


@mx.compile
def _fused_mg_single(h_in: mx.array, m_in: mx.array, wd: mx.array, wu: mx.array) -> mx.array:
    hn = mx.fast.rms_norm(h_in, None, 1e-6)
    mn = mx.fast.rms_norm(m_in, None, 1e-6)
    st = mx.concatenate([hn, mn], axis=-1).astype(mx.bfloat16)
    low = st @ wd.T
    fg = (low @ wu.T).astype(mx.float32)
    f, g = mx.split(fg, 2, axis=-1)
    return (1.0 - mx.tanh(f)) * h_in + mx.tanh(g) * m_in


@partial(mx.compile, shapeless=True)
def _gate_and_cast(attn_output: mx.array, gate: mx.array) -> mx.array:
    out = attn_output.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))
    return out.astype(gate.dtype)


class L2Clip(nn.Module):
    def __init__(self, threshold: float):
        super().__init__()
        self.threshold = threshold

    def __call__(self, hidden_states: mx.array) -> mx.array:
        return _l2_clip(hidden_states, 1.0, self.threshold)


class ScaledL2Clip(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, threshold: float):
        super().__init__()
        self.threshold = threshold
        self.scale = mx.ones((num_heads, head_dim))

    def __call__(self, hidden_states: mx.array) -> mx.array:
        return _l2_clip(hidden_states, self.scale, self.threshold)


class RelativeLogits(nn.Module):
    def __init__(self, d_rel: int, rel_extent: int):
        super().__init__()
        self.proj = mx.zeros((d_rel, rel_extent))

    def __call__(self, relative_states: mx.array) -> mx.array:
        return relative_states @ self.proj.astype(relative_states.dtype)


def _conv_input(
    hidden_states: mx.array,
    conv_state: mx.array | None,
    conv_mask: mx.array | None,
    kernel_size: int,
) -> mx.array:
    if conv_mask is not None:
        hidden_states = mx.where(conv_mask[..., None], hidden_states, 0)
    if conv_state is None:
        shape = (hidden_states.shape[0], kernel_size - 1, hidden_states.shape[-1])
        conv_state = mx.zeros(shape, hidden_states.dtype)
    return mx.concatenate([conv_state, hidden_states], axis=1)


def _conv_state(window: mx.array, lengths: mx.array | None, n: int) -> mx.array:
    if lengths is None:
        return window[:, -n:, :]
    ends = mx.clip(lengths, 0, window.shape[1] - n)
    pos = (ends[:, None] + mx.arange(n))[..., None]
    return mx.take_along_axis(window, pos, axis=1)


class ShortConvolution(nn.Module):
    def __init__(self, dims: int, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv1d = nn.Conv1d(dims, dims, kernel_size, groups=dims, bias=False)
        self._w_fast: mx.array | None = None

    def prepare_fast(self):
        # conv1d.weight is [C, K, 1] -> [K, C]
        self._w_fast = self.conv1d.weight.squeeze(-1).T
        mx.eval(self._w_fast)

    def __call__(
        self,
        hidden_states: mx.array,
        conv_state: mx.array | None,
        conv_mask: mx.array | None,
    ) -> tuple[mx.array, mx.array]:
        K = self.kernel_size
        L = hidden_states.shape[1]
        if (
            1 <= L <= 16
            and conv_mask is None
            and conv_state is not None
            and K == 4
            and self._w_fast is not None
            and _use_kernels()
        ):
            return fused_sconv4_step(hidden_states, conv_state, self._w_fast)
        if (
            L == 1
            and conv_mask is None
            and conv_state is not None
            and K == 4
            and self._w_fast is not None
        ):
            return _fast_sconv4_step(hidden_states, conv_state, self._w_fast)
        residual = hidden_states.astype(mx.float32)
        window = _conv_input(hidden_states, conv_state, conv_mask, K)
        out = self.conv1d(window.astype(self.conv1d.weight.dtype))
        out = (out.astype(mx.float32) + residual) / math.sqrt(K + 1)
        return out.astype(hidden_states.dtype), window


class DynamicShortConvolution(nn.Module):
    def __init__(self, dims: int, input_dims: int, num_heads: int, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.num_heads = num_heads
        self.static_weight = mx.zeros((kernel_size, dims))
        self.weight_proj = nn.Linear(input_dims, num_heads * kernel_size, bias=False)

    def __call__(
        self,
        hidden_states: mx.array,
        dynamic_input: mx.array,
        conv_state: mx.array | None,
        conv_mask: mx.array | None,
    ) -> tuple[mx.array, mx.array]:
        B, L, C = hidden_states.shape
        K, H = self.kernel_size, self.num_heads
        dynamic_weights = self.weight_proj(dynamic_input).astype(mx.float32)
        dynamic_weights = dynamic_weights.reshape(B, L, H, 1, K)
        static_weights = self.static_weight.astype(mx.float32).T.reshape(H, -1, K)
        weights = static_weights + dynamic_weights

        window = _conv_input(hidden_states, conv_state, conv_mask, K)
        windows = mx.stack(
            [window[:, K - 1 - lag : K - 1 - lag + L] for lag in range(K)], axis=-1
        )
        windows = windows.reshape(B, L, H, -1, K)
        out = (windows * weights).sum(axis=-1).reshape(B, L, C)
        out = (out + hidden_states.astype(mx.float32)) / math.sqrt(2 * K + 1)
        return out.astype(hidden_states.dtype), window


def _positions(offset, length: int) -> mx.array:
    pos = mx.arange(length)
    if isinstance(offset, mx.array):
        return offset[:, None] + pos
    return pos + offset


def _key_positions(cache: Any, num_keys: int, num_queries: int, end) -> mx.array:
    k = mx.arange(num_keys)
    if num_queries == 1 and isinstance(cache, (RotatingKVCache, BatchRotatingKVCache)):
        k = (k - cache._idx) % num_keys
    if isinstance(end, mx.array):
        return (end - num_keys)[:, None] + k
    return k + (end - num_keys)


def _attention_reference(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    position_bias: mx.array,
    sinks: mx.array,
    *,
    scale: float,
    window: int,
    query_positions: mx.array,
    key_positions: mx.array,
    log_mass: mx.array | None = None,
) -> mx.array:
    B, Hq, L, D = query.shape
    Hkv, S = key.shape[1], key.shape[2]
    R = position_bias.shape[-1]
    distance = query_positions[..., :, None] - key_positions[..., None, :]
    visible = (distance >= 0) & (key_positions[..., None, :] >= 0)
    if window:
        visible = visible & (distance < window)
    if distance.ndim == 3:
        distance, visible = distance[:, None], visible[:, None]
    bias = mx.take_along_axis(
        position_bias.transpose(0, 2, 1, 3),
        mx.broadcast_to(mx.clip(distance, 0, R - 1), (B, Hq, L, S)),
        axis=-1,
    )
    bias = mx.where(distance < R, bias.astype(mx.float32), 0.0)
    attention_mask = mx.where(visible, bias, -mx.inf).reshape(B, Hkv, -1, L, S)
    if log_mass is not None:
        lm = log_mass.astype(mx.float32)[:, :, None, None, :]
        attention_mask = mx.where(mx.isfinite(attention_mask) & mx.isfinite(lm), attention_mask + lm, -mx.inf)

    query = query.astype(mx.float32).reshape(B, Hkv, -1, L, D)
    key = key.astype(mx.float32)[:, :, None]
    attn_weights = (query @ key.swapaxes(-1, -2)) * scale + attention_mask
    sinks = sinks.astype(mx.float32).transpose(0, 2, 1).reshape(B, Hkv, -1, L, 1)
    combined_logits = mx.concatenate([attn_weights, sinks], axis=-1)
    attn_weights = mx.softmax(combined_logits, axis=-1)[..., :S]
    attn_output = attn_weights.astype(value.dtype) @ value[:, :, None]
    return attn_output.reshape(B, Hq, L, D).transpose(0, 2, 1, 3)


def _dequant_linear_weight(lin: nn.Module) -> mx.array:
    if isinstance(lin, nn.QuantizedLinear):
        return mx.dequantize(
            lin.weight, lin.scales, lin.biases, group_size=lin.group_size, bits=lin.bits, dtype=mx.bfloat16
        )
    return lin.weight.astype(mx.bfloat16)


class Attention(nn.Module):
    def __init__(self, args: TextArgs, *, sliding: bool):
        super().__init__()
        if sliding:
            self.num_heads = args.swa_num_attention_heads
            self.num_key_value_heads = args.swa_num_key_value_heads
            self.head_dim = args.swa_head_dim
            self.sliding_window = args.sliding_window_size
            rel_extent = args.sliding_window_size
        else:
            self.num_heads = args.num_attention_heads
            self.num_key_value_heads = args.num_key_value_heads
            self.head_dim = args.head_dim
            self.sliding_window = 0
            rel_extent = args.rel_extent
        self.scaling = self.head_dim**-0.5

        dim = args.hidden_size
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_key_value_heads * self.head_dim
        self.r_dim = self.num_heads * args.d_rel
        self.q_proj = nn.Linear(dim, self.q_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.kv_dim, bias=False)
        self.r_proj = nn.Linear(dim, self.r_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, dim, bias=False)
        self.gate_proj = nn.Linear(dim, self.q_dim, bias=False)
        self.sink_proj = nn.Linear(dim, self.num_heads, bias=False)
        self.rel_logits_proj = RelativeLogits(args.d_rel, rel_extent)
        self.q_l2_clip = ScaledL2Clip(
            self.num_heads, self.head_dim, args.qk_l2_clip_threshold
        )
        self.k_l2_clip = L2Clip(args.qk_l2_clip_threshold)
        self.rel_l2_clip = ScaledL2Clip(
            self.num_heads, args.d_rel, args.rel_l2_clip_threshold
        )
        self.eps = args.rms_norm_eps
        # Optional fused projections (populated by fuse_projections())
        self._qrg_proj: nn.Module | None = None
        self._qkvrg_proj: nn.Module | None = None
        self._kv_proj: nn.Module | None = None
        self._sinks_fused: bool = False

    def fuse_projections(
        self,
        *,
        quant_bits: int | None = None,
        group_size: int = 64,
        include_kv_all: bool = False,
        need_separate_qrg: bool = True,
    ):
        """Fuse q_proj + r_proj + gate_proj + sink_proj (+ k_proj + v_proj when same input) and free dead weights."""
        wq = _dequant_linear_weight(self.q_proj)
        wr = _dequant_linear_weight(self.r_proj)
        wg = _dequant_linear_weight(self.gate_proj)
        ws = _dequant_linear_weight(self.sink_proj)
        if need_separate_qrg:
            w_qrg = mx.concatenate([wq, wr, wg, ws], axis=0)
            lin_qrg = nn.Linear(w_qrg.shape[1], w_qrg.shape[0], bias=False)
            lin_qrg.weight = w_qrg
            if quant_bits is not None:
                lin_qrg = nn.QuantizedLinear.from_linear(lin_qrg, group_size=group_size, bits=quant_bits)
            self._qrg_proj = lin_qrg

        if include_kv_all:
            wk = _dequant_linear_weight(self.k_proj)
            wv = _dequant_linear_weight(self.v_proj)
            w_all = mx.concatenate([wq, wk, wv, wr, wg, ws], axis=0)
            lin_all = nn.Linear(w_all.shape[1], w_all.shape[0], bias=False)
            lin_all.weight = w_all
            if quant_bits is not None:
                lin_all = nn.QuantizedLinear.from_linear(lin_all, group_size=group_size, bits=quant_bits)
            self._qkvrg_proj = lin_all

        self._sinks_fused = True
        if self._qrg_proj is not None:
            mx.eval(self._qrg_proj.parameters())
        if self._qkvrg_proj is not None:
            mx.eval(self._qkvrg_proj.parameters())
        # Free dead unfused projections to save GPU unified RAM
        self.q_proj = None
        self.r_proj = None
        self.gate_proj = None
        self.sink_proj = None
        if include_kv_all and not need_separate_qrg:
            self.k_proj = None
            self.v_proj = None

    def _attend(
        self,
        hidden_states: mx.array,
        query_states: mx.array,
        key_states: mx.array,
        value_states: mx.array,
        relative_states: mx.array,
        gate: mx.array,
        cache: Any | None,
        tau: mx.array | None = None,
        sinks: mx.array | None = None,
        probe: dict | None = None,
        probe_key: str | None = None,
    ) -> mx.array:
        B, L, _ = hidden_states.shape
        if sinks is None:
            sinks = self.sink_proj(hidden_states)

        query_states = query_states.reshape(B, L, self.num_heads, -1)
        key_states = key_states.reshape(B, L, self.num_key_value_heads, -1)
        value_states = value_states.reshape(B, L, self.num_key_value_heads, -1)
        relative_states = relative_states.reshape(B, L, self.num_heads, -1)
        query_states = self.q_l2_clip(query_states)
        key_states = self.k_l2_clip(key_states)
        value_states = unweighted_rms_norm(
            value_states.astype(mx.float32), self.eps
        ).astype(value_states.dtype)
        relative_states = self.rel_l2_clip(relative_states)
        if tau is not None:
            query_states = (query_states.astype(mx.float32) * tau).astype(
                query_states.dtype
            )
            relative_states = (relative_states.astype(mx.float32) * tau).astype(
                relative_states.dtype
            )
        position_bias = self.rel_logits_proj(relative_states)

        query_states = query_states.transpose(0, 2, 1, 3)
        key_states = key_states.transpose(0, 2, 1, 3)
        value_states = value_states.transpose(0, 2, 1, 3)

        if probe is not None and probe_key is not None:
            probe.setdefault("kv", {})[probe_key] = (key_states, value_states)

        if isinstance(cache, QuantRotatingKVCache):
            if L <= 16 and _use_kernels() and query_states.dtype == mx.bfloat16:
                cache.update(key_states, value_states)
                attn_output = cache.attend_decode(
                    query_states, position_bias, sinks, scale=self.scaling
                )
            else:
                k_prev, v_prev = cache.fetch_temporal_prev(query_states.dtype)
                cache.update(key_states, value_states)
                if k_prev is not None:
                    k_full = mx.concatenate([k_prev, key_states], axis=2)
                    v_full = mx.concatenate([v_prev, value_states], axis=2)
                else:
                    k_full, v_full = key_states, value_states
                attn_output = self._attention(
                    query_states, k_full, v_full, position_bias, sinks, cache
                )
        elif isinstance(cache, ConvexHierarchicalKVCache):
            attn_output = self._attend_convex(
                query_states, key_states, value_states, position_bias, sinks, cache
            )
        elif isinstance(cache, (HadamardQuantKVCache, SinkWindowQuantKVCache)):
            cache.update(key_states, value_states)
            if L <= 16 and _use_kernels() and query_states.dtype == mx.bfloat16:
                attn_output = cache.attend_decode(
                    query_states, position_bias, sinks, scale=self.scaling
                )
            else:
                k_deq, v_deq = cache.fetch_dequantized(query_states.dtype)
                attn_output = self._attention(
                    query_states, k_deq, v_deq, position_bias, sinks, cache
                )
        else:
            if cache is not None:
                key_states, value_states = cache.update_and_fetch(key_states, value_states)
            attn_output = self._attention(
                query_states, key_states, value_states, position_bias, sinks, cache
            )

        attn_output = _gate_and_cast(attn_output.reshape(B, L, -1), gate)
        return self.o_proj(attn_output)

    def _attend_convex(
        self,
        query: mx.array,
        key: mx.array,
        value: mx.array,
        position_bias: mx.array,
        sinks: mx.array,
        cache: ConvexHierarchicalKVCache,
    ) -> mx.array:
        B, _, L, _ = query.shape
        prev_off = int(cache.offset)
        if L <= cache.recent_window:
            cache.update(key, value)
            pos_a = cache.slot_positions()
            s_act = cache.active_slots
            use_fused = (
                L <= 32
                and (query.shape[-1] % 32 == 0)
                and cache._active_k is not None
                and cache._active_k.dtype == query.dtype
                and os.environ.get("APEX_CONVEX_METAL_KERNEL", "1") != "0"
            )
            if use_fused:
                return convex_relative_decode_attention(
                    query,
                    cache._active_k,
                    cache._active_v,
                    cache._active_log_mass,
                    pos_a,
                    position_bias,
                    sinks,
                    scale=self.scaling,
                    q_start_pos=cache.offset - L,
                    num_slots=s_act,
                    window=self.sliding_window,
                )
            k_a, v_a, lm_a = cache.fetch_with_log_mass()
            q_pos = _positions(cache.offset - L, L)
            return _attention_reference(
                query,
                k_a,
                v_a,
                position_bias,
                sinks,
                scale=self.scaling,
                window=self.sliding_window,
                query_positions=q_pos,
                key_positions=pos_a,
                log_mass=lm_a,
            )
        if prev_off > 0:
            k_prev, v_prev, lm_prev = cache.fetch_with_log_mass()
            pos_prev = cache.slot_positions()
            k_cat = mx.concatenate([k_prev, key], axis=2)
            v_cat = mx.concatenate([v_prev, value], axis=2)
            lm_cat = mx.concatenate(
                [lm_prev, mx.zeros((B, key.shape[1], L), dtype=mx.float32)], axis=2
            )
            pos_cat = mx.concatenate([pos_prev, _positions(prev_off, L)], axis=0)
        else:
            k_cat, v_cat = key, value
            lm_cat = mx.zeros((B, key.shape[1], L), dtype=mx.float32)
            pos_cat = _positions(0, L)
        out = _attention_reference(
            query,
            k_cat,
            v_cat,
            position_bias,
            sinks,
            scale=self.scaling,
            window=self.sliding_window,
            query_positions=_positions(prev_off, L),
            key_positions=pos_cat,
            log_mass=lm_cat,
        )
        cache.update(key, value)
        return out

    def _attention(self, query, key, value, position_bias, sinks, cache) -> mx.array:
        B, _, L, _ = query.shape
        S = key.shape[2]
        end = cache.offset if cache is not None else L
        bf16 = query.dtype == key.dtype == value.dtype == mx.bfloat16
        if _use_kernels() and bf16:
            if L <= 16 and not isinstance(end, mx.array):
                rot_idx = -1
                if L == 1 and isinstance(cache, RotatingKVCache):
                    rot_idx = int(cache._idx)
                return relative_decode_attention(
                    query,
                    key,
                    value,
                    position_bias,
                    sinks,
                    scale=self.scaling,
                    window=self.sliding_window,
                    end_pos=int(end),
                    rot_idx=rot_idx,
                )
            if L > 1:
                key_start = mx.broadcast_to(S - end, (B,))
                return relative_attention(
                    query,
                    key,
                    value,
                    position_bias,
                    sinks,
                    scale=self.scaling,
                    window=self.sliding_window,
                    key_start=key_start,
                )

        query_positions = _positions(end - L, L)
        key_positions = _key_positions(cache, S, L, end)
        return _attention_reference(
            query,
            key,
            value,
            position_bias,
            sinks,
            scale=self.scaling,
            window=self.sliding_window,
            query_positions=query_positions,
            key_positions=key_positions,
        )


class SlidingAttention(Attention):
    def __init__(self, args: TextArgs):
        super().__init__(args, sliding=True)
        dims = self.num_key_value_heads * self.head_dim
        self.k_sconv = ShortConvolution(dims, args.sconv_kernel_size)
        self.v_sconv = ShortConvolution(dims, args.sconv_kernel_size)

    def __call__(
        self,
        hidden_states: mx.array,
        key_hidden_states: mx.array,
        value_hidden_states: mx.array,
        *,
        cache: Any | None,
        conv_states: list,
        conv_mask: mx.array | None,
        same_qkv_input: bool = False,
        probe: dict | None = None,
        probe_key: str | None = None,
        conv_rollbacks: list | None = None,
    ) -> mx.array:
        kv_cache = cache[0] if cache is not None else None
        sinks = None
        if same_qkv_input and self._qkvrg_proj is not None:
            packed = self._qkvrg_proj(hidden_states)
            q_end = self.q_dim
            k_end = q_end + self.kv_dim
            v_end = k_end + self.kv_dim
            r_end = v_end + self.r_dim
            g_end = r_end + self.q_dim
            q_st = packed[..., :q_end]
            k_raw = packed[..., q_end:k_end]
            v_raw = packed[..., k_end:v_end]
            r_st = packed[..., v_end:r_end]
            gate = packed[..., r_end:g_end]
            if self._sinks_fused:
                sinks = packed[..., g_end:]
        else:
            if self._qrg_proj is not None:
                packed = self._qrg_proj(hidden_states)
                q_end = self.q_dim
                r_end = q_end + self.r_dim
                g_end = r_end + self.q_dim
                q_st = packed[..., :q_end]
                r_st = packed[..., q_end:r_end]
                gate = packed[..., r_end:g_end]
                if self._sinks_fused:
                    sinks = packed[..., g_end:]
            else:
                q_st = self.q_proj(hidden_states)
                r_st = self.r_proj(hidden_states)
                gate = self.gate_proj(hidden_states)
            k_raw = self.k_proj(key_hidden_states)
            v_raw = self.v_proj(value_hidden_states)

        L = hidden_states.shape[1]
        if (
            1 <= L <= 16
            and conv_mask is None
            and conv_states[0] is not None
            and conv_states[1] is not None
            and self.k_sconv._w_fast is not None
            and probe is None
            and _use_kernels()
        ):
            if conv_rollbacks is not None:
                conv_rollbacks[0] = (conv_states[0], k_raw)
                conv_rollbacks[1] = (conv_states[1], v_raw)
            q_out, k_out, v_out, r_out, new_ks, new_vs = fused_sliding_qkv_prepare(
                q_st,
                k_raw,
                v_raw,
                r_st,
                conv_states[0],
                conv_states[1],
                self.k_sconv._w_fast,
                self.v_sconv._w_fast,
                self.q_l2_clip.scale,
                self.rel_l2_clip.scale,
                qk_thresh=self.q_l2_clip.threshold,
                rel_thresh=self.rel_l2_clip.threshold,
                eps=self.eps,
            )
            conv_states[0] = new_ks
            conv_states[1] = new_vs
            if sinks is None:
                sinks = self.sink_proj(hidden_states)
            position_bias = self.rel_logits_proj(r_out)
            if isinstance(kv_cache, PooledQuantKVCache):
                attn_output = kv_cache.update_and_attend_batched(
                    q_out, k_out, v_out, position_bias, sinks, scale=self.scaling
                )
            elif isinstance(kv_cache, QuantRotatingKVCache):
                kv_cache.update(k_out, v_out)
                attn_output = kv_cache.attend_decode(
                    q_out, position_bias, sinks, scale=self.scaling
                )
            else:
                if kv_cache is not None:
                    k_out, v_out = kv_cache.update_and_fetch(k_out, v_out)
                attn_output = self._attention(q_out, k_out, v_out, position_bias, sinks, kv_cache)
            B = hidden_states.shape[0]
            attn_output = _gate_and_cast(attn_output.reshape(B, L, -1), gate)
            return self.o_proj(attn_output)

        if conv_rollbacks is not None:
            conv_rollbacks[0] = (conv_states[0], k_raw) if conv_states[0] is not None else None
            conv_rollbacks[1] = (conv_states[1], v_raw) if conv_states[1] is not None else None
        key_states, conv_states[0] = self.k_sconv(k_raw, conv_states[0], conv_mask)
        value_states, conv_states[1] = self.v_sconv(v_raw, conv_states[1], conv_mask)
        if conv_rollbacks is not None:
            if conv_rollbacks[0] is None:
                conv_rollbacks[0] = conv_states[0]
            if conv_rollbacks[1] is None:
                conv_rollbacks[1] = conv_states[1]
        return self._attend(
            hidden_states,
            q_st,
            key_states,
            value_states,
            r_st,
            gate,
            kv_cache,
            sinks=sinks,
            probe=probe,
            probe_key=probe_key,
        )


class FullAttention(Attention):
    def __init__(self, args: TextArgs):
        super().__init__(args, sliding=False)
        dims = self.num_key_value_heads * self.head_dim
        conv_args = (args.hidden_size, self.num_key_value_heads, args.sconv_kernel_size)
        self.k_sconv = DynamicShortConvolution(dims, *conv_args)
        self.v_sconv = DynamicShortConvolution(dims, *conv_args)
        self.log_scaling_n_floor = args.log_scaling_n_floor
        self.log_scaling_alpha = args.log_scaling_alpha
        self._kw_proj: nn.Module | None = None
        self._vw_proj: nn.Module | None = None

    def fuse_kv_dynamic(self, *, quant_bits: int | None = None, group_size: int = 64):
        """Fuse k_proj + k_sconv.weight_proj and v_proj + v_sconv.weight_proj (saves 16 dispatches/step)."""
        wk = _dequant_linear_weight(self.k_proj)
        wk_dyn = _dequant_linear_weight(self.k_sconv.weight_proj)
        w_kw = mx.concatenate([wk, wk_dyn], axis=0)
        lin_kw = nn.Linear(w_kw.shape[1], w_kw.shape[0], bias=False)
        lin_kw.weight = w_kw
        if quant_bits is not None:
            lin_kw = nn.QuantizedLinear.from_linear(lin_kw, group_size=group_size, bits=quant_bits)
        self._kw_proj = lin_kw

        wv = _dequant_linear_weight(self.v_proj)
        wv_dyn = _dequant_linear_weight(self.v_sconv.weight_proj)
        w_vw = mx.concatenate([wv, wv_dyn], axis=0)
        lin_vw = nn.Linear(w_vw.shape[1], w_vw.shape[0], bias=False)
        lin_vw.weight = w_vw
        if quant_bits is not None:
            lin_vw = nn.QuantizedLinear.from_linear(lin_vw, group_size=group_size, bits=quant_bits)
        self._vw_proj = lin_vw
        mx.eval(self._kw_proj.parameters(), self._vw_proj.parameters())

        self.k_proj = None
        self.v_proj = None
        self.k_sconv.weight_proj = None
        self.v_sconv.weight_proj = None

    def __call__(
        self,
        hidden_states: mx.array,
        key_hidden_states: mx.array,
        value_hidden_states: mx.array,
        *,
        cache: Any | None,
        conv_states: list,
        conv_mask: mx.array | None,
        same_qkv_input: bool = False,
        probe: dict | None = None,
        probe_key: str | None = None,
        conv_rollbacks: list | None = None,
    ) -> mx.array:
        kv_cache = cache[0] if cache is not None else None
        sinks = None
        if self._qrg_proj is not None:
            packed = self._qrg_proj(hidden_states)
            q_end = self.q_dim
            r_end = q_end + self.r_dim
            g_end = r_end + self.q_dim
            q_st = packed[..., :q_end]
            r_st = packed[..., q_end:r_end]
            gate = packed[..., r_end:g_end]
            if self._sinks_fused:
                sinks = packed[..., g_end:]
        else:
            q_st = self.q_proj(hidden_states)
            r_st = self.r_proj(hidden_states)
            gate = self.gate_proj(hidden_states)

        if self._kw_proj is not None:
            pk = self._kw_proj(key_hidden_states)
            pv = self._vw_proj(value_hidden_states)
            k_raw = pk[..., : self.kv_dim]
            k_dyn = pk[..., self.kv_dim :]
            v_raw = pv[..., : self.kv_dim]
            v_dyn = pv[..., self.kv_dim :]
        else:
            k_raw = self.k_proj(key_hidden_states)
            k_dyn = self.k_sconv.weight_proj(key_hidden_states)
            v_raw = self.v_proj(value_hidden_states)
            v_dyn = self.v_sconv.weight_proj(value_hidden_states)

        B, L, _ = hidden_states.shape
        offset = kv_cache.offset if kv_cache is not None else 0
        position_ids = _positions(offset, L).astype(mx.float32)
        tau = 1.0 + self.log_scaling_alpha * mx.log(
            mx.maximum((position_ids + 1) / self.log_scaling_n_floor, 1.0)
        )

        if (
            1 <= L <= 16
            and conv_mask is None
            and conv_states[0] is not None
            and conv_states[1] is not None
            and probe is None
            and _use_kernels()
        ):
            if conv_rollbacks is not None:
                conv_rollbacks[0] = (conv_states[0], k_raw)
                conv_rollbacks[1] = (conv_states[1], v_raw)
            q_out, k_out, v_out, r_out, new_ks, new_vs = fused_full_qkv_prepare(
                q_st,
                k_raw,
                v_raw,
                r_st,
                k_dyn,
                v_dyn,
                conv_states[0],
                conv_states[1],
                self.k_sconv.static_weight,
                self.v_sconv.static_weight,
                self.q_l2_clip.scale,
                self.rel_l2_clip.scale,
                tau,
                qk_thresh=self.q_l2_clip.threshold,
                rel_thresh=self.rel_l2_clip.threshold,
                eps=self.eps,
            )
            conv_states[0] = new_ks
            conv_states[1] = new_vs
            if sinks is None:
                sinks = self.sink_proj(hidden_states)
            position_bias = self.rel_logits_proj(r_out)
            if isinstance(kv_cache, PooledQuantKVCache):
                attn_output = kv_cache.update_and_attend_batched(
                    q_out, k_out, v_out, position_bias, sinks, scale=self.scaling
                )
            elif isinstance(kv_cache, ConvexHierarchicalKVCache):
                attn_output = self._attend_convex(
                    q_out, k_out, v_out, position_bias, sinks, kv_cache
                )
            elif isinstance(kv_cache, (HadamardQuantKVCache, SinkWindowQuantKVCache)):
                kv_cache.update(k_out, v_out)
                if q_out.dtype == mx.bfloat16:
                    attn_output = kv_cache.attend_decode(
                        q_out, position_bias, sinks, scale=self.scaling
                    )
                else:
                    k_deq, v_deq = kv_cache.fetch_dequantized(q_out.dtype)
                    attn_output = self._attention(q_out, k_deq, v_deq, position_bias, sinks, kv_cache)
            else:
                if kv_cache is not None:
                    k_out, v_out = kv_cache.update_and_fetch(k_out, v_out)
                attn_output = self._attention(q_out, k_out, v_out, position_bias, sinks, kv_cache)
            attn_output = _gate_and_cast(attn_output.reshape(B, L, -1), gate)
            return self.o_proj(attn_output)

        # Prefill / general path (uses precomputed k_dyn, v_dyn cleanly)
        def _dyn_conv_apply(sconv: DynamicShortConvolution, raw: mx.array, dyn: mx.array, st):
            K, H = sconv.kernel_size, sconv.num_heads
            dw = dyn.astype(mx.float32).reshape(B, L, H, 1, K)
            sw = sconv.static_weight.astype(mx.float32).T.reshape(H, -1, K)
            w = sw + dw
            win = _conv_input(raw, st, conv_mask, K)
            wins = mx.stack([win[:, K - 1 - lag : K - 1 - lag + L] for lag in range(K)], axis=-1)
            wins = wins.reshape(B, L, H, -1, K)
            out = (wins * w).sum(axis=-1).reshape(B, L, raw.shape[-1])
            out = (out + raw.astype(mx.float32)) / math.sqrt(2 * K + 1)
            return out.astype(raw.dtype), win

        key_states, conv_states[0] = _dyn_conv_apply(self.k_sconv, k_raw, k_dyn, conv_states[0])
        value_states, conv_states[1] = _dyn_conv_apply(self.v_sconv, v_raw, v_dyn, conv_states[1])
        if conv_rollbacks is not None:
            conv_rollbacks[0] = conv_states[0]
            conv_rollbacks[1] = conv_states[1]

        return self._attend(
            hidden_states,
            q_st,
            key_states,
            value_states,
            r_st,
            gate,
            kv_cache,
            tau=tau[..., None, None],
            sinks=sinks,
            probe=probe,
            probe_key=probe_key,
        )


class NativeQuantizedSwitchLinear(nn.Module):
    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        num_experts: int,
        *,
        mode: str = "nvfp4",
        group_size: int = 16,
        bits: int = 4,
    ):
        super().__init__()
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.num_experts = num_experts
        self.mode = mode
        self.group_size = group_size
        self.bits = bits
        self.weight = mx.zeros((1,), dtype=mx.uint32)
        self.scales = mx.zeros((1,), dtype=mx.uint8)
        if mode == "nvfp4":
            self.expert_scale = mx.ones((num_experts,), dtype=mx.float32)
        else:
            self.expert_scale = None
        self.biases: mx.array | None = None

    def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False) -> mx.array:
        return mx.gather_qmm(
            x,
            self.weight,
            self.scales,
            self.biases,
            rhs_indices=indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            sorted_indices=sorted_indices,
        )


class Experts(nn.Module):
    def __init__(self, args: TextArgs, *, quant_mode: str = "nvfp4"):
        super().__init__()
        dims, hidden = args.hidden_size, args.intermediate_size
        num_experts = args.n_routed_experts
        gs = 16 if quant_mode == "nvfp4" else (32 if quant_mode == "mxfp8" else 64)
        bits = 4 if quant_mode in ("nvfp4", "affine4") else 8
        mode = "affine" if quant_mode.startswith("affine") else quant_mode
        self.gate_up_proj = NativeQuantizedSwitchLinear(
            dims, 2 * hidden, num_experts, mode=mode, group_size=gs, bits=bits
        )
        self.down_proj = NativeQuantizedSwitchLinear(
            hidden, dims, num_experts, mode=mode, group_size=gs, bits=bits
        )
        self.gate_softcap = args.mlp_gate_softcap
        self.up_softcap = args.mlp_up_softcap
        self.enable_m5_pad64: bool = _IS_M5_NAX

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        routing_weights: mx.array,
        *,
        dummy_expert: mx.array | None = None,
    ) -> mx.array:
        # Hardware-aware Apple M5+ MLX gather_qmm NAX fast-path:
        # - Disabled on M1-M4 (`_IS_M5_NAX=False`), avoiding 1.96x non-NAX dummy padding slowdown.
        # - On M5+ NAX (`24 <= M < 64`), dispatches NAX tensor-core qmm (up to 4.74x faster at 8L+DFlash2).
        # - Lossless pad64 dummy fix (KL=0): pad dummy rows with an already-active expert (`dummy_expert` or
        #   `inf[0, 0]`) instead of expert 0 so `gather_qmm` never loads an unrequested expert 0 from DRAM.
        orig_shape = x.shape[:-1]
        M = 1
        for s in orig_shape:
            M *= s
        padded = self.enable_m5_pad64 and (24 <= M < 64)
        if padded:
            pad = 64 - M
            xf = x.reshape(M, x.shape[-1])
            inf = indices.reshape(M, indices.shape[-1])
            rwf = routing_weights.reshape(M, routing_weights.shape[-1])
            pad_e = dummy_expert.astype(indices.dtype) if dummy_expert is not None else inf[:1, :1]
            pad_idx = mx.broadcast_to(pad_e.reshape(1, 1), (pad, indices.shape[-1]))
            x = mx.concatenate([xf, mx.zeros((pad, x.shape[-1]), dtype=x.dtype)], axis=0)[None, :, :]
            indices = mx.concatenate([inf, pad_idx], axis=0)[None, :, :]
            routing_weights = mx.concatenate([rwf, mx.zeros((pad, routing_weights.shape[-1]), dtype=routing_weights.dtype)], axis=0)[None, :, :]

        x = mx.expand_dims(x, (-2, -3))
        indices = mx.stop_gradient(indices)
        do_sort = indices.size >= 16
        idx, inv_order = indices, None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, indices)
        gate_up = self.gate_up_proj(x, idx, sorted_indices=do_sort)
        w13_scale = self.gate_up_proj.expert_scale
        if w13_scale is not None:
            sc = w13_scale[idx]
            while sc.ndim < gate_up.ndim:
                sc = mx.expand_dims(sc, -1)
            x = _softcapped_swiglu_scaled(
                gate_up[..., 0::2], gate_up[..., 1::2], sc, self.gate_softcap, self.up_softcap
            )
        else:
            x = _softcapped_swiglu(
                gate_up[..., 0::2], gate_up[..., 1::2], self.gate_softcap, self.up_softcap
            )
        x = self.down_proj(x, idx, sorted_indices=do_sort)
        if do_sort:
            x = _scatter_unsort(x, inv_order, indices.shape)
        x = x.squeeze(-2)
        w2_scale = self.down_proj.expert_scale
        if w2_scale is not None:
            routing_weights = routing_weights * w2_scale[indices]
        out = (x.astype(mx.float32) * routing_weights[..., None]).sum(axis=-2)
        if padded:
            return out[0, :M, :].reshape(*orig_shape, -1)
        return out


class TopKRouter(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.top_k = args.num_experts_per_tok
        self.routed_scaling_factor = args.route_scale
        num_experts, dims = args.n_routed_experts, args.hidden_size
        self.weight = mx.zeros((num_experts, dims), dtype=mx.float32)
        self.e_score_correction_bias = mx.zeros((num_experts,), dtype=mx.float32)

    def __call__(
        self,
        hidden_states: mx.array,
        *,
        top_k: int | None = None,
        bias_override: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        num_e = self.weight.shape[0]
        k = min(self.top_k if top_k is None else top_k, num_e)
        logits = hidden_states.astype(mx.float32) @ self.weight.T
        eff_bias = self.e_score_correction_bias if bias_override is None else (self.e_score_correction_bias + bias_override)
        if _use_kernels() and expert_routing is not None and eff_bias.ndim == 1:
            return expert_routing(
                logits,
                eff_bias,
                top_k=k,
                multiplier=1.0,
                score_eps=_ROUTER_SCORE_EPS,
                route_scale=self.routed_scaling_factor,
            )
        scores = mx.sigmoid(logits)
        biased = scores + eff_bias
        indices = mx.stop_gradient(mx.argpartition(-biased, kth=k - 1, axis=-1)[..., :k])
        weights = mx.take_along_axis(scores, indices, axis=-1)
        weights = weights / (weights.sum(axis=-1, keepdims=True) + _ROUTER_SCORE_EPS)
        return indices, weights * self.routed_scaling_factor


class SparseMoeBlock(nn.Module):
    def __init__(self, args: TextArgs, *, quant_mode: str = "nvfp4"):
        super().__init__()
        self.gate = TopKRouter(args)
        self.experts = Experts(args, quant_mode=quant_mode)
        from .moespec import get_default_moespec_budget
        self.moespec_budget: int = get_default_moespec_budget()

    def __call__(
        self,
        hidden_states: mx.array,
        probe: dict | None = None,
        probe_key: str | None = None,
        top_k: int | None = None,
        bias_override: mx.array | None = None,
    ) -> mx.array:
        dummy_expert = None
        M = 1
        for s in hidden_states.shape[:-1]:
            M *= s
        if self.moespec_budget > 0 and M >= 24 and hidden_states.ndim == 3:
            from .moespec import apply_moespec_budget
            num_e = self.gate.weight.shape[0]
            k = min(self.gate.top_k if top_k is None else top_k, num_e)
            logits = hidden_states.astype(mx.float32) @ self.gate.weight.T
            eff_bias = (
                self.gate.e_score_correction_bias
                if bias_override is None
                else (self.gate.e_score_correction_bias + bias_override)
            )
            scores = mx.sigmoid(logits)
            biased = scores + eff_bias
            selected_experts, routing_weights, dummy_expert = apply_moespec_budget(
                scores,
                biased,
                top_k=k,
                budget=self.moespec_budget,
                route_scale=self.gate.routed_scaling_factor,
                norm_topk_prob=True,
                ranking="prob_sum",
                policy="substitution",
                min_tokens=24,
            )
        else:
            selected_experts, routing_weights = self.gate(hidden_states, top_k=top_k, bias_override=bias_override)
        if probe is not None and probe_key is not None:
            probe.setdefault("experts", {})[probe_key] = selected_experts
            probe.setdefault("router_weights", {})[probe_key] = routing_weights
        final_hidden_states = self.experts(
            hidden_states, selected_experts, routing_weights, dummy_expert=dummy_expert
        )
        return final_hidden_states.astype(hidden_states.dtype)


def _depth_attention(
    block_states: mx.array, partial_block_states: mx.array, query: mx.array
) -> mx.array:
    query = query.astype(mx.float32)
    scale = partial_block_states.shape[-1] ** -0.5
    if _use_kernels():
        return depth_attention(block_states, partial_block_states, query, scale=scale)
    stacked_states = mx.concatenate([block_states, partial_block_states[None]])
    stacked_states = mx.moveaxis(stacked_states, 0, -2)
    weights = mx.softmax((stacked_states @ query.T) * scale, axis=-2, precise=True)
    return weights.swapaxes(-1, -2) @ stacked_states


class BlockAttentionResidual(nn.Module):
    def __init__(self, dims: int, num_queries: int = 1):
        super().__init__()
        shape = (dims,) if num_queries == 1 else (num_queries, dims)
        self.query = mx.zeros(shape, dtype=mx.float32)

    def __call__(
        self, block_states: mx.array, partial_block_states: mx.array
    ) -> mx.array:
        dims = partial_block_states.shape[-1]
        return _depth_attention(
            block_states, partial_block_states, self.query.reshape(-1, dims)
        )


class MessageGate(nn.Module):
    def __init__(self, dims: int, rank: int):
        super().__init__()
        self.down_proj = nn.Linear(2 * dims, rank, bias=False)
        self.forget_gate_proj = nn.Linear(rank, dims, bias=False)
        self.message_gate_proj = nn.Linear(rank, dims, bias=False)

    def __call__(self, hidden_states: mx.array, message: mx.array) -> mx.array:
        states = mx.concatenate(
            [unweighted_rms_norm(hidden_states), unweighted_rms_norm(message)],
            axis=-1,
        )
        states = self.down_proj(states.astype(self.down_proj.weight.dtype))
        states = states.astype(mx.float32)
        forget_gate = mx.tanh(self.forget_gate_proj(states))
        message_gate = mx.tanh(self.message_gate_proj(states))
        return (1 - forget_gate) * hidden_states + message_gate * message


class MessageInput(nn.Module):
    def __init__(self, dims: int, num_looped_layers: int):
        super().__init__()
        self.query = mx.zeros((num_looped_layers, 4, dims), mx.float32)

    def __call__(self, bank: tuple, loop_layer_idx: int) -> mx.array:
        return _depth_attention(*bank, self.query[loop_layer_idx])


class DecoderLayer(nn.Module):
    def __init__(
        self, args: TextArgs, layer_idx: int, *, num_queries: int, quant_mode: str = "nvfp4"
    ):
        super().__init__()
        dims = args.hidden_size
        self.layer_idx = layer_idx
        self.is_block_boundary = layer_idx % args.n_layers_per_attn_res_block == 0
        self.attention_input = (
            BlockAttentionResidual(dims, num_queries) if layer_idx > 0 else None
        )
        self.mlp_input = BlockAttentionResidual(dims)
        self.mlp = SparseMoeBlock(args, quant_mode=quant_mode)
        self.post_attention_layernorm = nn.RMSNorm(dims, eps=args.rms_norm_eps)
        kernel_size = args.sconv_kernel_size
        self.post_attention_convolution = ShortConvolution(dims, kernel_size)
        self.post_mlp_convolution = ShortConvolution(dims, kernel_size)
        self._qkv_mg_wd: mx.array | None = None
        self._qkv_mg_wu: mx.array | None = None
        self._mlp_mg_wd: mx.array | None = None
        self._mlp_mg_wu: mx.array | None = None
        if layer_idx in args.loop_core:
            rank = args.gate_rank
            self.q_message_gate = MessageGate(dims, rank)
            self.k_message_gate = MessageGate(dims, rank)
            self.v_message_gate = MessageGate(dims, rank)
            self.mlp_message_gate = MessageGate(dims, rank)

    def prepare_fast(self, *, quant_dense_bits: int | None = None, group_size: int = 64):
        """Pre-pack BF16 fused MessageGates, 4-tap conv weights, and QKVRGS projections, freeing dead weights."""
        self.post_attention_convolution.prepare_fast()
        self.post_mlp_convolution.prepare_fast()
        is_core = hasattr(self, "q_message_gate") and self.q_message_gate is not None
        if isinstance(self.self_attn, SlidingAttention):
            self.self_attn.k_sconv.prepare_fast()
            self.self_attn.v_sconv.prepare_fast()
            self.self_attn.fuse_projections(
                quant_bits=quant_dense_bits,
                group_size=group_size,
                include_kv_all=True,
                need_separate_qrg=is_core,
            )
        else:
            self.self_attn.fuse_projections(
                quant_bits=quant_dense_bits,
                group_size=group_size,
                include_kv_all=False,
                need_separate_qrg=True,
            )
            self.self_attn.fuse_kv_dynamic(
                quant_bits=quant_dense_bits,
                group_size=group_size,
            )
        if is_core:
            qkv_gates = (self.q_message_gate, self.k_message_gate, self.v_message_gate)
            self._qkv_mg_wd = mx.stack([g.down_proj.weight.astype(mx.bfloat16) for g in qkv_gates], axis=0)
            self._qkv_mg_wu = mx.stack(
                [
                    mx.concatenate(
                        [g.forget_gate_proj.weight.astype(mx.bfloat16), g.message_gate_proj.weight.astype(mx.bfloat16)],
                        axis=0,
                    )
                    for g in qkv_gates
                ],
                axis=0,
            )
            mg = self.mlp_message_gate
            self._mlp_mg_wd = mg.down_proj.weight.astype(mx.bfloat16)
            self._mlp_mg_wu = mx.concatenate(
                [mg.forget_gate_proj.weight.astype(mx.bfloat16), mg.message_gate_proj.weight.astype(mx.bfloat16)],
                axis=0,
            )
            mx.eval(self._qkv_mg_wd, self._qkv_mg_wu, self._mlp_mg_wd, self._mlp_mg_wu)
            # Free FP32 duplicate MessageGates (~113 MB across 12 core layers)
            self.q_message_gate = None
            self.k_message_gate = None
            self.v_message_gate = None
            self.mlp_message_gate = None

    def _mix_messages(self, states: tuple, messages: mx.array) -> tuple:
        if self._qkv_mg_wd is not None:
            q_s, k_s, v_s = states
            h3 = mx.stack([q_s, k_s, v_s], axis=-2)
            out = _fused_mg_batched(h3, messages[..., :3, :], self._qkv_mg_wd, self._qkv_mg_wu)
            return out[..., 0, :], out[..., 1, :], out[..., 2, :]
        q_states, k_states, v_states = states
        return (
            self.q_message_gate(q_states, messages[..., 0, :]),
            self.k_message_gate(k_states, messages[..., 1, :]),
            self.v_message_gate(v_states, messages[..., 2, :]),
        )

    def __call__(
        self,
        hidden_states: mx.array,
        block_states: mx.array | None,
        *,
        cache: Any | None = None,
        conv_mask: mx.array | None = None,
        messages: mx.array | None = None,
        probe: dict | None = None,
        probe_key: str | None = None,
        record_conv_windows: list | None = None,
        top_k: int | None = None,
        bias_override: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        dtype = hidden_states.dtype
        conv = cache[1] if cache is not None else None
        conv_states = list(conv.cache) if conv is not None else [None] * 4
        conv_rollbacks = [None, None, None, None] if record_conv_windows is not None else None
        block_residual = hidden_states
        normed_residual = unweighted_rms_norm(block_residual.astype(mx.float32))

        attention_inputs = None
        if self.attention_input is not None:
            attention_inputs = self.attention_input(block_states, normed_residual)
        hidden_states = self._self_attention(
            hidden_states,
            attention_inputs,
            cache,
            conv_states,
            conv_mask,
            messages,
            probe=probe,
            probe_key=probe_key,
            conv_rollbacks=conv_rollbacks,
        )
        if conv_rollbacks is not None:
            conv_rollbacks[2] = (conv_states[2], hidden_states) if conv_states[2] is not None else None
        hidden_states, conv_states[2] = self.post_attention_convolution(
            hidden_states, conv_states[2], conv_mask
        )
        if conv_rollbacks is not None and conv_rollbacks[2] is None:
            conv_rollbacks[2] = conv_states[2]

        residual = hidden_states = hidden_states.astype(mx.float32)
        if self.is_block_boundary:
            block = normed_residual[None]
            if block_states is None:
                block_states = block
            else:
                block_states = mx.concatenate([block_states, block])
        else:
            residual = hidden_states = block_residual.astype(mx.float32) + hidden_states

        normed_states = unweighted_rms_norm(hidden_states)
        hidden_states = self.mlp_input(block_states, normed_states)[..., 0, :]
        if messages is not None:
            if self._mlp_mg_wd is not None:
                hidden_states = _fused_mg_single(
                    hidden_states, messages[..., 3, :], self._mlp_mg_wd, self._mlp_mg_wu
                )
            else:
                hidden_states = self.mlp_message_gate(hidden_states, messages[..., 3, :])
        hidden_states = self.mlp(
            self.post_attention_layernorm(hidden_states).astype(dtype),
            probe=probe,
            probe_key=probe_key,
            top_k=top_k,
            bias_override=bias_override,
        )
        if conv_rollbacks is not None:
            conv_rollbacks[3] = (conv_states[3], hidden_states) if conv_states[3] is not None else None
        hidden_states, conv_states[3] = self.post_mlp_convolution(
            hidden_states, conv_states[3], conv_mask
        )
        if conv_rollbacks is not None:
            if conv_rollbacks[3] is None:
                conv_rollbacks[3] = conv_states[3]
            record_conv_windows.append(tuple(conv_rollbacks))

        if conv is not None:
            n = self.post_mlp_convolution.kernel_size - 1
            for i, window in enumerate(conv_states):
                if window.shape[1] == n:
                    conv[i] = window
                else:
                    conv[i] = _conv_state(window, conv.lengths, n)
            conv.advance(block_residual.shape[1])
        hidden_states = residual + hidden_states.astype(mx.float32)
        return hidden_states.astype(dtype), block_states

    def prune_physical(self, keep_indices: list[int] | mx.array) -> int:
        """Physically slice routed experts along axis 0 to free unified RAM."""
        if isinstance(keep_indices, mx.array):
            uniq = sorted({int(i) for i in keep_indices.tolist()})
        else:
            uniq = sorted({int(i) for i in keep_indices})
        if not uniq:
            raise ValueError("keep_indices must be non-empty")
        idx = mx.array(uniq, dtype=mx.uint32)
        m = len(uniq)
        gate = self.mlp.gate
        gate.weight = gate.weight[idx]
        gate.e_score_correction_bias = gate.e_score_correction_bias[idx]
        gate.top_k = min(gate.top_k, m)
        for proj in (self.mlp.experts.gate_up_proj, self.mlp.experts.down_proj):
            proj.weight = proj.weight[idx]
            proj.scales = proj.scales[idx]
            if getattr(proj, "biases", None) is not None:
                proj.biases = proj.biases[idx]
            if getattr(proj, "expert_scale", None) is not None:
                proj.expert_scale = proj.expert_scale[idx]
            proj.num_experts = m
        self._physical_expert_map = uniq
        return m


class SlidingDecoderLayer(DecoderLayer):
    def __init__(self, args: TextArgs, layer_idx: int, *, quant_mode: str = "nvfp4"):
        super().__init__(args, layer_idx, num_queries=1, quant_mode=quant_mode)
        self.self_attn = SlidingAttention(args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def _self_attention(
        self,
        hidden_states,
        attention_inputs,
        cache,
        conv_states,
        conv_mask,
        messages,
        *,
        probe=None,
        probe_key=None,
        conv_rollbacks=None,
    ):
        dtype = hidden_states.dtype
        if attention_inputs is not None:
            hidden_states = attention_inputs[..., 0, :]
        if messages is None:
            s0 = self.input_layernorm(hidden_states).astype(dtype)
            return self.self_attn(
                s0,
                s0,
                s0,
                cache=cache,
                conv_states=conv_states,
                conv_mask=conv_mask,
                same_qkv_input=True,
                probe=probe,
                probe_key=probe_key,
                conv_rollbacks=conv_rollbacks,
            )
        states = self._mix_messages((hidden_states,) * 3, messages)
        states = [self.input_layernorm(s).astype(dtype) for s in states]
        return self.self_attn(
            *states,
            cache=cache,
            conv_states=conv_states,
            conv_mask=conv_mask,
            same_qkv_input=False,
            probe=probe,
            probe_key=probe_key,
            conv_rollbacks=conv_rollbacks,
        )


class FullDecoderLayer(DecoderLayer):
    def __init__(self, args: TextArgs, layer_idx: int, *, quant_mode: str = "nvfp4"):
        super().__init__(args, layer_idx, num_queries=3, quant_mode=quant_mode)
        self.self_attn = FullAttention(args)
        eps = args.rms_norm_eps
        self.q_input_layernorm = nn.RMSNorm(args.hidden_size, eps=eps)
        self.k_input_layernorm = nn.RMSNorm(args.hidden_size, eps=eps)
        self.v_input_layernorm = nn.RMSNorm(args.hidden_size, eps=eps)

    def _self_attention(
        self,
        hidden_states,
        attention_inputs,
        cache,
        conv_states,
        conv_mask,
        messages,
        *,
        probe=None,
        probe_key=None,
        conv_rollbacks=None,
    ):
        dtype = hidden_states.dtype
        if attention_inputs is None:
            query_states = key_states = value_states = hidden_states
        else:
            query_states, key_states, value_states = (
                attention_inputs[..., i, :] for i in range(3)
            )
        if messages is not None:
            query_states, key_states, value_states = self._mix_messages(
                (query_states, key_states, value_states), messages
            )
        return self.self_attn(
            self.q_input_layernorm(query_states).astype(dtype),
            self.k_input_layernorm(key_states).astype(dtype),
            self.v_input_layernorm(value_states).astype(dtype),
            cache=cache,
            conv_states=conv_states,
            conv_mask=conv_mask,
            same_qkv_input=False,
            probe=probe,
            probe_key=probe_key,
            conv_rollbacks=conv_rollbacks,
        )
