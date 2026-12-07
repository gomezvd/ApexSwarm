"""Memory-efficient Quantized & Cross-Pass Tiered Hadamard KV Cache with exact trim/rollback."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from .kernels import relative_decode_attention_qkv, relative_decode_attention_qkv_batched


def make_hadamard_128(seed: int = 42) -> mx.array:
    H = np.array([[1.0]], dtype=np.float32)
    while H.shape[0] < 128:
        H = np.block([[H, H], [H, -H]])
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(128,)).astype(np.float32)
    H = (H / math.sqrt(128.0)) * signs[None, :]
    return mx.array(H, dtype=mx.bfloat16)


_H128_CACHE: mx.array | None = None


def get_hadamard_128() -> mx.array:
    global _H128_CACHE
    if _H128_CACHE is None:
        _H128_CACHE = make_hadamard_128()
        mx.eval(_H128_CACHE)
    return _H128_CACHE


def _quantize_pack(x: mx.array, bits: int) -> tuple[mx.array, mx.array]:
    """Symmetric group_size=32 quantization matching _QKV_DECODE_SOURCE."""
    B, H, L, D = x.shape
    ng = D // 32
    xf = x.astype(mx.float32).reshape(B, H, L, ng, 32)
    qmax = 127.0 if bits == 8 else 7.0
    sc = mx.maximum(mx.max(mx.abs(xf), axis=-1, keepdims=True) / qmax, 1e-8)
    q = mx.clip(mx.round(xf / sc), -qmax, qmax).astype(mx.int32)
    sc_h = sc.squeeze(-1).astype(mx.float16)
    if bits == 8:
        return q.reshape(B, H, L, D).astype(mx.int8), sc_h
    q_u = (q + 8).reshape(B, H, L, D // 2, 2).astype(mx.uint8)
    packed = q_u[..., 0] | (q_u[..., 1] << 4)
    return packed, sc_h


def _dequantize_unpack(data: mx.array, scales: mx.array, bits: int, dtype=mx.bfloat16) -> mx.array:
    B, H, L, ng = scales.shape
    D = ng * 32
    sc = scales.astype(mx.float32)[..., None]
    if bits == 8:
        xf = data.astype(mx.float32).reshape(B, H, L, ng, 32) * sc
    else:
        lo = (data & 0x0F).astype(mx.int32) - 8
        hi = ((data >> 4) & 0x0F).astype(mx.int32) - 8
        unpacked = mx.stack([lo, hi], axis=-1).reshape(B, H, L, ng, 32).astype(mx.float32)
        xf = unpacked * sc
    return xf.reshape(B, H, L, D).astype(dtype)


class HadamardQuantKVCache:
    """Packed K8V4 / K4V4 / Q8 Global KV Cache with optional Hadamard rotation and exact trim()."""

    step = 256

    def __init__(
        self,
        k_bits: int = 8,
        v_bits: int = 4,
        *,
        rotate_k: bool = False,
        rotate_v: bool = True,
    ):
        self.k_bits = k_bits
        self.v_bits = v_bits
        self.rotate_k = rotate_k
        self.rotate_v = rotate_v
        self.H = get_hadamard_128() if (rotate_k or rotate_v) else None
        self.k_data: mx.array | None = None
        self.k_scales: mx.array | None = None
        self.v_data: mx.array | None = None
        self.v_scales: mx.array | None = None
        self.offset = 0

    @property
    def capacity(self) -> int:
        return 0 if self.k_scales is None else self.k_scales.shape[2]

    def _grow(self, B: int, Hkv: int, D: int, needed: int):
        new_cap = ((needed + self.step - 1) // self.step) * self.step
        ng = D // 32
        k_dim = D if self.k_bits == 8 else D // 2
        v_dim = D if self.v_bits == 8 else D // 2
        k_dtype = mx.int8 if self.k_bits == 8 else mx.uint8
        v_dtype = mx.int8 if self.v_bits == 8 else mx.uint8

        if self.k_data is None:
            self.k_data = mx.zeros((B, Hkv, new_cap, k_dim), dtype=k_dtype)
            self.k_scales = mx.zeros((B, Hkv, new_cap, ng), dtype=mx.float16)
            self.v_data = mx.zeros((B, Hkv, new_cap, v_dim), dtype=v_dtype)
            self.v_scales = mx.zeros((B, Hkv, new_cap, ng), dtype=mx.float16)
        else:
            add = new_cap - self.capacity
            self.k_data = mx.concatenate([self.k_data, mx.zeros((B, Hkv, add, k_dim), dtype=k_dtype)], axis=2)
            self.k_scales = mx.concatenate([self.k_scales, mx.zeros((B, Hkv, add, ng), dtype=mx.float16)], axis=2)
            self.v_data = mx.concatenate([self.v_data, mx.zeros((B, Hkv, add, v_dim), dtype=v_dtype)], axis=2)
            self.v_scales = mx.concatenate([self.v_scales, mx.zeros((B, Hkv, add, ng), dtype=mx.float16)], axis=2)

    def update(self, keys: mx.array, values: mx.array) -> None:
        B, Hkv, L, D = keys.shape
        prev = self.offset
        if prev + L > self.capacity:
            self._grow(B, Hkv, D, prev + L)

        k_in = (keys @ self.H) if self.rotate_k else keys
        v_in = (values @ self.H) if self.rotate_v else values
        kd, ks = _quantize_pack(k_in, self.k_bits)
        vd, vs = _quantize_pack(v_in, self.v_bits)

        self.k_data[..., prev : prev + L, :] = kd
        self.k_scales[..., prev : prev + L, :] = ks
        self.v_data[..., prev : prev + L, :] = vd
        self.v_scales[..., prev : prev + L, :] = vs
        self.offset = prev + L

    def fetch_dequantized(self, dtype=mx.bfloat16) -> tuple[mx.array, mx.array]:
        S = self.offset
        k = _dequantize_unpack(self.k_data[..., :S, :], self.k_scales[..., :S, :], self.k_bits, dtype)
        v = _dequantize_unpack(self.v_data[..., :S, :], self.v_scales[..., :S, :], self.v_bits, dtype)
        if self.rotate_k:
            k = k @ self.H.T
        if self.rotate_v:
            v = v @ self.H.T
        return k, v

    def attend_decode(
        self,
        query: mx.array,
        position_bias: mx.array,
        sinks: mx.array,
        *,
        scale: float,
    ) -> mx.array:
        q_in = (query @ self.H) if self.rotate_k else query
        out = relative_decode_attention_qkv(
            q_in,
            self.k_data,
            self.k_scales,
            self.v_data,
            self.v_scales,
            position_bias,
            sinks,
            scale=scale,
            end_pos=self.offset,
            k_bits=self.k_bits,
            v_bits=self.v_bits,
            s_cap=self.capacity,
        )
        if self.rotate_v:
            out = out @ self.H.T
        return out

    def trim(self, n: int) -> int:
        n = min(self.offset, max(0, n))
        self.offset -= n
        return n

    @property
    def nbytes(self) -> int:
        if self.k_data is None:
            return 0
        return self.k_data.nbytes + self.k_scales.nbytes + self.v_data.nbytes + self.v_scales.nbytes


class QuantRotatingKVCache:
    """Packed K8V4 / K4V4 Hadamard Sliding-Window KV Cache with 16 slack slots for zero-copy exact rollback!

    At B=64 lanes across 40 sliding visits (window=1024):
      - BF16 RotatingKVCache: 10.74 GB
      - QuantRotatingKVCache (k8v4): 4.42 GB (-6.32 GB!)
      - QuantRotatingKVCache (k4v4): 3.15 GB (-7.59 GB!)
    """

    step = 256

    def __init__(
        self,
        max_size: int = 1024,
        k_bits: int = 8,
        v_bits: int = 4,
        *,
        rotate_k: bool = False,
        rotate_v: bool = True,
        slack: int = 16,
    ):
        self.max_size = max_size
        self.slack = slack
        self.max_cap = max_size + slack
        self.k_bits = k_bits
        self.v_bits = v_bits
        self.rotate_k = rotate_k
        self.rotate_v = rotate_v
        self.H = get_hadamard_128() if (rotate_k or rotate_v) else None
        self.k_data: mx.array | None = None
        self.k_scales: mx.array | None = None
        self.v_data: mx.array | None = None
        self.v_scales: mx.array | None = None
        self.offset = 0

    @property
    def capacity(self) -> int:
        return 0 if self.k_scales is None else self.k_scales.shape[2]

    def _ensure_cap(self, B: int, Hkv: int, D: int, needed: int):
        target = min(self.max_cap, ((needed + self.step - 1) // self.step) * self.step)
        if target > self.max_cap:
            target = self.max_cap
        if self.capacity >= target:
            return
        ng = D // 32
        k_dim = D if self.k_bits == 8 else D // 2
        v_dim = D if self.v_bits == 8 else D // 2
        k_dtype = mx.int8 if self.k_bits == 8 else mx.uint8
        v_dtype = mx.int8 if self.v_bits == 8 else mx.uint8
        if self.k_data is None:
            self.k_data = mx.zeros((B, Hkv, target, k_dim), dtype=k_dtype)
            self.k_scales = mx.zeros((B, Hkv, target, ng), dtype=mx.float16)
            self.v_data = mx.zeros((B, Hkv, target, v_dim), dtype=v_dtype)
            self.v_scales = mx.zeros((B, Hkv, target, ng), dtype=mx.float16)
        else:
            add = target - self.capacity
            self.k_data = mx.concatenate([self.k_data, mx.zeros((B, Hkv, add, k_dim), dtype=k_dtype)], axis=2)
            self.k_scales = mx.concatenate([self.k_scales, mx.zeros((B, Hkv, add, ng), dtype=mx.float16)], axis=2)
            self.v_data = mx.concatenate([self.v_data, mx.zeros((B, Hkv, add, v_dim), dtype=v_dtype)], axis=2)
            self.v_scales = mx.concatenate([self.v_scales, mx.zeros((B, Hkv, add, ng), dtype=mx.float16)], axis=2)

    def _write_packed(self, kd: mx.array, ks: mx.array, vd: mx.array, vs: mx.array, prev: int, L: int):
        cap = self.max_cap
        if prev + L <= cap:
            self.k_data[..., prev : prev + L, :] = kd
            self.k_scales[..., prev : prev + L, :] = ks
            self.v_data[..., prev : prev + L, :] = vd
            self.v_scales[..., prev : prev + L, :] = vs
            return
        # If incoming chunk >= cap, keep only the last cap tokens
        if L >= cap:
            kd = kd[..., -cap:, :]
            ks = ks[..., -cap:, :]
            vd = vd[..., -cap:, :]
            vs = vs[..., -cap:, :]
            prev = prev + L - cap
            L = cap
        start = prev % cap
        first = min(L, cap - start)
        self.k_data[..., start : start + first, :] = kd[..., :first, :]
        self.k_scales[..., start : start + first, :] = ks[..., :first, :]
        self.v_data[..., start : start + first, :] = vd[..., :first, :]
        self.v_scales[..., start : start + first, :] = vs[..., :first, :]
        if first < L:
            rem = L - first
            self.k_data[..., :rem, :] = kd[..., first:, :]
            self.k_scales[..., :rem, :] = ks[..., first:, :]
            self.v_data[..., :rem, :] = vd[..., first:, :]
            self.v_scales[..., :rem, :] = vs[..., first:, :]

    def update(self, keys: mx.array, values: mx.array) -> None:
        B, Hkv, L, D = keys.shape
        prev = self.offset
        self._ensure_cap(B, Hkv, D, prev + L)
        k_in = (keys @ self.H) if self.rotate_k else keys
        v_in = (values @ self.H) if self.rotate_v else values
        kd, ks = _quantize_pack(k_in, self.k_bits)
        vd, vs = _quantize_pack(v_in, self.v_bits)
        self._write_packed(kd, ks, vd, vs, prev, L)
        self.offset = prev + L

    def fetch_temporal_prev(self, dtype=mx.bfloat16) -> tuple[mx.array | None, mx.array | None]:
        """Return dequantized previous tokens in temporal order (up to max_size - 1) BEFORE updating with a prefill chunk."""
        if self.offset == 0 or self.k_data is None:
            return None, None
        cap = self.max_cap
        if self.offset <= cap:
            kd, ks = self.k_data[..., : self.offset, :], self.k_scales[..., : self.offset, :]
            vd, vs = self.v_data[..., : self.offset, :], self.v_scales[..., : self.offset, :]
        else:
            head = self.offset % cap
            kd = mx.concatenate([self.k_data[..., head:, :], self.k_data[..., :head, :]], axis=2)
            ks = mx.concatenate([self.k_scales[..., head:, :], self.k_scales[..., :head, :]], axis=2)
            vd = mx.concatenate([self.v_data[..., head:, :], self.v_data[..., :head, :]], axis=2)
            vs = mx.concatenate([self.v_scales[..., head:, :], self.v_scales[..., :head, :]], axis=2)
        # Keep at most max_size - 1 previous tokens for sliding prefill
        keep = min(kd.shape[2], self.max_size - 1)
        kd, ks = kd[..., -keep:, :], ks[..., -keep:, :]
        vd, vs = vd[..., -keep:, :], vs[..., -keep:, :]
        k = _dequantize_unpack(kd, ks, self.k_bits, dtype)
        v = _dequantize_unpack(vd, vs, self.v_bits, dtype)
        if self.rotate_k:
            k = k @ self.H.T
        if self.rotate_v:
            v = v @ self.H.T
        return k, v

    def attend_decode(
        self,
        query: mx.array,
        position_bias: mx.array,
        sinks: mx.array,
        *,
        scale: float,
    ) -> mx.array:
        q_in = (query @ self.H) if self.rotate_k else query
        cap = self.max_cap
        if self.offset <= cap:
            num_slots = self.offset
            ring_head = -1
        else:
            num_slots = cap
            ring_head = self.offset % cap
        out = relative_decode_attention_qkv(
            q_in,
            self.k_data,
            self.k_scales,
            self.v_data,
            self.v_scales,
            position_bias,
            sinks,
            scale=scale,
            end_pos=self.offset,
            k_bits=self.k_bits,
            v_bits=self.v_bits,
            s_cap=self.capacity,
            num_slots=num_slots,
            window=self.max_size,
            ring_head=ring_head,
            sink_keep=0,
        )
        if self.rotate_v:
            out = out @ self.H.T
        return out

    def trim(self, n: int) -> int:
        # 100% bit-exact zero-copy rollback for any n <= slack (16)!
        n = min(self.offset, max(0, n))
        self.offset -= n
        return n

    @property
    def nbytes(self) -> int:
        if self.k_data is None:
            return 0
        return self.k_data.nbytes + self.k_scales.nbytes + self.v_data.nbytes + self.v_scales.nbytes


class SinkWindowQuantKVCache:
    """Bounded Sink + Rolling Window Quantized Global KV Cache for early loop passes (p0/p1 of L11 & L17).

    Keeps the first `sink_keep` prompt anchor tokens [0..sink_keep-1] permanently + a rolling ring of
    `window + slack` most recent tokens. Cuts 32K global KV to 4.53x smaller than BF16 and 128K to 4.83x!
    """

    step = 256

    def __init__(
        self,
        window: int = 4096,
        sink_keep: int = 64,
        k_bits: int = 4,
        v_bits: int = 4,
        *,
        rotate_k: bool = True,
        rotate_v: bool = True,
        slack: int = 16,
    ):
        self.window = window
        self.sink_keep = sink_keep
        self.slack = slack
        self.ring_len = window + slack
        self.max_cap = sink_keep + self.ring_len
        self.k_bits = k_bits
        self.v_bits = v_bits
        self.rotate_k = rotate_k
        self.rotate_v = rotate_v
        self.H = get_hadamard_128() if (rotate_k or rotate_v) else None
        self.k_data: mx.array | None = None
        self.k_scales: mx.array | None = None
        self.v_data: mx.array | None = None
        self.v_scales: mx.array | None = None
        self.offset = 0

    @property
    def capacity(self) -> int:
        return 0 if self.k_scales is None else self.k_scales.shape[2]

    def _ensure_cap(self, B: int, Hkv: int, D: int, needed: int):
        target = min(self.max_cap, ((needed + self.step - 1) // self.step) * self.step)
        if self.capacity >= target:
            return
        ng = D // 32
        k_dim = D if self.k_bits == 8 else D // 2
        v_dim = D if self.v_bits == 8 else D // 2
        k_dtype = mx.int8 if self.k_bits == 8 else mx.uint8
        v_dtype = mx.int8 if self.v_bits == 8 else mx.uint8
        if self.k_data is None:
            self.k_data = mx.zeros((B, Hkv, target, k_dim), dtype=k_dtype)
            self.k_scales = mx.zeros((B, Hkv, target, ng), dtype=mx.float16)
            self.v_data = mx.zeros((B, Hkv, target, v_dim), dtype=v_dtype)
            self.v_scales = mx.zeros((B, Hkv, target, ng), dtype=mx.float16)
        else:
            add = target - self.capacity
            self.k_data = mx.concatenate([self.k_data, mx.zeros((B, Hkv, add, k_dim), dtype=k_dtype)], axis=2)
            self.k_scales = mx.concatenate([self.k_scales, mx.zeros((B, Hkv, add, ng), dtype=mx.float16)], axis=2)
            self.v_data = mx.concatenate([self.v_data, mx.zeros((B, Hkv, add, v_dim), dtype=v_dtype)], axis=2)
            self.v_scales = mx.concatenate([self.v_scales, mx.zeros((B, Hkv, add, ng), dtype=mx.float16)], axis=2)

    def update(self, keys: mx.array, values: mx.array) -> None:
        B, Hkv, L, D = keys.shape
        prev = self.offset
        self._ensure_cap(B, Hkv, D, prev + L)
        k_in = (keys @ self.H) if self.rotate_k else keys
        v_in = (values @ self.H) if self.rotate_v else values
        kd, ks = _quantize_pack(k_in, self.k_bits)
        vd, vs = _quantize_pack(v_in, self.v_bits)

        cap = self.max_cap
        sk = self.sink_keep
        rl = self.ring_len
        if prev + L <= cap:
            self.k_data[..., prev : prev + L, :] = kd
            self.k_scales[..., prev : prev + L, :] = ks
            self.v_data[..., prev : prev + L, :] = vd
            self.v_scales[..., prev : prev + L, :] = vs
        else:
            # Handle any part still inside sink_keep (rare, e.g. huge first chunk > max_cap)
            if prev < sk:
                take_sk = min(L, sk - prev)
                self.k_data[..., prev : prev + take_sk, :] = kd[..., :take_sk, :]
                self.k_scales[..., prev : prev + take_sk, :] = ks[..., :take_sk, :]
                self.v_data[..., prev : prev + take_sk, :] = vd[..., :take_sk, :]
                self.v_scales[..., prev : prev + take_sk, :] = vs[..., :take_sk, :]
                kd, ks = kd[..., take_sk:, :], ks[..., take_sk:, :]
                vd, vs = vd[..., take_sk:, :], vs[..., take_sk:, :]
                prev += take_sk
                L -= take_sk
            if L > 0:
                if L >= rl:
                    kd, ks = kd[..., -rl:, :], ks[..., -rl:, :]
                    vd, vs = vd[..., -rl:, :], vs[..., -rl:, :]
                    prev = prev + L - rl
                    L = rl
                start = (prev - sk) % rl
                first = min(L, rl - start)
                self.k_data[..., sk + start : sk + start + first, :] = kd[..., :first, :]
                self.k_scales[..., sk + start : sk + start + first, :] = ks[..., :first, :]
                self.v_data[..., sk + start : sk + start + first, :] = vd[..., :first, :]
                self.v_scales[..., sk + start : sk + start + first, :] = vs[..., :first, :]
                if first < L:
                    rem = L - first
                    self.k_data[..., sk : sk + rem, :] = kd[..., first:, :]
                    self.k_scales[..., sk : sk + rem, :] = ks[..., first:, :]
                    self.v_data[..., sk : sk + rem, :] = vd[..., first:, :]
                    self.v_scales[..., sk : sk + rem, :] = vs[..., first:, :]
        self.offset = self.offset + keys.shape[2]

    def fetch_dequantized(self, dtype=mx.bfloat16) -> tuple[mx.array, mx.array]:
        cap = self.max_cap
        sk = self.sink_keep
        if self.offset <= cap:
            S = self.offset
            kd, ks = self.k_data[..., :S, :], self.k_scales[..., :S, :]
            vd, vs = self.v_data[..., :S, :], self.v_scales[..., :S, :]
        else:
            rl = self.ring_len
            head = (self.offset - sk) % rl
            kd = mx.concatenate([self.k_data[..., :sk, :], self.k_data[..., sk + head :, :], self.k_data[..., sk : sk + head, :]], axis=2)
            ks = mx.concatenate([self.k_scales[..., :sk, :], self.k_scales[..., sk + head :, :], self.k_scales[..., sk : sk + head, :]], axis=2)
            vd = mx.concatenate([self.v_data[..., :sk, :], self.v_data[..., sk + head :, :], self.v_data[..., sk : sk + head, :]], axis=2)
            vs = mx.concatenate([self.v_scales[..., :sk, :], self.v_scales[..., sk + head :, :], self.v_scales[..., sk : sk + head, :]], axis=2)
        k = _dequantize_unpack(kd, ks, self.k_bits, dtype)
        v = _dequantize_unpack(vd, vs, self.v_bits, dtype)
        if self.rotate_k:
            k = k @ self.H.T
        if self.rotate_v:
            v = v @ self.H.T
        return k, v

    def attend_decode(
        self,
        query: mx.array,
        position_bias: mx.array,
        sinks: mx.array,
        *,
        scale: float,
    ) -> mx.array:
        q_in = (query @ self.H) if self.rotate_k else query
        cap = self.max_cap
        sk = self.sink_keep
        if self.offset <= cap:
            num_slots = self.offset
            ring_head = -1
            eff_sk = 0
        else:
            num_slots = cap
            ring_head = (self.offset - sk) % self.ring_len
            eff_sk = sk
        out = relative_decode_attention_qkv(
            q_in,
            self.k_data,
            self.k_scales,
            self.v_data,
            self.v_scales,
            position_bias,
            sinks,
            scale=scale,
            end_pos=self.offset,
            k_bits=self.k_bits,
            v_bits=self.v_bits,
            s_cap=self.capacity,
            num_slots=num_slots,
            window=0,
            ring_head=ring_head,
            sink_keep=eff_sk,
        )
        if self.rotate_v:
            out = out @ self.H.T
        return out

    def trim(self, n: int) -> int:
        n = min(self.offset, max(0, n))
        self.offset -= n
        return n

    @property
    def nbytes(self) -> int:
        if self.k_data is None:
            return 0
        return self.k_data.nbytes + self.k_scales.nbytes + self.v_data.nbytes + self.v_scales.nbytes


class PooledQuantKVCache:
    """Pooled quantized KV cache for 20-64 concurrent lanes with heterogeneous lengths and zero-copy Shared Prefix KV!

    Each visit owns ONE pool `[max_slots, Hkv, S_cap, D_bytes]` (growing S_cap lazily for global visits;
    fixed S_cap = 1040 for sliding visits) plus an optional read-only shared prefix `[1, Hkv, P_cap, D_bytes]`.
    During a batched decode step (B active lanes, L=1), `update_and_attend_batched` writes all B lanes' new K/V
    and executes `relative_decode_attention_qkv_batched` in ONE single Metal dispatch!
    """

    step = 512

    def __init__(
        self,
        max_slots: int,
        *,
        k_bits: int = 8,
        v_bits: int = 4,
        rotate_k: bool = False,
        rotate_v: bool = True,
        window: int = 0,
        hkv: int = 8,
        head_dim: int = 128,
    ):
        self.max_slots = max_slots
        self.k_bits = k_bits
        self.v_bits = v_bits
        self.rotate_k = rotate_k
        self.rotate_v = rotate_v
        self.window = window
        self.max_cap = (window + 16) if window > 0 else 0  # 1040 for sliding, dynamic for global
        self.hkv = hkv
        self.head_dim = head_dim
        self.H = get_hadamard_128() if (rotate_k or rotate_v) else None

        self.k_pool: mx.array | None = None
        self.k_scales: mx.array | None = None
        self.v_pool: mx.array | None = None
        self.v_scales: mx.array | None = None

        # Per-slot tracking (private suffix length for global; total logical offset for sliding)
        self.slot_offsets = [0] * max_slots
        self.slot_p_lens = [0] * max_slots

        # Shared read-only prefix buffers (for global layers; dummy 1-token buffer when unused)
        k_dim = head_dim if k_bits == 8 else head_dim // 2
        v_dim = head_dim if v_bits == 8 else head_dim // 2
        ng = head_dim // 32
        k_dtype = mx.int8 if k_bits == 8 else mx.uint8
        v_dtype = mx.int8 if v_bits == 8 else mx.uint8
        self._dummy_pk = mx.zeros((1, hkv, 1, k_dim), dtype=k_dtype)
        self._dummy_pks = mx.zeros((1, hkv, 1, ng), dtype=mx.float16)
        self._dummy_pv = mx.zeros((1, hkv, 1, v_dim), dtype=v_dtype)
        self._dummy_pvs = mx.zeros((1, hkv, 1, ng), dtype=mx.float16)
        mx.eval(self._dummy_pk, self._dummy_pks, self._dummy_pv, self._dummy_pvs)
        self.pk_data = self._dummy_pk
        self.pk_scales = self._dummy_pks
        self.pv_data = self._dummy_pv
        self.pv_scales = self._dummy_pvs

        # Per-step active batch view (set by ContinuousBatchEngine before model forward)
        self.active_slots: list[int] = []
        self.offset: mx.array | int = 0

    @property
    def capacity(self) -> int:
        return 0 if self.k_scales is None else self.k_scales.shape[2]

    def _ensure_cap(self, needed: int):
        if self.window > 0:
            target = min(self.max_cap, max(256, ((needed + 255) // 256) * 256))
            if needed > self.max_cap:
                target = self.max_cap
        else:
            target = max(256, ((needed + self.step - 1) // self.step) * self.step)
        if self.capacity >= target:
            return
        ng = self.head_dim // 32
        k_dim = self.head_dim if self.k_bits == 8 else self.head_dim // 2
        v_dim = self.head_dim if self.v_bits == 8 else self.head_dim // 2
        k_dtype = mx.int8 if self.k_bits == 8 else mx.uint8
        v_dtype = mx.int8 if self.v_bits == 8 else mx.uint8
        if self.k_pool is None:
            self.k_pool = mx.zeros((self.max_slots, self.hkv, target, k_dim), dtype=k_dtype)
            self.k_scales = mx.zeros((self.max_slots, self.hkv, target, ng), dtype=mx.float16)
            self.v_pool = mx.zeros((self.max_slots, self.hkv, target, v_dim), dtype=v_dtype)
            self.v_scales = mx.zeros((self.max_slots, self.hkv, target, ng), dtype=mx.float16)
        else:
            add = target - self.capacity
            self.k_pool = mx.concatenate([self.k_pool, mx.zeros((self.max_slots, self.hkv, add, k_dim), dtype=k_dtype)], axis=2)
            self.k_scales = mx.concatenate([self.k_scales, mx.zeros((self.max_slots, self.hkv, add, ng), dtype=mx.float16)], axis=2)
            self.v_pool = mx.concatenate([self.v_pool, mx.zeros((self.max_slots, self.hkv, add, v_dim), dtype=v_dtype)], axis=2)
            self.v_scales = mx.concatenate([self.v_scales, mx.zeros((self.max_slots, self.hkv, add, ng), dtype=mx.float16)], axis=2)

    def set_shared_prefix(self, single_kv: HadamardQuantKVCache | None):
        """Attach read-only shared global prefix KV (zero-copy!)."""
        if single_kv is None or single_kv.k_data is None or self.window > 0:
            self.pk_data = self._dummy_pk
            self.pk_scales = self._dummy_pks
            self.pv_data = self._dummy_pv
            self.pv_scales = self._dummy_pvs
            return
        self.pk_data = single_kv.k_data
        self.pk_scales = single_kv.k_scales
        self.pv_data = single_kv.v_data
        self.pv_scales = single_kv.v_scales

    def load_slot_from_single(self, slot: int, single_kv, *, p_len: int = 0):
        """Seed `slot` from a single-lane prefill cache (copies only private suffix for global, or compact ring for sliding)."""
        off = int(single_kv.offset)
        self.slot_offsets[slot] = off
        if self.window > 0:
            self.slot_p_lens[slot] = 0
            cap = self.max_cap
            n_copy = min(off, cap)
            self._ensure_cap(n_copy)
            if isinstance(single_kv, QuantRotatingKVCache):
                if off <= cap:
                    self.k_pool[slot, :, :n_copy, :] = single_kv.k_data[0, :, :n_copy, :]
                    self.k_scales[slot, :, :n_copy, :] = single_kv.k_scales[0, :, :n_copy, :]
                    self.v_pool[slot, :, :n_copy, :] = single_kv.v_data[0, :, :n_copy, :]
                    self.v_scales[slot, :, :n_copy, :] = single_kv.v_scales[0, :, :n_copy, :]
                else:
                    # Copy full ring intact (same cap=1040, same offset%cap ring_head!)
                    self.k_pool[slot, :, :cap, :] = single_kv.k_data[0, :, :cap, :]
                    self.k_scales[slot, :, :cap, :] = single_kv.k_scales[0, :, :cap, :]
                    self.v_pool[slot, :, :cap, :] = single_kv.v_data[0, :, :cap, :]
                    self.v_scales[slot, :, :cap, :] = single_kv.v_scales[0, :, :cap, :]
            else:
                raise TypeError(f"Expected QuantRotatingKVCache for sliding slot, got {type(single_kv)}")
        else:
            self.slot_p_lens[slot] = p_len
            n_priv = max(0, off - p_len)
            self._ensure_cap(max(n_priv, 1))
            if n_priv > 0:
                self.k_pool[slot, :, :n_priv, :] = single_kv.k_data[0, :, p_len:off, :]
                self.k_scales[slot, :, :n_priv, :] = single_kv.k_scales[0, :, p_len:off, :]
                self.v_pool[slot, :, :n_priv, :] = single_kv.v_data[0, :, p_len:off, :]
                self.v_scales[slot, :, :n_priv, :] = single_kv.v_scales[0, :, p_len:off, :]

    def load_slots_from_batch(self, slots: list[int], batch_kv):
        """Load M slots from a batched prefill cache `[M, Hkv, S, D]` (used for batched unique prefill)."""
        M = len(slots)
        off = int(batch_kv.offset)
        for s in slots:
            self.slot_offsets[s] = off
            self.slot_p_lens[s] = 0
        s_idx = mx.array(slots, dtype=mx.int32)
        if self.window > 0:
            cap = self.max_cap
            n_copy = min(off, cap)
            self._ensure_cap(max(n_copy, 1))
            if n_copy > 0:
                self.k_pool[s_idx, :, :n_copy, :] = batch_kv.k_data[:M, :, :n_copy, :]
                self.k_scales[s_idx, :, :n_copy, :] = batch_kv.k_scales[:M, :, :n_copy, :]
                self.v_pool[s_idx, :, :n_copy, :] = batch_kv.v_data[:M, :, :n_copy, :]
                self.v_scales[s_idx, :, :n_copy, :] = batch_kv.v_scales[:M, :, :n_copy, :]
        else:
            self._ensure_cap(max(off, 1))
            if off > 0:
                self.k_pool[s_idx, :, :off, :] = batch_kv.k_data[:M, :, :off, :]
                self.k_scales[s_idx, :, :off, :] = batch_kv.k_scales[:M, :, :off, :]
                self.v_pool[s_idx, :, :off, :] = batch_kv.v_data[:M, :, :off, :]
                self.v_scales[s_idx, :, :off, :] = batch_kv.v_scales[:M, :, :off, :]

    def load_slots_from_prefix(self, slots: list[int], single_kv, *, p_len: int = 0):
        """Vectorized bulk-seed of M slots directly from SharedPrefixEntry (ZERO copy for global layers!)."""
        if not slots:
            return
        M = len(slots)
        if self.window > 0:
            off = int(single_kv.offset)
            cap = self.max_cap
            n_copy = min(off, cap)
            self._ensure_cap(max(n_copy, 1))
            for s in slots:
                self.slot_offsets[s] = off
                self.slot_p_lens[s] = 0
            if n_copy > 0:
                is_contig = slots == list(range(M))
                kd_src = mx.broadcast_to(single_kv.k_data[:, :, :n_copy, :], (M, self.hkv, n_copy, self.k_pool.shape[-1]))
                ks_src = mx.broadcast_to(single_kv.k_scales[:, :, :n_copy, :], (M, self.hkv, n_copy, self.k_scales.shape[-1]))
                vd_src = mx.broadcast_to(single_kv.v_data[:, :, :n_copy, :], (M, self.hkv, n_copy, self.v_pool.shape[-1]))
                vs_src = mx.broadcast_to(single_kv.v_scales[:, :, :n_copy, :], (M, self.hkv, n_copy, self.v_scales.shape[-1]))
                if is_contig:
                    self.k_pool[:M, :, :n_copy, :] = kd_src
                    self.k_scales[:M, :, :n_copy, :] = ks_src
                    self.v_pool[:M, :, :n_copy, :] = vd_src
                    self.v_scales[:M, :, :n_copy, :] = vs_src
                else:
                    s_idx = mx.array(slots, dtype=mx.int32)
                    self.k_pool[s_idx, :, :n_copy, :] = kd_src
                    self.k_scales[s_idx, :, :n_copy, :] = ks_src
                    self.v_pool[s_idx, :, :n_copy, :] = vd_src
                    self.v_scales[s_idx, :, :n_copy, :] = vs_src
        else:
            # Global layers read prefix zero-copy from pk_data/pv_data -> ZERO bytes copied!
            self._ensure_cap(1)
            for s in slots:
                self.slot_offsets[s] = p_len
                self.slot_p_lens[s] = p_len

    def prepare_step(self, active_slots: list[int]):
        self.active_slots = active_slots
        self.offset = mx.array([self.slot_offsets[s] for s in active_slots], dtype=mx.int32)

    def rollback_slots(self, active_slots: list[int], n_rejects: list[int]):
        """O(1) zero-copy per-lane KV rollback after batched speculative verification!
        100% bit-exact for both global (unbounded) and sliding (max_cap = 1024 + 16 slack >= L)."""
        for s, nr in zip(active_slots, n_rejects):
            if nr > 0:
                self.slot_offsets[s] -= nr

    def update_and_attend_batched(
        self,
        query: mx.array,
        keys: mx.array,
        values: mx.array,
        position_bias: mx.array,
        sinks: mx.array,
        *,
        scale: float,
    ) -> mx.array:
        """Update B active lanes (1 <= L <= 16) in the pool and run 1-dispatch batched heterogeneous FlashDecoding."""
        B, Hkv, L, D = keys.shape
        assert 1 <= L <= 16, f"PooledQuantKVCache.update_and_attend_batched expects 1<=L<=16, got L={L}"
        slots = self.active_slots

        # Quantize all B x L tokens in one vectorized op!
        k_in = (keys @ self.H) if self.rotate_k else keys
        v_in = (values @ self.H) if self.rotate_v else values
        kd, ks = _quantize_pack(k_in, self.k_bits)  # [B, Hkv, L, D_k]
        vd, vs = _quantize_pack(v_in, self.v_bits)

        write_starts = []
        write_pos_mat = []
        meta_rows = []
        max_need = 0
        any_wrap = False
        for s in slots:
            off = self.slot_offsets[s]
            p_len = self.slot_p_lens[s]
            new_off = off + L
            if self.window > 0:
                cap = self.max_cap
                wp0 = off % cap
                if wp0 + L > cap:
                    any_wrap = True
                wps = [(off + j) % cap for j in range(L)]
                max_need = max(max_need, min(new_off, cap))
                s_priv = min(new_off, cap)
                r_head = (new_off % cap) if new_off > cap else -1
                meta_rows.append([s, s_priv, new_off, r_head, 0])
                write_starts.append(wp0)
                write_pos_mat.append(wps)
            else:
                priv_idx = off - p_len
                wps = [priv_idx + j for j in range(L)]
                s_priv = priv_idx + L
                max_need = max(max_need, s_priv)
                meta_rows.append([s, s_priv, new_off, -1, p_len])
                write_starts.append(priv_idx)
                write_pos_mat.append(wps)
            self.slot_offsets[s] = new_off

        self._ensure_cap(max_need)

        # Write B x L tokens into [max_slots, Hkv, S_cap, D_bytes] — fast contiguous slice path when aligned!
        if not any_wrap and len(set(write_starts)) == 1 and slots == list(range(B)):
            wp0 = write_starts[0]
            self.k_pool[:B, :, wp0 : wp0 + L, :] = kd
            self.k_scales[:B, :, wp0 : wp0 + L, :] = ks
            self.v_pool[:B, :, wp0 : wp0 + L, :] = vd
            self.v_scales[:B, :, wp0 : wp0 + L, :] = vs
        elif L == 1:
            s_idx = mx.array(slots, dtype=mx.int32)[:, None]       # [B, 1]
            p_idx = mx.array(write_starts, dtype=mx.int32)[:, None]  # [B, 1]
            h_idx = mx.arange(Hkv, dtype=mx.int32)[None, :]        # [1, Hkv]
            self.k_pool[s_idx, h_idx, p_idx, :] = kd[:, :, 0, :]
            self.k_scales[s_idx, h_idx, p_idx, :] = ks[:, :, 0, :]
            self.v_pool[s_idx, h_idx, p_idx, :] = vd[:, :, 0, :]
            self.v_scales[s_idx, h_idx, p_idx, :] = vs[:, :, 0, :]
        else:
            s_idx = mx.array(slots, dtype=mx.int32)[:, None, None]      # [B, 1, 1]
            h_idx = mx.arange(Hkv, dtype=mx.int32)[None, :, None]       # [1, Hkv, 1]
            p_idx = mx.array(write_pos_mat, dtype=mx.int32)[:, None, :]  # [B, 1, L]
            self.k_pool[s_idx, h_idx, p_idx, :] = kd
            self.k_scales[s_idx, h_idx, p_idx, :] = ks
            self.v_pool[s_idx, h_idx, p_idx, :] = vd
            self.v_scales[s_idx, h_idx, p_idx, :] = vs

        lane_meta = mx.array(meta_rows, dtype=mx.int32)
        q_in = (query @ self.H) if self.rotate_k else query
        out = relative_decode_attention_qkv_batched(
            q_in,
            self.k_pool,
            self.k_scales,
            self.v_pool,
            self.v_scales,
            self.pk_data,
            self.pk_scales,
            self.pv_data,
            self.pv_scales,
            position_bias,
            sinks,
            lane_meta,
            scale=scale,
            k_bits=self.k_bits,
            v_bits=self.v_bits,
            s_cap=self.capacity,
            p_cap=self.pk_scales.shape[2],
            window=self.window,
        )
        if self.rotate_v:
            out = out @ self.H.T
        return out

    def shrink_if_idle(self, max_keep_cap: int = 1024) -> bool:
        """Release bloated global KV pool buffers once all lanes are idle so long-context peaks don't stick in RAM."""
        if self.window > 0 or self.k_pool is None or self.capacity <= max_keep_cap:
            return False
        self.k_pool = None
        self.k_scales = None
        self.v_pool = None
        self.v_scales = None
        self.slot_offsets = [0] * self.max_slots
        self.slot_p_lens = [0] * self.max_slots
        return True

    @property
    def nbytes(self) -> int:
        tot = 0
        if self.k_pool is not None:
            tot += self.k_pool.nbytes + self.k_scales.nbytes + self.v_pool.nbytes + self.v_scales.nbytes
        if self.pk_data is not self._dummy_pk:
            tot += self.pk_data.nbytes + self.pk_scales.nbytes + self.pv_data.nbytes + self.pv_scales.nbytes
        return tot


from .convex_kv import (
    ConvexHierarchicalKVCache,
    ConvexLeafCompressor,
    audit_zero_breaker,
    compact_semigroup_parents,
    compress_convex_leaf,
    convex_scaled_dot_product_attention,
    semigroup_merge,
    use_convex_sdpa,
)


def make_kv_cache(kv_mode: str = "k8v4", **kwargs):
    """Factory for opt-in Inkling / MLX KV cache modes, including `kv_mode="convex"`."""
    mode = kv_mode.lower()
    if mode == "convex":
        return ConvexHierarchicalKVCache(**kwargs)
    if mode == "convex_nope":
        kwargs.setdefault("rope_mode", "nope")
        return ConvexHierarchicalKVCache(**kwargs)
    if mode == "convex_rope":
        kwargs.setdefault("rope_mode", "post_rope")
        return ConvexHierarchicalKVCache(**kwargs)
    if mode == "k8v4":
        return HadamardQuantKVCache(8, 4, rotate_k=False, rotate_v=True)
    if mode == "q8":
        return HadamardQuantKVCache(8, 8, rotate_k=False, rotate_v=False)
    if mode == "k4v4":
        return HadamardQuantKVCache(4, 4, rotate_k=True, rotate_v=True)
    if mode == "sink_window":
        return SinkWindowQuantKVCache(**kwargs)
    if mode == "rotating_k8v4":
        return QuantRotatingKVCache(k_bits=8, v_bits=4, rotate_k=False, rotate_v=True, **kwargs)
    if mode in ("bf16", "fp16"):
        from mlx_lm.models.cache import KVCache
        return KVCache()
    raise ValueError(f"Unknown kv_mode: {kv_mode!r}")
