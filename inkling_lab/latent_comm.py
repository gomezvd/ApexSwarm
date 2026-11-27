"""Phase 2 Isolated Experimental Engine: Wordless Latent Inter-Agent Communication for Inkling-2-Mini (MLX).

Zero impact on live production servers — standalone, opt-in research module implementing 2026
state-of-the-art latent collaboration primitives directly over Inkling-2-Mini's hybrid architecture
(Looped Transformer + Hadamard Quantized Global KV + Sliding-Window Ring KV + 4-tap ShortConv):

1. HyLaMAS Hybrid State Snapshot & Transfer (`HybridLatentState`):
   - Captures and restores Global KV + Sliding Ring KV + 4-tap ShortConv recurrent buffers together.
   - Cryptographic HMAC-SHA256 integrity manifest (*When Latent Agents Lie*, Jun 2026) binding all
     tensor payloads and offsets to detect silent cache corruption or tampering.

2. Training-Free Wordless Latent Thinking (`LatentProjector`, `run_latent_steps`, `latent_handoff`):
   - `soft_embed`: Top-K temperature-scaled probability-weighted embedding feedback (works directly
     with quantized lm_head/embed_tokens, guaranteed inside the embed_norm manifold).
   - `latentmas_ridge`: Closed-form LatentMAS (ICML 2026) ridge alignment W_a = (W_out^T W_out + lam I)^-1 W_out^T W_in.
   - `norm_match`: Zero-lm_head direct RMS-matched hidden feedback (fast ablation baseline).

3. Selective Transfer & Commutative Parallel Merge:
   - KITE key-layer selection (Sep 2026): transfer latent deltas only on chosen global visits.
   - SelectKV boundary-aware pruning (2026): retain delta boundaries + highest K-norm salient tokens.
   - CanonicalMerge (Jul 2026 CvRDT): permutation-invariant merging of N parallel agent branches
     sorted deterministically by middle-layer mean K-norm + content hash tie-breaker.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import struct
import time
from typing import Any, Callable, Sequence

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, RotatingKVCache
import numpy as np

from .kv_cache import HadamardQuantKVCache, QuantRotatingKVCache
from .spec_decode import DEFAULT_TAPS, TOK_END_SAMPLING, _sample_token


# ---------------------------------------------------------------------------
# Low-level hybrid cache helpers (deep clone, dequantize, slice, re-quantize)
# ---------------------------------------------------------------------------


def _clone_kv(kv: Any) -> Any:
    """Deep-clone a single visit KV cache (HadamardQuantKVCache, QuantRotatingKVCache, KVCache, RotatingKVCache)."""
    if isinstance(kv, HadamardQuantKVCache):
        out = HadamardQuantKVCache(
            k_bits=kv.k_bits,
            v_bits=kv.v_bits,
            rotate_k=kv.rotate_k,
            rotate_v=kv.rotate_v,
        )
        out.offset = int(kv.offset)
        if kv.k_data is not None:
            out.k_data = mx.array(kv.k_data)
            out.k_scales = mx.array(kv.k_scales)
            out.v_data = mx.array(kv.v_data)
            out.v_scales = mx.array(kv.v_scales)
        return out
    if isinstance(kv, QuantRotatingKVCache):
        out = QuantRotatingKVCache(
            max_size=kv.max_size,
            k_bits=kv.k_bits,
            v_bits=kv.v_bits,
            rotate_k=kv.rotate_k,
            rotate_v=kv.rotate_v,
            slack=kv.slack,
        )
        out.offset = int(kv.offset)
        if kv.k_data is not None:
            out.k_data = mx.array(kv.k_data)
            out.k_scales = mx.array(kv.k_scales)
            out.v_data = mx.array(kv.v_data)
            out.v_scales = mx.array(kv.v_scales)
        return out
    if isinstance(kv, KVCache):
        out = KVCache()
        out.offset = int(kv.offset)
        if kv.keys is not None:
            out.keys = mx.array(kv.keys)
            out.values = mx.array(kv.values)
        return out
    if isinstance(kv, RotatingKVCache):
        out = RotatingKVCache(max_size=kv.max_size)
        out.offset = int(kv.offset)
        out._idx = int(getattr(kv, "_idx", 0))
        if kv.keys is not None:
            out.keys = mx.array(kv.keys)
            out.values = mx.array(kv.values)
        return out
    raise TypeError(f"Unsupported KV cache type for latent state cloning: {type(kv)}")


def _fetch_global_kv_tensors(kv: Any, dtype=mx.bfloat16) -> tuple[mx.array, mx.array]:
    """Return dequantized (K, V) of shape [1, Hkv, S, D] for a global KV cache."""
    if isinstance(kv, HadamardQuantKVCache):
        if kv.offset == 0 or kv.k_data is None:
            raise ValueError("Cannot fetch from empty HadamardQuantKVCache")
        return kv.fetch_dequantized(dtype=dtype)
    if isinstance(kv, KVCache):
        if kv.offset == 0 or kv.keys is None:
            raise ValueError("Cannot fetch from empty KVCache")
        return kv.keys[..., : kv.offset, :].astype(dtype), kv.values[..., : kv.offset, :].astype(dtype)
    raise TypeError(f"Expected global KV cache, got {type(kv)}")


def _rebuild_global_kv_like(template_kv: Any, keys: mx.array, values: mx.array) -> Any:
    """Create a fresh global KV cache matching `template_kv`'s quantization config populated with `(keys, values)`."""
    if isinstance(template_kv, HadamardQuantKVCache):
        out = HadamardQuantKVCache(
            k_bits=template_kv.k_bits,
            v_bits=template_kv.v_bits,
            rotate_k=template_kv.rotate_k,
            rotate_v=template_kv.rotate_v,
        )
        if keys.shape[2] > 0:
            out.update(keys, values)
        return out
    if isinstance(template_kv, KVCache):
        out = KVCache()
        if keys.shape[2] > 0:
            out.update_and_fetch(keys, values)
        return out
    raise TypeError(f"Unsupported global KV template: {type(template_kv)}")


def _fetch_sliding_kv_temporal(kv: Any, dtype=mx.bfloat16) -> tuple[mx.array | None, mx.array | None]:
    """Return temporal-order dequantized (K, V) up to `max_size` for a sliding KV cache."""
    if isinstance(kv, QuantRotatingKVCache):
        if kv.offset == 0 or kv.k_data is None:
            return None, None
        cap = kv.max_cap
        if kv.offset <= cap:
            kd, ks = kv.k_data[..., : kv.offset, :], kv.k_scales[..., : kv.offset, :]
            vd, vs = kv.v_data[..., : kv.offset, :], kv.v_scales[..., : kv.offset, :]
        else:
            head = kv.offset % cap
            kd = mx.concatenate([kv.k_data[..., head:, :], kv.k_data[..., :head, :]], axis=2)
            ks = mx.concatenate([kv.k_scales[..., head:, :], kv.k_scales[..., :head, :]], axis=2)
            vd = mx.concatenate([kv.v_data[..., head:, :], kv.v_data[..., :head, :]], axis=2)
            vs = mx.concatenate([kv.v_scales[..., head:, :], kv.v_scales[..., :head, :]], axis=2)
        keep = min(kd.shape[2], kv.max_size)
        kd, ks = kd[..., -keep:, :], ks[..., -keep:, :]
        vd, vs = vd[..., -keep:, :], vs[..., -keep:, :]
        from .kv_cache import _dequantize_unpack

        k = _dequantize_unpack(kd, ks, kv.k_bits, dtype)
        v = _dequantize_unpack(vd, vs, kv.v_bits, dtype)
        if kv.rotate_k:
            k = k @ kv.H.T
        if kv.rotate_v:
            v = v @ kv.H.T
        return k, v
    if isinstance(kv, RotatingKVCache):
        if kv.offset == 0 or kv.keys is None:
            return None, None
        s = min(kv.offset, kv.keys.shape[2])
        return kv.keys[..., :s, :].astype(dtype), kv.values[..., :s, :].astype(dtype)
    raise TypeError(f"Expected sliding KV cache, got {type(kv)}")


def _rebuild_sliding_kv_like(template_kv: Any, keys: mx.array | None, values: mx.array | None) -> Any:
    """Create a fresh sliding KV cache matching `template_kv`'s config populated with temporal `(keys, values)`."""
    if isinstance(template_kv, QuantRotatingKVCache):
        out = QuantRotatingKVCache(
            max_size=template_kv.max_size,
            k_bits=template_kv.k_bits,
            v_bits=template_kv.v_bits,
            rotate_k=template_kv.rotate_k,
            rotate_v=template_kv.rotate_v,
            slack=template_kv.slack,
        )
        if keys is not None and values is not None and keys.shape[2] > 0:
            out.update(keys, values)
        return out
    if isinstance(template_kv, RotatingKVCache):
        out = RotatingKVCache(max_size=template_kv.max_size)
        if keys is not None and values is not None and keys.shape[2] > 0:
            out.update_and_fetch(keys, values)
        return out
    raise TypeError(f"Unsupported sliding KV template: {type(template_kv)}")


def _array_bytes(arr: mx.array | None) -> bytes:
    if arr is None:
        return b""
    mx.eval(arr)
    # Cast bfloat16 -> float16/uint16 view safely via float32 for deterministic numpy export
    if arr.dtype == mx.bfloat16:
        return np.asarray(arr.astype(mx.float32), dtype=np.float32).tobytes()
    return np.asarray(arr).tobytes()


# ---------------------------------------------------------------------------
# 1. HyLaMAS Hybrid Latent State + Cryptographic Integrity Manifest
# ---------------------------------------------------------------------------


@dataclass
class HybridLatentState:
    """Complete HyLaMAS state of an Inkling-2-Mini agent (Global KV + Sliding KV + 4-tap ShortConv)."""

    num_visits: int
    global_kvs: dict[int, Any]
    sliding_kvs: dict[int, Any]
    conv_states: list[tuple[mx.array | None, ...]]
    prompt_len: int
    total_len: int
    latent_steps: int
    mode: str = "soft_embed"
    source_id: str = ""
    last_hidden: mx.array | None = None
    manifest_hmac: str = ""
    created_at: float = field(default_factory=time.time)

    @property
    def delta_len(self) -> int:
        return max(0, self.total_len - self.prompt_len)

    @property
    def global_visit_ids(self) -> list[int]:
        return sorted(self.global_kvs.keys())

    @property
    def nbytes(self) -> int:
        tot = 0
        for kv in self.global_kvs.values():
            tot += int(getattr(kv, "nbytes", 0))
        for kv in self.sliding_kvs.values():
            tot += int(getattr(kv, "nbytes", 0))
        for tup in self.conv_states:
            for arr in tup:
                if arr is not None:
                    tot += int(arr.nbytes)
        if self.last_hidden is not None:
            tot += int(self.last_hidden.nbytes)
        return tot

    def clone(self) -> HybridLatentState:
        return HybridLatentState(
            num_visits=self.num_visits,
            global_kvs={v: _clone_kv(kv) for v, kv in self.global_kvs.items()},
            sliding_kvs={v: _clone_kv(kv) for v, kv in self.sliding_kvs.items()},
            conv_states=[
                tuple(mx.array(a) if a is not None else None for a in tup)
                for tup in self.conv_states
            ],
            prompt_len=self.prompt_len,
            total_len=self.total_len,
            latent_steps=self.latent_steps,
            mode=self.mode,
            source_id=self.source_id,
            last_hidden=mx.array(self.last_hidden) if self.last_hidden is not None else None,
            manifest_hmac=self.manifest_hmac,
        )

    def compute_manifest(self, secret_key: bytes) -> str:
        """Compute HMAC-SHA256 integrity manifest binding metadata, KV payloads, and ShortConv states."""
        mac = hmac.new(secret_key, digestmod=hashlib.sha256)
        header = struct.pack(">IIII", self.num_visits, self.prompt_len, self.total_len, self.latent_steps)
        mac.update(header)
        mac.update(self.mode.encode("utf-8"))
        mac.update(b"|")
        mac.update(self.source_id.encode("utf-8"))

        for v_idx in range(self.num_visits):
            mac.update(struct.pack(">I", v_idx))
            if v_idx in self.global_kvs:
                kv = self.global_kvs[v_idx]
                mac.update(b"G")
                mac.update(struct.pack(">I", int(kv.offset)))
                if isinstance(kv, HadamardQuantKVCache):
                    s = int(kv.offset)
                    if kv.k_data is not None and s > 0:
                        mac.update(_array_bytes(kv.k_data[..., :s, :]))
                        mac.update(_array_bytes(kv.k_scales[..., :s, :]))
                        mac.update(_array_bytes(kv.v_data[..., :s, :]))
                        mac.update(_array_bytes(kv.v_scales[..., :s, :]))
                elif isinstance(kv, KVCache) and kv.keys is not None and kv.offset > 0:
                    mac.update(_array_bytes(kv.keys[..., : kv.offset, :]))
                    mac.update(_array_bytes(kv.values[..., : kv.offset, :]))
            elif v_idx in self.sliding_kvs:
                kv = self.sliding_kvs[v_idx]
                mac.update(b"S")
                mac.update(struct.pack(">I", int(kv.offset)))
                if isinstance(kv, QuantRotatingKVCache) and kv.k_data is not None and kv.offset > 0:
                    n_s = min(int(kv.offset), kv.max_cap)
                    mac.update(_array_bytes(kv.k_data[..., :n_s, :]))
                    mac.update(_array_bytes(kv.k_scales[..., :n_s, :]))
                    mac.update(_array_bytes(kv.v_data[..., :n_s, :]))
                    mac.update(_array_bytes(kv.v_scales[..., :n_s, :]))
                elif isinstance(kv, RotatingKVCache) and kv.keys is not None and kv.offset > 0:
                    mac.update(_array_bytes(kv.keys))
                    mac.update(_array_bytes(kv.values))
            if v_idx < len(self.conv_states):
                for c_arr in self.conv_states[v_idx]:
                    mac.update(b"C")
                    mac.update(_array_bytes(c_arr))
        return mac.hexdigest()

    def seal(self, secret_key: bytes) -> str:
        self.manifest_hmac = self.compute_manifest(secret_key)
        return self.manifest_hmac

    def verify(self, secret_key: bytes) -> bool:
        if not self.manifest_hmac:
            return False
        expected = self.compute_manifest(secret_key)
        return hmac.compare_digest(self.manifest_hmac, expected)

    def to_cache_list(self) -> list[CacheList]:
        """Materialize a fresh independent `list[CacheList]` ready to pass into `model(..., cache=...)`."""
        caches: list[CacheList] = []
        for v_idx in range(self.num_visits):
            if v_idx in self.global_kvs:
                kv = _clone_kv(self.global_kvs[v_idx])
            elif v_idx in self.sliding_kvs:
                kv = _clone_kv(self.sliding_kvs[v_idx])
            else:
                raise KeyError(f"Visit {v_idx} missing from HybridLatentState")
            conv_tup = self.conv_states[v_idx]
            conv = ArraysCache(len(conv_tup))
            for j, arr in enumerate(conv_tup):
                if arr is not None:
                    conv[j] = mx.array(arr)
            caches.append(CacheList(kv, conv))
        return caches


def snapshot_hybrid_cache(
    cache: list[Any],
    *,
    prompt_len: int,
    latent_steps: int = 0,
    mode: str = "soft_embed",
    source_id: str = "",
    last_hidden: mx.array | None = None,
) -> HybridLatentState:
    """Capture a complete HyLaMAS snapshot from an Inkling `list[CacheList]`."""
    global_kvs: dict[int, Any] = {}
    sliding_kvs: dict[int, Any] = {}
    conv_states: list[tuple[mx.array | None, ...]] = []
    total_len = prompt_len
    for v_idx, pair in enumerate(cache):
        kv_c, conv_c = pair[0], pair[1]
        cloned = _clone_kv(kv_c)
        if isinstance(kv_c, (QuantRotatingKVCache, RotatingKVCache)):
            sliding_kvs[v_idx] = cloned
        else:
            global_kvs[v_idx] = cloned
            total_len = int(cloned.offset)
        n_conv = len(conv_c.cache) if hasattr(conv_c, "cache") else 4
        conv_states.append(tuple(mx.array(conv_c[j]) if conv_c[j] is not None else None for j in range(n_conv)))
    return HybridLatentState(
        num_visits=len(cache),
        global_kvs=global_kvs,
        sliding_kvs=sliding_kvs,
        conv_states=conv_states,
        prompt_len=prompt_len,
        total_len=total_len,
        latent_steps=latent_steps,
        mode=mode,
        source_id=source_id,
        last_hidden=mx.array(last_hidden) if last_hidden is not None else None,
    )


# ---------------------------------------------------------------------------
# 2. Training-Free Latent Feedback Projectors (LatentMAS + SoftEmbed)
# ---------------------------------------------------------------------------


class LatentProjector:
    """Projects a last-layer hidden state `h_t` [1, 1, D] back onto Inkling's input embedding manifold.

    Supports three training-free projection modes:
      - `soft_embed`: Top-K temperature-scaled probability-weighted embedding combination.
        Works natively with quantized weights (NVFP4/4-bit) and guarantees staying in the
        convex hull of `embed_norm(embed_tokens)`.
      - `latentmas_ridge`: Exact LatentMAS (ICML 2026) closed-form ridge alignment operator
        W_a = (W_out^T W_out + lam * I)^-1 W_out^T W_in with RMS norm matching.
      - `norm_match`: Zero-lm_head direct RMS-matched hidden-state feedback (fast ablation).
    """

    def __init__(
        self,
        model: Any,
        *,
        mode: str = "soft_embed",
        top_k: int = 32,
        temperature: float = 1.0,
        ridge_lambda: float = 1e-2,
        ridge_vocab_sample: int = 4096,
    ):
        if mode not in ("soft_embed", "latentmas_ridge", "norm_match"):
            raise ValueError(f"Unknown LatentProjector mode: {mode}")
        self.model = model
        self.mode = mode
        self.top_k = max(2, int(top_k))
        self.temperature = max(1e-3, float(temperature))
        self.ridge_lambda = float(ridge_lambda)
        self.ridge_vocab_sample = int(ridge_vocab_sample)
        self._target_rms: float | None = None
        self._w_align: mx.array | None = None

    def _estimate_target_rms(self) -> float:
        if self._target_rms is not None:
            return self._target_rms
        vocab_n = int(getattr(self.model.args.text, "unpadded_vocab_size", self.model.args.text.vocab_size))
        n_samp = min(512, vocab_n)
        idx = mx.arange(n_samp, dtype=mx.int32)[None, :]
        embs = self.model.language_model.embed(idx).astype(mx.float32)
        rms = mx.sqrt(mx.mean(embs * embs, axis=-1))
        val = float(mx.mean(rms).item())
        self._target_rms = max(val, 1e-4)
        return self._target_rms

    def _match_rms(self, x: mx.array) -> mx.array:
        target = self._estimate_target_rms()
        xf = x.astype(mx.float32)
        cur = mx.sqrt(mx.maximum(mx.mean(xf * xf, axis=-1, keepdims=True), 1e-12))
        return (xf * (target / cur)).astype(x.dtype)

    def _ensure_ridge_matrix(self) -> mx.array:
        if self._w_align is not None:
            return self._w_align
        vocab_n = int(getattr(self.model.args.text, "unpadded_vocab_size", self.model.args.text.vocab_size))
        n_rows = min(vocab_n, self.ridge_vocab_sample)
        step = max(1, vocab_n // n_rows)
        ids = mx.arange(0, vocab_n, step, dtype=mx.int32)[:n_rows]
        # W_in: normalized input embeddings [N, D]
        w_in = self.model.language_model.embed(ids[None, :])[0].astype(mx.float32)
        # W_out: extract rows of lm_head weight (works for nn.Linear or QuantizedLinear)
        lm_head = self.model.lm_head
        if hasattr(lm_head, "scales") and hasattr(mx, "dequantize"):
            full_w = mx.dequantize(
                lm_head.weight,
                lm_head.scales,
                getattr(lm_head, "biases", None),
                group_size=getattr(lm_head, "group_size", 64),
                bits=getattr(lm_head, "bits", 4),
            )
            w_out = full_w[ids].astype(mx.float32)
        else:
            w_out = lm_head.weight[ids].astype(mx.float32)
        mx.eval(w_in, w_out)
        w_out_np = np.asarray(w_out, dtype=np.float32)
        w_in_np = np.asarray(w_in, dtype=np.float32)
        d = w_out_np.shape[1]
        gram = w_out_np.T @ w_out_np + self.ridge_lambda * np.eye(d, dtype=np.float32)
        rhs = w_out_np.T @ w_in_np
        w_a = np.linalg.solve(gram, rhs).astype(np.float32)
        self._w_align = mx.array(w_a, dtype=mx.float32)
        mx.eval(self._w_align)
        return self._w_align

    def project(self, last_hidden: mx.array) -> mx.array:
        """Map `last_hidden` [1, 1, D] -> continuous input embedding [1, 1, D]."""
        dtype = last_hidden.dtype
        if self.mode == "norm_match":
            return self._match_rms(last_hidden).astype(dtype)

        if self.mode == "latentmas_ridge":
            w_a = self._ensure_ridge_matrix()
            proj = last_hidden.astype(mx.float32) @ w_a
            return self._match_rms(proj).astype(dtype)

        # mode == "soft_embed": Top-K softmax mixture over embed_norm(embed_tokens)
        logits = self.model.project_logits(last_hidden)[0, -1, :].astype(mx.float32)  # [V]
        k = min(self.top_k, logits.shape[-1])
        top_idx = mx.argpartition(-logits, kth=k - 1)[:k]
        top_lg = logits[top_idx] / self.temperature
        probs = mx.softmax(top_lg, axis=-1)  # [k]
        embs = self.model.language_model.embed(top_idx[None, :])[0].astype(mx.float32)  # [k, D]
        mixed = mx.sum(probs[:, None] * embs, axis=0, keepdims=True)[None, :, :]  # [1, 1, D]
        return self._match_rms(mixed).astype(dtype)


# ---------------------------------------------------------------------------
# 3. Wordless Latent Stepping, Selective Filtering (KITE / SelectKV) & Handoff
# ---------------------------------------------------------------------------


def _select_delta_indices(keys_delta: mx.array, keep_ratio: float) -> mx.array:
    """SelectKV boundary-aware salience selection over delta positions [0..L-1].

    Always preserves first and last boundary positions of the latent thought sequence,
    filling the remaining budget with the highest mean-L2 K-norm positions in original
    chronological order.
    """
    L = int(keys_delta.shape[2])
    if keep_ratio >= 1.0 or L <= 2:
        return mx.arange(L, dtype=mx.int32)
    target = max(2, min(L, int(round(L * keep_ratio))))
    if target >= L:
        return mx.arange(L, dtype=mx.int32)
    # Salience per position: mean L2 norm across heads
    kf = keys_delta[0].astype(mx.float32)  # [Hkv, L, D]
    norms = mx.mean(mx.sqrt(mx.sum(kf * kf, axis=-1) + 1e-12), axis=0)  # [L]
    mx.eval(norms)
    scores = np.asarray(norms, dtype=np.float32)
    interior = list(range(1, L - 1))
    interior.sort(key=lambda pos: (-float(scores[pos]), pos))
    chosen = sorted([0, L - 1] + interior[: max(0, target - 2)])
    return mx.array(chosen, dtype=mx.int32)


def filter_latent_state(
    state: HybridLatentState,
    *,
    kite_visits: Sequence[int] | None = None,
    select_keep_ratio: float = 1.0,
) -> HybridLatentState:
    """Apply KITE (key-layer selection) and/or SelectKV (salience pruning) to the latent delta `[prompt_len:]`."""
    out = state.clone()
    p_len = out.prompt_len
    if out.delta_len <= 0:
        return out
    kite_set = set(kite_visits) if kite_visits is not None else None
    new_total = out.total_len

    for v_idx in out.global_visit_ids:
        kv = out.global_kvs[v_idx]
        k_all, v_all = _fetch_global_kv_tensors(kv)
        k_pref, v_pref = k_all[..., :p_len, :], v_all[..., :p_len, :]
        k_del, v_del = k_all[..., p_len:, :], v_all[..., p_len:, :]

        if kite_set is not None and v_idx not in kite_set:
            # Non-key visit: keep prefix only (zero latent delta bandwidth on this layer!)
            out.global_kvs[v_idx] = _rebuild_global_kv_like(kv, k_pref, v_pref)
            continue

        if select_keep_ratio < 1.0 and k_del.shape[2] > 2:
            idx = _select_delta_indices(k_del, select_keep_ratio)
            k_del = mx.take(k_del, idx, axis=2)
            v_del = mx.take(v_del, idx, axis=2)
            new_total = p_len + int(k_del.shape[2])

        k_new = mx.concatenate([k_pref, k_del], axis=2)
        v_new = mx.concatenate([v_pref, v_del], axis=2)
        out.global_kvs[v_idx] = _rebuild_global_kv_like(kv, k_new, v_new)

    if kite_set is not None and len(kite_set) == 0:
        new_total = p_len
    out.total_len = new_total
    out.manifest_hmac = ""  # Filtered state must be re-sealed if integrity is required
    return out


def zero_latent_delta(state: HybridLatentState) -> HybridLatentState:
    """NULL CONTROL for 2026 causal audits: strips all latent delta positions, leaving only the prompt prefix."""
    out = state.clone()
    p_len = out.prompt_len
    for v_idx in out.global_visit_ids:
        kv = out.global_kvs[v_idx]
        if int(kv.offset) > p_len:
            k_all, v_all = _fetch_global_kv_tensors(kv)
            out.global_kvs[v_idx] = _rebuild_global_kv_like(kv, k_all[..., :p_len, :], v_all[..., :p_len, :])
    for v_idx, kv in list(out.sliding_kvs.items()):
        if int(kv.offset) > p_len:
            k_t, v_t = _fetch_sliding_kv_temporal(kv)
            if k_t is not None and v_t is not None:
                trim_n = min(int(kv.offset) - p_len, int(k_t.shape[2]))
                keep_k = k_t[..., :-trim_n, :] if trim_n < k_t.shape[2] else k_t[..., :0, :]
                keep_v = v_t[..., :-trim_n, :] if trim_n < v_t.shape[2] else v_t[..., :0, :]
                out.sliding_kvs[v_idx] = _rebuild_sliding_kv_like(kv, keep_k, keep_v)
    out.total_len = p_len
    out.latent_steps = 0
    out.mode = "zeroed_control"
    out.manifest_hmac = ""
    return out


def run_latent_steps(
    model: Any,
    prompt_ids: list[int],
    *,
    n_latent_steps: int = 16,
    mode: str = "soft_embed",
    kv_mode: str = "tiered",
    sliding_kv_mode: str = "k8v4",
    projector: LatentProjector | None = None,
    source_id: str = "",
    secret_key: bytes | None = None,
    prefill_chunk: int = 512,
    num_passes: int | None = None,
) -> HybridLatentState:
    """Run wordless autoregressive latent reasoning on `model` and return a HyLaMAS `HybridLatentState`.

    Zero discrete text tokens are decoded by the sender. After prefilling `prompt_ids`,
    the sender runs `n_latent_steps` continuous forward steps via `input_embeddings`, updating
    all Global KV, Sliding Ring KV, and 4-tap ShortConv buffers in place.
    """
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")
    cache = model.make_cache(num_passes=num_passes, kv_mode=kv_mode, sliding_kv_mode=sliding_kv_mode)
    proj = projector or LatentProjector(model, mode=mode)

    # 1. Chunked prefill of prompt_ids (no logits computed)
    n = len(prompt_ids)
    last_h: mx.array | None = None
    for s0 in range(0, n, prefill_chunk):
        s1 = min(n, s0 + prefill_chunk)
        xc = mx.array([prompt_ids[s0:s1]], dtype=mx.int32)
        h = model.language_model(xc, cache=cache, num_passes=num_passes)
        last_h = h[:, -1:, :]
        mx.eval(cache, last_h)

    # 2. Wordless continuous latent thinking steps (no vocabulary decoding!)
    dummy_in = mx.zeros((1, 1), dtype=mx.int32)
    for _ in range(max(0, int(n_latent_steps))):
        assert last_h is not None
        e_lat = proj.project(last_h)  # [1, 1, D]
        h = model.language_model(dummy_in, cache=cache, input_embeddings=e_lat, num_passes=num_passes)
        last_h = h[:, -1:, :]
        mx.eval(cache, last_h)

    state = snapshot_hybrid_cache(
        cache,
        prompt_len=n,
        latent_steps=max(0, int(n_latent_steps)),
        mode=proj.mode,
        source_id=source_id,
        last_hidden=last_h,
    )
    if secret_key is not None:
        state.seal(secret_key)
    return state


@dataclass
class HandoffResult:
    output_ids: list[int]
    latent_steps_received: int
    receiver_suffix_tokens: int
    generated_tokens: int
    elapsed_ms: float
    manifest_verified: bool | None = None


def latent_handoff(
    model: Any,
    state: HybridLatentState,
    receiver_suffix_ids: list[int],
    *,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float | None = None,
    eos_ids: set[int] | None = None,
    kite_visits: Sequence[int] | None = None,
    select_keep_ratio: float = 1.0,
    secret_key: bytes | None = None,
    num_passes: int | None = None,
) -> HandoffResult:
    """Transfer a `HybridLatentState` into a Receiver agent, prefill only its suffix, and decode."""
    t0 = time.perf_counter()
    verified: bool | None = None
    if secret_key is not None:
        verified = state.verify(secret_key)
        if not verified:
            raise ValueError("HybridLatentState HMAC-SHA256 integrity verification failed (tampered or mismatched state)")

    work_state = state
    if kite_visits is not None or select_keep_ratio < 1.0:
        work_state = filter_latent_state(state, kite_visits=kite_visits, select_keep_ratio=select_keep_ratio)

    cache = work_state.to_cache_list()
    if eos_ids is None:
        eos_ids = {int(getattr(model.args, "eos_token_id", -1)), TOK_END_SAMPLING}

    # Prefill receiver's short role/question suffix over the inherited latent KV + ShortConv state
    last_logits: mx.array | None = None
    if receiver_suffix_ids:
        for s0 in range(0, len(receiver_suffix_ids), 512):
            s1 = min(len(receiver_suffix_ids), s0 + 512)
            is_last = s1 >= len(receiver_suffix_ids)
            xc = mx.array([receiver_suffix_ids[s0:s1]], dtype=mx.int32)
            lg = model(
                xc,
                cache=cache,
                num_passes=num_passes,
                return_logits=is_last,
                last_token_only=is_last,
            )
            if is_last and lg is not None:
                last_logits = lg[:, -1, :]
                mx.eval(last_logits, cache)
            else:
                mx.eval(cache)
    else:
        if work_state.last_hidden is None:
            raise ValueError("receiver_suffix_ids is empty and state.last_hidden is None")
        last_logits = model.project_logits(work_state.last_hidden)[:, -1, :]
        mx.eval(last_logits)

    out_ids: list[int] = []
    assert last_logits is not None
    tok = _sample_token(last_logits[0], temperature=temperature, top_p=top_p)
    for _ in range(max(0, int(max_tokens))):
        if tok in eos_ids:
            break
        out_ids.append(tok)
        if len(out_ids) >= max_tokens:
            break
        xc = mx.array([[tok]], dtype=mx.int32)
        lg = model(xc, cache=cache, num_passes=num_passes, return_logits=True, last_token_only=True)
        assert lg is not None
        mx.eval(lg, cache)
        tok = _sample_token(lg[0, -1, :], temperature=temperature, top_p=top_p)

    return HandoffResult(
        output_ids=out_ids,
        latent_steps_received=work_state.delta_len,
        receiver_suffix_tokens=len(receiver_suffix_ids),
        generated_tokens=len(out_ids),
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        manifest_verified=verified,
    )


# ---------------------------------------------------------------------------
# 4. CanonicalMerge (Jul 2026 CvRDT): Permutation-Invariant Parallel KV Merging
# ---------------------------------------------------------------------------


def _branch_canonical_key(state: HybridLatentState, mid_global_visit: int) -> tuple[float, str]:
    """Deterministic CvRDT sort key: mean L2 K-norm on private delta at middle global visit + content digest."""
    kv = state.global_kvs[mid_global_visit]
    k_all, _ = _fetch_global_kv_tensors(kv, dtype=mx.float32)
    k_del = k_all[..., state.prompt_len :, :]
    if k_del.shape[2] == 0:
        return (0.0, hashlib.sha256(b"empty").hexdigest())
    mean_norm = float(mx.mean(mx.sqrt(mx.sum(k_del * k_del, axis=-1) + 1e-12)).item())
    # Round norm to 6 decimals so tiny FP tie-breaks are decided by deterministic SHA-256 of delta bytes
    digest = hashlib.sha256(_array_bytes(k_del)).hexdigest()
    return (round(mean_norm, 6), digest)


def canonical_merge_states(
    branches: Sequence[HybridLatentState],
    *,
    per_branch_keep_ratio: float = 1.0,
    secret_key: bytes | None = None,
) -> HybridLatentState:
    """Merge N parallel `HybridLatentState` branches commutatively (bit-identical under any permutation!).

    Implements CanonicalMerge (Jul 2026) extended for HyLaMAS hybrid caches:
      - Shared prefix `[:p_len]` is kept ONCE (zero duplication).
      - Private latent deltas `[p_len:]` are sorted canonically by middle-global-visit mean K-norm
        (with SHA-256 tie-breaker) and concatenated across all global visits.
      - Sliding-window KV rings concatenate canonical private tails capped to `max_size`.
      - 4-tap ShortConv recurrent buffers are combined via exact commutative mean in float32
        (sorted order before summation guarantees identical floating-point rounding across permutations!).
    """
    if not branches:
        raise ValueError("canonical_merge_states requires at least 1 branch")
    if len(branches) == 1:
        out = branches[0].clone()
        if secret_key is not None:
            out.seal(secret_key)
        return out

    ref = branches[0]
    p_len = ref.prompt_len
    n_visits = ref.num_visits
    g_ids = ref.global_visit_ids
    if not g_ids:
        raise ValueError("Branches must contain at least one global attention visit")
    for b in branches[1:]:
        if b.num_visits != n_visits or b.prompt_len != p_len or b.global_visit_ids != g_ids:
            raise ValueError("All branches in canonical_merge_states must share identical visit layout and prompt_len")

    mid_visit = g_ids[len(g_ids) // 2]
    ordered = sorted(branches, key=lambda st: _branch_canonical_key(st, mid_visit))

    # Merge Global KV visits: shared prefix + canonical concatenated private deltas
    merged_global: dict[int, Any] = {}
    merged_total_len = p_len
    for v_idx in g_ids:
        k_ref, v_ref = _fetch_global_kv_tensors(ordered[0].global_kvs[v_idx])
        k_parts = [k_ref[..., :p_len, :]]
        v_parts = [v_ref[..., :p_len, :]]
        for st in ordered:
            kb, vb = _fetch_global_kv_tensors(st.global_kvs[v_idx])
            kd, vd = kb[..., p_len:, :], vb[..., p_len:, :]
            if kd.shape[2] == 0:
                continue
            if per_branch_keep_ratio < 1.0 and kd.shape[2] > 2:
                idx = _select_delta_indices(kd, per_branch_keep_ratio)
                kd = mx.take(kd, idx, axis=2)
                vd = mx.take(vd, idx, axis=2)
            k_parts.append(kd)
            v_parts.append(vd)
        k_cat = mx.concatenate(k_parts, axis=2)
        v_cat = mx.concatenate(v_parts, axis=2)
        merged_global[v_idx] = _rebuild_global_kv_like(ordered[0].global_kvs[v_idx], k_cat, v_cat)
        merged_total_len = int(k_cat.shape[2])

    # Merge Sliding-Window visits: shared prefix tail + canonical private tails, capped to window
    merged_sliding: dict[int, Any] = {}
    for v_idx in sorted(ref.sliding_kvs.keys()):
        tmpl = ordered[0].sliding_kvs[v_idx]
        max_w = int(tmpl.max_size)
        k_ref, v_ref = _fetch_sliding_kv_temporal(tmpl)
        if k_ref is None or v_ref is None:
            merged_sliding[v_idx] = _rebuild_sliding_kv_like(tmpl, None, None)
            continue
        # Extract shared prefix portion that still sits inside the sliding window
        ref_delta = ordered[0].delta_len
        shared_keep = max(0, int(k_ref.shape[2]) - ref_delta)
        k_parts = [k_ref[..., :shared_keep, :]] if shared_keep > 0 else []
        v_parts = [v_ref[..., :shared_keep, :]] if shared_keep > 0 else []
        for st in ordered:
            kb, vb = _fetch_sliding_kv_temporal(st.sliding_kvs[v_idx])
            if kb is None or vb is None or st.delta_len <= 0:
                continue
            take_n = min(st.delta_len, int(kb.shape[2]))
            k_parts.append(kb[..., -take_n:, :])
            v_parts.append(vb[..., -take_n:, :])
        if k_parts:
            k_cat = mx.concatenate(k_parts, axis=2)[..., -max_w:, :]
            v_cat = mx.concatenate(v_parts, axis=2)[..., -max_w:, :]
            merged_sliding[v_idx] = _rebuild_sliding_kv_like(tmpl, k_cat, v_cat)
        else:
            merged_sliding[v_idx] = _rebuild_sliding_kv_like(tmpl, None, None)

    # Merge 4-tap ShortConv states in canonical order (exact bit-identical float32 mean!)
    merged_convs: list[tuple[mx.array | None, ...]] = []
    for v_idx in range(n_visits):
        n_taps = len(ordered[0].conv_states[v_idx])
        merged_tup: list[mx.array | None] = []
        for j in range(n_taps):
            arrs = [st.conv_states[v_idx][j] for st in ordered if st.conv_states[v_idx][j] is not None]
            if not arrs:
                merged_tup.append(None)
            else:
                orig_dtype = arrs[0].dtype
                acc = arrs[0].astype(mx.float32)
                for a in arrs[1:]:
                    acc = acc + a.astype(mx.float32)
                merged_tup.append((acc / float(len(arrs))).astype(orig_dtype))
        merged_convs.append(tuple(merged_tup))

    merged_last_h: mx.array | None = None
    hs = [st.last_hidden for st in ordered if st.last_hidden is not None]
    if hs:
        acc_h = hs[0].astype(mx.float32)
        for h in hs[1:]:
            acc_h = acc_h + h.astype(mx.float32)
        merged_last_h = (acc_h / float(len(hs))).astype(hs[0].dtype)

    out = HybridLatentState(
        num_visits=n_visits,
        global_kvs=merged_global,
        sliding_kvs=merged_sliding,
        conv_states=merged_convs,
        prompt_len=p_len,
        total_len=merged_total_len,
        latent_steps=sum(st.latent_steps for st in ordered),
        mode=f"canonical_merge({len(ordered)})",
        source_id="+".join(st.source_id or f"b{i}" for i, st in enumerate(ordered)),
        last_hidden=merged_last_h,
    )
    if secret_key is not None:
        out.seal(secret_key)
    return out


# ---------------------------------------------------------------------------
# 5. 2026 Causal Audit Harness (*Do Latent Channels Actually Communicate?*)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AuditTask:
    task_id: str
    sender_prompt_ids: list[int]
    receiver_suffix_ids: list[int]
    expected_answer: str


@dataclass
class CausalAuditReport:
    n_tasks: int
    mode: str
    n_latent_steps: int
    acc_text_handoff: float
    acc_latent_real: float
    acc_latent_deranged: float
    acc_latent_zeroed: float
    causal_lift: float  # acc_latent_real - acc_latent_deranged
    null_lift: float  # acc_latent_real - acc_latent_zeroed
    mean_text_sender_tokens: float
    mean_latent_ms: float
    mean_text_ms: float
    per_task: list[dict[str, Any]]

    def passes_causal_gate(self, min_causal_lift: float = 0.05) -> bool:
        """Gate from 2026 causal audits: real latent channel must beat deranged control!"""
        return self.causal_lift >= min_causal_lift and self.acc_latent_real >= self.acc_latent_zeroed


def run_causal_audit(
    model: Any,
    tasks: Sequence[AuditTask],
    *,
    decode_fn: Callable[[list[int]], str],
    encode_fn: Callable[[str], list[int]],
    grade_fn: Callable[[str, str], bool],
    n_latent_steps: int = 12,
    latent_mode: str = "soft_embed",
    text_plan_tokens: int = 48,
    receiver_max_tokens: int = 48,
    kv_mode: str = "tiered",
    sliding_kv_mode: str = "k8v4",
    kite_visits: Sequence[int] | None = None,
    select_keep_ratio: float = 1.0,
    secret_key: bytes = b"next-lm-phase2-audit",
) -> CausalAuditReport:
    """Execute the 4-arm 2026 causal audit across `tasks`:
      1. `text_handoff`: sender generates discrete text plan -> receiver prefills prompt + plan + suffix
      2. `latent_real`: sender runs wordless `run_latent_steps` -> receiver inherits exact HybridLatentState
      3. `latent_deranged`: CAUSAL CONTROL — receiver inherits sender latent delta from task `(i + 1) % N`
      4. `latent_zeroed`: NULL CONTROL — receiver inherits prefix only (zero latent delta)
    """
    if len(tasks) < 2:
        raise ValueError("Causal audit requires at least 2 tasks for deranged control pairing")

    projector = LatentProjector(model, mode=latent_mode)

    # First produce all sender latent states (needed to form deranged control pairs cleanly)
    sender_states: list[HybridLatentState] = []
    latent_sender_ms: list[float] = []
    for t in tasks:
        t0 = time.perf_counter()
        st = run_latent_steps(
            model,
            t.sender_prompt_ids,
            n_latent_steps=n_latent_steps,
            mode=latent_mode,
            kv_mode=kv_mode,
            sliding_kv_mode=sliding_kv_mode,
            projector=projector,
            source_id=t.task_id,
            secret_key=secret_key,
        )
        latent_sender_ms.append((time.perf_counter() - t0) * 1000.0)
        sender_states.append(st)

    rows: list[dict[str, Any]] = []
    hits = {"text": 0, "real": 0, "deranged": 0, "zeroed": 0}
    text_sender_toks: list[int] = []
    text_ms_list: list[float] = []
    lat_ms_list: list[float] = []

    n = len(tasks)
    for i, task in enumerate(tasks):
        st_real = sender_states[i]
        st_deranged = sender_states[(i + 1) % n]
        st_zeroed = zero_latent_delta(st_real)
        st_zeroed.seal(secret_key)

        # Arm 1: Text handoff baseline (sender decodes text plan -> receiver prefills full text)
        t_txt0 = time.perf_counter()
        plan_res = latent_handoff(
            model,
            st_zeroed,
            [],
            max_tokens=text_plan_tokens,
            temperature=0.0,
            secret_key=secret_key,
        )
        plan_text = decode_fn(plan_res.output_ids)
        text_sender_toks.append(plan_res.generated_tokens)
        full_recv_ids = list(task.sender_prompt_ids) + encode_fn(plan_text) + list(task.receiver_suffix_ids)
        st_text_prefill = run_latent_steps(
            model,
            full_recv_ids,
            n_latent_steps=0,
            mode=latent_mode,
            kv_mode=kv_mode,
            sliding_kv_mode=sliding_kv_mode,
            projector=projector,
            source_id=f"{task.task_id}:text",
            secret_key=secret_key,
        )
        txt_out_res = latent_handoff(
            model,
            st_text_prefill,
            [],
            max_tokens=receiver_max_tokens,
            temperature=0.0,
            secret_key=secret_key,
        )
        txt_ms = (time.perf_counter() - t_txt0) * 1000.0
        text_ms_list.append(txt_ms)
        txt_ans = decode_fn(txt_out_res.output_ids)

        # Arm 2: Real wordless latent handoff
        real_res = latent_handoff(
            model,
            st_real,
            task.receiver_suffix_ids,
            max_tokens=receiver_max_tokens,
            temperature=0.0,
            kite_visits=kite_visits,
            select_keep_ratio=select_keep_ratio,
            secret_key=secret_key,
        )
        lat_ms_list.append(latent_sender_ms[i] + real_res.elapsed_ms)
        real_ans = decode_fn(real_res.output_ids)

        # Arm 3: Deranged causal control (wrong task's latent state!)
        der_res = latent_handoff(
            model,
            st_deranged,
            task.receiver_suffix_ids,
            max_tokens=receiver_max_tokens,
            temperature=0.0,
            kite_visits=kite_visits,
            select_keep_ratio=select_keep_ratio,
            secret_key=secret_key,
        )
        der_ans = decode_fn(der_res.output_ids)

        # Arm 4: Zeroed null control (prefix only, 0 latent steps)
        zero_res = latent_handoff(
            model,
            st_zeroed,
            task.receiver_suffix_ids,
            max_tokens=receiver_max_tokens,
            temperature=0.0,
            secret_key=secret_key,
        )
        zero_ans = decode_fn(zero_res.output_ids)

        ok_t = bool(grade_fn(txt_ans, task.expected_answer))
        ok_r = bool(grade_fn(real_ans, task.expected_answer))
        ok_d = bool(grade_fn(der_ans, task.expected_answer))
        ok_z = bool(grade_fn(zero_ans, task.expected_answer))
        hits["text"] += int(ok_t)
        hits["real"] += int(ok_r)
        hits["deranged"] += int(ok_d)
        hits["zeroed"] += int(ok_z)
        rows.append(
            {
                "task_id": task.task_id,
                "expected": task.expected_answer,
                "text_ok": ok_t,
                "real_ok": ok_r,
                "deranged_ok": ok_d,
                "zeroed_ok": ok_z,
                "text_sender_tokens": plan_res.generated_tokens,
                "latent_delta_tokens": real_res.latent_steps_received,
            }
        )

    acc_t = hits["text"] / n
    acc_r = hits["real"] / n
    acc_d = hits["deranged"] / n
    acc_z = hits["zeroed"] / n
    return CausalAuditReport(
        n_tasks=n,
        mode=latent_mode,
        n_latent_steps=n_latent_steps,
        acc_text_handoff=round(acc_t, 4),
        acc_latent_real=round(acc_r, 4),
        acc_latent_deranged=round(acc_d, 4),
        acc_latent_zeroed=round(acc_z, 4),
        causal_lift=round(acc_r - acc_d, 4),
        null_lift=round(acc_r - acc_z, 4),
        mean_text_sender_tokens=round(sum(text_sender_toks) / n, 2),
        mean_latent_ms=round(sum(lat_ms_list) / n, 2),
        mean_text_ms=round(sum(text_ms_list) / n, 2),
        per_task=rows,
    )
