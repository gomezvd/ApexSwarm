"""PHOTON-Draft v2: Lossless Hierarchical Parallel Speculative Drafter in MLX.

Grounded in PHOTON (ACL 2026, Section 2.1.2 — Top-Down Parallel Local Decoder
D = G o U) and enhanced in v2 with:
  1. Bounded O(1) Sliding-Window Context Ring Buffer (`W = 64` recent target
     hidden/tap states cached once per committed token as fixed-shape pre-RoPE
     `(K_ctx, V_ctx)` ring buffers — strictly O(1) memory vs sequence length T,
     `< 200 KB` for 1.5B, zero RoPE drift and zero `mx.compile` recompiles).
  2. Identity-Preserving Context Converter `U`: combines per-layer learned
     convex tap fusion (`softmax(fuse_logits)`) with a compact low-rank anchor
     adapter (`u_down` -> `u_up`) and PHOTON 1D-convolution slot expansion
     (`slot_conv`) that preserves the target model's native 151k-token
     embedding geometry and warm-started tail layers.
  3. Parallel Bounded Local Decoder `G`: cross-attends from the `K` block
     queries over the bounded `W`-slot ring buffer + `K` draft slots in a
     SINGLE parallel forward pass, with optional Q8 fused projections
     (`fuse_projections(quantize_bits=8)`) for `< 2.0 ms` M5 Max draft latency.
  4. Confidence-Gated Adaptive Block Size (`adaptive_k=True`): combines an
     ultra-fast early-exit pre-gate (`conf_head`) with post-draft Bayes-optimal
     expected-throughput selection over `K in {0 (skip verify!), 2, 4, 8}`,
     remaining 100.0% lossless for both greedy (`T = 0`) and stochastic
     Leviathan et al. rejection sampling (`T > 0, top_p`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import random
import time
from typing import Any, Callable, Iterator, Sequence

import mlx.core as mx
from mlx import nn
import numpy as np

try:
    from mlx_lm.models.base import create_attention_mask as _mlx_lm_create_attention_mask
    from mlx_lm.models.cache import (
        make_prompt_cache as _mlx_lm_make_prompt_cache,
        trim_prompt_cache as _mlx_lm_trim_prompt_cache,
    )
except Exception:  # pragma: no cover - fallback when mlx_lm is absent
    _mlx_lm_create_attention_mask = None
    _mlx_lm_make_prompt_cache = None
    _mlx_lm_trim_prompt_cache = None


_DTYPE_MAP = {
    "float32": mx.float32,
    "fp32": mx.float32,
    "float16": mx.float16,
    "fp16": mx.float16,
    "bfloat16": mx.bfloat16,
    "bf16": mx.bfloat16,
}

_DTYPE_BYTES = {
    "float32": 4,
    "fp32": 4,
    "float16": 2,
    "fp16": 2,
    "bfloat16": 2,
    "bf16": 2,
}


def resolve_mlx_dtype(name: str) -> mx.Dtype:
    key = str(name).strip().lower()
    if key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype={name!r}; expected one of {sorted(_DTYPE_MAP)}")
    return _DTYPE_MAP[key]


def _dtype_nbytes(name: str) -> int:
    key = str(name).strip().lower()
    return _DTYPE_BYTES.get(key, 2)


@dataclass
class PHOTONDraftConfig:
    """Configuration for PHOTON-Draft v2 (`D = G o U` + O(1) sliding window)."""

    target_hidden_size: int = 1536
    vocab_size: int = 151936
    draft_hidden_size: int = 1536
    intermediate_size: int = 8960
    num_layers: int = 3
    num_heads: int = 12
    num_kv_heads: int = 2
    head_dim: int = 128
    prefix_len: int = 4  # Compatibility metadata (R=4 conditioning / slot count)
    context_window: int = 64  # W: bounded O(1) sliding-window ring buffer (0 = stateless)
    max_block_size: int = 16  # Supports K = 2, 4, 8, 16 from one checkpoint
    default_block_size: int = 8
    tap_layers: tuple[int, ...] = (2, 10, 18, 24)  # Plus final post-norm hidden state h_t
    u_bottleneck_dim: int = 384
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    qkv_bias: bool = True
    use_qk_norm: bool = False
    use_out_proj: bool = False
    tie_target_lm_head: bool = True
    bidirectional_block: bool = True
    use_early_exit_gate: bool = True
    warm_start_mode: str = "tail"  # "tail" or "first_and_last"
    dropout: float = 0.0
    architecture_version: int = 2
    target_model_id: str = "mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit"
    dtype: str = "bfloat16"

    @property
    def num_taps(self) -> int:
        """Total target hidden states consumed by Converter U (intermediate taps + final h_t)."""
        return len(self.tap_layers) + 1

    @property
    def mlx_dtype(self) -> mx.Dtype:
        return resolve_mlx_dtype(self.dtype)

    @property
    def ring_kv_bytes(self) -> int:
        """Strictly O(1) byte capacity of the bounded W-slot context KV ring buffer."""
        if self.context_window <= 0:
            return 0
        elem = _dtype_nbytes(self.dtype)
        return int(2 * self.num_layers * self.num_kv_heads * self.context_window * self.head_dim * elem)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tap_layers"] = list(self.tap_layers)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PHOTONDraftConfig":
        cfg = dict(data)
        if "tap_layers" in cfg and cfg["tap_layers"] is not None:
            cfg["tap_layers"] = tuple(int(x) for x in cfg["tap_layers"])
        else:
            cfg["tap_layers"] = ()
        if "context_window" not in cfg:
            cfg["context_window"] = 0
            cfg.setdefault("bidirectional_block", False)
            cfg.setdefault("architecture_version", 1)
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in cfg.items() if k in valid}
        return cls(**filtered)

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> "PHOTONDraftConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class LoRALinear(nn.Module):
    """Low-rank adapter wrapper over a frozen base Linear weight (merged before save)."""

    def __init__(self, base: nn.Linear, rank: int = 64, alpha: float = 64.0):
        super().__init__()
        self.in_features = int(base.weight.shape[1])
        self.out_features = int(base.weight.shape[0])
        self.rank = int(rank)
        self.scale = float(alpha) / float(max(1, rank))
        self.base_weight = mx.stop_gradient(base.weight.astype(mx.float32))
        self.base_bias = (
            mx.stop_gradient(base.bias.astype(mx.float32))
            if getattr(base, "bias", None) is not None
            else None
        )
        self.lora_a = mx.random.normal((self.rank, self.in_features), dtype=mx.float32) * (
            1.0 / np.sqrt(float(self.in_features))
        )
        self.lora_b = mx.zeros((self.out_features, self.rank), dtype=mx.float32)

    def merged_weight(self) -> mx.array:
        return mx.stop_gradient(self.base_weight) + (self.scale * (self.lora_b @ self.lora_a))

    def to_linear(self) -> nn.Linear:
        has_bias = self.base_bias is not None
        lin = nn.Linear(self.in_features, self.out_features, bias=has_bias)
        lin.weight = self.merged_weight()
        if has_bias:
            lin.bias = self.base_bias
        return lin

    def __call__(self, x: mx.array) -> mx.array:
        w = self.merged_weight().astype(x.dtype)
        y = x @ w.T
        if self.base_bias is not None:
            y = y + mx.stop_gradient(self.base_bias).astype(x.dtype)
        return y


def _dequantize_weight(mod: Any) -> mx.array:
    if hasattr(mod, "scales"):
        return mx.dequantize(
            mod.weight,
            mod.scales,
            getattr(mod, "biases", None),
            group_size=mod.group_size,
            bits=mod.bits,
        ).astype(mx.float32)
    return mod.weight.astype(mx.float32)


class ContextConverter(nn.Module):
    """PHOTON §2.1.2 Context Converter `U` (v2 identity-preserving + multi-tap)."""

    def __init__(self, config: PHOTONDraftConfig):
        super().__init__()
        self.config = config
        self.d_target = config.target_hidden_size
        self.d_draft = config.draft_hidden_size
        self.num_taps = config.num_taps
        self.num_layers = config.num_layers
        self.max_block_size = config.max_block_size
        self.u_dim = int(config.u_bottleneck_dim)
        self.same_dim = self.d_draft == self.d_target
        self.dropout_p = float(config.dropout)

        self.tap_in_norms = [
            nn.RMSNorm(self.d_target, eps=config.rms_norm_eps) for _ in range(self.num_taps)
        ]
        self.emb_in_norm = nn.RMSNorm(self.d_target, eps=config.rms_norm_eps)

        init_fl = np.full((self.num_layers, self.num_taps), -1.0, dtype=np.float32)
        pref_idx = max(0, self.num_taps - 2) if self.num_taps >= 2 else 0
        init_fl[:, pref_idx] = 2.0
        self.fuse_logits = mx.array(init_fl, dtype=mx.float32)
        init_ctx_scale = 6.0 if self.same_dim else 1.0
        self.ctx_scale = mx.array(
            np.full((self.num_layers, 1, 1, 1), init_ctx_scale, dtype=np.float32)
        )

        init_u_tap = np.full((self.num_taps,), -1.0, dtype=np.float32)
        init_u_tap[pref_idx] = 2.0
        self.u_tap_logits = mx.array(init_u_tap, dtype=mx.float32)

        if not self.same_dim:
            self.ctx_in_proj = nn.Linear(self.d_target, self.d_draft, bias=False)
            self.ctx_in_norm = nn.RMSNorm(self.d_draft, eps=config.rms_norm_eps)
            self.in_emb_proj = nn.Linear(self.d_target, self.d_draft, bias=False)
            self.in_h_proj = nn.Linear(self.d_target, self.d_draft, bias=False)

        init_s = 3.0 if self.same_dim else 1.0
        self.emb_scale = mx.array(np.array([init_s], dtype=np.float32))
        self.h_scale = mx.array(np.array([init_s], dtype=np.float32))

        self.u_down = nn.Linear(2 * self.d_draft, self.u_dim, bias=False)
        self.u_up = nn.Linear(self.u_dim, self.d_draft, bias=False)
        if self.same_dim:
            self.u_up.weight = mx.zeros_like(self.u_up.weight)

        self.slot_conv = nn.Conv1d(
            in_channels=self.u_dim,
            out_channels=self.max_block_size * self.u_dim,
            kernel_size=1,
            bias=False,
        )
        self.slot_up = nn.Linear(self.u_dim, self.d_draft, bias=False)
        if self.same_dim:
            self.slot_up.weight = mx.zeros_like(self.slot_up.weight)

        self.block_queries = nn.Embedding(self.max_block_size, self.d_draft)
        self.slot_emb_gate = mx.array(
            np.array(
                [1.0] + [0.2 * (0.75 ** i) for i in range(self.max_block_size - 1)],
                dtype=np.float32,
            ).reshape(1, self.max_block_size, 1)
        )
        self.slot_h_gate = mx.array(
            np.array(
                [1.0] + [0.4 * (0.8 ** i) for i in range(self.max_block_size - 1)],
                dtype=np.float32,
            ).reshape(1, self.max_block_size, 1)
        )

        if config.use_early_exit_gate:
            self.conf_fc1 = nn.Linear(self.u_dim, 64, bias=True)
            self.conf_fc2 = nn.Linear(64, 1, bias=True)

    @property
    def param_dtype(self) -> mx.Dtype:
        return self.u_down.weight.dtype

    def normalize_taps(self, taps: mx.array) -> mx.array:
        """Normalize raw target taps `[B, T, num_taps, d_target]` (or `[B, num_taps, d_target]`)."""
        dtype = self.param_dtype
        t_in = taps.astype(dtype)
        if t_in.ndim == 3:
            if self.num_taps == 1:
                return self.tap_in_norms[0](t_in)[:, :, None, :]
            return mx.stack(
                [self.tap_in_norms[i](t_in[:, i, :]) for i in range(self.num_taps)], axis=1
            )
        if t_in.ndim == 2:
            return self.tap_in_norms[0](t_in)[:, None, :]
        return mx.stack(
            [self.tap_in_norms[i](t_in[:, :, i, :]) for i in range(self.num_taps)], axis=2
        )

    def fuse_context_for_layer(self, normed_taps: mx.array, layer_idx: int) -> mx.array:
        """Fuse `[B, T, num_taps, d_target]` into `[B, T, d_draft]` for layer `layer_idx`."""
        dtype = normed_taps.dtype
        w = mx.softmax(self.fuse_logits[layer_idx].astype(mx.float32), axis=-1).astype(dtype)
        cm = mx.sum(normed_taps * w[None, None, :, None], axis=2)
        if not self.same_dim:
            cm = self.ctx_in_norm(self.ctx_in_proj(cm))
        return cm * self.ctx_scale[layer_idx].astype(dtype)

    def compute_anchor_bottleneck(
        self,
        last_taps: mx.array,
        anchor_emb: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Compute `(z [B, u_dim], anc_e [B, d_draft], h_last [B, d_draft])` from frontier taps + anchor emb."""
        dtype = self.param_dtype
        if anchor_emb.ndim == 3:
            anchor_emb = anchor_emb[:, -1, :]
        if last_taps.ndim == 4:
            last_taps = last_taps[:, -1, :, :]
        elif last_taps.ndim == 2:
            last_taps = last_taps[:, None, :]

        if last_taps.shape[1] != self.num_taps:
            last_taps = mx.repeat(last_taps[:, -1:, :], self.num_taps, axis=1)

        normed_last = mx.stack(
            [self.tap_in_norms[i](last_taps[:, i, :].astype(dtype)) for i in range(self.num_taps)],
            axis=1,
        )
        wu = mx.softmax(self.u_tap_logits.astype(mx.float32), axis=-1).astype(dtype)
        h_last = mx.sum(normed_last * wu[None, :, None], axis=1)
        anc_e = self.emb_in_norm(anchor_emb.astype(dtype))

        if not self.same_dim:
            h_last = self.in_h_proj(h_last)
            anc_e = self.in_emb_proj(anc_e)

        z = nn.silu(self.u_down(mx.concatenate([h_last, anc_e], axis=-1)))
        if self.training and self.dropout_p > 0.0:
            keep = 1.0 - self.dropout_p
            mask = (mx.random.uniform(shape=z.shape) < keep).astype(z.dtype) / keep
            z = z * mask
        return z, anc_e, h_last

    def predict_conf_logit(self, z: mx.array) -> mx.array | None:
        if not self.config.use_early_exit_gate:
            return None
        return self.conf_fc2(nn.silu(self.conf_fc1(z)))

    def build_block_inputs(
        self,
        last_taps: mx.array,
        anchor_emb: mx.array,
        block_size: int,
    ) -> tuple[mx.array, mx.array | None]:
        """Construct `(x_block [B, K, d_draft], conf_logit [B, 1] | None)`."""
        if block_size < 1 or block_size > self.max_block_size:
            raise ValueError(
                f"block_size={block_size} out of bounds [1, {self.max_block_size}]"
            )
        z, anc_e, h_last = self.compute_anchor_bottleneck(last_taps, anchor_emb)
        B = z.shape[0]
        dtype = z.dtype

        u_delta = self.u_up(z)
        slot_all = self.slot_conv(z[:, None, :]).reshape(B, self.max_block_size, self.u_dim)
        slot_mod = self.slot_up(slot_all[:, :block_size, :])

        q_ids = mx.arange(block_size, dtype=mx.int32)
        q_base = self.block_queries(q_ids).astype(dtype)[None, :, :]
        emb_s = self.emb_scale.astype(dtype)
        h_s = self.h_scale.astype(dtype)
        e_gate = self.slot_emb_gate[:, :block_size, :].astype(dtype)
        h_gate = self.slot_h_gate[:, :block_size, :].astype(dtype)

        x = (
            mx.broadcast_to(q_base, (B, block_size, self.d_draft))
            + e_gate * (anc_e * emb_s)[:, None, :]
            + h_gate * (h_last * h_s + u_delta)[:, None, :]
            + slot_mod
        )
        conf_logit = self.predict_conf_logit(z)
        return x, conf_logit


class BoundedLocalDecoderLayer(nn.Module):
    """Cross-window local Transformer block over bounded `W`-slot KV ring + `K` block tokens."""

    def __init__(self, config: PHOTONDraftConfig):
        super().__init__()
        d = config.draft_hidden_size
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.inter_dim = config.intermediate_size
        self.scale = self.head_dim ** -0.5
        self.use_qk_norm = bool(config.use_qk_norm)

        self.input_layernorm = nn.RMSNorm(d, eps=config.rms_norm_eps)
        self.ctx_layernorm = nn.RMSNorm(d, eps=config.rms_norm_eps)

        self.q_proj = nn.Linear(d, self.q_dim, bias=bool(config.qkv_bias))
        self.k_proj = nn.Linear(d, self.kv_dim, bias=bool(config.qkv_bias))
        self.v_proj = nn.Linear(d, self.kv_dim, bias=bool(config.qkv_bias))
        self.k_proj_ctx = nn.Linear(d, self.kv_dim, bias=bool(config.qkv_bias))
        self.v_proj_ctx = nn.Linear(d, self.kv_dim, bias=bool(config.qkv_bias))
        self.o_proj = nn.Linear(self.q_dim, d, bias=False)

        if self.use_qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm_ctx = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        self.rope = nn.RoPE(self.head_dim, traditional=False, base=config.rope_theta)

        self.post_attention_layernorm = nn.RMSNorm(d, eps=config.rms_norm_eps)
        self.gate_proj = nn.Linear(d, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(d, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, d, bias=False)

        self._qkv_proj: nn.Module | None = None
        self._kv_ctx_proj: nn.Module | None = None
        self._gate_up_proj: nn.Module | None = None

    def fuse_projections(self, *, quantize_bits: int = 8, group_size: int = 64) -> None:
        """Fuse q+k+v, k_ctx+v_ctx, and gate+up projections (optional Q8 quantization)."""
        if self._qkv_proj is not None:
            return
        can_quant = (
            quantize_bits in (4, 8)
            and (self.q_proj.weight.shape[1] % group_size == 0)
            and (self.down_proj.weight.shape[1] % group_size == 0)
            and (self.o_proj.weight.shape[1] % group_size == 0)
        )

        def _pack(mods: list[nn.Linear]) -> nn.Module:
            w = mx.concatenate([m.weight.astype(mx.bfloat16) for m in mods], axis=0)
            has_b = all(getattr(m, "bias", None) is not None for m in mods)
            lin = nn.Linear(int(w.shape[1]), int(w.shape[0]), bias=has_b)
            lin.weight = w
            if has_b:
                lin.bias = mx.concatenate([m.bias.astype(mx.bfloat16) for m in mods], axis=0)
            if can_quant:
                return nn.QuantizedLinear.from_linear(lin, group_size=group_size, bits=quantize_bits)
            return lin

        self._qkv_proj = _pack([self.q_proj, self.k_proj, self.v_proj])
        self._kv_ctx_proj = _pack([self.k_proj_ctx, self.v_proj_ctx])
        self._gate_up_proj = _pack([self.gate_proj, self.up_proj])
        if can_quant:
            self.o_proj = nn.QuantizedLinear.from_linear(
                self.o_proj, group_size=group_size, bits=quantize_bits
            )
            self.down_proj = nn.QuantizedLinear.from_linear(
                self.down_proj, group_size=group_size, bits=quantize_bits
            )
        mx.eval(
            self._qkv_proj.parameters(),
            self._kv_ctx_proj.parameters(),
            self._gate_up_proj.parameters(),
            self.o_proj.parameters(),
            self.down_proj.parameters(),
        )

    def encode_ctx_kv_raw(self, cm: mx.array) -> tuple[mx.array, mx.array]:
        """Project context states `[B, T, d_draft]` into PRE-RoPE `(k_ctx, v_ctx)`."""
        B, T, _ = cm.shape
        hc = self.ctx_layernorm(cm)
        if self._kv_ctx_proj is not None:
            kv = self._kv_ctx_proj(hc)
            k = kv[..., : self.kv_dim]
            v = kv[..., self.kv_dim :]
        else:
            k = self.k_proj_ctx(hc)
            v = self.v_proj_ctx(hc)
        k = k.reshape(B, T, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        if self.use_qk_norm:
            k = self.k_norm_ctx(k)
        return k, v

    def __call__(
        self,
        x: mx.array,
        k_ctx_raw: mx.array | None = None,
        v_ctx: mx.array | None = None,
        mask: mx.array | None = None,
    ) -> mx.array:
        B, Lk, _ = x.shape
        hq = self.input_layernorm(x)

        if self._qkv_proj is not None:
            qkv = self._qkv_proj(hq)
            q = qkv[..., : self.q_dim]
            kq = qkv[..., self.q_dim : self.q_dim + self.kv_dim]
            vq = qkv[..., self.q_dim + self.kv_dim :]
        else:
            q = self.q_proj(hq)
            kq = self.k_proj(hq)
            vq = self.v_proj(hq)

        q = q.reshape(B, Lk, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        kq = kq.reshape(B, Lk, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        vq = vq.reshape(B, Lk, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        if self.use_qk_norm:
            q = self.q_norm(q)
            kq = self.k_norm(kq)

        if k_ctx_raw is not None and v_ctx is not None:
            Lw = int(k_ctx_raw.shape[2])
            k_all = self.rope(mx.concatenate([k_ctx_raw, kq], axis=2), offset=0)
            q = self.rope(q, offset=Lw)
            v_all = mx.concatenate([v_ctx, vq], axis=2)
        else:
            q = self.rope(q, offset=0)
            k_all = self.rope(kq, offset=0)
            v_all = vq

        attn = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=self.scale, mask=mask)
        attn = attn.transpose(0, 2, 1, 3).reshape(B, Lk, self.q_dim)
        x = x + self.o_proj(attn)

        h2 = self.post_attention_layernorm(x)
        if self._gate_up_proj is not None:
            gu = self._gate_up_proj(h2)
            act = nn.silu(gu[..., : self.inter_dim]) * gu[..., self.inter_dim :]
        else:
            act = nn.silu(self.gate_proj(h2)) * self.up_proj(h2)
        return x + self.down_proj(act)


def build_prefix_causal_mask(
    prefix_len: int,
    block_size: int,
    dtype: mx.Dtype,
    *,
    bidirectional_block: bool = False,
) -> mx.array:
    """Build bounded prefix-causal attention mask of size `(1, 1, R + K, R + K)`."""
    L = prefix_len + block_size
    if bidirectional_block:
        allowed = np.ones((L, L), dtype=bool)
    else:
        allowed = np.tril(np.ones((L, L), dtype=bool))
        allowed[:prefix_len, :prefix_len] = True
    mask_np = np.where(allowed, 0.0, -1e9).astype(np.float32)
    return mx.array(mask_np, dtype=dtype)[None, None, :, :]


def build_cross_window_mask(
    ctx_len: int,
    block_size: int,
    dtype: mx.Dtype,
    *,
    bidirectional_block: bool = True,
) -> mx.array | None:
    """Build cross-window attention mask `[1, 1, K, ctx_len + K]` (or None if bidirectional)."""
    if bidirectional_block:
        return None
    m_np = np.zeros((block_size, ctx_len + block_size), dtype=np.float32)
    for i in range(block_size):
        m_np[i, ctx_len + i + 1 :] = -1e9
    return mx.array(m_np, dtype=dtype)[None, None, :, :]


class BoundedLocalDecoder(nn.Module):
    """PHOTON §2.1.2 Parallel Bounded Local Decoder `G` (v2 cross-window)."""

    def __init__(self, config: PHOTONDraftConfig):
        super().__init__()
        self.config = config
        self.layers = [BoundedLocalDecoderLayer(config) for _ in range(config.num_layers)]
        self._mask_cache: dict[tuple[int, int, bool, mx.Dtype], mx.array | None] = {}

    def _get_base_mask(self, ctx_len: int, block_size: int, dtype: mx.Dtype) -> mx.array | None:
        key = (ctx_len, block_size, bool(self.config.bidirectional_block), dtype)
        if key not in self._mask_cache:
            self._mask_cache[key] = build_cross_window_mask(
                ctx_len,
                block_size,
                dtype,
                bidirectional_block=bool(self.config.bidirectional_block),
            )
        return self._mask_cache[key]

    def __call__(
        self,
        x: mx.array,
        ctx_kv: list[tuple[mx.array, mx.array]] | None = None,
        ctx_valid_mask: mx.array | None = None,
    ) -> mx.array:
        _, K, _ = x.shape
        dtype = x.dtype
        ctx_len = int(ctx_kv[0][0].shape[2]) if ctx_kv is not None and len(ctx_kv) > 0 else 0
        base_mask = self._get_base_mask(ctx_len, K, dtype)

        if ctx_valid_mask is not None and ctx_len > 0:
            pad_q = mx.zeros((ctx_valid_mask.shape[0], 1, 1, K), dtype=dtype)
            full_valid = mx.concatenate([ctx_valid_mask.astype(dtype), pad_q], axis=-1)
            mask = full_valid if base_mask is None else (base_mask + full_valid)
        else:
            mask = base_mask

        for idx, layer in enumerate(self.layers):
            if ctx_kv is not None:
                kc, vc = ctx_kv[idx]
            else:
                kc, vc = None, None
            x = layer(x, kc, vc, mask)
        return x


class PHOTONDrafter(nn.Module):
    """Complete PHOTON-Draft v2 (`D = G o U` + O(1) bounded KV ring buffer) in MLX."""

    def __init__(self, config: PHOTONDraftConfig):
        super().__init__()
        self.config = config
        self.converter = ContextConverter(config)
        self.decoder = BoundedLocalDecoder(config)
        self.use_out_proj = bool(
            config.use_out_proj or (config.draft_hidden_size != config.target_hidden_size)
        )
        self.out_norm = nn.RMSNorm(config.draft_hidden_size, eps=config.rms_norm_eps)
        if self.use_out_proj:
            self.out_proj = nn.Linear(
                config.draft_hidden_size, config.target_hidden_size, bias=False
            )
        if not config.tie_target_lm_head:
            self.lm_head = nn.Linear(config.target_hidden_size, config.vocab_size, bias=False)

        self._ring_k: list[mx.array] = []
        self._ring_v: list[mx.array] = []
        self._ring_valid: int = 0
        self._last_taps: mx.array | None = None
        self._compiled_draft: dict[tuple[int, int, bool, bool], Callable[..., Any]] = {}
        self._compiled_conf: dict[int, Callable[..., mx.array]] = {}
        self._ctx_mask_cache: dict[tuple[int, mx.Dtype], mx.array] = {}
        self._is_fused: bool = False

    @property
    def persistent_kv_bytes(self) -> int:
        """Exact O(1) byte capacity of the bounded context ring buffer (0 when W == 0)."""
        return self.config.ring_kv_bytes

    @property
    def live_kv_bytes(self) -> int:
        """Actual byte size of currently allocated ring buffers (strictly <= persistent_kv_bytes)."""
        return int(sum(t.nbytes for t in self._ring_k) + sum(t.nbytes for t in self._ring_v))

    @property
    def ring_valid_tokens(self) -> int:
        return int(self._ring_valid)

    def reset(self) -> None:
        """Reset bounded O(1) sliding-window context ring buffer for a new sequence."""
        self._ring_valid = 0
        self._last_taps = None
        W = int(self.config.context_window)
        if W <= 0:
            self._ring_k = []
            self._ring_v = []
            return
        dtype = self.converter.param_dtype
        nkv = int(self.config.num_kv_heads)
        hd = int(self.config.head_dim)
        self._ring_k = [
            mx.zeros((1, nkv, W, hd), dtype=dtype) for _ in range(self.config.num_layers)
        ]
        self._ring_v = [
            mx.zeros((1, nkv, W, hd), dtype=dtype) for _ in range(self.config.num_layers)
        ]

    def invalidate_compiled_cache(self) -> None:
        self._compiled_draft.clear()
        self._compiled_conf.clear()

    def _get_ctx_valid_mask(self, valid_count: int, dtype: mx.Dtype) -> mx.array | None:
        W = int(self.config.context_window)
        if W <= 0 or valid_count >= W:
            return None
        key = (valid_count, dtype)
        m = self._ctx_mask_cache.get(key)
        if m is None:
            arr = np.zeros((1, 1, 1, W), dtype=np.float32)
            pad = max(0, W - valid_count)
            if pad > 0:
                arr[:, :, :, :pad] = -1e9
            m = mx.array(arr, dtype=dtype)
            self._ctx_mask_cache[key] = m
        return m

    def push_context(
        self,
        h_new: mx.array,
        taps_new: mx.array | None = None,
    ) -> None:
        """Project newly committed target states ONCE and shift into O(1) W-slot ring buffer."""
        if taps_new is None:
            if h_new.ndim == 2:
                taps_4d = h_new[:, None, None, :]
            else:
                taps_4d = h_new[:, :, None, :]
            if self.config.num_taps > 1:
                taps_4d = mx.repeat(taps_4d, self.config.num_taps, axis=2)
        else:
            if taps_new.ndim == 3:
                taps_4d = taps_new[:, None, :, :]
            else:
                taps_4d = taps_new

        M = int(taps_4d.shape[1])
        if M <= 0:
            return
        self._last_taps = taps_4d[:, -1, :, :]

        W = int(self.config.context_window)
        if W <= 0:
            return
        if len(self._ring_k) != self.config.num_layers:
            self.reset()

        if M > W:
            taps_4d = taps_4d[:, -W:, :, :]
            M = W

        normed = self.converter.normalize_taps(taps_4d)
        for l, layer in enumerate(self.decoder.layers):
            cm = self.converter.fuse_context_for_layer(normed, l)
            k_new, v_new = layer.encode_ctx_kv_raw(cm)
            if M >= W:
                self._ring_k[l] = k_new[:, :, -W:, :]
                self._ring_v[l] = v_new[:, :, -W:, :]
            else:
                self._ring_k[l] = mx.concatenate([self._ring_k[l][:, :, M:, :], k_new], axis=2)
                self._ring_v[l] = mx.concatenate([self._ring_v[l][:, :, M:, :], v_new], axis=2)

        self._ring_valid = min(W, self._ring_valid + M)

    def init_from_target_tail(self, target_model: Any) -> int:
        """Warm-start BoundedLocalDecoder `G` and `out_norm` from frozen target model layers."""
        inner = getattr(target_model, "model", None)
        if inner is None or not hasattr(inner, "layers"):
            return 0
        if self.config.draft_hidden_size != self.config.target_hidden_size:
            self.invalidate_compiled_cache()
            mx.eval(self.parameters())
            return 0

        n_copy = min(len(self.decoder.layers), len(inner.layers))
        if self.config.warm_start_mode == "first_and_last" and n_copy >= 2:
            src_layers = [inner.layers[0]] + list(inner.layers[len(inner.layers) - (n_copy - 1) :])
        else:
            src_layers = list(inner.layers[len(inner.layers) - n_copy :])

        for dst, src in zip(self.decoder.layers, src_layers):
            dst.input_layernorm.weight = src.input_layernorm.weight.astype(mx.float32)
            dst.ctx_layernorm.weight = src.input_layernorm.weight.astype(mx.float32)
            dst.post_attention_layernorm.weight = src.post_attention_layernorm.weight.astype(
                mx.float32
            )
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                s_lin = getattr(src.self_attn, name)
                d_lin = getattr(dst, name)
                d_lin.weight = _dequantize_weight(s_lin)
                if hasattr(d_lin, "bias") and getattr(s_lin, "bias", None) is not None:
                    d_lin.bias = s_lin.bias.astype(mx.float32)
            for name in ("k_proj", "v_proj"):
                s_lin = getattr(src.self_attn, name)
                d_lin = getattr(dst, f"{name}_ctx")
                d_lin.weight = _dequantize_weight(s_lin)
                if hasattr(d_lin, "bias") and getattr(s_lin, "bias", None) is not None:
                    d_lin.bias = s_lin.bias.astype(mx.float32)
            for name in ("gate_proj", "up_proj", "down_proj"):
                s_lin = getattr(src.mlp, name)
                d_lin = getattr(dst, name)
                d_lin.weight = _dequantize_weight(s_lin)

        if hasattr(inner, "norm") and hasattr(inner.norm, "weight"):
            self.out_norm.weight = inner.norm.weight.astype(mx.float32)

        self.invalidate_compiled_cache()
        mx.eval(self.parameters())
        return n_copy

    def enable_lora(
        self,
        *,
        rank: int = 64,
        alpha: float = 64.0,
        target_modules: Sequence[str] = ("gate_proj", "up_proj", "down_proj"),
    ) -> int:
        """Wrap heavy decoder projections in LoRALinear during training (merged before save)."""
        wrapped = 0
        for layer in self.decoder.layers:
            for name in target_modules:
                mod = getattr(layer, name, None)
                if isinstance(mod, nn.Linear):
                    setattr(layer, name, LoRALinear(mod, rank=rank, alpha=alpha))
                    wrapped += 1
        self.invalidate_compiled_cache()
        return wrapped

    def export_merged_bf16(self) -> "PHOTONDrafter":
        """Create a clean deployable bfloat16 PHOTONDrafter with all LoRA adapters folded in."""
        clean_cfg = PHOTONDraftConfig.from_dict(self.config.to_dict())
        clean_cfg.dropout = 0.0
        clean_cfg.dtype = "bfloat16"
        merged = PHOTONDrafter(clean_cfg)
        from mlx.utils import tree_flatten, tree_unflatten

        src_flat = dict(tree_flatten(self.parameters()))
        dst_flat = dict(tree_flatten(merged.parameters()))
        new_items: list[tuple[str, mx.array]] = []
        for k, dst_v in dst_flat.items():
            if k in src_flat:
                new_items.append((k, src_flat[k]))
            else:
                new_items.append((k, dst_v))
        merged.update(tree_unflatten(new_items))

        for dst_layer, src_layer in zip(merged.decoder.layers, self.decoder.layers):
            for name in (
                "q_proj",
                "k_proj",
                "v_proj",
                "k_proj_ctx",
                "v_proj_ctx",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ):
                s_mod = getattr(src_layer, name, None)
                if isinstance(s_mod, LoRALinear):
                    d_mod = getattr(dst_layer, name)
                    d_mod.weight = s_mod.merged_weight()
                    if s_mod.base_bias is not None and hasattr(d_mod, "bias"):
                        d_mod.bias = s_mod.base_bias

        merged.set_dtype(mx.bfloat16)
        merged.eval()
        merged.invalidate_compiled_cache()
        mx.eval(merged.parameters())
        return merged

    def fuse_projections(self, *, quantize_bits: int = 8, group_size: int = 64) -> None:
        """Fuse QKV, ctx-KV, and SwiGLU projections (optional Q8 quantization) for fast deploy."""
        if self._is_fused:
            return
        for layer in self.decoder.layers:
            layer.fuse_projections(quantize_bits=quantize_bits, group_size=group_size)
        self._is_fused = True
        self.invalidate_compiled_cache()

    def _apply_lm_head(
        self,
        h_hat: mx.array,
        target_model: Any = None,
        target_lm_head: Callable[[mx.array], mx.array] | None = None,
    ) -> mx.array:
        if target_lm_head is not None:
            return target_lm_head(h_hat)
        if self.config.tie_target_lm_head and target_model is not None:
            return apply_target_lm_head(target_model, h_hat)
        if hasattr(self, "lm_head"):
            return self.lm_head(h_hat)
        raise ValueError(
            "tie_target_lm_head=True requires either target_model or target_lm_head"
        )

    def forward_window_hidden(
        self,
        taps_window: mx.array,
        anchor_emb: mx.array,
        *,
        block_size: int | None = None,
        ctx_valid_mask: mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        """Forward over a `W`-token target tap window `[B, W, num_taps, D]` + `anchor_emb [B, D]`."""
        k = self.config.default_block_size if block_size is None else int(block_size)
        if taps_window.ndim == 3:
            taps_window = taps_window[:, :, None, :]
        last_taps = taps_window[:, -1, :, :]
        x, conf_logit = self.converter.build_block_inputs(last_taps, anchor_emb, block_size=k)

        if self.config.context_window > 0 and taps_window.shape[1] > 0:
            normed = self.converter.normalize_taps(taps_window)
            ctx_kv: list[tuple[mx.array, mx.array]] = []
            for l, layer in enumerate(self.decoder.layers):
                cm = self.converter.fuse_context_for_layer(normed, l)
                ctx_kv.append(layer.encode_ctx_kv_raw(cm))
            g_out = self.decoder(x, ctx_kv=ctx_kv, ctx_valid_mask=ctx_valid_mask)
        else:
            g_out = self.decoder(x, ctx_kv=None, ctx_valid_mask=None)

        normed_out = self.out_norm(g_out)
        h_hat = self.out_proj(normed_out) if self.use_out_proj else normed_out
        return h_hat, conf_logit

    def forward_window_logits(
        self,
        taps_window: mx.array,
        anchor_emb: mx.array,
        *,
        target_model: Any = None,
        target_lm_head: Callable[[mx.array], mx.array] | None = None,
        block_size: int | None = None,
        ctx_valid_mask: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        """Training / batch forward returning `(logits [B, K, V], h_hat [B, K, D], conf_logit)`."""
        h_hat, conf_logit = self.forward_window_hidden(
            taps_window,
            anchor_emb,
            block_size=block_size,
            ctx_valid_mask=ctx_valid_mask,
        )
        logits = self._apply_lm_head(h_hat, target_model=target_model, target_lm_head=target_lm_head)
        return logits, h_hat, conf_logit

    def forward_hidden(
        self,
        h_t: mx.array,
        anchor_emb: mx.array,
        *,
        taps: mx.array | None = None,
        block_size: int | None = None,
    ) -> mx.array:
        """Single-step compatibility forward (`W=1` or stateless `W=0`)."""
        if taps is None:
            h_2d = h_t[:, -1, :] if h_t.ndim == 3 else h_t
            taps_4d = mx.repeat(h_2d[:, None, None, :], self.config.num_taps, axis=2)
        else:
            if taps.ndim == 3:
                taps_4d = taps[:, None, :, :]
            else:
                taps_4d = taps
        h_hat, _ = self.forward_window_hidden(taps_4d, anchor_emb, block_size=block_size)
        return h_hat

    def forward_logits(
        self,
        h_t: mx.array,
        anchor_emb: mx.array,
        *,
        target_model: Any = None,
        target_lm_head: Callable[[mx.array], mx.array] | None = None,
        taps: mx.array | None = None,
        block_size: int | None = None,
    ) -> tuple[mx.array, mx.array]:
        h_hat = self.forward_hidden(h_t, anchor_emb, taps=taps, block_size=block_size)
        logits = self._apply_lm_head(h_hat, target_model=target_model, target_lm_head=target_lm_head)
        return logits, h_hat

    def __call__(
        self,
        h_t: mx.array,
        anchor_emb: mx.array,
        *,
        target_model: Any = None,
        target_lm_head: Callable[[mx.array], mx.array] | None = None,
        taps: mx.array | None = None,
        block_size: int | None = None,
    ) -> tuple[mx.array, mx.array]:
        return self.forward_logits(
            h_t,
            anchor_emb,
            target_model=target_model,
            target_lm_head=target_lm_head,
            taps=taps,
            block_size=block_size,
        )

    def _get_compiled_conf(self, target_model: Any) -> Callable[..., mx.array]:
        key = id(target_model)
        fn = self._compiled_conf.get(key)
        if fn is None:
            def _conf_step(last_taps: mx.array, anchor_id: mx.array) -> mx.array:
                anc_emb = extract_target_embeddings(target_model, anchor_id)
                z, _, _ = self.converter.compute_anchor_bottleneck(last_taps, anc_emb)
                logit = self.converter.predict_conf_logit(z)
                if logit is None:
                    return mx.array(1.0, dtype=mx.float32)
                return mx.sigmoid(logit[0, 0].astype(mx.float32))

            fn = mx.compile(_conf_step)
            self._compiled_conf[key] = fn
        return fn

    def predict_pre_confidence(
        self,
        anchor_token_id: int,
        target_model: Any,
        *,
        h_t: mx.array | None = None,
        taps: mx.array | None = None,
        use_compile: bool = True,
    ) -> float:
        """Ultra-fast (`~0.1 ms`) pre-draft confidence estimate `P(pos_0 == target_argmax)`."""
        if not self.config.use_early_exit_gate:
            return 1.0
        last_taps = self._resolve_last_taps(h_t, taps)
        anc_arr = mx.array([[int(anchor_token_id)]], dtype=mx.int32)
        if use_compile and not self.training:
            fn = self._get_compiled_conf(target_model)
            prob = fn(last_taps, anc_arr)
        else:
            anc_emb = extract_target_embeddings(target_model, anc_arr)
            z, _, _ = self.converter.compute_anchor_bottleneck(last_taps, anc_emb)
            logit = self.converter.predict_conf_logit(z)
            prob = mx.sigmoid(logit[0, 0].astype(mx.float32)) if logit is not None else mx.array(1.0)
        mx.eval(prob)
        return float(prob.item())

    def _resolve_last_taps(self, h_t: mx.array | None, taps: mx.array | None) -> mx.array:
        if taps is not None:
            return taps[:, -1, :, :] if taps.ndim == 4 else taps
        if self._last_taps is not None:
            return self._last_taps
        if h_t is None:
            raise ValueError("Either taps, h_t, or prior push_context() state is required")
        h_2d = h_t[:, -1, :] if h_t.ndim == 3 else h_t
        return mx.repeat(h_2d[:, None, :], self.config.num_taps, axis=1)

    def _get_compiled_ring_draft(
        self,
        target_model: Any,
        block_size: int,
        *,
        has_ctx_mask: bool,
        return_confidence: bool,
    ) -> Callable[..., Any]:
        key = (id(target_model), block_size, has_ctx_mask, return_confidence)
        fn = self._compiled_draft.get(key)
        if fn is None:
            n_layers = self.config.num_layers
            has_window = self.config.context_window > 0

            def _run(last_taps: mx.array, anchor_id: mx.array, *rest: mx.array):
                idx = 0
                ctx_mask = None
                if has_window and has_ctx_mask:
                    ctx_mask = rest[0]
                    idx = 1
                ctx_kv = None
                if has_window:
                    ctx_kv = [
                        (rest[idx + 2 * l], rest[idx + 2 * l + 1]) for l in range(n_layers)
                    ]
                anc_emb = extract_target_embeddings(target_model, anchor_id)
                x, _ = self.converter.build_block_inputs(last_taps, anc_emb, block_size=block_size)
                g_out = self.decoder(x, ctx_kv=ctx_kv, ctx_valid_mask=ctx_mask)
                normed_out = self.out_norm(g_out)
                h_hat = self.out_proj(normed_out) if self.use_out_proj else normed_out
                logits = self._apply_lm_head(h_hat, target_model=target_model)[0]
                ids = mx.argmax(logits, axis=-1)
                if not return_confidence:
                    return ids
                lg32 = logits.astype(mx.float32)
                max_probs = mx.exp(mx.max(lg32, axis=-1) - mx.logsumexp(lg32, axis=-1))
                return ids, max_probs

            fn = mx.compile(_run)
            self._compiled_draft[key] = fn
        return fn

    def draft_block(
        self,
        h_t: mx.array,
        anchor_token_id: int,
        target_model: Any,
        *,
        taps: mx.array | None = None,
        block_size: int | None = None,
        temperature: float = 0.0,
        top_p: float | None = None,
        use_compile: bool = True,
        return_confidence: bool = False,
    ) -> tuple[list[int], mx.array | None] | tuple[list[int], mx.array | None, list[float]]:
        """Propose a block of `K` draft tokens in a single parallel forward pass."""
        k = self.config.default_block_size if block_size is None else int(block_size)
        if k <= 0:
            return ([], None, []) if return_confidence else ([], None)

        last_taps = self._resolve_last_taps(h_t, taps)
        anc_arr = mx.array([[int(anchor_token_id)]], dtype=mx.int32)
        has_window = self.config.context_window > 0
        if has_window and len(self._ring_k) != self.config.num_layers:
            self.push_context(h_t, taps_new=taps)

        ctx_mask = (
            self._get_ctx_valid_mask(self._ring_valid, self.converter.param_dtype)
            if has_window
            else None
        )
        kv_flat = (
            [t for pair in zip(self._ring_k, self._ring_v) for t in pair]
            if has_window
            else []
        )

        if temperature <= 0.0:
            if use_compile and not self.training:
                fn = self._get_compiled_ring_draft(
                    target_model,
                    k,
                    has_ctx_mask=(ctx_mask is not None),
                    return_confidence=return_confidence,
                )
                args = [last_taps, anc_arr]
                if has_window and ctx_mask is not None:
                    args.append(ctx_mask)
                args.extend(kv_flat)
                out = fn(*args)
                if return_confidence:
                    ids, max_probs = out
                    mx.eval(ids, max_probs)
                    return (
                        [int(x) for x in ids.tolist()],
                        None,
                        [float(p) for p in max_probs.tolist()],
                    )
                mx.eval(out)
                return [int(x) for x in out.tolist()], None

            anc_emb = extract_target_embeddings(target_model, anc_arr)
            x, _ = self.converter.build_block_inputs(last_taps, anc_emb, block_size=k)
            ctx_kv = list(zip(self._ring_k, self._ring_v)) if has_window else None
            g_out = self.decoder(x, ctx_kv=ctx_kv, ctx_valid_mask=ctx_mask)
            normed_out = self.out_norm(g_out)
            h_hat = self.out_proj(normed_out) if self.use_out_proj else normed_out
            logits = self._apply_lm_head(h_hat, target_model=target_model)[0]
            ids = mx.argmax(logits, axis=-1)
            if return_confidence:
                lg32 = logits.astype(mx.float32)
                max_probs = mx.exp(mx.max(lg32, axis=-1) - mx.logsumexp(lg32, axis=-1))
                mx.eval(ids, max_probs)
                return (
                    [int(x) for x in ids.tolist()],
                    None,
                    [float(p) for p in max_probs.tolist()],
                )
            mx.eval(ids)
            return [int(x) for x in ids.tolist()], None

        anc_emb = extract_target_embeddings(target_model, anc_arr)
        x, _ = self.converter.build_block_inputs(last_taps, anc_emb, block_size=k)
        ctx_kv = list(zip(self._ring_k, self._ring_v)) if has_window else None
        g_out = self.decoder(x, ctx_kv=ctx_kv, ctx_valid_mask=ctx_mask)
        normed_out = self.out_norm(g_out)
        h_hat = self.out_proj(normed_out) if self.use_out_proj else normed_out
        logits = self._apply_lm_head(h_hat, target_model=target_model)
        q_rows = [_sampling_probs(logits[0, j], temperature, top_p) for j in range(k)]
        q_mat = mx.stack(q_rows, axis=0)
        sampled = mx.random.categorical(mx.log(mx.maximum(q_mat, 1e-30)))
        if return_confidence:
            max_probs = mx.max(q_mat, axis=-1)
            mx.eval(q_mat, sampled, max_probs)
            return (
                [int(x) for x in sampled.tolist()],
                q_mat,
                [float(p) for p in max_probs.tolist()],
            )
        mx.eval(q_mat, sampled)
        return [int(x) for x in sampled.tolist()], q_mat

    def count_parameters(self) -> int:
        from mlx.utils import tree_flatten

        return int(sum(v.size for _, v in tree_flatten(self.parameters())))

    def weight_bytes(self) -> int:
        from mlx.utils import tree_flatten

        return int(sum(v.nbytes for _, v in tree_flatten(self.parameters())))

    def save_pretrained(self, output_dir: str | Path) -> tuple[Path, Path]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        cfg_path = self.config.save_json(out / "config.json")
        weights_path = out / "drafter.safetensors"
        self.save_weights(str(weights_path))
        return weights_path, cfg_path

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: str | Path,
        *,
        dtype: str | None = None,
        fuse_q8: bool = False,
        fuse_bits: int = 0,
    ) -> "PHOTONDrafter":
        ckpt = Path(checkpoint_dir)
        cfg = PHOTONDraftConfig.load_json(ckpt / "config.json")
        if dtype is not None:
            cfg.dtype = dtype
        drafter = cls(cfg)
        drafter.set_dtype(cfg.mlx_dtype)
        weights_file = ckpt / "drafter.safetensors"
        drafter.load_weights(str(weights_file))
        bits = int(fuse_bits) if fuse_bits > 0 else (8 if fuse_q8 else 0)
        if bits > 0:
            drafter.fuse_projections(quantize_bits=bits)
        drafter.invalidate_compiled_cache()
        drafter.eval()
        mx.eval(drafter.parameters())
        return drafter


def find_local_photon_draft_dir(preferred: str | Path | None = None) -> Path | None:
    """Locate a trained PHOTON-Draft checkpoint directory (`drafter.safetensors` + `config.json`)."""
    import os

    cands: list[Path] = []
    if preferred:
        cands.append(Path(preferred).expanduser())
    env_dir = os.environ.get("APEX_PHOTON_DRAFT_DIR", "").strip()
    if env_dir:
        cands.append(Path(env_dir).expanduser())
    repo_root = Path(__file__).resolve().parent.parent
    cands.extend([
        repo_root / "output" / "photon_draft",
        repo_root / "assets" / "photon_draft",
    ])
    for cand in cands:
        if (cand / "drafter.safetensors").is_file() and (cand / "config.json").is_file():
            return cand.resolve()
    return None


def load_photon_drafter(
    checkpoint_dir: str | Path | None = None,
    *,
    fuse_bits: int = 4,
    target_hidden_size: int | None = None,
    verbose: bool = True,
) -> PHOTONDrafter:
    """Load a trained PHOTON-Draft v2 checkpoint with optional deploy-time projection fusion."""
    ckpt = find_local_photon_draft_dir(checkpoint_dir)
    if ckpt is None:
        raise FileNotFoundError(
            f"PHOTON-Draft checkpoint not found (checked {checkpoint_dir!r}, APEX_PHOTON_DRAFT_DIR, output/photon_draft, assets/photon_draft)"
        )
    cfg = PHOTONDraftConfig.load_json(ckpt / "config.json")
    if target_hidden_size is not None and int(cfg.target_hidden_size) != int(target_hidden_size):
        raise ValueError(
            f"PHOTON-Draft checkpoint at {ckpt} has target_hidden_size={cfg.target_hidden_size}, "
            f"which does not match target model hidden_size={target_hidden_size}. "
            f"Train or supply a checkpoint matching this target model via --photon-draft-dir / APEX_PHOTON_DRAFT_DIR."
        )
    drafter = PHOTONDrafter.from_pretrained(ckpt, fuse_bits=int(fuse_bits))
    if verbose:
        print(
            f"[photon_draft] Loaded v{drafter.config.architecture_version} checkpoint={ckpt} "
            f"| target_hidden_size={drafter.config.target_hidden_size} W={drafter.config.context_window} "
            f"| fuse_bits={fuse_bits} | kv={drafter.persistent_kv_bytes / 1024:.1f} KB",
            flush=True,
        )
    return drafter


def compute_photon_draft_loss(
    draft_logits: mx.array,
    draft_hidden: mx.array,
    target_next_ids: mx.array,
    target_next_hidden: mx.array,
    *,
    teacher_top_ids: mx.array | None = None,
    teacher_top_probs: mx.array | None = None,
    conf_logit: mx.array | None = None,
    alpha_rec: float = 0.3,
    kl_weight: float = 0.5,
    norm_weight: float = 0.05,
    conf_weight: float = 0.1,
    pos_decay: float = 0.86,
) -> tuple[mx.array, dict[str, mx.array]]:
    """Compute PHOTON-Draft distillation loss: L_token + alpha_rec * L_rec (+ norm + conf gate)."""
    _, K, _ = draft_logits.shape
    pos_w = mx.array([pos_decay ** k for k in range(K)], dtype=mx.float32)
    pos_w = pos_w / mx.mean(pos_w)

    logits_f32 = draft_logits.astype(mx.float32)
    lse = mx.logsumexp(logits_f32, axis=-1)

    target_logit = mx.take_along_axis(
        logits_f32, target_next_ids[..., None].astype(mx.int32), axis=-1
    ).squeeze(-1)
    ce_per_pos = lse - target_logit
    loss_ce = mx.mean(ce_per_pos * pos_w[None, :])

    if teacher_top_ids is not None and teacher_top_probs is not None and kl_weight > 0.0:
        t_probs = teacher_top_probs.astype(mx.float32)
        t_probs = t_probs / mx.maximum(mx.sum(t_probs, axis=-1, keepdims=True), 1e-8)
        gathered_z = mx.take_along_axis(
            logits_f32, teacher_top_ids.astype(mx.int32), axis=-1
        )
        log_q = gathered_z - lse[..., None]
        log_p = mx.log(mx.maximum(t_probs, 1e-8))
        kl_per_pos = mx.sum(t_probs * (log_p - log_q), axis=-1)
        loss_kl = mx.mean(kl_per_pos * pos_w[None, :])
        loss_token = (1.0 - kl_weight) * loss_ce + kl_weight * loss_kl
    else:
        loss_kl = mx.array(0.0, dtype=mx.float32)
        loss_token = loss_ce

    h_hat = draft_hidden.astype(mx.float32)
    h_tgt = target_next_hidden.astype(mx.float32)
    hat_norm = mx.sqrt(mx.sum(h_hat * h_hat, axis=-1) + 1e-8)
    tgt_norm = mx.sqrt(mx.sum(h_tgt * h_tgt, axis=-1) + 1e-8)
    cos_sim = mx.sum(h_hat * h_tgt, axis=-1) / (hat_norm * tgt_norm)
    loss_rec = mx.mean((1.0 - cos_sim) * pos_w[None, :])

    rel_norm_err = mx.abs(hat_norm - tgt_norm) / mx.maximum(tgt_norm, 1.0)
    loss_norm = mx.mean(rel_norm_err * pos_w[None, :])

    preds = mx.argmax(draft_logits, axis=-1)
    hit_pos0 = (preds[:, 0] == target_next_ids[:, 0]).astype(mx.float32)
    if conf_logit is not None and conf_weight > 0.0:
        c = conf_logit.squeeze(-1).astype(mx.float32)
        y = mx.stop_gradient(hit_pos0)
        loss_conf = mx.mean(mx.maximum(c, 0.0) - c * y + mx.log1p(mx.exp(-mx.abs(c))))
    else:
        loss_conf = mx.array(0.0, dtype=mx.float32)

    total_loss = (
        loss_token + alpha_rec * loss_rec + norm_weight * loss_norm + conf_weight * loss_conf
    )

    acc_all = mx.mean((preds == target_next_ids).astype(mx.float32))
    acc_pos0 = mx.mean(hit_pos0)
    metrics = {
        "loss_total": total_loss,
        "loss_token": loss_token,
        "loss_ce": loss_ce,
        "loss_kl": loss_kl,
        "loss_rec": loss_rec,
        "loss_conf": loss_conf,
        "cos_sim": mx.mean(cos_sim),
        "acc_all": acc_all,
        "acc_pos0": acc_pos0,
    }
    return total_loss, metrics


def extract_target_embeddings(target_model: Any, token_ids: mx.array) -> mx.array:
    """Lookup frozen target token embeddings without copying the vocab table."""
    if hasattr(target_model, "embed_tokens_for_draft"):
        return target_model.embed_tokens_for_draft(token_ids)
    if hasattr(target_model, "language_model") and hasattr(target_model.language_model, "embed"):
        return target_model.language_model.embed(token_ids)
    if hasattr(target_model, "model") and hasattr(target_model.model, "embed_tokens"):
        return target_model.model.embed_tokens(token_ids)
    if hasattr(target_model, "embed_tokens"):
        return target_model.embed_tokens(token_ids)
    raise AttributeError(f"Unsupported target_model embedding lookup for {type(target_model)}")


def apply_target_lm_head(target_model: Any, hidden: mx.array) -> mx.array:
    """Apply frozen target `lm_head` (handles tied `QuantizedEmbedding.as_linear`)."""
    if hasattr(target_model, "apply_lm_head"):
        return target_model.apply_lm_head(hidden)
    if hasattr(target_model, "lm_head") and target_model.lm_head is not None:
        return target_model.lm_head(hidden)
    args = getattr(target_model, "args", None)
    if (
        hasattr(target_model, "model")
        and hasattr(target_model.model, "embed_tokens")
        and hasattr(target_model.model.embed_tokens, "as_linear")
        and (args is None or getattr(args, "tie_word_embeddings", True))
    ):
        return target_model.model.embed_tokens.as_linear(hidden)
    if hasattr(target_model, "embed_tokens") and hasattr(target_model.embed_tokens, "as_linear"):
        return target_model.embed_tokens.as_linear(hidden)
    raise AttributeError(f"Unsupported target_model lm_head for {type(target_model)}")


def make_target_cache(target_model: Any) -> list[Any]:
    """Allocate a fresh target KV cache compatible with exact rollback."""
    if hasattr(target_model, "make_cache"):
        return target_model.make_cache()
    if _mlx_lm_make_prompt_cache is not None:
        return _mlx_lm_make_prompt_cache(target_model)
    raise RuntimeError(f"Cannot create KV cache for target_model {type(target_model)}")


def trim_target_cache(cache: list[Any], num_tokens: int) -> int:
    """Exact in-place target KV cache rewind by `num_tokens`."""
    if num_tokens <= 0:
        return 0
    if _mlx_lm_trim_prompt_cache is not None and all(hasattr(c, "is_trimmable") for c in cache):
        return int(_mlx_lm_trim_prompt_cache(cache, num_tokens))
    trimmed = 0
    for c in cache:
        if hasattr(c, "trim"):
            trimmed = int(c.trim(num_tokens))
    return trimmed


def target_forward_with_hidden(
    target_model: Any,
    inputs: mx.array,
    cache: list[Any] | None = None,
    *,
    tap_layers: Sequence[int] = (),
    last_token_only: bool = False,
    taps_last_n: int | None = None,
) -> tuple[mx.array, mx.array, mx.array | None]:
    """Run one target forward pass returning `(logits, h_out, taps_stack)`."""
    tap_tuple = tuple(int(i) for i in tap_layers)

    if hasattr(target_model, "forward_with_hidden"):
        if taps_last_n is not None and last_token_only:
            logits, h_all, taps_all = target_model.forward_with_hidden(
                inputs,
                cache=cache,
                tap_layers=tap_tuple,
                last_token_only=False,
            )
            n_keep = min(int(h_all.shape[1]), int(taps_last_n))
            return (
                logits[:, -1:, :],
                h_all[:, -n_keep:, :],
                taps_all[:, -n_keep:, :, :] if taps_all is not None else None,
            )
        return target_model.forward_with_hidden(
            inputs,
            cache=cache,
            tap_layers=tap_tuple,
            last_token_only=last_token_only,
        )

    inner = getattr(target_model, "model", None)
    if inner is not None and hasattr(inner, "layers") and hasattr(inner, "embed_tokens"):
        h = inner.embed_tokens(inputs)
        layers = getattr(inner, "pipeline_layers", inner.layers)
        if cache is None:
            cache = [None] * len(layers)
        if _mlx_lm_create_attention_mask is not None:
            mask = _mlx_lm_create_attention_mask(h, cache[0])
        else:
            mask = "causal" if h.shape[1] > 1 else None

        L_seq = int(h.shape[1])
        keep_n = (
            min(L_seq, int(taps_last_n))
            if taps_last_n is not None
            else (1 if last_token_only else L_seq)
        )

        tap_set = set(tap_tuple)
        recorded: dict[int, mx.array] = {}
        for idx, (layer, c) in enumerate(zip(layers, cache)):
            h = layer(h, mask, c)
            if idx in tap_set:
                recorded[idx] = h[:, -keep_n:, :] if keep_n < L_seq else h

        h_final = inner.norm(h)
        h_out = h_final[:, -keep_n:, :] if keep_n < L_seq else h_final
        h_for_logits = h_final[:, -1:, :] if last_token_only else h_out
        logits = apply_target_lm_head(target_model, h_for_logits)
        taps_stack = None
        if tap_tuple:
            taps_stack = mx.stack([recorded[i] for i in tap_tuple] + [h_out], axis=2)
        return logits, h_out, taps_stack

    raise TypeError(
        f"target_model {type(target_model)} does not expose forward_with_hidden or mlx_lm .model.layers"
    )


def _sampling_probs(logits_row: mx.array, temperature: float, top_p: float | None) -> mx.array:
    scaled = logits_row.astype(mx.float32) / float(temperature)
    p = mx.softmax(scaled, axis=-1)
    if top_p is not None and 0.0 < top_p < 1.0:
        K = min(2048, p.shape[-1])
        top_idx = mx.argpartition(-p, kth=K - 1)[:K]
        top_vals = p[top_idx]
        order = mx.argsort(-top_vals)
        sorted_vals = top_vals[order]
        sorted_idx = top_idx[order]
        cum = mx.cumsum(sorted_vals)
        keep = (cum - sorted_vals) < top_p
        kept_vals = mx.where(keep, sorted_vals, 0.0)
        kept_vals = kept_vals / mx.maximum(mx.sum(kept_vals), 1e-12)
        out = mx.zeros_like(p)
        out = out.at[sorted_idx].add(kept_vals)
        return out
    return p


def _sample_from_logits(
    logits_row: mx.array,
    temperature: float = 0.0,
    top_p: float | None = None,
) -> int:
    if temperature <= 0.0:
        return int(mx.argmax(logits_row).item())
    p = _sampling_probs(logits_row, temperature, top_p)
    return int(mx.random.categorical(mx.log(mx.maximum(p, 1e-30))).item())


def verify_stochastic_exact(
    target_logits: mx.array,
    draft_toks: list[int],
    draft_probs: mx.array,
    temperature: float,
    top_p: float | None = None,
) -> tuple[int, int]:
    """Exact lossless Leviathan et al. rejection sampling for `T > 0`."""
    k = len(draft_toks)
    p_rows = [_sampling_probs(target_logits[j], temperature, top_p) for j in range(k + 1)]
    mx.eval(*p_rows)
    q_np = np.array(draft_probs[:k], dtype=np.float64)

    for j in range(k):
        tok_j = draft_toks[j]
        p_j = np.array(p_rows[j], dtype=np.float64)
        p_val = float(p_j[tok_j])
        q_val = float(q_np[j, tok_j])
        accept_prob = 1.0 if q_val <= 1e-12 else min(1.0, p_val / q_val)
        if random.random() < accept_prob:
            continue
        diff = np.maximum(0.0, p_j - q_np[j])
        s = float(diff.sum())
        if s > 1e-12:
            diff /= s
            corr = int(np.random.choice(len(diff), p=diff))
        else:
            p_norm = p_j / max(float(p_j.sum()), 1e-12)
            corr = int(np.random.choice(len(p_norm), p=p_norm))
        return j, corr

    p_bonus = np.array(p_rows[k], dtype=np.float64)
    p_bonus /= max(float(p_bonus.sum()), 1e-12)
    bonus = int(np.random.choice(len(p_bonus), p=p_bonus))
    return k, bonus


def select_adaptive_block_size(
    max_probs: Sequence[float],
    *,
    candidates: Sequence[int] = (0, 2, 4, 8),
    verify_per_tok_ratio: float = 0.098,
    draft_cost_ratio: float = 0.30,
    prob_calibration: float = 0.96,
    min_pos0_prob: float = 0.22,
) -> int:
    """Pick Bayes-optimal verify block size `k in {0, 2, 4, 8}` maximizing `E[tau(k)] / Cost(k)`."""
    k_max = len(max_probs)
    if k_max == 0 or max_probs[0] < min_pos0_prob:
        return 0

    valid_cands = [c for c in candidates if 0 <= c <= k_max]
    if 0 not in valid_cands:
        valid_cands.insert(0, 0)
    if k_max not in valid_cands:
        valid_cands.append(k_max)

    exp_tau = [1.0] * (k_max + 1)
    surv = 1.0
    for j in range(k_max):
        p_raw = min(1.0, max(0.0, float(max_probs[j])))
        p_hat = min(1.0, (p_raw ** (0.90 if j > 0 else 1.0)) * prob_calibration)
        surv *= p_hat
        exp_tau[j + 1] = exp_tau[j] + surv

    best_k = 0
    best_rate = -1.0
    for k in valid_cands:
        extra_k = verify_per_tok_ratio * float(k) + (0.015 * max(0, k - 4))
        step_cost = draft_cost_ratio + 1.0 + extra_k
        rate = exp_tau[k] / step_cost
        if rate > best_rate:
            best_rate = rate
            best_k = k
    return best_k


@dataclass
class PhotonGenStats:
    """Telemetry for PHOTON-Draft v2 lossless speculative decoding."""

    prompt_tokens: int = 0
    generated_tokens: int = 0
    ttft_ms: float = 0.0
    decode_sec: float = 0.0
    verify_steps: int = 0
    total_drafted: int = 0
    total_accepted: int = 0
    draft_ms_total: float = 0.0
    verify_ms_total: float = 0.0
    drafter_kv_bytes: int = 0
    block_size: int = 0
    adaptive_k: bool = False
    early_exit_skips: int = 0
    k_histogram: dict[int, int] = field(default_factory=dict)
    per_pos_trials: list[int] = field(default_factory=list)
    per_pos_accepted: list[int] = field(default_factory=list)
    per_pos_direct_match: list[int] = field(default_factory=list)

    @property
    def decode_tok_s(self) -> float:
        return (
            (self.generated_tokens - 1) / self.decode_sec
            if self.decode_sec > 0 and self.generated_tokens > 1
            else 0.0
        )

    @property
    def mean_tokens_per_step(self) -> float:
        if self.verify_steps <= 0:
            return 0.0
        return (self.generated_tokens - 1) / self.verify_steps

    @property
    def acceptance_rate(self) -> float:
        return self.total_accepted / self.total_drafted if self.total_drafted > 0 else 0.0

    @property
    def mean_draft_ms(self) -> float:
        return self.draft_ms_total / self.verify_steps if self.verify_steps > 0 else 0.0

    @property
    def mean_verify_ms(self) -> float:
        return self.verify_ms_total / self.verify_steps if self.verify_steps > 0 else 0.0

    def per_position_acceptance_rates(self) -> list[float]:
        return [
            (a / t if t > 0 else 0.0)
            for a, t in zip(self.per_pos_accepted, self.per_pos_trials)
        ]

    def per_position_direct_match_rates(self) -> list[float]:
        return [
            (m / t if t > 0 else 0.0)
            for m, t in zip(self.per_pos_direct_match, self.per_pos_trials)
        ]


def vanilla_autoregressive_generate(
    target_model: Any,
    prompt_ids: Sequence[int],
    *,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float | None = None,
    eos_token_ids: set[int] | None = None,
    stats: PhotonGenStats | None = None,
) -> tuple[list[int], PhotonGenStats]:
    """Baseline autoregressive target decoding (apples-to-apples reference)."""
    if stats is None:
        stats = PhotonGenStats()
    stats.prompt_tokens = len(prompt_ids)
    stats.drafter_kv_bytes = 0
    stats.block_size = 0
    eos_set = set(eos_token_ids) if eos_token_ids is not None else set()

    if max_tokens <= 0:
        return [], stats

    cache = make_target_cache(target_model)
    t0 = time.perf_counter()
    x0 = mx.array([list(prompt_ids)], dtype=mx.int32)
    logits, _, _ = target_forward_with_hidden(
        target_model, x0, cache=cache, tap_layers=(), last_token_only=True
    )
    first_tok = _sample_from_logits(logits[0, -1], temperature, top_p)
    stats.ttft_ms = (time.perf_counter() - t0) * 1000.0

    out = [first_tok]
    stats.generated_tokens = 1
    if first_tok in eos_set or max_tokens <= 1:
        return out, stats

    t_dec0 = time.perf_counter()
    cur = first_tok
    try:
        while stats.generated_tokens < max_tokens:
            tv0 = time.perf_counter()
            lg, _, _ = target_forward_with_hidden(
                target_model,
                mx.array([[cur]], dtype=mx.int32),
                cache=cache,
                tap_layers=(),
                last_token_only=True,
            )
            nxt = _sample_from_logits(lg[0, -1], temperature, top_p)
            stats.verify_ms_total += (time.perf_counter() - tv0) * 1000.0
            stats.verify_steps += 1
            stats.generated_tokens += 1
            out.append(nxt)
            if nxt in eos_set or stats.generated_tokens >= max_tokens:
                break
            cur = nxt
    finally:
        stats.decode_sec = time.perf_counter() - t_dec0

    return out, stats


def photon_speculative_stream(
    target_model: Any,
    drafter: PHOTONDrafter,
    prompt_ids: Sequence[int],
    *,
    max_tokens: int = 128,
    block_size: int | None = None,
    adaptive_k: bool = False,
    adaptive_pre_thresh: float = 0.58,
    adaptive_pos0_min: float = 0.22,
    adaptive_verify_per_tok_ratio: float = 0.098,
    adaptive_draft_cost_ratio: float = 0.30,
    adaptive_prob_calibration: float = 0.96,
    temperature: float = 0.0,
    top_p: float | None = None,
    eos_token_ids: set[int] | None = None,
    use_compile: bool = True,
    stats: PhotonGenStats | None = None,
) -> Iterator[int]:
    """Stream tokens using lossless PHOTON-Draft v2 speculative verification."""
    if stats is None:
        stats = PhotonGenStats()
    k_block = drafter.config.default_block_size if block_size is None else int(block_size)
    if k_block < 1 or k_block > drafter.config.max_block_size:
        raise ValueError(
            f"block_size={k_block} must be within [1, {drafter.config.max_block_size}]"
        )

    stats.prompt_tokens = len(prompt_ids)
    stats.drafter_kv_bytes = drafter.persistent_kv_bytes
    stats.block_size = k_block
    stats.adaptive_k = bool(adaptive_k)
    stats.early_exit_skips = 0
    stats.k_histogram = {}
    stats.per_pos_trials = [0] * k_block
    stats.per_pos_accepted = [0] * k_block
    stats.per_pos_direct_match = [0] * k_block
    eos_set = set(eos_token_ids) if eos_token_ids is not None else set()
    tap_layers = drafter.config.tap_layers
    win_w = int(drafter.config.context_window)

    if max_tokens <= 0:
        return

    drafter.reset()
    cache = make_target_cache(target_model)

    t0 = time.perf_counter()
    x0 = mx.array([list(prompt_ids)], dtype=mx.int32)
    logits0, h_prefill, taps_prefill = target_forward_with_hidden(
        target_model,
        x0,
        cache=cache,
        tap_layers=tap_layers,
        last_token_only=True,
        taps_last_n=win_w if win_w > 0 else 1,
    )
    first_tok = _sample_from_logits(logits0[0, -1], temperature, top_p)
    drafter.push_context(h_prefill, taps_new=taps_prefill)
    h_prev = h_prefill[:, -1:, :]
    taps_prev = taps_prefill[:, -1:, :, :] if taps_prefill is not None else None
    if win_w > 0:
        mx.eval(*drafter._ring_k, *drafter._ring_v, h_prev)
    elif taps_prev is not None:
        mx.eval(h_prev, taps_prev)
    else:
        mx.eval(h_prev)

    stats.drafter_kv_bytes = drafter.live_kv_bytes if win_w > 0 else drafter.persistent_kv_bytes
    stats.ttft_ms = (time.perf_counter() - t0) * 1000.0
    stats.generated_tokens = 1
    yield first_tok
    if first_tok in eos_set or max_tokens <= 1:
        return

    t_dec0 = time.perf_counter()
    anchor = first_tok
    last_n_match = 0
    recent_hit_ema = 0.5
    try:
        while stats.generated_tokens < max_tokens:
            rem = max_tokens - stats.generated_tokens
            k_cap = min(k_block, rem - 1)

            td0 = time.perf_counter()
            if k_cap <= 0:
                draft_toks, draft_probs = [], None
                k_eff = 0
            elif adaptive_k:
                skip_early = False
                if (
                    drafter.config.use_early_exit_gate
                    and adaptive_pre_thresh > 0.0
                    and last_n_match == 0
                    and recent_hit_ema < 0.52
                ):
                    p_pre = drafter.predict_pre_confidence(
                        anchor,
                        target_model,
                        h_t=h_prev,
                        taps=taps_prev,
                        use_compile=use_compile,
                    )
                    if p_pre < adaptive_pre_thresh:
                        skip_early = True

                if skip_early:
                    draft_toks, draft_probs = [], None
                    k_eff = 0
                    stats.early_exit_skips += 1
                else:
                    k_draft = (
                        min(8, k_cap)
                        if (k_cap >= 8 and (last_n_match >= 2 or recent_hit_ema >= 0.58))
                        else min(4, k_cap)
                    )
                    draft_toks_all, draft_probs_all, max_probs = drafter.draft_block(
                        h_prev,
                        anchor,
                        target_model,
                        taps=taps_prev,
                        block_size=k_draft,
                        temperature=temperature,
                        top_p=top_p,
                        use_compile=use_compile,
                        return_confidence=True,
                    )
                    k_eff = select_adaptive_block_size(
                        max_probs,
                        candidates=(0, 2, 4, 8),
                        verify_per_tok_ratio=adaptive_verify_per_tok_ratio,
                        draft_cost_ratio=adaptive_draft_cost_ratio,
                        prob_calibration=adaptive_prob_calibration,
                        min_pos0_prob=adaptive_pos0_min,
                    )
                    draft_toks = draft_toks_all[:k_eff]
                    draft_probs = (
                        draft_probs_all[:k_eff]
                        if (draft_probs_all is not None and k_eff > 0)
                        else None
                    )
            else:
                k_eff = k_cap
                draft_toks, draft_probs = drafter.draft_block(
                    h_prev,
                    anchor,
                    target_model,
                    taps=taps_prev,
                    block_size=k_eff,
                    temperature=temperature,
                    top_p=top_p,
                    use_compile=use_compile,
                )
            stats.draft_ms_total += (time.perf_counter() - td0) * 1000.0
            stats.k_histogram[k_eff] = stats.k_histogram.get(k_eff, 0) + 1

            chunk_ids = [anchor] + draft_toks
            tv0 = time.perf_counter()
            logits, h_chunk, taps_chunk = target_forward_with_hidden(
                target_model,
                mx.array([chunk_ids], dtype=mx.int32),
                cache=cache,
                tap_layers=tap_layers,
                last_token_only=(k_eff == 0),
            )

            if temperature <= 0.0:
                preds = mx.argmax(logits[0], axis=-1)
                if taps_chunk is not None:
                    mx.eval(preds, h_chunk, taps_chunk)
                else:
                    mx.eval(preds, h_chunk)
                pred_list = [int(x) for x in preds.tolist()]
                n_match = 0
                for j in range(len(draft_toks)):
                    stats.per_pos_trials[j] += 1
                    if pred_list[j] == draft_toks[j]:
                        stats.per_pos_direct_match[j] += 1
                for j in range(len(draft_toks)):
                    if pred_list[j] == draft_toks[j]:
                        n_match += 1
                        stats.per_pos_accepted[j] += 1
                    else:
                        break
                next_tok = pred_list[n_match]
            else:
                if draft_toks and draft_probs is not None:
                    n_match, next_tok = verify_stochastic_exact(
                        logits[0], draft_toks, draft_probs, temperature, top_p
                    )
                    for j in range(len(draft_toks)):
                        stats.per_pos_trials[j] += 1
                        if j < n_match:
                            stats.per_pos_accepted[j] += 1
                else:
                    n_match = 0
                    next_tok = _sample_from_logits(logits[0, 0], temperature, top_p)
                if taps_chunk is not None:
                    mx.eval(h_chunk, taps_chunk)
                else:
                    mx.eval(h_chunk)

            stats.verify_ms_total += (time.perf_counter() - tv0) * 1000.0
            stats.verify_steps += 1
            stats.total_drafted += len(draft_toks)
            stats.total_accepted += n_match

            n_reject = len(draft_toks) - n_match
            if n_reject > 0:
                trim_target_cache(cache, n_reject)

            td_push = time.perf_counter()
            h_committed = h_chunk[:, : n_match + 1, :]
            taps_committed = (
                taps_chunk[:, : n_match + 1, :, :] if taps_chunk is not None else None
            )
            drafter.push_context(h_committed, taps_new=taps_committed)
            stats.draft_ms_total += (time.perf_counter() - td_push) * 1000.0

            h_prev = h_chunk[:, n_match : n_match + 1, :]
            taps_prev = (
                taps_chunk[:, n_match : n_match + 1, :, :] if taps_chunk is not None else None
            )
            last_n_match = n_match
            if k_eff > 0:
                recent_hit_ema = 0.72 * recent_hit_ema + 0.28 * (
                    min(1.0, float(n_match) / 2.0)
                )
            else:
                recent_hit_ema = 0.85 * recent_hit_ema + 0.15 * 0.25

            emitted = draft_toks[:n_match] + [next_tok]
            hit_eos = False
            for tid in emitted:
                stats.generated_tokens += 1
                yield tid
                if tid in eos_set or stats.generated_tokens >= max_tokens:
                    hit_eos = True
                    break
            if hit_eos:
                break
            anchor = next_tok
    finally:
        stats.decode_sec = time.perf_counter() - t_dec0
        if win_w > 0:
            stats.drafter_kv_bytes = drafter.live_kv_bytes


def photon_speculative_generate(
    target_model: Any,
    drafter: PHOTONDrafter,
    prompt_ids: Sequence[int],
    *,
    max_tokens: int = 128,
    block_size: int = 8,
    adaptive_k: bool = False,
    adaptive_pre_thresh: float = 0.58,
    adaptive_pos0_min: float = 0.22,
    adaptive_verify_per_tok_ratio: float = 0.098,
    adaptive_draft_cost_ratio: float = 0.30,
    adaptive_prob_calibration: float = 0.96,
    temperature: float = 0.0,
    top_p: float | None = None,
    eos_token_ids: set[int] | None = None,
    use_compile: bool = True,
    stats: PhotonGenStats | None = None,
) -> tuple[list[int], PhotonGenStats]:
    """Run lossless PHOTON-Draft v2 speculative decoding and return `(token_ids, stats)`."""
    if stats is None:
        stats = PhotonGenStats()
    tokens = list(
        photon_speculative_stream(
            target_model,
            drafter,
            prompt_ids,
            max_tokens=max_tokens,
            block_size=block_size,
            adaptive_k=adaptive_k,
            adaptive_pre_thresh=adaptive_pre_thresh,
            adaptive_pos0_min=adaptive_pos0_min,
            adaptive_verify_per_tok_ratio=adaptive_verify_per_tok_ratio,
            adaptive_draft_cost_ratio=adaptive_draft_cost_ratio,
            adaptive_prob_calibration=adaptive_prob_calibration,
            temperature=temperature,
            top_p=top_p,
            eos_token_ids=eos_token_ids,
            use_compile=use_compile,
            stats=stats,
        )
    )
    return tokens, stats
