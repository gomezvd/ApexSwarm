"""V3 Pretrained DFlash (L=16 / Chained 16+16=32 / Stretched L=24,32) Speculative Engine (MLX).

Designed for `Qwen3.6-35B-A3B` (`30 GatedDeltaNet + 10 FullAttn`, `256E + shared`) paired with
`z-lab/Qwen3.6-35B-A3B-DFlash` (`8` full-attention layers, `target_layer_ids=[1, 10, 19, 28, 37]`,
`mask_token_id=248070`, YaRN RoPE, tied target `embed_tokens` + `lm_head`).

Core components:
  1. `Qwen36DFlashDrafter`: Exact MLX port of `DFlashDraftModel` (`strict=True` 91/91 weight parity
     with `z-lab/Qwen3.6-35B-A3B-DFlash`), supporting:
       - Native 1-pass `L=16` drafting
       - Chained 2-step `16 + 16 = 32` drafting (`noise_refill` & `ephemeral_ctx` modes)
       - Stretched single-pass `L=24 / L=32` drafting (for TSD-adapted checkpoints)
  2. `target_forward_with_taps`: Single-pass target forward capturing hidden taps at
     `target_layer_ids` (`hidden_states[layer_id + 1] == output of layers[layer_id]`, zero extra pass).
  3. `HybridCacheManager`: Bit-exact KV + `GatedDeltaNet` SSM/Conv cache rewind supporting:
       - Tier 0: Full acceptance (`k == L`) -> `0.0 ms` no-op
       - Tier 1: Automatic step-state capture hook (e.g. `deltanet_metal` / rollback cache) -> O(1) slice
       - Tier 2: Built-in `GatedDeltaNet` SSM-only replay (`conv_input` slice + `gated_delta_update`
         on `[:k]`, zero MoE/Attention/Linear projections) + instant `0 ms` `KVCache.trim(L - k)`
       - Tier 3: Universal snapshot + `k`-token recommit fallback for arbitrary hybrid SSM/RNN models
  4. `SpecDecodeEngine`: Full streaming & batch speculative decoding loop plugging directly into
     optional `fast_verify_patcher` (e.g. `deltanet_metal.patch_qwen_v3_fast_verify`) and
     `moespec_nax.patch_qwen_moe_moespec_nax`, reporting honest single-stream user-visible `tok/s`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
import glob
import json
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import (
    ArraysCache,
    ConcatenateKVCache,
    KVCache,
    QuantizedKVCache,
    make_prompt_cache,
)
from mlx_lm.models.rope_utils import initialize_rope

DEFAULT_DFLASH_HUB_DIR = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--z-lab--Qwen3.6-35B-A3B-DFlash"
    / "snapshots"
)
DEFAULT_TARGET_MODEL_DIR = Path.home() / ".cache" / "kapitsa" / "models" / "qwen3.6-35b-a3b-4bit"

SUPPORTED_MODES: tuple[str, ...] = (
    "ar_baseline",
    "dflash_L16",
    "dflash_L16_chained32",
    "dflash_L24_tsd",
    "dflash_L32_tsd",
)


def find_local_qwen36_dflash_dir(hub_dir: str | Path | None = None) -> Path | None:
    """Locate locally cached `z-lab/Qwen3.6-35B-A3B-DFlash` snapshot (honoring HF `refs/main`)."""
    root = Path(hub_dir).expanduser() if hub_dir is not None else DEFAULT_DFLASH_HUB_DIR
    if not root.exists():
        return None
    if (root / "config.json").exists() and list(root.glob("*.safetensors")):
        return root
    # Honor HuggingFace Hub refs/main when resolving a snapshots directory
    refs_main = root.parent / "refs" / "main"
    if refs_main.exists():
        try:
            rev = refs_main.read_text(encoding="utf-8").strip()
            main_snap = root / rev
            if (main_snap / "config.json").exists() and list(main_snap.glob("*.safetensors")):
                return main_snap
        except OSError:
            pass
    candidates: list[Path] = []
    for snap in sorted(root.iterdir(), reverse=True):
        if not snap.is_dir():
            continue
        if (snap / "config.json").exists() and list(snap.glob("*.safetensors")):
            candidates.append(snap)
    return candidates[0] if candidates else None


# ---------------------------------------------------------------------------
# DFlash Configuration & Load Telemetry
# ---------------------------------------------------------------------------


@dataclass
class Qwen36DFlashConfig:
    """Configuration for `Qwen36DFlashDrafter` (`z-lab/Qwen3.6-35B-A3B-DFlash`)."""

    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 8
    num_attention_heads: int = 32
    num_key_value_heads: int = 4
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    vocab_size: int = 248320
    max_position_embeddings: int = 262144
    rope_theta: float = 10_000_000.0
    rope_scaling: dict[str, Any] | None = None
    attention_bias: bool = False
    block_size: int = 16
    mask_token_id: int = 248070
    target_layer_ids: tuple[int, ...] = (1, 10, 19, 28, 37)
    num_target_layers: int = 40
    eos_token_id: int = 248046
    sliding_window: int | None = None
    layer_types: tuple[str, ...] = ()
    model_type: str = "qwen3"
    extra_dflash_config: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Qwen36DFlashConfig":
        dcfg = dict(raw.get("dflash_config") or {})
        rope_params = raw.get("rope_parameters") or {}

        hidden_size = int(raw.get("hidden_size", 2048))
        num_heads = int(raw.get("num_attention_heads", 32))
        head_dim = int(raw.get("head_dim") or (hidden_size // num_heads))
        num_layers = int(raw.get("num_hidden_layers", 8))

        rope_theta = raw.get("rope_theta")
        if rope_theta is None and isinstance(rope_params, dict):
            rope_theta = rope_params.get("rope_theta")
        if rope_theta is None:
            rope_theta = 10_000_000.0

        rope_scaling = raw.get("rope_scaling")
        if rope_scaling is None and isinstance(rope_params, dict) and rope_params:
            rope_scaling = dict(rope_params)

        block_size = raw.get("block_size")
        if block_size is None:
            block_size = dcfg.get("block_size", 16)

        target_layer_ids = dcfg.get("target_layer_ids") or raw.get("target_layer_ids")
        if not target_layer_ids:
            target_layer_ids = [1, 10, 19, 28, 37]

        mask_token_id = dcfg.get("mask_token_id")
        if mask_token_id is None:
            mask_token_id = raw.get("mask_token_id", 248070)

        layer_types = tuple(raw.get("layer_types") or ("full_attention",) * num_layers)
        sliding_window = raw.get("sliding_window")
        if sliding_window is not None:
            sliding_window = int(sliding_window)

        return cls(
            hidden_size=hidden_size,
            intermediate_size=int(raw.get("intermediate_size", 6144)),
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=int(raw.get("num_key_value_heads", 4)),
            head_dim=head_dim,
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            vocab_size=int(raw.get("vocab_size", 248320)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 262144)),
            rope_theta=float(rope_theta),
            rope_scaling=dict(rope_scaling) if isinstance(rope_scaling, dict) else None,
            attention_bias=bool(raw.get("attention_bias", False)),
            block_size=int(block_size),
            mask_token_id=int(mask_token_id),
            target_layer_ids=tuple(int(x) for x in target_layer_ids),
            num_target_layers=int(raw.get("num_target_layers", 40)),
            eos_token_id=int(raw.get("eos_token_id", 248046)),
            sliding_window=sliding_window,
            layer_types=layer_types,
            model_type=str(raw.get("model_type", "qwen3")),
            extra_dflash_config=dcfg,
        )

    @classmethod
    def from_pretrained(cls, model_path: str | Path) -> "Qwen36DFlashConfig":
        p = Path(model_path).expanduser()
        cfg_file = p / "config.json" if p.is_dir() else p
        with open(cfg_file, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def to_hf_dict(self) -> dict[str, Any]:
        dcfg = dict(self.extra_dflash_config)
        dcfg["mask_token_id"] = int(self.mask_token_id)
        dcfg["target_layer_ids"] = list(self.target_layer_ids)
        out: dict[str, Any] = {
            "architectures": ["DFlashDraftModel"],
            "attention_bias": bool(self.attention_bias),
            "attention_dropout": 0.0,
            "block_size": int(self.block_size),
            "dflash_config": dcfg,
            "dtype": "bfloat16",
            "eos_token_id": int(self.eos_token_id),
            "head_dim": int(self.head_dim),
            "hidden_act": "silu",
            "hidden_size": int(self.hidden_size),
            "intermediate_size": int(self.intermediate_size),
            "layer_types": list(self.layer_types or ("full_attention",) * self.num_hidden_layers),
            "max_position_embeddings": int(self.max_position_embeddings),
            "model_type": self.model_type,
            "num_attention_heads": int(self.num_attention_heads),
            "num_hidden_layers": int(self.num_hidden_layers),
            "num_key_value_heads": int(self.num_key_value_heads),
            "num_target_layers": int(self.num_target_layers),
            "rms_norm_eps": float(self.rms_norm_eps),
            "rope_theta": float(self.rope_theta),
            "sliding_window": self.sliding_window,
            "tie_word_embeddings": False,
            "vocab_size": int(self.vocab_size),
        }
        if self.rope_scaling is not None:
            out["rope_scaling"] = dict(self.rope_scaling)
        return out


@dataclass
class DrafterLoadReport:
    """Verification report produced by `Qwen36DFlashDrafter.from_pretrained`."""

    model_path: str
    num_loaded: int
    num_expected: int
    missing_keys: list[str]
    unexpected_keys: list[str]
    shape_mismatches: list[str]
    total_parameters: int
    load_sec: float


# ---------------------------------------------------------------------------
# Draft Context KV Cache (Chunked Pre-Allocation, Optional Window)
# ---------------------------------------------------------------------------


class DraftContextKVCache:
    """Per-layer context-only KV cache for DFlash target hidden states.

    Stores ONLY committed target context KV (never speculative noise KV). Uses
    chunked pre-allocation (`step=256`) for O(1) amortized appends during decoding,
    with optional `sink_size + max_context` window eviction for long sequences.
    """

    step: int = 256

    def __init__(self, *, max_context: int | None = None, sink_size: int = 64):
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset: int = 0
        self._stored: int = 0
        self.max_context = int(max_context) if max_context is not None else None
        self.sink_size = int(sink_size)

    def reset(self) -> None:
        self.keys = None
        self.values = None
        self.offset = 0
        self._stored = 0

    def append(self, k_ctx: mx.array, v_ctx: mx.array) -> None:
        """Append context keys/values of shape `[B, Hkv, T_new, D_h]`."""
        t_new = int(k_ctx.shape[2])
        if t_new <= 0:
            return

        prev = self._stored
        needed = prev + t_new
        if self.keys is None or needed > int(self.keys.shape[2]):
            B, Hkv, _, Dk = k_ctx.shape
            Dv = int(v_ctx.shape[3])
            n_steps = (self.step + t_new - 1) // self.step
            alloc = n_steps * self.step
            new_k = mx.zeros((B, Hkv, alloc, Dk), dtype=k_ctx.dtype)
            new_v = mx.zeros((B, Hkv, alloc, Dv), dtype=v_ctx.dtype)
            if self.keys is not None:
                if prev != int(self.keys.shape[2]):
                    self.keys = self.keys[:, :, :prev, :]
                    self.values = self.values[:, :, :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys = new_k
                self.values = new_v

        self._stored = needed
        self.offset += t_new
        self.keys[:, :, prev:needed, :] = k_ctx
        self.values[:, :, prev:needed, :] = v_ctx
        self._maybe_prune()

    def _maybe_prune(self) -> None:
        if self.max_context is None or self.keys is None or self.values is None:
            return
        cap = self.sink_size + self.max_context
        if self._stored <= cap:
            return
        k_live = self.keys[:, :, : self._stored, :]
        v_live = self.values[:, :, : self._stored, :]
        sink_k = k_live[:, :, : self.sink_size, :]
        sink_v = v_live[:, :, : self.sink_size, :]
        win_k = k_live[:, :, -self.max_context :, :]
        win_v = v_live[:, :, -self.max_context :, :]
        self.keys = mx.concatenate([sink_k, win_k], axis=2)
        self.values = mx.concatenate([sink_v, win_v], axis=2)
        self._stored = int(self.keys.shape[2])

    def fetch(self) -> tuple[mx.array | None, mx.array | None]:
        if self.keys is None or self._stored == 0:
            return None, None
        if self._stored < int(self.keys.shape[2]):
            return self.keys[:, :, : self._stored, :], self.values[:, :, : self._stored, :]
        return self.keys, self.values

    def trim(self, n: int) -> int:
        """Trim the last `n` appended context positions."""
        n = min(int(n), self._stored, self.offset)
        if n <= 0:
            return 0
        self._stored -= n
        self.offset -= n
        return n


# ---------------------------------------------------------------------------
# Pretrained Qwen3.6 DFlash Drafter (`DFlashDraftModel` 1:1 MLX Port)
# ---------------------------------------------------------------------------


class Qwen36DFlashAttention(nn.Module):
    """Exact MLX port of `Qwen3DFlashAttention` from `z-lab/Qwen3.6-35B-A3B-DFlash`."""

    def __init__(self, config: Qwen36DFlashConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        self.num_kv_heads = int(config.num_key_value_heads)
        self.head_dim = int(config.head_dim)
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(
            self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias
        )
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.rope = initialize_rope(
            self.head_dim,
            base=config.rope_theta,
            traditional=False,
            scaling_config=config.rope_scaling,
            max_position_embeddings=config.max_position_embeddings,
        )

    def _project_kv(self, x: mx.array) -> tuple[mx.array, mx.array]:
        B, T, _ = x.shape
        k = self.k_proj(x).reshape(B, T, self.num_kv_heads, self.head_dim)
        k = self.k_norm(k).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, T, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        return k, v

    def __call__(
        self,
        hidden_states: mx.array,
        *,
        target_hidden: mx.array | None = None,
        cache: DraftContextKVCache | None = None,
        ephemeral_ctx: mx.array | None = None,
        attention_mask: mx.array | None = None,
    ) -> mx.array:
        B, q_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states).reshape(B, q_len, self.num_heads, self.head_dim)
        q = self.q_norm(q).transpose(0, 2, 1, 3)

        k_noise, v_noise = self._project_kv(hidden_states)

        k_parts: list[mx.array] = []
        v_parts: list[mx.array] = []

        if cache is not None:
            if target_hidden is not None and int(target_hidden.shape[1]) > 0:
                ctx_offset = cache.offset
                k_ctx, v_ctx = self._project_kv(target_hidden)
                k_ctx = self.rope(k_ctx, offset=ctx_offset)
                cache.append(k_ctx, v_ctx)
            cached_k, cached_v = cache.fetch()
            if cached_k is not None and cached_v is not None:
                k_parts.append(cached_k)
                v_parts.append(cached_v)
            base_offset = cache.offset
        else:
            base_offset = 0
            if target_hidden is not None and int(target_hidden.shape[1]) > 0:
                k_ctx, v_ctx = self._project_kv(target_hidden)
                k_ctx = self.rope(k_ctx, offset=0)
                k_parts.append(k_ctx)
                v_parts.append(v_ctx)
                base_offset = int(target_hidden.shape[1])

        if ephemeral_ctx is not None and int(ephemeral_ctx.shape[1]) > 0:
            k_eph, v_eph = self._project_kv(ephemeral_ctx)
            k_eph = self.rope(k_eph, offset=base_offset)
            k_parts.append(k_eph)
            v_parts.append(v_eph)
            query_offset = base_offset + int(ephemeral_ctx.shape[1])
        else:
            query_offset = base_offset

        q = self.rope(q, offset=query_offset)
        k_noise = self.rope(k_noise, offset=query_offset)
        k_parts.append(k_noise)
        v_parts.append(v_noise)

        k_all = k_parts[0] if len(k_parts) == 1 else mx.concatenate(k_parts, axis=2)
        v_all = v_parts[0] if len(v_parts) == 1 else mx.concatenate(v_parts, axis=2)

        attn_out = mx.fast.scaled_dot_product_attention(
            q,
            k_all,
            v_all,
            scale=self.scale,
            mask=attention_mask,
        )
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B, q_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_out)


class Qwen36DFlashMLP(nn.Module):
    """Exact Qwen3 SwiGLU MLP matching `layers.{i}.mlp.{gate,up,down}_proj`."""

    def __init__(self, config: Qwen36DFlashConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen36DFlashDecoderLayer(nn.Module):
    """Exact MLX port of `Qwen3DFlashDecoderLayer`."""

    def __init__(self, config: Qwen36DFlashConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.self_attn = Qwen36DFlashAttention(config, layer_idx=layer_idx)
        self.mlp = Qwen36DFlashMLP(config)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(
        self,
        hidden_states: mx.array,
        *,
        target_hidden: mx.array | None = None,
        cache: DraftContextKVCache | None = None,
        ephemeral_ctx: mx.array | None = None,
        attention_mask: mx.array | None = None,
    ) -> mx.array:
        residual = hidden_states
        h = self.input_layernorm(hidden_states)
        h = self.self_attn(
            h,
            target_hidden=target_hidden,
            cache=cache,
            ephemeral_ctx=ephemeral_ctx,
            attention_mask=attention_mask,
        )
        hidden_states = residual + h

        residual = hidden_states
        h = self.post_attention_layernorm(hidden_states)
        h = self.mlp(h)
        return residual + h


class Qwen36DFlashDrafter(nn.Module):
    """Exact 8-layer MLX implementation of `z-lab/Qwen3.6-35B-A3B-DFlash`.

    Weight keys match `model.safetensors` 1:1 (91/91 tensors, zero missing/unexpected):
      - `fc.weight` `[D, len(target_layer_ids) * D]`
      - `hidden_norm.weight` `[D]`
      - `norm.weight` `[D]`
      - `layers.{0..7}.{input_layernorm, post_attention_layernorm, self_attn.*, mlp.*}`
    """

    def __init__(self, config: Qwen36DFlashConfig):
        super().__init__()
        self.config = config
        self.target_layer_ids: tuple[int, ...] = tuple(config.target_layer_ids)
        self.block_size: int = int(config.block_size)
        self.mask_token_id: int = int(config.mask_token_id)

        self.fc = nn.Linear(
            len(self.target_layer_ids) * config.hidden_size,
            config.hidden_size,
            bias=False,
        )
        self.hidden_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layers = [
            Qwen36DFlashDecoderLayer(config, layer_idx=i)
            for i in range(config.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.load_report: DrafterLoadReport | None = None

    def quantize_linears(self, bits: int = 8, group_size: int = 64) -> int:
        """Quantize linear projections (fc, attn, mlp) to Q8/Q4 in-place for ~2x faster drafting."""
        if bits not in (4, 8):
            return 0
        count = 0
        def _pred(path: str, module: Any) -> bool:
            nonlocal count
            ok = isinstance(module, nn.Linear) and int(module.weight.shape[-1]) % group_size == 0
            if ok:
                count += 1
            return ok
        nn.quantize(self, group_size=group_size, bits=int(bits), class_predicate=_pred)
        return count

    def make_cache(
        self,
        *,
        max_context: int | None = None,
        sink_size: int = 64,
    ) -> list[DraftContextKVCache]:
        return [
            DraftContextKVCache(max_context=max_context, sink_size=sink_size)
            for _ in range(len(self.layers))
        ]

    def project_target_taps(self, target_taps: mx.array | None) -> mx.array | None:
        if target_taps is None or int(target_taps.shape[1]) == 0:
            return None
        return self.hidden_norm(self.fc(target_taps))

    def __call__(
        self,
        noise_embedding: mx.array,
        *,
        target_taps: mx.array | None = None,
        projected_target_hidden: mx.array | None = None,
        cache: list[DraftContextKVCache] | None = None,
        ephemeral_ctx: mx.array | None = None,
        attention_mask: mx.array | None = None,
    ) -> mx.array:
        if projected_target_hidden is not None:
            target_hidden = projected_target_hidden
        else:
            target_hidden = self.project_target_taps(target_taps)

        hidden_states = noise_embedding
        layer_caches: list[DraftContextKVCache | None] = (
            list(cache) if cache is not None else [None] * len(self.layers)
        )
        if len(layer_caches) != len(self.layers):
            raise ValueError(
                f"Expected {len(self.layers)} draft caches, got {len(layer_caches)}"
            )

        for layer, layer_cache in zip(self.layers, layer_caches):
            hidden_states = layer(
                hidden_states,
                target_hidden=target_hidden,
                cache=layer_cache,
                ephemeral_ctx=ephemeral_ctx,
                attention_mask=attention_mask,
            )
        return self.norm(hidden_states)

    def draft_block(
        self,
        anchor_token: int,
        embed_fn: Callable[[mx.array], mx.array],
        lm_head_fn: Callable[[mx.array], mx.array],
        *,
        target_taps: mx.array | None = None,
        cache: list[DraftContextKVCache] | None = None,
        block_size: int | None = None,
        prefill_tokens: list[int] | None = None,
        ephemeral_ctx: mx.array | None = None,
        return_logits: bool = False,
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        """Run a single bidirectional DFlash denoising pass (`L=16`, `L=24`, or `L=32`)."""
        L = int(block_size if block_size is not None else self.block_size)
        if L < 2:
            raise ValueError(f"block_size must be >= 2, got {L}")

        init_ids = [int(anchor_token)] + [self.mask_token_id] * (L - 1)
        if prefill_tokens:
            n_fill = min(len(prefill_tokens), L - 1)
            for idx in range(n_fill):
                init_ids[1 + idx] = int(prefill_tokens[idx])

        noise_ids = mx.array([init_ids], dtype=mx.int32)
        noise_emb = embed_fn(noise_ids)
        draft_hidden = self(
            noise_emb,
            target_taps=target_taps,
            cache=cache,
            ephemeral_ctx=ephemeral_ctx,
        )
        draft_logits = lm_head_fn(draft_hidden[:, 1:, :])
        pred_ids = mx.argmax(draft_logits, axis=-1).astype(mx.int32)  # [1, L - 1]
        anchor_arr = mx.array([[int(anchor_token)]], dtype=mx.int32)
        block_tokens = mx.concatenate([anchor_arr, pred_ids], axis=1)
        return block_tokens, draft_hidden, (draft_logits if return_logits else None)

    def draft_chained_32(
        self,
        anchor_token: int,
        embed_fn: Callable[[mx.array], mx.array],
        lm_head_fn: Callable[[mx.array], mx.array],
        *,
        target_taps: mx.array | None = None,
        cache: list[DraftContextKVCache] | None = None,
        step1_size: int = 16,
        total_size: int = 32,
        chain_mode: str = "noise_refill",
        refine_first_block: bool = False,
        return_logits: bool = False,
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        """Chained 2-step `16 + 16 = 32` drafting without mutating `cache` on pass 2."""
        if chain_mode not in ("noise_refill", "ephemeral_ctx"):
            raise ValueError(f"Unsupported chain_mode: {chain_mode!r}")
        if step1_size < 2 or total_size <= step1_size:
            raise ValueError(
                f"Need 2 <= step1_size < total_size, got step1_size={step1_size}, total_size={total_size}"
            )

        # Pass 1: commit verified target taps into cache ONCE and draft tokens 1 .. step1_size-1.
        block1_tokens, h1, logits1 = self.draft_block(
            anchor_token,
            embed_fn,
            lm_head_fn,
            target_taps=target_taps,
            cache=cache,
            block_size=step1_size,
            return_logits=return_logits,
        )
        mx.eval(block1_tokens)
        pass1_list = [int(x) for x in block1_tokens[0].tolist()]
        first_drafts = pass1_list[1:]  # d_1..d_{step1_size-1}
        tail_count = total_size - step1_size  # e.g. 16 (slots 16..31)

        if chain_mode == "noise_refill":
            # Pass 2: [anchor, d_1..d_15, MASK * tail_count], read-only cache.
            p2_ids = [int(anchor_token)] + first_drafts + [self.mask_token_id] * tail_count
            p2_emb = embed_fn(mx.array([p2_ids], dtype=mx.int32))
            h2 = self(p2_emb, target_taps=None, cache=cache)
            if refine_first_block:
                logits2 = lm_head_fn(h2[:, 1:, :])
                pred2 = mx.argmax(logits2, axis=-1).astype(mx.int32)
                full_tokens = mx.concatenate(
                    [mx.array([[int(anchor_token)]], dtype=mx.int32), pred2],
                    axis=1,
                )
                return full_tokens, h2, (logits2 if return_logits else None)

            tail_logits = lm_head_fn(h2[:, step1_size:, :])  # [1, tail_count, V]
            tail_pred = mx.argmax(tail_logits, axis=-1).astype(mx.int32)
            full_tokens = mx.concatenate([block1_tokens, tail_pred], axis=1)
            combined_logits = (
                mx.concatenate([logits1, tail_logits], axis=1)
                if (return_logits and logits1 is not None)
                else None
            )
            return full_tokens, h2, combined_logits

        # chain_mode == "ephemeral_ctx":
        eph_ctx = h1[:, : step1_size - 1, :]
        anchor2 = first_drafts[-1]
        p2_ids = [anchor2] + [self.mask_token_id] * tail_count
        p2_emb = embed_fn(mx.array([p2_ids], dtype=mx.int32))
        h2 = self(p2_emb, target_taps=None, cache=cache, ephemeral_ctx=eph_ctx)
        tail_logits = lm_head_fn(h2[:, 1:, :])
        tail_pred = mx.argmax(tail_logits, axis=-1).astype(mx.int32)
        full_tokens = mx.concatenate([block1_tokens, tail_pred], axis=1)
        combined_logits = (
            mx.concatenate([logits1, tail_logits], axis=1)
            if (return_logits and logits1 is not None)
            else None
        )
        return full_tokens, h2, combined_logits

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        *,
        strict: bool = True,
        dtype: mx.Dtype | None = None,
        quantize_bits: int | None = None,
        quantize_group_size: int = 64,
    ) -> "Qwen36DFlashDrafter":
        """Load pretrained `DFlashDraftModel` safetensors with exact key & shape validation."""
        t0 = time.perf_counter()
        path = Path(model_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"DFlash model directory not found: {path}")

        config = Qwen36DFlashConfig.from_pretrained(path)
        drafter = cls(config)

        weight_files = sorted(glob.glob(str(path / "*.safetensors")))
        if not weight_files:
            raise FileNotFoundError(f"No *.safetensors files found in {path}")

        raw_weights: dict[str, mx.array] = {}
        for wf in weight_files:
            loaded = mx.load(wf)
            for k, v in loaded.items():
                clean_k = k[6:] if k.startswith("model.") else k
                raw_weights[clean_k] = v.astype(dtype) if dtype is not None else v

        expected_flat = dict(tree_flatten(drafter.parameters()))
        expected_keys = set(expected_flat.keys())
        loaded_keys = set(raw_weights.keys())

        missing_keys = sorted(expected_keys - loaded_keys)
        unexpected_keys = sorted(loaded_keys - expected_keys)

        shape_mismatches: list[str] = []
        matched_items: list[tuple[str, mx.array]] = []
        for k in sorted(expected_keys & loaded_keys):
            exp_shape = tuple(expected_flat[k].shape)
            got_shape = tuple(raw_weights[k].shape)
            if exp_shape != got_shape:
                shape_mismatches.append(f"{k}: expected {exp_shape}, got {got_shape}")
            else:
                matched_items.append((k, raw_weights[k]))

        if strict and (missing_keys or unexpected_keys or shape_mismatches):
            raise ValueError(
                "Strict DFlash weight loading failed:\n"
                f"  missing_keys ({len(missing_keys)}): {missing_keys[:10]}\n"
                f"  unexpected_keys ({len(unexpected_keys)}): {unexpected_keys[:10]}\n"
                f"  shape_mismatches ({len(shape_mismatches)}): {shape_mismatches[:10]}"
            )

        drafter.update(tree_unflatten(matched_items))

        if quantize_bits is not None:
            nn.quantize(drafter, group_size=quantize_group_size, bits=int(quantize_bits))

        mx.eval(drafter.parameters())
        total_params = sum(int(v.size) for _, v in tree_flatten(drafter.parameters()))
        drafter.load_report = DrafterLoadReport(
            model_path=str(path),
            num_loaded=len(matched_items),
            num_expected=len(expected_keys),
            missing_keys=missing_keys,
            unexpected_keys=unexpected_keys,
            shape_mismatches=shape_mismatches,
            total_parameters=total_params,
            load_sec=time.perf_counter() - t0,
        )
        return drafter

    def save_pretrained(
        self,
        output_dir: str | Path,
        *,
        save_dtype: mx.Dtype = mx.bfloat16,
    ) -> Path:
        """Save `config.json` + `model.safetensors` in exact HuggingFace DFlash format."""
        out = Path(output_dir).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "config.json", "w", encoding="utf-8") as f:
            json.dump(self.config.to_hf_dict(), f, indent=2)
            f.write("\n")

        flat = dict(tree_flatten(self.parameters()))
        tensors = {k: v.astype(save_dtype) for k, v in flat.items()}
        mx.eval(*tensors.values())
        mx.save_safetensors(str(out / "model.safetensors"), tensors, metadata={"format": "mlx"})
        return out


# ---------------------------------------------------------------------------
# Target Model Wrapper Utilities & Single-Pass Hidden-Tap Collector
# ---------------------------------------------------------------------------


def get_target_text_wrapper(target_model: Any) -> Any:
    """Return the `TextModel` wrapper (`lm_head` + `.model`) for Qwen3.5/3.6 or synthetic models."""
    if hasattr(target_model, "language_model"):
        return target_model.language_model
    return target_model


def get_target_inner_model(target_model: Any) -> Any:
    """Return inner backbone (`embed_tokens`, `layers`, `norm`) of target model."""
    wrapper = get_target_text_wrapper(target_model)
    if hasattr(wrapper, "model"):
        return wrapper.model
    return wrapper


def get_target_layers(target_model: Any) -> list[Any]:
    inner = get_target_inner_model(target_model)
    if hasattr(inner, "pipeline_layers"):
        return list(inner.pipeline_layers)
    return list(inner.layers)


def target_embed_tokens(target_model: Any, token_ids: mx.array) -> mx.array:
    return get_target_inner_model(target_model).embed_tokens(token_ids)


def target_lm_head(target_model: Any, hidden_states: mx.array) -> mx.array:
    wrapper = get_target_text_wrapper(target_model)
    args = getattr(wrapper, "args", None)
    tie = bool(getattr(args, "tie_word_embeddings", False))
    if tie or not hasattr(wrapper, "lm_head"):
        return get_target_inner_model(target_model).embed_tokens.as_linear(hidden_states)
    return wrapper.lm_head(hidden_states)


def make_target_cache(target_model: Any) -> list[Any]:
    if hasattr(target_model, "make_cache"):
        return target_model.make_cache()
    wrapper = get_target_text_wrapper(target_model)
    if hasattr(wrapper, "make_cache"):
        return wrapper.make_cache()
    return make_prompt_cache(target_model)


def target_forward_with_taps(
    target_model: Any,
    input_ids: mx.array,
    cache: list[Any] | None,
    *,
    target_layer_ids: tuple[int, ...] = (1, 10, 19, 28, 37),
    lm_head_last_only: bool = False,
    skip_lm_head: bool = False,
) -> tuple[mx.array | None, mx.array | None]:
    """Run ONE target forward pass capturing hidden taps at `target_layer_ids`.

    Exact HuggingFace `output_hidden_states` equivalence verified against `transformers`,
    `llama.cpp`, and `dflash_mlx`:
        `outputs.hidden_states[layer_id + 1] == output of inner.layers[layer_id]`.
    """
    inner = get_target_inner_model(target_model)
    layers = get_target_layers(target_model)
    n_layers = len(layers)
    layer_caches = cache if cache is not None else [None] * n_layers

    h = inner.embed_tokens(input_ids)

    fa_mask = None
    ssm_mask = None
    is_hybrid = hasattr(inner, "fa_idx") and hasattr(inner, "ssm_idx")
    if is_hybrid:
        fa_idx = getattr(inner, "fa_idx", None)
        ssm_idx = getattr(inner, "ssm_idx", None)
        if fa_idx is not None and 0 <= fa_idx < n_layers:
            fa_mask = create_attention_mask(h, layer_caches[fa_idx])
        if ssm_idx is not None and 0 <= ssm_idx < n_layers:
            ssm_mask = create_ssm_mask(h, layer_caches[ssm_idx])
    else:
        fa_mask = create_attention_mask(h, layer_caches[0] if n_layers > 0 else None)

    tap_set = set(int(i) for i in target_layer_ids)
    captured: dict[int, mx.array] = {}

    for idx, (layer, layer_cache) in enumerate(zip(layers, layer_caches)):
        is_linear = bool(getattr(layer, "is_linear", False))
        mask = ssm_mask if (is_hybrid and is_linear) else fa_mask
        h = layer(h, mask=mask, cache=layer_cache)
        if idx in tap_set:
            captured[idx] = h

    taps: mx.array | None = None
    if target_layer_ids:
        missing_taps = [i for i in target_layer_ids if i not in captured]
        if missing_taps:
            raise ValueError(
                f"Target model has {n_layers} layers; missing tap layer(s): {missing_taps}"
            )
        taps = mx.concatenate([captured[i] for i in target_layer_ids], axis=-1)

    if skip_lm_head:
        return None, taps

    h_norm = inner.norm(h[:, -1:, :] if lm_head_last_only else h)
    logits = target_lm_head(target_model, h_norm)
    return logits, taps


# ---------------------------------------------------------------------------
# Exact Hybrid KV + GatedDeltaNet SSM/Conv Cache Rewind Manager
# ---------------------------------------------------------------------------


@dataclass
class RewindTelemetry:
    rewind_ms: float
    method: str
    kv_trimmed: int
    ssm_rewound: int
    discard_tokens: int


def _is_kv_cache(c: Any) -> bool:
    return isinstance(c, (KVCache, QuantizedKVCache, ConcatenateKVCache)) or (
        hasattr(c, "trim")
        and hasattr(c, "offset")
        and callable(getattr(c, "is_trimmable", None))
        and c.is_trimmable()
    )


def _trim_kv_cache_exact(c: Any, n_discard: int) -> None:
    if n_discard <= 0:
        return
    if isinstance(c, ConcatenateKVCache):
        c.trim(n_discard)
        if c.keys is not None:
            c.keys = c.keys[..., : c.offset, :]
            c.values = c.values[..., : c.offset, :]
    else:
        c.trim(n_discard)


def _is_standard_gated_delta_net(linear_attn: Any) -> bool:
    required = (
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_b",
        "in_proj_a",
        "conv1d",
        "conv_kernel_size",
        "conv_dim",
        "num_k_heads",
        "num_v_heads",
        "head_k_dim",
        "head_v_dim",
        "key_dim",
        "A_log",
        "dt_bias",
        "norm",
        "out_proj",
    )
    if not all(hasattr(linear_attn, attr) for attr in required):
        return False
    cls_name = type(linear_attn).__name__
    return cls_name in ("GatedDeltaNet", "_SyntheticGatedDeltaNet")


def _extract_step_state_hook(
    layer: Any,
    cache: Any,
    accepted_keep: int,
) -> bool:
    """Attempt Tier-1 O(1) step-state rewind via external hook (`deltanet_metal` or rollback cache)."""
    if hasattr(cache, "rewind_to_step") and callable(cache.rewind_to_step):
        cache.rewind_to_step(accepted_keep)
        return True
    if hasattr(cache, "rollback") and callable(cache.rollback) and getattr(cache, "_armed", False):
        cache.rollback(accepted_keep - 1)
        return True

    linear_attn = getattr(layer, "linear_attn", None)
    if linear_attn is None:
        return False

    if hasattr(linear_attn, "rewind_cache_to_step") and callable(linear_attn.rewind_cache_to_step):
        linear_attn.rewind_cache_to_step(cache, accepted_keep)
        return True

    step_states = None
    for attr in ("_last_step_states", "last_step_states", "step_states"):
        val = getattr(linear_attn, attr, None)
        if val is not None:
            step_states = val
            break
    if step_states is None:
        return False

    idx = accepted_keep - 1
    if isinstance(step_states, (list, tuple)):
        if idx < 0 or idx >= len(step_states):
            return False
        ssm_k = step_states[idx]
    else:
        if step_states.ndim >= 5 and int(step_states.shape[1]) >= accepted_keep:
            ssm_k = step_states[:, idx]
        elif step_states.ndim >= 5 and int(step_states.shape[0]) >= accepted_keep:
            ssm_k = step_states[idx]
        else:
            return False

    conv_k = None
    for attr in ("_last_conv_states", "last_conv_states", "conv_states"):
        val = getattr(linear_attn, attr, None)
        if val is not None:
            if isinstance(val, (list, tuple)) and idx < len(val):
                conv_k = val[idx]
            elif hasattr(val, "ndim") and val.ndim >= 4 and int(val.shape[1]) >= accepted_keep:
                conv_k = val[:, idx]
            break

    if conv_k is None:
        conv_input = None
        for attr in ("_last_conv_input", "last_conv_input", "conv_input"):
            val = getattr(linear_attn, attr, None)
            if val is not None:
                conv_input = val
                break
        if conv_input is not None:
            n_keep = int(getattr(linear_attn, "conv_kernel_size", 4)) - 1
            if n_keep > 0 and int(conv_input.shape[1]) >= accepted_keep + n_keep:
                conv_k = mx.contiguous(conv_input[:, accepted_keep : accepted_keep + n_keep, :])

    if conv_k is None:
        return False

    cache[0] = conv_k
    cache[1] = ssm_k
    return True


class HybridCacheManager:
    """Bit-exact KV + `GatedDeltaNet` SSM/Conv cache snapshot & rewind manager."""

    def __init__(self, strategy: str = "auto", deltanet_rewind_buffer: Any | None = None):
        if strategy not in ("auto", "step_state", "ssm_replay", "snapshot_recommit"):
            raise ValueError(f"Unsupported rewind strategy: {strategy!r}")
        self.strategy = strategy
        self._deltanet_rewind_buffer = deltanet_rewind_buffer
        self._kv_offsets: dict[int, int] = {}
        self._ssm_snapshots: dict[int, tuple[mx.array | None, mx.array | None]] = {}
        self._replay_captures: dict[int, dict[str, mx.array]] = {}

    def _clear_step_state(self) -> None:
        self._kv_offsets.clear()
        self._ssm_snapshots.clear()
        self._replay_captures.clear()

    @contextmanager
    def capture_verify_step(
        self,
        target_model: Any,
        caches: list[Any],
    ) -> Iterator[None]:
        """Wrap a single verify forward pass with pre-verify snapshots & optional capture."""
        self._clear_step_state()
        layers = get_target_layers(target_model)

        eval_snaps: list[mx.array] = []
        for idx, (layer, c) in enumerate(zip(layers, caches)):
            if c is None:
                continue
            if _is_kv_cache(c):
                self._kv_offsets[idx] = int(c.offset)
            elif isinstance(c, ArraysCache) or hasattr(c, "cache"):
                c0 = c[0]
                c1 = c[1]
                self._ssm_snapshots[idx] = (c0, c1)
                if c0 is not None:
                    eval_snaps.append(c0)
                if c1 is not None:
                    eval_snaps.append(c1)
                if hasattr(c, "arm_rollback") and callable(c.arm_rollback):
                    c.arm_rollback()
                linear_attn = getattr(layer, "linear_attn", None)
                if linear_attn is not None and hasattr(linear_attn, "arm_step_state_capture"):
                    linear_attn.arm_step_state_capture(True)

        if eval_snaps:
            mx.eval(*eval_snaps)

        if self._deltanet_rewind_buffer is not None:
            self._deltanet_rewind_buffer.clear()
        patched_linear: list[tuple[Any, Any]] = []
        use_ssm_capture = (self.strategy in ("auto", "ssm_replay")) and (self._deltanet_rewind_buffer is None)
        if use_ssm_capture:
            import mlx_lm.models.qwen3_5 as q35_mod
            from mlx_lm.models.gated_delta import normalize_qk

            for idx, (layer, c) in enumerate(zip(layers, caches)):
                if idx not in self._ssm_snapshots:
                    continue
                linear_attn = getattr(layer, "linear_attn", None)
                if linear_attn is None or not _is_standard_gated_delta_net(linear_attn):
                    continue
                if hasattr(linear_attn, "arm_step_state_capture") or getattr(c, "_armed", False):
                    continue

                orig_cls = type(linear_attn)
                captures = self._replay_captures

                def _make_capture_call(layer_index: int):
                    def _captured_call(
                        self_la: Any,
                        inputs: mx.array,
                        mask: mx.array | None = None,
                        cache: Any = None,
                    ) -> mx.array:
                        B, S, _ = inputs.shape
                        if getattr(self_la, "sharding_group", None) is not None:
                            from mlx.nn.layers.distributed import sum_gradients
                            inputs = sum_gradients(self_la.sharding_group)(inputs)

                        qkv = self_la.in_proj_qkv(inputs)
                        z = self_la.in_proj_z(inputs).reshape(
                            B, S, self_la.num_v_heads, self_la.head_v_dim
                        )
                        b = self_la.in_proj_b(inputs)
                        a = self_la.in_proj_a(inputs)

                        if cache is not None and cache[0] is not None:
                            conv_state = cache[0]
                        else:
                            conv_state = mx.zeros(
                                (B, self_la.conv_kernel_size - 1, self_la.conv_dim),
                                dtype=inputs.dtype,
                            )

                        if mask is not None:
                            qkv = mx.where(mask[..., None], qkv, 0)
                        conv_input = mx.concatenate([conv_state, qkv], axis=1)
                        if cache is not None:
                            n_keep = self_la.conv_kernel_size - 1
                            if getattr(cache, "lengths", None) is not None:
                                ends = mx.clip(cache.lengths, 0, S)
                                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
                            else:
                                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])

                        conv_out = nn.silu(self_la.conv1d(conv_input))
                        q, k, v = [
                            t.reshape(B, S, h, d)
                            for t, h, d in zip(
                                mx.split(
                                    conv_out,
                                    [self_la.key_dim, 2 * self_la.key_dim],
                                    -1,
                                ),
                                [self_la.num_k_heads, self_la.num_k_heads, self_la.num_v_heads],
                                [self_la.head_k_dim, self_la.head_k_dim, self_la.head_v_dim],
                            )
                        ]
                        state = cache[1] if cache is not None else None
                        q, k = normalize_qk(q, k, inv_scale=self_la.head_k_dim ** -0.5, eps=1e-6)

                        captures[layer_index] = {
                            "conv_input": conv_input,
                            "q": q,
                            "k": k,
                            "v": v,
                            "a": a,
                            "b": b,
                        }

                        out, state = q35_mod.gated_delta_update(
                            q,
                            k,
                            v,
                            a,
                            b,
                            self_la.A_log,
                            self_la.dt_bias,
                            state,
                            mask,
                            use_kernel=not self_la.training,
                        )
                        if cache is not None:
                            cache[1] = state
                            if hasattr(cache, "advance"):
                                cache.advance(S)

                        out = self_la.norm(out, z)
                        out = self_la.out_proj(out.reshape(B, S, -1))
                        if getattr(self_la, "sharding_group", None) is not None:
                            out = mx.distributed.all_sum(out, group=self_la.sharding_group)
                        return out

                    return _captured_call

                sub_cls = type(
                    f"{orig_cls.__name__}ReplayCapture",
                    (orig_cls,),
                    {"__call__": _make_capture_call(idx)},
                )
                linear_attn.__class__ = sub_cls
                patched_linear.append((linear_attn, orig_cls))

        try:
            yield
        finally:
            for linear_attn, orig_cls in patched_linear:
                linear_attn.__class__ = orig_cls

    def commit_and_rewind(
        self,
        target_model: Any,
        caches: list[Any],
        verify_ids: mx.array,
        *,
        block_len: int,
        accepted_keep: int,
    ) -> RewindTelemetry:
        """Rewind KV + SSM/Conv caches from `start + block_len` back to `start + accepted_keep`."""
        t0 = time.perf_counter()
        if accepted_keep < 1 or accepted_keep > block_len:
            raise ValueError(
                f"accepted_keep must be in [1, {block_len}], got {accepted_keep}"
            )
        discard = block_len - accepted_keep
        if discard == 0:
            self._clear_step_state()
            return RewindTelemetry(
                rewind_ms=0.0,
                method="zero_discard",
                kv_trimmed=0,
                ssm_rewound=0,
                discard_tokens=0,
            )

        layers = get_target_layers(target_model)
        ssm_indices = sorted(self._ssm_snapshots.keys())

        if not ssm_indices:
            for idx in self._kv_offsets:
                _trim_kv_cache_exact(caches[idx], discard)
            self._clear_step_state()
            return RewindTelemetry(
                rewind_ms=(time.perf_counter() - t0) * 1000.0,
                method="kv_trim_only",
                kv_trimmed=len(self._kv_offsets),
                ssm_rewound=0,
                discard_tokens=discard,
            )

        # Tier 1a: Direct deltanet_metal DeltaNetRewindBuffer (~0.5ms fused SSM rollback, 0 projections)
        if (
            self.strategy in ("auto", "step_state")
            and self._deltanet_rewind_buffer is not None
            and int(getattr(self._deltanet_rewind_buffer, "last_num_tokens", 0)) > 0
        ):
            from .deltanet_metal import rewind_deltanet_cache
            rewind_deltanet_cache(
                caches,
                self._deltanet_rewind_buffer,
                accepted_keep,
                trim_kv_cache=True,
            )
            self._clear_step_state()
            return RewindTelemetry(
                rewind_ms=(time.perf_counter() - t0) * 1000.0,
                method="deltanet_metal_rewind",
                kv_trimmed=len(self._kv_offsets),
                ssm_rewound=len(ssm_indices),
                discard_tokens=discard,
            )

        # Tier 1: External step-state hook (e.g. deltanet_metal or rollback cache)
        if self.strategy in ("auto", "step_state"):
            all_step_ok = True
            rewound_step_arrays: list[mx.array] = []
            for idx in ssm_indices:
                ok = _extract_step_state_hook(layers[idx], caches[idx], accepted_keep)
                if not ok:
                    all_step_ok = False
                    break
                if caches[idx][0] is not None:
                    rewound_step_arrays.append(caches[idx][0])
                if caches[idx][1] is not None:
                    rewound_step_arrays.append(caches[idx][1])
            if all_step_ok:
                for idx in self._kv_offsets:
                    _trim_kv_cache_exact(caches[idx], discard)
                if rewound_step_arrays:
                    mx.eval(*rewound_step_arrays)
                self._clear_step_state()
                return RewindTelemetry(
                    rewind_ms=(time.perf_counter() - t0) * 1000.0,
                    method="step_state",
                    kv_trimmed=len(self._kv_offsets),
                    ssm_rewound=len(ssm_indices),
                    discard_tokens=discard,
                )
            elif self.strategy == "step_state":
                raise RuntimeError(
                    "rewind_strategy='step_state' requested, but target layers/caches did not "
                    "expose step_state capture hooks."
                )

        # Tier 2: Built-in fast SSM-only replay (zero MoE, zero Attention, zero projections)
        if self.strategy in ("auto", "ssm_replay") and all(
            idx in self._replay_captures for idx in ssm_indices
        ):
            import mlx_lm.models.qwen3_5 as q35_mod

            for idx in self._kv_offsets:
                _trim_kv_cache_exact(caches[idx], discard)

            to_eval: list[mx.array] = []
            k = accepted_keep
            for idx in ssm_indices:
                cap = self._replay_captures[idx]
                linear_attn = layers[idx].linear_attn
                _, snap_ssm = self._ssm_snapshots[idx]

                n_keep = int(linear_attn.conv_kernel_size) - 1
                conv_k = mx.contiguous(cap["conv_input"][:, k : k + n_keep, :])
                _, state_k = q35_mod.gated_delta_update(
                    cap["q"][:, :k],
                    cap["k"][:, :k],
                    cap["v"][:, :k],
                    cap["a"][:, :k],
                    cap["b"][:, :k],
                    linear_attn.A_log,
                    linear_attn.dt_bias,
                    snap_ssm,
                    None,
                    use_kernel=not linear_attn.training,
                )
                caches[idx][0] = conv_k
                caches[idx][1] = state_k
                to_eval.extend([conv_k, state_k])

            if to_eval:
                mx.eval(*to_eval)
            self._clear_step_state()
            return RewindTelemetry(
                rewind_ms=(time.perf_counter() - t0) * 1000.0,
                method="ssm_replay",
                kv_trimmed=len(self._kv_offsets),
                ssm_rewound=len(ssm_indices),
                discard_tokens=discard,
            )

        # Tier 3: Universal snapshot restore + k-token target recommit (bit-exact fallback)
        for idx, prev_off in self._kv_offsets.items():
            cur_off = int(caches[idx].offset)
            if cur_off > prev_off:
                _trim_kv_cache_exact(caches[idx], cur_off - prev_off)
        for idx, (snap_c0, snap_c1) in self._ssm_snapshots.items():
            caches[idx][0] = snap_c0
            caches[idx][1] = snap_c1

        target_forward_with_taps(
            target_model,
            verify_ids[:, :accepted_keep],
            caches,
            target_layer_ids=(),
            skip_lm_head=True,
        )
        eval_items: list[mx.array] = []
        for idx in ssm_indices:
            if caches[idx][0] is not None:
                eval_items.append(caches[idx][0])
            if caches[idx][1] is not None:
                eval_items.append(caches[idx][1])
        if eval_items:
            mx.eval(*eval_items)

        self._clear_step_state()
        return RewindTelemetry(
            rewind_ms=(time.perf_counter() - t0) * 1000.0,
            method="snapshot_recommit",
            kv_trimmed=len(self._kv_offsets),
            ssm_rewound=len(ssm_indices),
            discard_tokens=discard,
        )


# ---------------------------------------------------------------------------
# Speculative Decoding Engine & Honest Single-Stream Metrics
# ---------------------------------------------------------------------------


@dataclass
class SpecDecodeConfig:
    """Runtime configuration for `SpecDecodeEngine.generate` / `stream_generate`."""

    mode: str = "dflash_L16"
    max_tokens: int = 256
    moespec_budget: int | None = None
    moespec_backend: str = "auto"
    moespec_ranking: str = "prob_sum"
    moespec_policy: str = "substitution"
    moespec_min_tokens: int = 8
    chain_mode: str = "noise_refill"
    refine_first_block: bool = False
    rewind_strategy: str = "auto"
    eos_token_ids: tuple[int, ...] = ()
    stop_on_eos: bool = True
    draft_max_context: int | None = None
    draft_sink_size: int = 64

    def __post_init__(self) -> None:
        if self.mode not in SUPPORTED_MODES:
            raise ValueError(
                f"Unsupported mode {self.mode!r}; expected one of {SUPPORTED_MODES}"
            )
        if self.max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {self.max_tokens}")
        if self.moespec_budget is not None and int(self.moespec_budget) <= 0:
            raise ValueError(f"moespec_budget must be positive or None, got {self.moespec_budget}")


@dataclass
class SpecStreamChunk:
    """Streaming chunk emitted after prefill or each verify step."""

    step: int
    token_ids: list[int]
    text_delta: str
    is_prefill: bool
    accepted_draft_tokens: int
    proposed_draft_tokens: int
    elapsed_sec: float


@dataclass
class SpecDecodeMetrics:
    """Honest single-stream user-visible `tok/s` & speculative step telemetry."""

    mode: str
    moespec_budget: int | None
    prompt_tokens: int
    generated_visible_tokens: int
    prefill_ms: float
    ttft_ms: float
    total_decode_wall_sec: float
    total_wall_sec: float
    visible_tps: float
    e2e_tps: float
    verify_steps: int
    avg_tpf: float
    draft_ms_avg: float
    verify_ms_avg: float
    rewind_ms_avg: float
    accept_rate: float
    max_streak: int
    rewind_methods: dict[str, int] = field(default_factory=dict)
    fast_verify_telemetry: dict[str, Any] = field(default_factory=dict)
    moespec_telemetry: dict[str, Any] = field(default_factory=dict)
    greedy_parity_vs_ar: bool | None = None
    parity_first_mismatch_idx: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SpecDecodeResult:
    """Complete result returned by `SpecDecodeEngine.generate`."""

    token_ids: list[int]
    text: str
    metrics: SpecDecodeMetrics


def compare_greedy_parity(
    candidate_ids: list[int],
    ar_reference_ids: list[int],
) -> tuple[bool, int | None]:
    """Compare generated token IDs against AR baseline for exact token-for-token parity."""
    n = min(len(candidate_ids), len(ar_reference_ids))
    for i in range(n):
        if int(candidate_ids[i]) != int(ar_reference_ids[i]):
            return False, i
    if len(candidate_ids) != len(ar_reference_ids):
        return False, n
    return True, None


def _resolve_block_plan(mode: str) -> tuple[int, bool]:
    """Return `(block_size, is_chained)` for a given speculative mode."""
    if mode == "ar_baseline":
        return 1, False
    if mode == "dflash_L16":
        return 16, False
    if mode == "dflash_L16_chained32":
        return 32, True
    if mode == "dflash_L24_tsd":
        return 24, False
    if mode == "dflash_L32_tsd":
        return 32, False
    raise ValueError(f"Unsupported mode: {mode!r}")


class SpecDecodeEngine:
    """Full streaming speculative decoding engine for Qwen3.6-35B-A3B + DFlash."""

    def __init__(
        self,
        target_model: Any,
        drafter: Qwen36DFlashDrafter | None = None,
        tokenizer: Any | None = None,
        *,
        fast_verify_patcher: Callable[..., Any] | None = None,
    ):
        self.target_model = target_model
        self.drafter = drafter
        self.tokenizer = tokenizer
        self.fast_verify_patcher = fast_verify_patcher
        self.last_metrics: SpecDecodeMetrics | None = None
        self.last_target_cache: list[Any] | None = None
        self._active_rewind_buffer: Any | None = None

    def _encode_prompt(self, prompt: str | list[int]) -> list[int]:
        if isinstance(prompt, (list, tuple)):
            return [int(x) for x in prompt]
        if self.tokenizer is None:
            raise ValueError("Tokenizer is required when passing string prompt to SpecDecodeEngine")
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                ids = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                return [int(x) for x in ids]
            except TypeError:
                ids = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=True,
                    add_generation_prompt=True,
                )
                return [int(x) for x in ids]
        return [int(x) for x in self.tokenizer.encode(prompt)]

    def _decode_tokens(self, token_ids: list[int]) -> str:
        if self.tokenizer is None or not token_ids:
            return ""
        try:
            return str(self.tokenizer.decode(token_ids))
        except Exception:
            return ""

    def _resolve_eos_set(self, cfg: SpecDecodeConfig) -> set[int]:
        if not cfg.stop_on_eos:
            return set()
        eos: set[int] = set(int(x) for x in cfg.eos_token_ids)
        if not eos and self.tokenizer is not None:
            tok_eos = getattr(self.tokenizer, "eos_token_ids", None)
            if tok_eos is not None:
                if isinstance(tok_eos, int):
                    eos.add(int(tok_eos))
                else:
                    eos.update(int(x) for x in tok_eos)
            single = getattr(self.tokenizer, "eos_token_id", None)
            if single is not None:
                eos.add(int(single))
        return eos

    def _enter_patchers(
        self,
        stack: ExitStack,
        cfg: SpecDecodeConfig,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        fast_tel: dict[str, Any] = {}
        moespec_tel: dict[str, Any] = {}

        from .moespec_nax import ensure_mlx_lm_gather_qmm_compat
        ensure_mlx_lm_gather_qmm_compat()
        self._active_rewind_buffer = None
        fast_handled_moe = False
        if self.fast_verify_patcher is not None and cfg.mode != "ar_baseline":
            import inspect as _inspect
            _sig = _inspect.signature(self.fast_verify_patcher)
            if "rewind_buffer" in _sig.parameters:
                from .deltanet_metal import DeltaNetRewindBuffer, FastVerifyConfig
                _rbuf = DeltaNetRewindBuffer()
                _fcfg = FastVerifyConfig(
                    budget=int(cfg.moespec_budget) if cfg.moespec_budget is not None else 256,
                    min_tokens=int(cfg.moespec_min_tokens),
                    ranking=cfg.moespec_ranking,
                    policy=cfg.moespec_policy,
                    moe_backend=(cfg.moespec_backend if cfg.moespec_budget is not None else "stock_mlx"),
                    record_deltanet_rewind=True,
                )
                res = stack.enter_context(
                    self.fast_verify_patcher(self.target_model, _fcfg, rewind_buffer=_rbuf)
                )
                self._active_rewind_buffer = _rbuf
                fast_handled_moe = True
            else:
                res = stack.enter_context(self.fast_verify_patcher(self.target_model))
            if isinstance(res, dict):
                fast_tel = res

        if (not fast_handled_moe) and cfg.moespec_budget is not None and cfg.mode != "ar_baseline":
            from .moespec_nax import MoESpecNAXConfig, patch_qwen_moe_moespec_nax

            moe_cfg = MoESpecNAXConfig(
                budget=int(cfg.moespec_budget),
                min_tokens=int(cfg.moespec_min_tokens),
                ranking=cfg.moespec_ranking,
                policy=cfg.moespec_policy,
                backend=cfg.moespec_backend,
            )
            moespec_tel = stack.enter_context(
                patch_qwen_moe_moespec_nax(self.target_model, moe_cfg)
            )

        return fast_tel, moespec_tel

    def stream_generate(
        self,
        prompt: str | list[int],
        cfg: SpecDecodeConfig | None = None,
    ) -> Iterator[SpecStreamChunk]:
        """Stream generated tokens in single-stream mode with exact wall-clock timing."""
        cfg = cfg or SpecDecodeConfig()
        prompt_ids = self._encode_prompt(prompt)
        if not prompt_ids:
            raise ValueError("Prompt must contain at least 1 token")

        if cfg.mode != "ar_baseline" and self.drafter is None:
            raise ValueError(f"Mode {cfg.mode!r} requires a Qwen36DFlashDrafter instance")

        eos_set = self._resolve_eos_set(cfg)
        block_size, is_chained = _resolve_block_plan(cfg.mode)
        target_layer_ids = (
            tuple(self.drafter.target_layer_ids)
            if (cfg.mode != "ar_baseline" and self.drafter is not None)
            else ()
        )

        embed_fn = lambda ids: target_embed_tokens(self.target_model, ids)
        lm_head_fn = lambda h: target_lm_head(self.target_model, h)

        with ExitStack() as stack:
            fast_tel, moespec_tel = self._enter_patchers(stack, cfg)

            t_start = time.perf_counter()
            target_cache = make_target_cache(self.target_model)
            prompt_arr = mx.array([prompt_ids], dtype=mx.int32)

            # 1. Prefill target model (captures taps at target_layer_ids in the same pass!)
            prefill_logits, pending_taps = target_forward_with_taps(
                self.target_model,
                prompt_arr,
                target_cache,
                target_layer_ids=target_layer_ids,
                lm_head_last_only=True,
            )
            first_tok_arr = mx.argmax(prefill_logits[:, -1, :], axis=-1).astype(mx.int32)
            if pending_taps is not None:
                mx.eval(first_tok_arr, pending_taps)
            else:
                mx.eval(first_tok_arr)
            t_after_prefill = time.perf_counter()

            first_token = int(first_tok_arr[0].item())
            prefill_ms = (t_after_prefill - t_start) * 1000.0
            ttft_ms = prefill_ms

            generated_ids: list[int] = [first_token]
            yield SpecStreamChunk(
                step=0,
                token_ids=[first_token],
                text_delta=self._decode_tokens([first_token]),
                is_prefill=True,
                accepted_draft_tokens=0,
                proposed_draft_tokens=0,
                elapsed_sec=t_after_prefill - t_start,
            )

            decode_start = time.perf_counter()
            verify_steps = 0
            draft_ms_total = 0.0
            verify_ms_total = 0.0
            rewind_ms_total = 0.0
            total_matched_drafts = 0
            total_proposed_drafts = 0
            total_committed_in_decode = 0
            max_streak = 1
            rewind_methods: dict[str, int] = {}

            stopped_early = first_token in eos_set or len(generated_ids) >= cfg.max_tokens

            if not stopped_early and cfg.mode == "ar_baseline":
                cur_tok = first_token
                while len(generated_ids) < cfg.max_tokens:
                    t_v0 = time.perf_counter()
                    step_in = mx.array([[cur_tok]], dtype=mx.int32)
                    step_logits, _ = target_forward_with_taps(
                        self.target_model,
                        step_in,
                        target_cache,
                        target_layer_ids=(),
                        lm_head_last_only=True,
                    )
                    next_arr = mx.argmax(step_logits[:, -1, :], axis=-1).astype(mx.int32)
                    mx.eval(next_arr)
                    verify_ms_total += (time.perf_counter() - t_v0) * 1000.0

                    next_tok = int(next_arr[0].item())
                    verify_steps += 1
                    total_committed_in_decode += 1
                    generated_ids.append(next_tok)
                    cur_tok = next_tok

                    yield SpecStreamChunk(
                        step=verify_steps,
                        token_ids=[next_tok],
                        text_delta=self._decode_tokens([next_tok]),
                        is_prefill=False,
                        accepted_draft_tokens=0,
                        proposed_draft_tokens=0,
                        elapsed_sec=time.perf_counter() - t_start,
                    )
                    if next_tok in eos_set:
                        break

            elif not stopped_early:
                assert self.drafter is not None
                draft_cache = self.drafter.make_cache(
                    max_context=cfg.draft_max_context,
                    sink_size=cfg.draft_sink_size,
                )
                cache_mgr = HybridCacheManager(
                    strategy=cfg.rewind_strategy,
                    deltanet_rewind_buffer=self._active_rewind_buffer,
                )
                anchor_token = first_token

                while len(generated_ids) < cfg.max_tokens:
                    remaining = cfg.max_tokens - len(generated_ids)
                    cur_block_size = block_size
                    if cur_block_size <= 1:
                        t_v0 = time.perf_counter()
                        step_in = mx.array([[anchor_token]], dtype=mx.int32)
                        step_logits, _ = target_forward_with_taps(
                            self.target_model,
                            step_in,
                            target_cache,
                            target_layer_ids=(),
                            lm_head_last_only=True,
                        )
                        next_arr = mx.argmax(step_logits[:, -1, :], axis=-1).astype(mx.int32)
                        mx.eval(next_arr)
                        verify_ms_total += (time.perf_counter() - t_v0) * 1000.0
                        next_tok = int(next_arr[0].item())
                        verify_steps += 1
                        total_committed_in_decode += 1
                        generated_ids.append(next_tok)
                        yield SpecStreamChunk(
                            step=verify_steps,
                            token_ids=[next_tok],
                            text_delta=self._decode_tokens([next_tok]),
                            is_prefill=False,
                            accepted_draft_tokens=0,
                            proposed_draft_tokens=0,
                            elapsed_sec=time.perf_counter() - t_start,
                        )
                        break

                    # A. Draft candidate block `[anchor, d_1, ..., d_{L-1}]`
                    t_d0 = time.perf_counter()
                    if is_chained and cur_block_size > 16:
                        candidate_block, _, _ = self.drafter.draft_chained_32(
                            anchor_token,
                            embed_fn,
                            lm_head_fn,
                            target_taps=pending_taps,
                            cache=draft_cache,
                            step1_size=16,
                            total_size=cur_block_size,
                            chain_mode=cfg.chain_mode,
                            refine_first_block=cfg.refine_first_block,
                        )
                    else:
                        candidate_block, _, _ = self.drafter.draft_block(
                            anchor_token,
                            embed_fn,
                            lm_head_fn,
                            target_taps=pending_taps,
                            cache=draft_cache,
                            block_size=cur_block_size,
                        )
                    mx.eval(candidate_block)
                    draft_ms_total += (time.perf_counter() - t_d0) * 1000.0

                    # B. Verify block on target model (single pass captures next taps!)
                    t_v0 = time.perf_counter()
                    with cache_mgr.capture_verify_step(self.target_model, target_cache):
                        verify_logits, verify_taps = target_forward_with_taps(
                            self.target_model,
                            candidate_block,
                            target_cache,
                            target_layer_ids=target_layer_ids,
                            lm_head_last_only=False,
                        )
                    posterior = mx.argmax(verify_logits[0], axis=-1).astype(mx.int32)
                    if verify_taps is not None:
                        mx.eval(posterior, verify_taps)
                    else:
                        mx.eval(posterior)
                    verify_ms_total += (time.perf_counter() - t_v0) * 1000.0

                    # C. Exact greedy prefix acceptance
                    cand_list = [int(x) for x in candidate_block[0].tolist()]
                    post_list = [int(x) for x in posterior.tolist()]
                    n_proposed = cur_block_size - 1
                    max_match = min(n_proposed, max(0, remaining - 1))
                    n_match = 0
                    while n_match < max_match and post_list[n_match] == cand_list[n_match + 1]:
                        n_match += 1

                    accepted_keep = n_match + 1
                    bonus_token = post_list[n_match]
                    new_tokens = cand_list[1:accepted_keep] + [bonus_token]

                    # D. Exact KV + GatedDeltaNet SSM/Conv cache rewind
                    rew = cache_mgr.commit_and_rewind(
                        self.target_model,
                        target_cache,
                        candidate_block,
                        block_len=cur_block_size,
                        accepted_keep=accepted_keep,
                    )
                    rewind_ms_total += rew.rewind_ms
                    rewind_methods[rew.method] = rewind_methods.get(rew.method, 0) + 1

                    pending_taps = (
                        verify_taps[:, :accepted_keep, :] if verify_taps is not None else None
                    )
                    anchor_token = bonus_token

                    emitted: list[int] = []
                    hit_eos = False
                    for tok in new_tokens:
                        if len(generated_ids) >= cfg.max_tokens:
                            break
                        generated_ids.append(tok)
                        emitted.append(tok)
                        if tok in eos_set:
                            hit_eos = True
                            break

                    verify_steps += 1
                    total_proposed_drafts += n_proposed
                    total_matched_drafts += n_match
                    total_committed_in_decode += len(emitted)
                    if len(emitted) > max_streak:
                        max_streak = len(emitted)

                    yield SpecStreamChunk(
                        step=verify_steps,
                        token_ids=emitted,
                        text_delta=self._decode_tokens(emitted),
                        is_prefill=False,
                        accepted_draft_tokens=n_match,
                        proposed_draft_tokens=n_proposed,
                        elapsed_sec=time.perf_counter() - t_start,
                    )

                    if hit_eos or len(generated_ids) >= cfg.max_tokens:
                        break

            t_end = time.perf_counter()
            total_decode_wall_sec = max(t_end - decode_start, 1e-9)
            total_wall_sec = max(t_end - t_start, 1e-9)
            n_visible = len(generated_ids)

            denom_decode = total_decode_wall_sec if verify_steps > 0 else total_wall_sec
            visible_tps = float(n_visible) / denom_decode
            e2e_tps = float(n_visible) / total_wall_sec

            self.last_target_cache = target_cache
            self.last_metrics = SpecDecodeMetrics(
                mode=cfg.mode,
                moespec_budget=cfg.moespec_budget,
                prompt_tokens=len(prompt_ids),
                generated_visible_tokens=n_visible,
                prefill_ms=prefill_ms,
                ttft_ms=ttft_ms,
                total_decode_wall_sec=denom_decode,
                total_wall_sec=total_wall_sec,
                visible_tps=visible_tps,
                e2e_tps=e2e_tps,
                verify_steps=verify_steps,
                avg_tpf=(
                    float(total_committed_in_decode) / float(verify_steps)
                    if verify_steps > 0
                    else 1.0
                ),
                draft_ms_avg=(
                    draft_ms_total / float(verify_steps) if verify_steps > 0 else 0.0
                ),
                verify_ms_avg=(
                    verify_ms_total / float(verify_steps) if verify_steps > 0 else 0.0
                ),
                rewind_ms_avg=(
                    rewind_ms_total / float(verify_steps) if verify_steps > 0 else 0.0
                ),
                accept_rate=(
                    float(total_matched_drafts) / float(total_proposed_drafts)
                    if total_proposed_drafts > 0
                    else 0.0
                ),
                max_streak=max_streak,
                rewind_methods=rewind_methods,
                fast_verify_telemetry=dict(fast_tel),
                moespec_telemetry=dict(moespec_tel),
            )

    def generate(
        self,
        prompt: str | list[int],
        cfg: SpecDecodeConfig | None = None,
        *,
        ar_reference_ids: list[int] | None = None,
    ) -> SpecDecodeResult:
        """Run full single-stream speculative generation and return tokens, text, and metrics."""
        token_ids: list[int] = []
        for chunk in self.stream_generate(prompt, cfg):
            token_ids.extend(chunk.token_ids)

        assert self.last_metrics is not None
        metrics = self.last_metrics
        if ar_reference_ids is not None:
            parity_ok, mismatch_idx = compare_greedy_parity(token_ids, ar_reference_ids)
            metrics.greedy_parity_vs_ar = parity_ok
            metrics.parity_first_mismatch_idx = mismatch_idx

        text = self._decode_tokens(token_ids)
        return SpecDecodeResult(token_ids=token_ids, text=text, metrics=metrics)


# ---------------------------------------------------------------------------
# Synthetic Hybrid (FullAttn KVCache + GatedDeltaNet ArraysCache) Test Model
# ---------------------------------------------------------------------------


class _SyntheticHybridLayer(nn.Module):
    """Lightweight hybrid layer using real `mlx_lm` `GatedDeltaNet` or `Qwen3NextAttention`."""

    def __init__(self, args: Any, layer_idx: int):
        super().__init__()
        from mlx_lm.models.qwen3_5 import GatedDeltaNet
        from mlx_lm.models.qwen3_next import Qwen3NextAttention, Qwen3NextMLP

        self.is_linear = (layer_idx + 1) % args.full_attention_interval != 0
        if self.is_linear:
            self.linear_attn = GatedDeltaNet(args)
        else:
            self.self_attn = Qwen3NextAttention(args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.mlp = Qwen3NextMLP(args.hidden_size, args.intermediate_size)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any = None,
    ) -> mx.array:
        if self.is_linear:
            r = self.linear_attn(self.input_layernorm(x), mask, cache)
        else:
            r = self.self_attn(self.input_layernorm(x), mask, cache)
        h = x + r
        return h + self.mlp(self.post_attention_layernorm(h))


class _SyntheticHybridBackbone(nn.Module):
    def __init__(self, args: Any):
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [_SyntheticHybridLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.ssm_idx = 0
        self.fa_idx = args.full_attention_interval - 1

    def __call__(self, inputs: mx.array, cache: list[Any] | None = None) -> mx.array:
        h = self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * len(self.layers)
        fa_mask = create_attention_mask(h, cache[self.fa_idx])
        ssm_mask = create_ssm_mask(h, cache[self.ssm_idx])
        for layer, c in zip(self.layers, cache):
            h = layer(h, mask=(ssm_mask if layer.is_linear else fa_mask), cache=c)
        return self.norm(h)


class SyntheticHybridTargetModel(nn.Module):
    """Tiny real-GatedDeltaNet + real-Qwen3NextAttention hybrid model for CPU validation."""

    def __init__(
        self,
        *,
        vocab_size: int = 256,
        hidden_size: int = 64,
        intermediate_size: int = 128,
        num_hidden_layers: int = 8,
        full_attention_interval: int = 4,
    ):
        super().__init__()
        from mlx_lm.models.qwen3_5 import TextModelArgs

        self.args = TextModelArgs(
            model_type="qwen3_5_moe_text",
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=vocab_size,
            rms_norm_eps=1e-6,
            full_attention_interval=full_attention_interval,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
            tie_word_embeddings=False,
        )
        self.model = _SyntheticHybridBackbone(self.args)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def make_cache(self) -> list[Any]:
        return [
            ArraysCache(size=2) if layer.is_linear else KVCache()
            for layer in self.model.layers
        ]

    def __call__(self, inputs: mx.array, cache: list[Any] | None = None) -> mx.array:
        return self.lm_head(self.model(inputs, cache=cache))
