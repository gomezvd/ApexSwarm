"""PHOTON-JEV: Ultra-Compact Hierarchical MLX Encoder Router & Death-Spiral Detector.

Implements the bottom-up Hierarchical Encoder from PHOTON (Ichikawa et al., ACL 2026, §2.1.1):
    X^(l) = E^(l)(X^(l-1)) := F^(l) ∘ C^(l)(X^(l-1)),   for l = 1..L

where:
  - C^(l) (Context Chunker) groups C_l contiguous level-(l-1) states by concatenation +
    linear projection + RMSNorm, reducing sequence length by C_l per level.
  - F^(l) (Context Encoder) contextualizes the compressed chunk stream with a causal
    Transformer using RMSNorm, RoPE, SwiGLU, and Metal FlashAttention (block-local at lower
    levels for O(T) scaling, full global attention at the top level L over T / prod(C) units).

Multi-task classification heads pool the top-level compressed latent stream X^(L) (T / 16 units
for L=2, C=[4, 4]) using task-specific masked attention pooling combined with last-valid-state
and masked mean pooling:
  1. Route / Tier head  : fast_direct | hybrid_cascade | strong_direct | specialist_rescue
  2. Intent head        : general | code_hard | web_app | svg | research | swarm_orch
  3. Death-Spiral head  : calibrated binary risk score in [0, 1] detecting web_thrash,
                          repeated swarm_status/bash polling loops, and stuck tool-call spirals.

Runs standalone in pure MLX (< 5 ms, < 150 MB RAM) with ZERO external HTTP/server calls.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

try:
    from tokenizers import Tokenizer as _HFTokenizer
    from tokenizers import decoders as _hf_decoders
    from tokenizers import models as _hf_models
    from tokenizers import pre_tokenizers as _hf_pre_tokenizers
    from tokenizers import trainers as _hf_trainers
except Exception:  # pragma: no cover - optional runtime speedup; pure-Python fallback exists
    _HFTokenizer = None  # type: ignore[assignment]
    _hf_decoders = None  # type: ignore[assignment]
    _hf_models = None  # type: ignore[assignment]
    _hf_pre_tokenizers = None  # type: ignore[assignment]
    _hf_trainers = None  # type: ignore[assignment]


ROUTE_LABELS: tuple[str, ...] = (
    "fast_direct",
    "hybrid_cascade",
    "strong_direct",
    "specialist_rescue",
)

INTENT_LABELS: tuple[str, ...] = (
    "general",
    "code_hard",
    "web_app",
    "svg",
    "research",
    "swarm_orch",
)

APEXFORGE_LABELS: tuple[str, ...] = (
    "STANDARD",
    "ARCHITECTURE_DESIGN",
    "STRATEGY_ECONOMIC",
)

APEXFORGE_TO_CREATION_MODE: dict[str, str] = {
    "STANDARD": "none",
    "ARCHITECTURE_DESIGN": "architecture_design",
    "STRATEGY_ECONOMIC": "strategy_economic",
}

VALID_BLOCK_TYPES: tuple[str, ...] = (
    "attention",
    "o1_gated_conv",
)

SPECIAL_TOKENS: tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "[META]",
    "[SYS]",
    "[USR]",
    "[AST]",
    "[CALL]",
    "[TOOL]",
    "[ERR]",
    "[OK]",
    "[TRUNC]",
)

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3

_FALLBACK_TOK_RE = re.compile(
    r"\[(?:META|SYS|USR|AST|CALL|TOOL|ERR|OK|TRUNC)\]"
    r"|[A-Za-z_][A-Za-z0-9_]*"
    r"|[0-9]+(?:\.[0-9]+)?"
    r"|\n"
    r"|[^\sA-Za-z0-9_]"
)


def _swiglu_hidden_dim(d_model: int, mlp_ratio: float = 8.0 / 3.0) -> int:
    raw = int(round(d_model * mlp_ratio))
    return max(32, ((raw + 31) // 32) * 32)


def _extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text") or ""))
                elif item.get("type") in ("image_url", "input_image", "image"):
                    parts.append("<image>")
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _messages_have_images(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if isinstance(p, dict) and p.get("type") in ("image_url", "input_image", "image"):
                    return True
    return False


def format_messages_for_photon(
    messages: list[dict[str, Any]],
    body: dict[str, Any] | None = None,
    *,
    max_chars: int = 65536,
) -> str:
    """Serialize OpenAI-style chat messages + tool traces into a structured PHOTON input stream.

    Unlike bounded 2200-char prompt-only serializers, PHOTON-JEV natively ingests long multi-turn
    agent transcripts (up to 16K tokens) via hierarchical chunk compression. Only transcripts
    exceeding `max_chars` are head+tail trimmed while preserving both initial goal and recent turns.
    """
    body = body or {}
    msgs = list(messages or body.get("messages") or [])
    tools = list(body.get("tools") or [])
    tool_names: list[str] = []
    for t in tools[:16]:
        if isinstance(t, dict):
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            nm = str((fn or {}).get("name") or "").strip()
            if nm:
                tool_names.append(nm)

    has_imgs = _messages_have_images(msgs)
    total_chars = 0
    lines: list[str] = []

    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user").strip().lower()
        txt = _extract_text_content(m.get("content")).strip()
        total_chars += len(txt)

        if role in ("system", "developer"):
            lines.append(f"[SYS] {txt[:1200]}")
        elif role == "user":
            lines.append(f"[USR] {txt}")
        elif role == "assistant":
            if txt:
                lines.append(f"[AST] {txt}")
            tcs = m.get("tool_calls") or []
            if isinstance(tcs, list):
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    nm = str((fn or {}).get("name") or "tool").strip()
                    args = (fn or {}).get("arguments")
                    if not isinstance(args, str):
                        try:
                            args = json.dumps(args, ensure_ascii=False, sort_keys=True)
                        except Exception:
                            args = str(args or "")
                    args_str = args.strip()[:1200]
                    total_chars += len(args_str)
                    lines.append(f"[CALL] {nm}({args_str})")
        elif role == "tool":
            nm = str(m.get("name") or m.get("tool_name") or "tool").strip()
            lines.append(f"[TOOL] {nm}: {txt[:12000]}")
        else:
            lines.append(f"[USR] {txt}")

    header = (
        f"[META] turns={len(msgs)} has_tools={int(bool(tools))} "
        f"has_imgs={int(has_imgs)} chars={total_chars}"
    )
    if tool_names:
        header += " tools=" + ",".join(tool_names)[:160]

    joined = header + "\n" + "\n".join(lines)
    if len(joined) > max_chars:
        head_len = int(max_chars * 0.35)
        tail_len = max_chars - head_len - 32
        joined = joined[:head_len] + "\n[TRUNC]\n" + joined[-tail_len:]
    return joined


class PhotonJevTokenizer:
    """Fast standalone tokenizer: Rust ByteLevel BPE (`tokenizer.json`) with deterministic hash fallback."""

    def __init__(
        self,
        vocab_size: int = 4096,
        hf_tokenizer: Any | None = None,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self._hf = hf_tokenizer
        self._special_to_id = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        if self._hf is not None:
            self.vocab_size = int(self._hf.get_vocab_size())

    @property
    def backend(self) -> str:
        return "rust_bpe" if self._hf is not None else "hash_subword"

    @classmethod
    def from_file(cls, path: str | Path, *, fallback_vocab_size: int = 4096) -> "PhotonJevTokenizer":
        p = Path(path)
        if p.is_file() and _HFTokenizer is not None:
            tok = _HFTokenizer.from_file(str(p))
            return cls(vocab_size=tok.get_vocab_size(), hf_tokenizer=tok)
        return cls(vocab_size=fallback_vocab_size, hf_tokenizer=None)

    @classmethod
    def train_bpe(
        cls,
        texts: list[str],
        *,
        vocab_size: int = 4096,
        min_frequency: int = 2,
        save_path: str | Path | None = None,
    ) -> "PhotonJevTokenizer":
        if _HFTokenizer is None:
            return cls(vocab_size=vocab_size, hf_tokenizer=None)
        tok = _HFTokenizer(_hf_models.BPE(unk_token="<unk>"))
        tok.pre_tokenizer = _hf_pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = _hf_decoders.ByteLevel()
        trainer = _hf_trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=list(SPECIAL_TOKENS),
            initial_alphabet=_hf_pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train_from_iterator(texts, trainer=trainer)
        if save_path is not None:
            sp = Path(save_path)
            sp.parent.mkdir(parents=True, exist_ok=True)
            tok.save(str(sp))
        return cls(vocab_size=tok.get_vocab_size(), hf_tokenizer=tok)

    def save(self, path: str | Path) -> bool:
        if self._hf is None:
            return False
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._hf.save(str(p))
        return True

    def encode(self, text: str, *, max_length: int = 16384, add_bos_eos: bool = True) -> list[int]:
        if self._hf is not None:
            ids = self._hf.encode(text).ids
        else:
            ids = self._encode_fallback(text)

        if add_bos_eos:
            budget = max(1, max_length - 2)
            if len(ids) > budget:
                # Keep head (goal/meta) + tail (recent tool turns / death-spiral signal)
                head = budget // 3
                tail = budget - head
                ids = ids[:head] + ids[-tail:]
            return [BOS_ID] + ids + [EOS_ID]

        if len(ids) > max_length:
            head = max_length // 3
            tail = max_length - head
            ids = ids[:head] + ids[-tail:]
        return ids if ids else [BOS_ID, EOS_ID]

    def _encode_fallback(self, text: str) -> list[int]:
        base = len(SPECIAL_TOKENS)
        span = max(1, self.vocab_size - base)
        out: list[int] = []
        for piece in _FALLBACK_TOK_RE.findall(text):
            sid = self._special_to_id.get(piece)
            if sid is not None:
                out.append(sid)
            else:
                digest = hashlib.blake2b(piece.encode("utf-8", "ignore"), digest_size=4).digest()
                h = int.from_bytes(digest, "little")
                out.append(base + (h % span))
        return out


@dataclass
class PhotonJevConfig:
    vocab_size: int = 4096
    embed_dim: int = 192
    num_levels: int = 2
    chunk_sizes: tuple[int, ...] = (4, 4)
    level_dims: tuple[int, ...] = (192, 256)
    level_layers: tuple[int, ...] = (1, 3)
    level_heads: tuple[int, ...] = (3, 4)
    level_kv_heads: tuple[int, ...] = (3, 2)
    level_local_windows: tuple[int, ...] = (64, 0)
    mlp_ratio: float = 8.0 / 3.0
    rope_theta: float = 10000.0
    dropout: float = 0.0
    max_seq_len: int = 16384
    route_labels: tuple[str, ...] = ROUTE_LABELS
    intent_labels: tuple[str, ...] = INTENT_LABELS
    route_temp: float = 1.0
    intent_temp: float = 1.0
    spiral_temp: float = 1.0
    death_spiral_threshold: float = 0.5
    block_type: str = "attention"
    o1_kernel_size: int = 5
    o1_dilation: int = 4
    apexforge_enabled: bool = False
    apexforge_labels: tuple[str, ...] = APEXFORGE_LABELS
    apexforge_temp: float = 1.0
    apexforge_threshold: float = 0.80

    def __post_init__(self) -> None:
        self.chunk_sizes = tuple(int(c) for c in self.chunk_sizes)
        self.level_dims = tuple(int(d) for d in self.level_dims)
        self.level_layers = tuple(int(n) for n in self.level_layers)
        self.level_heads = tuple(int(h) for h in self.level_heads)
        self.level_kv_heads = tuple(int(h) for h in self.level_kv_heads)
        self.level_local_windows = tuple(int(w) for w in self.level_local_windows)
        self.route_labels = tuple(str(x) for x in self.route_labels)
        self.intent_labels = tuple(str(x) for x in self.intent_labels)
        self.block_type = str(self.block_type or "attention").strip().lower()
        if self.block_type not in VALID_BLOCK_TYPES:
            raise ValueError(f"block_type must be one of {VALID_BLOCK_TYPES}, got {self.block_type!r}")
        self.o1_kernel_size = int(self.o1_kernel_size)
        self.o1_dilation = int(self.o1_dilation)
        if self.o1_kernel_size < 1 or self.o1_dilation < 1:
            raise ValueError("o1_kernel_size and o1_dilation must be >= 1")
        self.apexforge_enabled = bool(self.apexforge_enabled)
        self.apexforge_labels = tuple(str(x) for x in self.apexforge_labels)
        self.apexforge_temp = float(self.apexforge_temp)
        self.apexforge_threshold = float(self.apexforge_threshold)
        L = int(self.num_levels)
        if L < 1:
            raise ValueError(f"num_levels must be >= 1, got {L}")
        for name, seq in (
            ("chunk_sizes", self.chunk_sizes),
            ("level_dims", self.level_dims),
            ("level_layers", self.level_layers),
            ("level_heads", self.level_heads),
            ("level_kv_heads", self.level_kv_heads),
            ("level_local_windows", self.level_local_windows),
        ):
            if len(seq) != L:
                raise ValueError(f"{name} length ({len(seq)}) must equal num_levels ({L})")
        for l in range(L):
            if self.chunk_sizes[l] < 1:
                raise ValueError(f"chunk_sizes[{l}] must be >= 1")
            if self.level_dims[l] % self.level_heads[l] != 0:
                raise ValueError(
                    f"level_dims[{l}]={self.level_dims[l]} not divisible by level_heads[{l}]={self.level_heads[l]}"
                )
            if self.level_heads[l] % self.level_kv_heads[l] != 0:
                raise ValueError(
                    f"level_heads[{l}]={self.level_heads[l]} not divisible by level_kv_heads[{l}]={self.level_kv_heads[l]}"
                )

    @property
    def total_compression(self) -> int:
        return math.prod(self.chunk_sizes)

    @property
    def top_dim(self) -> int:
        return self.level_dims[-1]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in (
            "chunk_sizes",
            "level_dims",
            "level_layers",
            "level_heads",
            "level_kv_heads",
            "level_local_windows",
            "route_labels",
            "intent_labels",
            "apexforge_labels",
        ):
            d[k] = list(d[k])
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PhotonJevConfig":
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else None

    def __call__(self, x: mx.array) -> mx.array:
        h = nn.silu(self.w_gate(x)) * self.w_up(x)
        if self.drop is not None:
            h = self.drop(h)
        return self.w_down(h)


class HierarchicalAttention(nn.Module):
    """Causal multi-head / GQA attention with RoPE and optional O(T) block-local window."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int | None = None,
        *,
        rope_theta: float = 10000.0,
        local_window: int = 0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads or num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.local_window = int(local_window)

        self.q_proj = nn.Linear(self.d_model, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.d_model, bias=False)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=rope_theta)

    def _sdpa(self, x: mx.array) -> mx.array:
        B, T, _ = x.shape
        q = self.q_proj(x).reshape(B, T, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, T, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, T, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        q = self.rope(q)
        k = self.rope(k)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
        return y.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)

    def __call__(self, x: mx.array) -> mx.array:
        B, T, D = x.shape
        if self.local_window > 0 and T > self.local_window:
            w = self.local_window
            pad = (w - (T % w)) % w
            x_in = mx.pad(x, [(0, 0), (0, pad), (0, 0)]) if pad else x
            Tp = x_in.shape[1]
            nb = Tp // w
            y = self._sdpa(x_in.reshape(B * nb, w, D)).reshape(B, Tp, D)
            if pad:
                y = y[:, :T, :]
        else:
            y = self._sdpa(x)
        return self.o_proj(y)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int | None = None,
        *,
        mlp_ratio: float = 8.0 / 3.0,
        rope_theta: float = 10000.0,
        local_window: int = 0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = HierarchicalAttention(
            d_model,
            num_heads,
            num_kv_heads,
            rope_theta=rope_theta,
            local_window=local_window,
        )
        self.norm2 = nn.RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, _swiglu_hidden_dim(d_model, mlp_ratio), dropout=dropout)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else None

    def __call__(self, x: mx.array) -> mx.array:
        h = self.attn(self.norm1(x))
        if self.drop is not None:
            h = self.drop(h)
        x = x + h
        m = self.mlp(self.norm2(x))
        if self.drop is not None:
            m = self.drop(m)
        return x + m


class O1GatedConvMix(nn.Module):
    """Strictly causal O(T)-time, O(1)-state sequence mixer (zero attention, zero KV cache).

    Combines:
      1. Causal short depthwise conv (k=5, lags 0..4) -> local syntax/tool-call patterns
      2. Causal dilated depthwise conv (k=5, dilation=4, lags 0,4,8,12,16) -> medium span
      3. Causal running prefix mean (cumsum / t) -> global long-range O(1)-state context
      4. SiLU output gating
    """

    def __init__(self, d_model: int, kernel_size: int = 5, dilation: int = 4) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.in_proj = nn.Linear(self.d_model, 2 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        w_short = (mx.random.normal((self.kernel_size, self.d_model)) * 0.04).astype(mx.float32)
        if self.kernel_size > 1:
            eye_tap = mx.concatenate(
                [
                    mx.full((1, self.d_model), 0.9, dtype=mx.float32),
                    mx.zeros((self.kernel_size - 1, self.d_model), dtype=mx.float32),
                ],
                axis=0,
            )
        else:
            eye_tap = mx.full((1, self.d_model), 0.9, dtype=mx.float32)
        self.dw_short = w_short + eye_tap
        self.dw_dilated = (mx.random.normal((self.kernel_size, self.d_model)) * 0.04).astype(mx.float32)
        self.global_scale = mx.full((self.d_model,), 0.25, dtype=mx.float32)

    def _causal_dwconv(self, u: mx.array, w: mx.array, dilation: int) -> mx.array:
        B, T, D = u.shape
        w_d = w.astype(u.dtype)
        y = u * w_d[0]
        if self.kernel_size <= 1 or T <= 1:
            return y
        max_tap = min(self.kernel_size - 1, (T - 1) // dilation)
        if max_tap < 1:
            return y
        pad_left = max_tap * dilation
        u_pad = mx.pad(u, [(0, 0), (pad_left, 0), (0, 0)])
        for tap in range(1, max_tap + 1):
            start = pad_left - tap * dilation
            y = y + u_pad[:, start : start + T, :] * w_d[tap]
        return y

    def __call__(self, x: mx.array) -> mx.array:
        B, T, D = x.shape
        ug = self.in_proj(x)
        u, g = mx.split(ug, 2, axis=-1)
        ws = self.dw_short.astype(u.dtype)
        wd = self.dw_dilated.astype(u.dtype)
        # Tap 0 is shared across short and dilated kernels; combine into one fused multiply.
        mixed = u * (ws[0] + wd[0])
        if self.kernel_size > 1 and T > 1:
            max_short = min(self.kernel_size - 1, T - 1)
            max_dil = min(self.kernel_size - 1, (T - 1) // self.dilation)
            pad_left = max(max_short, max_dil * self.dilation)
            if pad_left > 0:
                u_pad = mx.pad(u, [(0, 0), (pad_left, 0), (0, 0)])
                # Accumulate unique lags (merging any lag hit by both short and dilated, e.g. lag=4)
                lag_weights: dict[int, mx.array] = {}
                for tap in range(1, max_short + 1):
                    lag_weights[tap] = ws[tap]
                for tap in range(1, max_dil + 1):
                    lag = tap * self.dilation
                    lag_weights[lag] = (lag_weights[lag] + wd[tap]) if lag in lag_weights else wd[tap]
                for lag, w_lag in lag_weights.items():
                    start = pad_left - lag
                    mixed = mixed + u_pad[:, start : start + T, :] * w_lag
        pos = mx.arange(1, T + 1, dtype=mx.float32)[None, :, None]
        g_mean = (mx.cumsum(u.astype(mx.float32), axis=1) / pos).astype(u.dtype)
        mixed = mixed + g_mean * self.global_scale.astype(u.dtype)
        return self.out_proj(mixed * nn.silu(g))


class O1GatedConvBlock(nn.Module):
    """Attention-free O(1)-state replacement block for PHOTON-JEV TransformerBlock."""

    def __init__(
        self,
        d_model: int,
        *,
        mlp_ratio: float = 8.0 / 3.0,
        kernel_size: int = 5,
        dilation: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.norm1 = nn.RMSNorm(d_model)
        self.mixer = O1GatedConvMix(d_model, kernel_size=kernel_size, dilation=dilation)
        self.norm2 = nn.RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, _swiglu_hidden_dim(d_model, mlp_ratio), dropout=dropout)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else None

    def __call__(self, x: mx.array) -> mx.array:
        h = self.mixer(self.norm1(x))
        if self.drop is not None:
            h = self.drop(h)
        x = x + h
        m = self.mlp(self.norm2(x))
        if self.drop is not None:
            m = self.drop(m)
        return x + m


class ContextChunker(nn.Module):
    """PHOTON Context Chunker C^(l): concatenates C_l adjacent states and projects to D_l."""

    def __init__(self, in_dim: int, out_dim: int, chunk_size: int) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.chunk_size = int(chunk_size)
        self.proj = nn.Linear(self.in_dim * self.chunk_size, self.out_dim, bias=False)
        self.norm = nn.RMSNorm(self.out_dim)

    def __call__(
        self,
        x: mx.array,
        valid_mask: mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        B, T, D = x.shape
        c = self.chunk_size
        pad = (c - (T % c)) % c
        if pad:
            x = mx.pad(x, [(0, 0), (0, pad), (0, 0)])
            if valid_mask is not None:
                valid_mask = mx.pad(valid_mask, [(0, 0), (0, pad)])
        Tp = x.shape[1]
        m_units = Tp // c
        chunks = x.reshape(B, m_units, c * D)
        out = self.norm(self.proj(chunks))
        out_mask = None
        if valid_mask is not None:
            out_mask = valid_mask.reshape(B, m_units, c).any(axis=-1)
        return out, out_mask


class ContextEncoderLevel(nn.Module):
    """Single PHOTON hierarchical encoder level: E^(l) = F^(l) ∘ C^(l)."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        chunk_size: int,
        num_layers: int,
        num_heads: int,
        num_kv_heads: int,
        *,
        mlp_ratio: float = 8.0 / 3.0,
        rope_theta: float = 10000.0,
        local_window: int = 0,
        dropout: float = 0.0,
        block_type: str = "attention",
        o1_kernel_size: int = 5,
        o1_dilation: int = 4,
    ) -> None:
        super().__init__()
        self.block_type = str(block_type)
        self.chunker = ContextChunker(in_dim, out_dim, chunk_size)
        if self.block_type == "o1_gated_conv":
            self.blocks = [
                O1GatedConvBlock(
                    out_dim,
                    mlp_ratio=mlp_ratio,
                    kernel_size=o1_kernel_size,
                    dilation=o1_dilation,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        else:
            self.blocks = [
                TransformerBlock(
                    out_dim,
                    num_heads,
                    num_kv_heads,
                    mlp_ratio=mlp_ratio,
                    rope_theta=rope_theta,
                    local_window=local_window,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]

    def __call__(
        self,
        x: mx.array,
        valid_mask: mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        # C^(l): compress M_{l-1} -> M_l = M_{l-1} / C_l
        a_l, mask_l = self.chunker(x, valid_mask)
        # F^(l): contextualize compressed chunk states
        x_l = a_l
        for block in self.blocks:
            x_l = block(x_l)
        if mask_l is not None:
            x_l = mx.where(mask_l[:, :, None], x_l, mx.zeros_like(x_l))
        return x_l, mask_l


class TaskAttentionPool(nn.Module):
    """Task-specific masked attention pooling + last-valid state + masked mean -> classifier head."""

    def __init__(self, d_model: int, num_outputs: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_outputs = int(num_outputs)
        self.key_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.query = mx.random.normal((self.d_model,)) * (self.d_model ** -0.5)
        self.pool_norm = nn.RMSNorm(self.d_model * 3)
        self.fc1 = nn.Linear(self.d_model * 3, self.d_model)
        self.fc2 = nn.Linear(self.d_model, self.num_outputs)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else None

    def __call__(self, x: mx.array, valid_mask: mx.array | None = None) -> mx.array:
        # x: (B, M, D), valid_mask: (B, M) bool
        B, M, D = x.shape
        keys = self.key_proj(x)
        # Cast dot-product scores to float32 for numerical stability in bfloat16
        scores = mx.matmul(keys.astype(mx.float32), self.query.astype(mx.float32)) * (D ** -0.5)

        if valid_mask is not None:
            mask_f = valid_mask.astype(mx.float32)
            scores = mx.where(valid_mask, scores, mx.full(scores.shape, -1e9, dtype=mx.float32))
            weights = mx.softmax(scores, axis=-1).astype(x.dtype)
            attn_pool = mx.sum(x * weights[:, :, None], axis=1)

            denom = mx.maximum(mx.sum(mask_f, axis=-1, keepdims=True), 1.0)
            mean_pool = (mx.sum(x.astype(mx.float32) * mask_f[:, :, None], axis=1) / denom).astype(x.dtype)

            # Last valid chunk index per batch element
            positions = mx.arange(M, dtype=mx.int32)[None, :]
            last_idx = mx.max(mx.where(valid_mask, positions, mx.zeros_like(positions)), axis=-1)
            batch_idx = mx.arange(B, dtype=mx.int32)
            last_state = x[batch_idx, last_idx]
        else:
            weights = mx.softmax(scores, axis=-1).astype(x.dtype)
            attn_pool = mx.sum(x * weights[:, :, None], axis=1)
            mean_pool = mx.mean(x, axis=1)
            last_state = x[:, -1, :]

        feat = mx.concatenate([last_state, attn_pool, mean_pool], axis=-1)
        feat = self.pool_norm(feat)
        h = nn.silu(self.fc1(feat))
        if self.drop is not None:
            h = self.drop(h)
        return self.fc2(h)


class PHOTONJevEncoder(nn.Module):
    """Multi-level PHOTON Hierarchical Encoder with Route, Intent, and Death-Spiral heads."""

    def __init__(self, config: PhotonJevConfig) -> None:
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.embed_dim)

        levels: list[ContextEncoderLevel] = []
        in_dim = config.embed_dim
        for l in range(config.num_levels):
            lvl = ContextEncoderLevel(
                in_dim=in_dim,
                out_dim=config.level_dims[l],
                chunk_size=config.chunk_sizes[l],
                num_layers=config.level_layers[l],
                num_heads=config.level_heads[l],
                num_kv_heads=config.level_kv_heads[l],
                mlp_ratio=config.mlp_ratio,
                rope_theta=config.rope_theta,
                local_window=config.level_local_windows[l],
                dropout=config.dropout,
                block_type=config.block_type,
                o1_kernel_size=config.o1_kernel_size,
                o1_dilation=config.o1_dilation,
            )
            levels.append(lvl)
            in_dim = config.level_dims[l]
        self.levels = levels

        top_dim = config.top_dim
        self.top_norm = nn.RMSNorm(top_dim)
        self.route_head = TaskAttentionPool(top_dim, len(config.route_labels), dropout=config.dropout)
        self.intent_head = TaskAttentionPool(top_dim, len(config.intent_labels), dropout=config.dropout)
        self.spiral_head = TaskAttentionPool(top_dim, 1, dropout=config.dropout)
        if config.apexforge_enabled:
            self.apexforge_head: TaskAttentionPool | None = TaskAttentionPool(
                top_dim, len(config.apexforge_labels), dropout=config.dropout
            )
        else:
            self.apexforge_head = None

    def _pad_to_compression(
        self,
        input_ids: mx.array,
        attention_mask: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, int]:
        B, T = input_ids.shape
        comp = self.config.total_compression
        rem = T % comp
        pad = (comp - rem) % comp
        if T == 0:
            pad = comp
        if attention_mask is None:
            valid_mask = input_ids != PAD_ID
        else:
            valid_mask = attention_mask.astype(mx.bool_)
        if pad:
            input_ids = mx.pad(input_ids, [(0, 0), (0, pad)], constant_values=PAD_ID)
            valid_mask = mx.pad(valid_mask, [(0, 0), (0, pad)], constant_values=False)
        return input_ids, valid_mask, int(input_ids.shape[1])

    def encode(
        self,
        input_ids: mx.array,
        attention_mask: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, list[tuple[int, int, int]], int]:
        """Run bottom-up hierarchical encoding E^(L) ∘ ... ∘ E^(1) and return top-level latents."""
        ids, mask, padded_T = self._pad_to_compression(input_ids, attention_mask)
        x = self.embed(ids)
        # Zero out padding embeddings so boundary chunks are strictly invariant to PAD weights
        x = mx.where(mask[:, :, None], x, mx.zeros_like(x))

        level_shapes: list[tuple[int, int, int]] = []
        for level in self.levels:
            x, mask = level(x, mask)
            assert mask is not None
            level_shapes.append((int(x.shape[0]), int(x.shape[1]), int(x.shape[2])))

        x = self.top_norm(x)
        return x, mask, level_shapes, padded_T

    def forward_with_intermediates(
        self,
        input_ids: mx.array,
        attention_mask: mx.array | None = None,
    ) -> dict[str, Any]:
        """Forward pass returning per-block activations and masks for Direct-KD alignment."""
        ids, mask, padded_T = self._pad_to_compression(input_ids, attention_mask)
        x = self.embed(ids)
        x = mx.where(mask[:, :, None], x, mx.zeros_like(x))

        block_outs: list[mx.array] = []
        block_masks: list[mx.array] = []
        level_shapes: list[tuple[int, int, int]] = []
        for level in self.levels:
            a_l, mask_l = level.chunker(x, mask)
            x_l = a_l
            for block in level.blocks:
                x_l = block(x_l)
                block_outs.append(x_l)
                block_masks.append(mask_l)
            if mask_l is not None:
                x_l = mx.where(mask_l[:, :, None], x_l, mx.zeros_like(x_l))
            x, mask = x_l, mask_l
            assert mask is not None
            level_shapes.append((int(x.shape[0]), int(x.shape[1]), int(x.shape[2])))

        top_latents = self.top_norm(x)
        route_logits = self.route_head(top_latents, mask)
        intent_logits = self.intent_head(top_latents, mask)
        spiral_logit = self.spiral_head(top_latents, mask).squeeze(-1)
        apexforge_logits = (
            self.apexforge_head(top_latents, mask) if self.apexforge_head is not None else None
        )
        return {
            "block_outs": block_outs,
            "block_masks": block_masks,
            "route_logits": route_logits,
            "intent_logits": intent_logits,
            "spiral_logit": spiral_logit,
            "apexforge_logits": apexforge_logits,
            "top_latents": top_latents,
            "top_mask": mask,
            "level_shapes": level_shapes,
            "padded_tokens": padded_T,
            "compressed_units": int(top_latents.shape[1]),
        }

    def __call__(
        self,
        input_ids: mx.array,
        attention_mask: mx.array | None = None,
    ) -> dict[str, Any]:
        top_latents, top_mask, level_shapes, padded_T = self.encode(input_ids, attention_mask)
        route_logits = self.route_head(top_latents, top_mask)
        intent_logits = self.intent_head(top_latents, top_mask)
        spiral_logit = self.spiral_head(top_latents, top_mask).squeeze(-1)
        apexforge_logits = (
            self.apexforge_head(top_latents, top_mask) if self.apexforge_head is not None else None
        )
        return {
            "route_logits": route_logits,
            "intent_logits": intent_logits,
            "spiral_logit": spiral_logit,
            "apexforge_logits": apexforge_logits,
            "top_latents": top_latents,
            "top_mask": top_mask,
            "level_shapes": level_shapes,
            "padded_tokens": padded_T,
            "compressed_units": int(top_latents.shape[1]),
        }

    def num_parameters(self) -> int:
        return int(sum(v.size for _, v in tree_flatten(self.parameters())))

    def top_level_kv_cache_bytes(self, seq_len: int, *, dtype_bytes: int = 2) -> int:
        """Persistent top-level KV^(L) cache size in bytes for a sequence of `seq_len` tokens."""
        comp = self.config.total_compression
        m_top = max(1, math.ceil(seq_len / comp))
        n_layers = self.config.level_layers[-1]
        n_kv = self.config.level_kv_heads[-1]
        hd = self.config.level_dims[-1] // self.config.level_heads[-1]
        # 2 (K and V) * layers * kv_heads * head_dim * m_top * dtype_bytes
        return int(2 * n_layers * n_kv * hd * m_top * dtype_bytes)

    def streaming_state_bytes(self, seq_len: int, *, dtype_bytes: int = 2) -> int:
        """Streaming recurrent state size in bytes (O(1) constant for o1_gated_conv, KV cache for attention)."""
        if self.config.block_type == "o1_gated_conv":
            k = self.config.o1_kernel_size
            d = self.config.o1_dilation
            slots_per_block = (k - 1) * d + (k - 1) + 1
            total_block_dim = sum(
                dim * n_layers for dim, n_layers in zip(self.config.level_dims, self.config.level_layers)
            )
            return int(slots_per_block * total_block_dim * dtype_bytes)
        return self.top_level_kv_cache_bytes(seq_len, dtype_bytes=dtype_bytes)


class FlatTransformerJevBaseline(nn.Module):
    """Parameter-matched flat token-level Transformer encoder baseline for fair benchmarking."""

    def __init__(
        self,
        *,
        vocab_size: int = 4096,
        d_model: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        num_kv_heads: int = 4,
        mlp_ratio: float = 8.0 / 3.0,
        rope_theta: float = 10000.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = [
            TransformerBlock(
                d_model,
                num_heads,
                num_kv_heads,
                mlp_ratio=mlp_ratio,
                rope_theta=rope_theta,
                local_window=0,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ]
        self.norm = nn.RMSNorm(d_model)
        self.route_head = TaskAttentionPool(d_model, len(ROUTE_LABELS), dropout=dropout)
        self.intent_head = TaskAttentionPool(d_model, len(INTENT_LABELS), dropout=dropout)
        self.spiral_head = TaskAttentionPool(d_model, 1, dropout=dropout)

    def __call__(
        self,
        input_ids: mx.array,
        attention_mask: mx.array | None = None,
    ) -> dict[str, Any]:
        valid_mask = (input_ids != PAD_ID) if attention_mask is None else attention_mask.astype(mx.bool_)
        x = self.embed(input_ids)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return {
            "route_logits": self.route_head(x, valid_mask),
            "intent_logits": self.intent_head(x, valid_mask),
            "spiral_logit": self.spiral_head(x, valid_mask).squeeze(-1),
            "compressed_units": int(x.shape[1]),
        }

    def num_parameters(self) -> int:
        return int(sum(v.size for _, v in tree_flatten(self.parameters())))

    def kv_cache_bytes(self, seq_len: int, *, dtype_bytes: int = 2) -> int:
        hd = self.d_model // self.num_heads
        return int(2 * self.num_layers * self.num_kv_heads * hd * seq_len * dtype_bytes)


def _softmax_np(logits: list[float], temp: float = 1.0) -> list[float]:
    t = max(1e-3, float(temp))
    scaled = [x / t for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _sigmoid(x: float, temp: float = 1.0) -> float:
    z = max(-40.0, min(40.0, float(x) / max(1e-3, float(temp))))
    return 1.0 / (1.0 + math.exp(-z))


class PhotonJevClassifier:
    """Production runtime wrapper around PHOTONJevEncoder for < 5 ms local ApexSwarm routing."""

    def __init__(
        self,
        model: PHOTONJevEncoder,
        tokenizer: PhotonJevTokenizer,
        config: PhotonJevConfig,
        *,
        dtype: str = "bfloat16",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.dtype = dtype
        self.model.eval()
        self._compiled_device: str | None = None
        self._compiled_fn: Any = None

    @classmethod
    def load(
        cls,
        checkpoint_dir: str | Path,
        *,
        dtype: str = "bfloat16",
        warmup: bool = True,
    ) -> "PhotonJevClassifier":
        ckpt = Path(checkpoint_dir)
        cfg_path = ckpt / "config.json"
        weights_path = ckpt / "model.safetensors"
        tok_path = ckpt / "tokenizer.json"

        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing PHOTON-JEV config: {cfg_path}")
        if not weights_path.is_file():
            raise FileNotFoundError(f"Missing PHOTON-JEV weights: {weights_path}")

        cfg = PhotonJevConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
        tokenizer = PhotonJevTokenizer.from_file(tok_path, fallback_vocab_size=cfg.vocab_size)
        # Ensure inference runs with zero dropout
        cfg.dropout = 0.0
        model = PHOTONJevEncoder(cfg)
        weights = mx.load(str(weights_path))
        model.load_weights(list(weights.items()))

        mx_dtype = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}.get(
            dtype.lower(), mx.bfloat16
        )
        model.set_dtype(mx_dtype)
        model.eval()
        mx.eval(model.parameters())

        inst = cls(model=model, tokenizer=tokenizer, config=cfg, dtype=dtype)
        if warmup:
            inst._warmup()
        return inst

    def save(self, checkpoint_dir: str | Path, *, save_dtype: str = "bfloat16") -> Path:
        ckpt = Path(checkpoint_dir)
        ckpt.mkdir(parents=True, exist_ok=True)
        (ckpt / "config.json").write_text(
            json.dumps(self.config.to_dict(), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        mx_dtype = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}.get(
            save_dtype.lower(), mx.bfloat16
        )
        flat_weights = {
            k: v.astype(mx_dtype) if mx.issubdtype(v.dtype, mx.floating) else v
            for k, v in tree_flatten(self.model.parameters())
        }
        mx.save_safetensors(str(ckpt / "model.safetensors"), flat_weights)
        self.tokenizer.save(ckpt / "tokenizer.json")
        return ckpt

    def _bucket_seq_len(self, in_len: int) -> int:
        comp = self.config.total_compression
        min_pad = max(comp, math.ceil(max(1, in_len) / comp) * comp)
        for cap in (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384):
            if cap >= min_pad and cap % comp == 0:
                return cap
        return min_pad

    def _get_compiled_forward(self) -> Any:
        dev_key = str(mx.default_device())
        if self._compiled_fn is not None and self._compiled_device == dev_key:
            return self._compiled_fn
        has_af = self.model.apexforge_head is not None
        mdl = self.model

        def _fwd(arr: mx.array) -> tuple[mx.array, ...]:
            out = mdl(arr)
            if has_af:
                return (
                    out["route_logits"],
                    out["intent_logits"],
                    out["spiral_logit"],
                    out["apexforge_logits"],
                )
            return (out["route_logits"], out["intent_logits"], out["spiral_logit"])

        self._compiled_fn = mx.compile(_fwd)
        self._compiled_device = dev_key
        return self._compiled_fn

    def _warmup(self) -> None:
        comp = self.config.total_compression
        fwd = self._get_compiled_forward()
        # Pre-compile common prompt length buckets so live classify_text hits 0 recompiles
        buckets = sorted({max(comp * 4, b) for b in (64, 128, 256, 512) if b % comp == 0} or {max(64, comp * 4)})
        for b in buckets:
            dummy = mx.ones((1, b), dtype=mx.int32)
            outs = fwd(dummy)
            mx.eval(*outs)

    def classify_text(self, text: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        ids = self.tokenizer.encode(text, max_length=self.config.max_seq_len, add_bos_eos=True)
        in_len = len(ids)
        comp = self.config.total_compression
        logical_padded = max(comp, math.ceil(max(1, in_len) / comp) * comp)
        bucket_len = self._bucket_seq_len(in_len)
        if bucket_len > in_len:
            padded_ids = ids + [PAD_ID] * (bucket_len - in_len)
        else:
            padded_ids = ids
        arr = mx.array([padded_ids], dtype=mx.int32)
        fwd = self._get_compiled_forward()
        outs = fwd(arr)
        mx.eval(*outs)
        r_logits, i_logits, s_logit = outs[0], outs[1], outs[2]
        af_logits = outs[3] if len(outs) > 3 else None

        r_list = r_logits[0].astype(mx.float32).tolist()
        i_list = i_logits[0].astype(mx.float32).tolist()
        s_val = float(s_logit[0].astype(mx.float32).item())

        r_probs_vec = _softmax_np(r_list, self.config.route_temp)
        i_probs_vec = _softmax_np(i_list, self.config.intent_temp)
        spiral_prob = _sigmoid(s_val, self.config.spiral_temp)

        route_probs = {lbl: round(p, 5) for lbl, p in zip(self.config.route_labels, r_probs_vec)}
        intent_probs = {lbl: round(p, 5) for lbl, p in zip(self.config.intent_labels, i_probs_vec)}

        best_route = self.config.route_labels[max(range(len(r_probs_vec)), key=lambda idx: r_probs_vec[idx])]
        best_intent = self.config.intent_labels[max(range(len(i_probs_vec)), key=lambda idx: i_probs_vec[idx])]
        is_spiral = bool(spiral_prob >= self.config.death_spiral_threshold)

        af_enabled = af_logits is not None
        if af_logits is not None:
            af_list = af_logits[0].astype(mx.float32).tolist()
            af_probs_vec = _softmax_np(af_list, self.config.apexforge_temp)
            af_probs: dict[str, float] | None = {
                lbl: round(p, 5) for lbl, p in zip(self.config.apexforge_labels, af_probs_vec)
            }
            if len(af_probs_vec) >= 2:
                # Decoupled fail-safe gate: trigger only when total P(ApexForge) = 1 - P(STANDARD) >= threshold,
                # then select the highest-probability ApexForge mode (ARCHITECTURE_DESIGN vs STRATEGY_ECONOMIC).
                p_trigger = 1.0 - af_probs_vec[0]
                best_pos_idx = max(range(1, len(af_probs_vec)), key=lambda idx: af_probs_vec[idx])
                if p_trigger >= self.config.apexforge_threshold and p_trigger > af_probs_vec[0]:
                    best_af = self.config.apexforge_labels[best_pos_idx]
                else:
                    best_af = self.config.apexforge_labels[0]
            else:
                best_af = self.config.apexforge_labels[0]
        else:
            af_probs = None
            best_af = "STANDARD"
        af_creation_mode = APEXFORGE_TO_CREATION_MODE.get(best_af, "none")

        # Derive JevRouteResult-compatible scalar difficulty [1.0..4.0] and verifiability [0.0..1.0]
        e_diff = (
            1.0 * route_probs.get("fast_direct", 0.0)
            + 2.3 * route_probs.get("hybrid_cascade", 0.0)
            + 3.5 * route_probs.get("strong_direct", 0.0)
            + 4.0 * route_probs.get("specialist_rescue", 0.0)
        )
        p_verif = min(
            1.0,
            max(
                0.0,
                route_probs.get("hybrid_cascade", 0.0)
                + 0.45 * intent_probs.get("code_hard", 0.0)
                + 0.20 * route_probs.get("specialist_rescue", 0.0),
            ),
        )

        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "route": best_route,
            "route_probs": route_probs,
            "intent": best_intent,
            "intent_probs": intent_probs,
            "death_spiral": is_spiral,
            "death_spiral_prob": round(spiral_prob, 5),
            "apexforge_enabled": af_enabled,
            "apexforge_mode": best_af,
            "apexforge_creation_mode": af_creation_mode,
            "apexforge_probs": af_probs,
            "block_type": self.config.block_type,
            "e_diff": round(e_diff, 3),
            "p_verifiable": round(p_verif, 3),
            "latency_ms": dt_ms,
            "input_tokens": in_len,
            "padded_tokens": int(logical_padded),
            "compressed_units": int(logical_padded // comp),
            "compression_ratio": int(self.config.total_compression),
        }

    def classify_messages(
        self,
        messages: list[dict[str, Any]],
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        text = format_messages_for_photon(messages, body)
        return self.classify_text(text)
