"""Clean-room MLX + NumPy Logit Parity Gate and Chunk-Boundary Needle Suite.

Implements a distributional acceptance gate (epsilon_A) for validating KV cache
compression, quantization, speculative decoding, and runtime kernel changes
against a reference baseline:

- Exact forward KL divergence KL(P_ref || P_cand) in nats (FP32 logsumexp on
  MLX GPU and FP64 logsumexp on NumPy CPU), clamped >= 0 with NaN/Inf guards.
- Top-1 and confident Top-1 agreement (positions where max(P_ref) >= threshold).
- Exact sliding n-gram repetition ratio to catch autoregressive degeneration.
- Reusable end-to-end MLX KV cache parity harness measuring active/allocated KV
  memory, compression ratio, prefill latency, and decode throughput (tok/s).
- Chunk-boundary needle diagnostic suite exercising exact boundary lengths
  (e.g., 55, 63, 64, 65 tokens around chunk_size=64) and positional retrieval
  (start / middle / end across distractor counts) to catch boundary clipping
  and early-termination bugs.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
import glob
import inspect
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

try:
    import mlx.core as mx
except ImportError:  # pragma: no cover - CPU-only fallback
    mx = None  # type: ignore[assignment]


DEFAULT_MODEL_ID = "mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit"

DEFAULT_PARITY_PROMPTS: tuple[str, ...] = (
    (
        "Write a concise Python function `binary_search(arr, target)` that returns "
        "the index of `target` in a sorted list `arr` or -1 if absent.\n\n```python\n"
    ),
    (
        "Explain in three short bullet points why forward KL divergence KL(P || Q) "
        "is asymmetric and always non-negative.\n\n- "
    ),
    (
        "Compute the sum of squares of the first 6 positive integers step by step "
        "and state the final integer answer clearly.\n\nStep 1: "
    ),
    (
        "Given a JSON object with keys 'host', 'port', and 'tls', write a short "
        "Python dataclass named Endpoint with a method `url(self) -> str`.\n\n```python\n"
    ),
)

_NEEDLE_TOKENS: tuple[str, ...] = (
    "ORBIT-7429",
    "SIGMA-4821",
    "DELTA-9315",
    "QUARTZ-6052",
    "VECTOR-3184",
    "ZENITH-8540",
    "PRISM-2917",
    "RADIX-5603",
    "HELIX-1748",
    "VERTEX-6490",
    "CIPHER-8205",
    "MATRIX-4173",
    "PHOTON-9061",
    "TENSOR-2584",
    "SCALAR-7319",
    "KERNEL-5842",
)


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert scalars/arrays to JSON-serializable native Python types."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return str(obj)
        return obj
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return str(val) if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(v) for v in obj.tolist()]
    if mx is not None and isinstance(obj, mx.array):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _to_json_safe(obj.to_dict())
    return str(obj)


@dataclass(frozen=True)
class ParityGateThresholds:
    """Acceptance thresholds for the epsilon_A distributional logit parity gate."""

    kl_max: float = 0.05
    top1_min: float = 0.90
    conf_top1_min: float = 0.95
    conf_threshold: float = 0.50
    max_repeat_4gram: float = 0.10

    def __post_init__(self) -> None:
        if not math.isfinite(self.kl_max) or self.kl_max < 0.0:
            raise ValueError(f"kl_max must be finite and >= 0, got {self.kl_max}")
        for name, val in (
            ("top1_min", self.top1_min),
            ("conf_top1_min", self.conf_top1_min),
            ("conf_threshold", self.conf_threshold),
            ("max_repeat_4gram", self.max_repeat_4gram),
        ):
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {val}")

    def to_dict(self) -> dict[str, float]:
        return {
            "kl_max": float(self.kl_max),
            "top1_min": float(self.top1_min),
            "conf_top1_min": float(self.conf_top1_min),
            "conf_threshold": float(self.conf_threshold),
            "max_repeat_4gram": float(self.max_repeat_4gram),
        }


@dataclass
class ParityGateReport:
    """Structured result of evaluating candidate logits against reference logits."""

    passed: bool
    mean_kl_nats: float
    max_kl_nats: float
    p95_kl_nats: float
    top1_agreement: float
    confident_top1_agreement: float
    confident_count: int
    total_positions: int
    repeat_4gram_ratio: float | None
    failed_checks: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "mean_kl_nats": _to_json_safe(float(self.mean_kl_nats)),
            "max_kl_nats": _to_json_safe(float(self.max_kl_nats)),
            "p95_kl_nats": _to_json_safe(float(self.p95_kl_nats)),
            "top1_agreement": _to_json_safe(float(self.top1_agreement)),
            "confident_top1_agreement": _to_json_safe(float(self.confident_top1_agreement)),
            "confident_count": int(self.confident_count),
            "total_positions": int(self.total_positions),
            "repeat_4gram_ratio": (
                None if self.repeat_4gram_ratio is None else _to_json_safe(float(self.repeat_4gram_ratio))
            ),
            "failed_checks": [str(c) for c in self.failed_checks],
            "metadata": _to_json_safe(self.metadata),
        }


def _coerce_token_sequence(token_ids: Any) -> list[int]:
    """Convert a 1D token sequence (list/tuple/ndarray/mx.array/iterable) to list[int]."""
    if mx is not None and isinstance(token_ids, mx.array):
        arr = np.asarray(token_ids)
        if arr.ndim > 1:
            raise ValueError(f"Expected 1D token_ids, got shape {arr.shape}")
        return [int(t) for t in arr.tolist()]
    if isinstance(token_ids, np.ndarray):
        if token_ids.ndim > 1:
            raise ValueError(f"Expected 1D token_ids, got shape {token_ids.shape}")
        return [int(t) for t in token_ids.tolist()]
    return [int(t) for t in token_ids]


def compute_ngram_repetition(token_ids: Iterable[int] | Any, n: int = 4) -> float:
    """Compute the exact fraction of sliding n-gram windows repeating an earlier n-gram.

    For a token sequence of length L and window size n >= 1:
    - If L < n, returns 0.0 (zero windows, zero repetition).
    - Otherwise, with W = L - n + 1 windows, counts how many windows have
      already occurred at an earlier index, and returns repeats / W in [0.0, 1.0).
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    tokens = _coerce_token_sequence(token_ids)
    num_windows = len(tokens) - n + 1
    if num_windows <= 0:
        return 0.0
    seen: set[tuple[int, ...]] = set()
    repeats = 0
    for i in range(num_windows):
        gram = tuple(tokens[i : i + n])
        if gram in seen:
            repeats += 1
        else:
            seen.add(gram)
    return float(repeats / num_windows)


def compute_corpus_ngram_repetition(sequences: Sequence[Iterable[int] | Any], n: int = 4) -> float:
    """Compute window-weighted n-gram repetition across independent token sequences.

    Each sequence tracks its own seen n-grams so independent responses sharing
    boilerplate phrasing are not falsely penalized across prompt boundaries.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    total_windows = 0
    total_repeats = 0
    for seq in sequences:
        tokens = _coerce_token_sequence(seq)
        num_windows = len(tokens) - n + 1
        if num_windows <= 0:
            continue
        seen: set[tuple[int, ...]] = set()
        for i in range(num_windows):
            gram = tuple(tokens[i : i + n])
            if gram in seen:
                total_repeats += 1
            else:
                seen.add(gram)
        total_windows += num_windows
    if total_windows == 0:
        return 0.0
    return float(total_repeats / total_windows)


def _is_mlx_array(x: Any) -> bool:
    return mx is not None and isinstance(x, mx.array)


def _logsumexp_np(x: np.ndarray) -> np.ndarray:
    """Numerically stable logsumexp along axis=-1 with keepdims=True."""
    m = np.max(x, axis=-1, keepdims=True)
    finite_m = np.isfinite(m)
    safe_m = np.where(finite_m, m, 0.0)
    shifted = np.where(finite_m, x - safe_m, -np.inf)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        lse = safe_m + np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return np.where(finite_m, lse, m)


def _position_metrics_mlx(
    ref_2d: Any,
    cand_2d: Any,
    conf_threshold: float,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-position (kl_nats, top1_agree, conf_mask) on MLX in FP32."""
    assert mx is not None
    total = int(ref_2d.shape[0])
    step = max(1, int(chunk_size))
    kl_parts: list[np.ndarray] = []
    agree_parts: list[np.ndarray] = []
    conf_parts: list[np.ndarray] = []

    zero_f32 = mx.array(0.0, dtype=mx.float32)
    nan_f32 = mx.array(float("nan"), dtype=mx.float32)

    for start in range(0, total, step):
        end = min(start + step, total)
        ref_f = ref_2d[start:end].astype(mx.float32)
        cand_f = cand_2d[start:end].astype(mx.float32)

        # Subtract finite row max before logsumexp to preserve full FP32 mantissa
        # precision even when logits have large constant offsets (e.g. +/-1e4).
        ref_m = mx.max(ref_f, axis=-1, keepdims=True)
        cand_m = mx.max(cand_f, axis=-1, keepdims=True)
        ref_s = mx.where(mx.isfinite(ref_m), ref_f - ref_m, ref_f)
        cand_s = mx.where(mx.isfinite(cand_m), cand_f - cand_m, cand_f)
        log_p = ref_s - mx.logsumexp(ref_s, axis=-1, keepdims=True)
        log_q = cand_s - mx.logsumexp(cand_s, axis=-1, keepdims=True)
        p = mx.exp(log_p)

        # Exact 0 * log(0 / q) = 0 while retaining +inf when p > 0 and q == 0.
        term = mx.where(p > 0.0, p * (log_p - log_q), zero_f32)
        row_invalid = mx.any(mx.isnan(log_p) | mx.isnan(log_q), axis=-1)
        kl = mx.sum(term, axis=-1)
        kl = mx.where(row_invalid, nan_f32, mx.maximum(kl, zero_f32))

        ref_top1 = mx.argmax(ref_f, axis=-1)
        cand_top1 = mx.argmax(cand_f, axis=-1)
        agree = ref_top1 == cand_top1

        max_p_ref = mx.exp(mx.max(log_p, axis=-1))
        conf_mask = max_p_ref >= conf_threshold

        mx.eval(kl, agree, conf_mask)
        kl_parts.append(np.asarray(kl, dtype=np.float64))
        agree_parts.append(np.asarray(agree, dtype=np.bool_))
        conf_parts.append(np.asarray(conf_mask, dtype=np.bool_))

    return (
        np.concatenate(kl_parts, axis=0),
        np.concatenate(agree_parts, axis=0),
        np.concatenate(conf_parts, axis=0),
    )


def _position_metrics_numpy(
    ref_2d: np.ndarray,
    cand_2d: np.ndarray,
    conf_threshold: float,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-position (kl_nats, top1_agree, conf_mask) in NumPy FP64."""
    total = int(ref_2d.shape[0])
    step = max(1, int(chunk_size))
    kl_parts: list[np.ndarray] = []
    agree_parts: list[np.ndarray] = []
    conf_parts: list[np.ndarray] = []

    for start in range(0, total, step):
        end = min(start + step, total)
        ref_f = np.asarray(ref_2d[start:end], dtype=np.float64)
        cand_f = np.asarray(cand_2d[start:end], dtype=np.float64)

        ref_lse = _logsumexp_np(ref_f)
        cand_lse = _logsumexp_np(cand_f)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            log_p = ref_f - ref_lse
            log_q = cand_f - cand_lse
            p = np.exp(log_p)
            prod = p * (log_p - log_q)

        term = np.where(p > 0.0, prod, 0.0)
        row_invalid = np.any(np.isnan(log_p) | np.isnan(log_q), axis=-1)
        kl = np.sum(term, axis=-1)
        kl = np.where(row_invalid, np.nan, np.maximum(kl, 0.0))

        ref_top1 = np.argmax(ref_f, axis=-1)
        cand_top1 = np.argmax(cand_f, axis=-1)
        agree = ref_top1 == cand_top1

        with np.errstate(invalid="ignore"):
            max_p_ref = np.exp(np.max(log_p, axis=-1))
            conf_mask = max_p_ref >= conf_threshold

        kl_parts.append(kl.astype(np.float64))
        agree_parts.append(agree.astype(np.bool_))
        conf_parts.append(conf_mask.astype(np.bool_))

    return (
        np.concatenate(kl_parts, axis=0),
        np.concatenate(agree_parts, axis=0),
        np.concatenate(conf_parts, axis=0),
    )


def _compute_position_metrics(
    ref_logits: Any,
    cand_logits: Any,
    *,
    conf_threshold: float,
    chunk_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, tuple[int, ...]]:
    """Validate shapes, dispatch to MLX or NumPy, and return per-position metrics."""
    use_mlx = _is_mlx_array(ref_logits) or _is_mlx_array(cand_logits)
    if use_mlx:
        assert mx is not None
        ref_arr = ref_logits if _is_mlx_array(ref_logits) else mx.array(np.asarray(ref_logits))
        cand_arr = cand_logits if _is_mlx_array(cand_logits) else mx.array(np.asarray(cand_logits))
        orig_shape = tuple(int(d) for d in ref_arr.shape)
        cand_shape = tuple(int(d) for d in cand_arr.shape)
        backend = "mlx"
    else:
        ref_arr = np.asarray(ref_logits)
        cand_arr = np.asarray(cand_logits)
        orig_shape = tuple(int(d) for d in ref_arr.shape)
        cand_shape = tuple(int(d) for d in cand_arr.shape)
        backend = "numpy"

    if orig_shape != cand_shape:
        raise ValueError(
            f"ref_logits shape {orig_shape} does not match cand_logits shape {cand_shape}"
        )
    if len(orig_shape) not in (1, 2, 3):
        raise ValueError(
            f"Expected logits with ndim in (1, 2, 3) for shapes (V,), (T, V), or (B, T, V); "
            f"got shape {orig_shape}"
        )

    vocab_size = orig_shape[-1]
    if vocab_size < 1:
        raise ValueError(f"Vocabulary dimension must be >= 1, got shape {orig_shape}")

    num_positions = 1 if len(orig_shape) == 1 else int(math.prod(orig_shape[:-1]))
    if num_positions < 1:
        raise ValueError(f"Logits must have at least 1 position, got shape {orig_shape}")

    ref_2d = ref_arr.reshape(num_positions, vocab_size)
    cand_2d = cand_arr.reshape(num_positions, vocab_size)

    if use_mlx:
        kl, agree, conf_mask = _position_metrics_mlx(ref_2d, cand_2d, conf_threshold, chunk_size)
    else:
        kl, agree, conf_mask = _position_metrics_numpy(ref_2d, cand_2d, conf_threshold, chunk_size)

    return kl, agree, conf_mask, backend, orig_shape


def _compute_repeat_ratio_from_arg(generated_ids: Any, ngram_n: int) -> float | None:
    if generated_ids is None:
        return None
    if _is_mlx_array(generated_ids):
        arr = np.asarray(generated_ids)
        if arr.ndim == 2:
            return compute_corpus_ngram_repetition(arr.tolist(), n=ngram_n)
        return compute_ngram_repetition(arr, n=ngram_n)
    if isinstance(generated_ids, np.ndarray):
        if generated_ids.ndim == 2:
            return compute_corpus_ngram_repetition(generated_ids.tolist(), n=ngram_n)
        return compute_ngram_repetition(generated_ids, n=ngram_n)
    if isinstance(generated_ids, (list, tuple)) and len(generated_ids) > 0:
        first = generated_ids[0]
        if isinstance(first, (list, tuple, np.ndarray)) or _is_mlx_array(first):
            return compute_corpus_ngram_repetition(generated_ids, n=ngram_n)
    return compute_ngram_repetition(generated_ids, n=ngram_n)


def _build_report_from_position_metrics(
    kl_values: np.ndarray,
    agree_flags: np.ndarray,
    conf_flags: np.ndarray,
    *,
    repeat_4gram_ratio: float | None,
    thresholds: ParityGateThresholds,
    metadata: dict[str, Any],
) -> ParityGateReport:
    total_positions = int(kl_values.shape[0])
    if total_positions == 0:
        raise ValueError("Cannot build ParityGateReport with zero positions")

    has_non_finite = bool(np.any(~np.isfinite(kl_values)))
    if np.any(np.isnan(kl_values)):
        mean_kl = float("nan")
        max_kl = float("nan")
        p95_kl = float("nan")
    else:
        mean_kl = float(np.mean(kl_values))
        max_kl = float(np.max(kl_values))
        if np.any(np.isinf(kl_values)):
            sorted_kl = np.sort(kl_values)
            idx = 0.95 * (total_positions - 1)
            lo = int(math.floor(idx))
            hi = int(math.ceil(idx))
            if lo == hi or sorted_kl[lo] == sorted_kl[hi]:
                p95_kl = float(sorted_kl[lo])
            elif math.isinf(float(sorted_kl[hi])):
                p95_kl = float(sorted_kl[hi])
            else:
                frac = idx - lo
                p95_kl = float(sorted_kl[lo] + frac * (sorted_kl[hi] - sorted_kl[lo]))
        else:
            p95_kl = float(np.percentile(kl_values, 95))

    top1_agreement = float(np.mean(agree_flags.astype(np.float64)))
    confident_count = int(np.sum(conf_flags))
    if confident_count > 0:
        confident_top1_agreement = float(np.sum(agree_flags & conf_flags) / confident_count)
    else:
        confident_top1_agreement = 1.0

    failed_checks: list[str] = []
    if has_non_finite:
        failed_checks.append("kl_non_finite")
    if (not math.isfinite(mean_kl)) or (mean_kl > thresholds.kl_max):
        failed_checks.append(
            f"mean_kl_nats ({mean_kl:.6f}) > kl_max ({thresholds.kl_max:.6f})"
        )
    if top1_agreement < thresholds.top1_min:
        failed_checks.append(
            f"top1_agreement ({top1_agreement:.4f}) < top1_min ({thresholds.top1_min:.4f})"
        )
    if confident_count > 0 and confident_top1_agreement < thresholds.conf_top1_min:
        failed_checks.append(
            f"confident_top1_agreement ({confident_top1_agreement:.4f}) < "
            f"conf_top1_min ({thresholds.conf_top1_min:.4f})"
        )
    if repeat_4gram_ratio is not None and repeat_4gram_ratio > thresholds.max_repeat_4gram:
        failed_checks.append(
            f"repeat_4gram_ratio ({repeat_4gram_ratio:.4f}) > "
            f"max_repeat_4gram ({thresholds.max_repeat_4gram:.4f})"
        )

    return ParityGateReport(
        passed=(len(failed_checks) == 0),
        mean_kl_nats=mean_kl,
        max_kl_nats=max_kl,
        p95_kl_nats=p95_kl,
        top1_agreement=top1_agreement,
        confident_top1_agreement=confident_top1_agreement,
        confident_count=confident_count,
        total_positions=total_positions,
        repeat_4gram_ratio=repeat_4gram_ratio,
        failed_checks=failed_checks,
        metadata=metadata,
    )


def evaluate_logit_parity(
    ref_logits: Any,
    cand_logits: Any,
    *,
    generated_ids: Any = None,
    thresholds: ParityGateThresholds | None = None,
    ngram_n: int = 4,
    chunk_size: int = 128,
    metadata: dict[str, Any] | None = None,
) -> ParityGateReport:
    """Evaluate distributional parity KL(P_ref || P_cand) and agreement gates.

    Accepts both ``mlx.core.array`` (evaluated stably in FP32 via ``mx.logsumexp``)
    and ``numpy.ndarray`` (FP64) with shapes ``(V,)``, ``(T, V)``, or ``(B, T, V)``.
    """
    cfg = thresholds if thresholds is not None else ParityGateThresholds()
    kl_vals, agree_flags, conf_flags, backend, orig_shape = _compute_position_metrics(
        ref_logits,
        cand_logits,
        conf_threshold=cfg.conf_threshold,
        chunk_size=chunk_size,
    )
    repeat_ratio = _compute_repeat_ratio_from_arg(generated_ids, ngram_n=ngram_n)

    meta: dict[str, Any] = {
        "backend": backend,
        "shape": list(orig_shape),
        "ngram_n": int(ngram_n),
        "thresholds": cfg.to_dict(),
    }
    if metadata:
        meta.update(metadata)

    return _build_report_from_position_metrics(
        kl_vals,
        agree_flags,
        conf_flags,
        repeat_4gram_ratio=repeat_ratio,
        thresholds=cfg,
        metadata=meta,
    )


def _array_tree_nbytes(obj: Any) -> int:
    """Recursively sum `.nbytes` over nested MLX/NumPy arrays and containers."""
    if obj is None:
        return 0
    if _is_mlx_array(obj) or isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, (list, tuple)):
        return sum(_array_tree_nbytes(item) for item in obj)
    if isinstance(obj, dict):
        return sum(_array_tree_nbytes(item) for item in obj.values())
    return 0


def measure_kv_cache_bytes(cache: Any) -> tuple[int, int]:
    """Return ``(active_bytes, allocated_bytes)`` across a cache or layer list."""
    if cache is None:
        return 0, 0
    layers = cache if isinstance(cache, (list, tuple)) else [cache]
    active_total = 0
    alloc_total = 0
    for layer_cache in layers:
        if layer_cache is None:
            continue
        layer_alloc: int | None = None
        if hasattr(layer_cache, "nbytes"):
            try:
                layer_alloc = int(layer_cache.nbytes)
            except Exception:
                layer_alloc = None

        layer_active: int
        if hasattr(layer_cache, "active_nbytes"):
            layer_active = int(layer_cache.active_nbytes)
        elif hasattr(layer_cache, "keys_and_values") and callable(layer_cache.keys_and_values):
            is_empty = False
            if hasattr(layer_cache, "empty") and callable(layer_cache.empty):
                is_empty = bool(layer_cache.empty())
            elif getattr(layer_cache, "keys", None) is None:
                is_empty = True
            layer_active = 0 if is_empty else _array_tree_nbytes(layer_cache.keys_and_values())
        elif layer_alloc is not None:
            layer_active = layer_alloc
        elif hasattr(layer_cache, "state"):
            layer_active = _array_tree_nbytes(layer_cache.state)
        else:
            layer_active = 0

        if layer_alloc is None:
            layer_alloc = layer_active

        active_total += layer_active
        alloc_total += layer_alloc
    return active_total, alloc_total


def _get_eos_ids(tokenizer: Any) -> set[int]:
    eos: set[int] = set()
    eos_ids = getattr(tokenizer, "eos_token_ids", None)
    if eos_ids is not None:
        if isinstance(eos_ids, int):
            eos.add(int(eos_ids))
        else:
            for tid in eos_ids:
                if tid is not None:
                    eos.add(int(tid))
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        eos.add(int(eos_id))
    return eos


def _model_forward_logits(model: Any, input_ids_2d: Any, cache: Any) -> Any:
    out = model(input_ids_2d, cache=cache)
    if isinstance(out, tuple):
        out = out[0]
    return out


def _prefill_tokens(
    model: Any,
    prompt_ids: list[int],
    cache: Any,
    *,
    prefill_chunk_size: int | None = None,
) -> tuple[Any, float]:
    """Prefill prompt_ids into cache and return (last_step_logits_1d, prefill_ms)."""
    assert mx is not None
    if not prompt_ids:
        raise ValueError("Prompt must tokenize to at least 1 token")
    t0 = time.perf_counter()
    if prefill_chunk_size is None or prefill_chunk_size <= 0 or len(prompt_ids) <= prefill_chunk_size:
        x = mx.array([prompt_ids], dtype=mx.int32)
        logits = _model_forward_logits(model, x, cache)
    else:
        logits = None
        for i in range(0, len(prompt_ids), prefill_chunk_size):
            chunk = prompt_ids[i : i + prefill_chunk_size]
            x = mx.array([chunk], dtype=mx.int32)
            logits = _model_forward_logits(model, x, cache)
            mx.eval(logits[:, -1, :])
    assert logits is not None
    last_logit = logits[0, -1, :]
    mx.eval(last_logit)
    prefill_ms = (time.perf_counter() - t0) * 1000.0
    return last_logit, prefill_ms


def _run_greedy_sequence(
    model: Any,
    prompt_ids: list[int],
    cache: Any,
    *,
    max_new_tokens: int,
    eos_ids: set[int],
    stop_on_eos: bool,
    prefill_chunk_size: int | None = None,
) -> dict[str, Any]:
    """Run greedy decoding with cache, returning step logits, tokens, and timings."""
    assert mx is not None
    first_logit, prefill_ms = _prefill_tokens(
        model, prompt_ids, cache, prefill_chunk_size=prefill_chunk_size
    )
    step_logits = [first_logit]
    tok = int(mx.argmax(first_logit, axis=-1).item())
    gen_ids: list[int] = [tok]

    decode_steps = 0
    t_dec0 = time.perf_counter()
    if not (stop_on_eos and tok in eos_ids):
        for _ in range(1, max_new_tokens):
            logits = _model_forward_logits(model, mx.array([[tok]], dtype=mx.int32), cache)
            step_logit = logits[0, -1, :]
            mx.eval(step_logit)
            decode_steps += 1
            step_logits.append(step_logit)
            tok = int(mx.argmax(step_logit, axis=-1).item())
            gen_ids.append(tok)
            if stop_on_eos and tok in eos_ids:
                break
    decode_elapsed_s = time.perf_counter() - t_dec0
    active_bytes, alloc_bytes = measure_kv_cache_bytes(cache)
    stacked_logits = mx.stack(step_logits, axis=0)
    mx.eval(stacked_logits)

    decode_tok_s = (
        float(decode_steps / decode_elapsed_s)
        if decode_steps > 0 and decode_elapsed_s > 0.0
        else (1000.0 / prefill_ms if prefill_ms > 0.0 else 0.0)
    )
    return {
        "logits": stacked_logits,
        "token_ids": gen_ids,
        "prefill_ms": prefill_ms,
        "decode_steps": decode_steps,
        "decode_elapsed_s": decode_elapsed_s,
        "decode_tok_s": decode_tok_s,
        "active_kv_bytes": active_bytes,
        "allocated_kv_bytes": alloc_bytes,
    }


def _run_teacher_forced_sequence(
    model: Any,
    prompt_ids: list[int],
    forced_token_ids: list[int],
    cache: Any,
    *,
    prefill_chunk_size: int | None = None,
) -> dict[str, Any]:
    """Run teacher-forced step-by-step evaluation aligned to forced_token_ids."""
    assert mx is not None
    first_logit, prefill_ms = _prefill_tokens(
        model, prompt_ids, cache, prefill_chunk_size=prefill_chunk_size
    )
    step_logits = [first_logit]
    pred_ids = [int(mx.argmax(first_logit, axis=-1).item())]

    decode_steps = 0
    t_dec0 = time.perf_counter()
    for prev_tok in forced_token_ids[:-1]:
        logits = _model_forward_logits(model, mx.array([[prev_tok]], dtype=mx.int32), cache)
        step_logit = logits[0, -1, :]
        mx.eval(step_logit)
        decode_steps += 1
        step_logits.append(step_logit)
        pred_ids.append(int(mx.argmax(step_logit, axis=-1).item()))
    decode_elapsed_s = time.perf_counter() - t_dec0
    active_bytes, alloc_bytes = measure_kv_cache_bytes(cache)
    stacked_logits = mx.stack(step_logits, axis=0)
    mx.eval(stacked_logits)

    decode_tok_s = (
        float(decode_steps / decode_elapsed_s)
        if decode_steps > 0 and decode_elapsed_s > 0.0
        else (1000.0 / prefill_ms if prefill_ms > 0.0 else 0.0)
    )
    return {
        "logits": stacked_logits,
        "token_ids": pred_ids,
        "prefill_ms": prefill_ms,
        "decode_steps": decode_steps,
        "decode_elapsed_s": decode_elapsed_s,
        "decode_tok_s": decode_tok_s,
        "active_kv_bytes": active_bytes,
        "allocated_kv_bytes": alloc_bytes,
    }


def evaluate_kv_cache_parity(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    ref_cache_factory: Callable[[], Any],
    cand_cache_factory: Callable[[], Any],
    max_new_tokens: int = 32,
    thresholds: ParityGateThresholds | None = None,
    decode_mode: str = "teacher_forced",
    stop_on_eos: bool = True,
    prefill_chunk_size: int | None = None,
) -> dict[str, Any]:
    """End-to-end MLX KV cache parity harness.

    Runs each prompt through ``ref_cache_factory()`` and ``cand_cache_factory()``,
    collects step-by-step logits, measures active/allocated KV bytes, compression
    ratio, prefill latency, and decode tok/s, evaluates ``evaluate_logit_parity``,
    and returns a structured JSON-serializable verdict.

    ``decode_mode``:
      - ``"teacher_forced"`` (default): reference runs greedy; candidate is
        teacher-forced on reference tokens for exact prefix-aligned KL parity.
      - ``"greedy"``: both reference and candidate run free-running greedy decode.
      - ``"both"``: teacher-forced logits for exact prefix-aligned KL/top1 PLUS
        a free-running candidate greedy pass for autoregressive repetition &
        exact-match verification.
    """
    if mx is None:
        raise RuntimeError("mlx is required to run evaluate_kv_cache_parity")
    if not prompts:
        raise ValueError("prompts must be non-empty")
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    if decode_mode not in ("teacher_forced", "greedy", "both"):
        raise ValueError(f"Unsupported decode_mode={decode_mode!r}")

    cfg = thresholds if thresholds is not None else ParityGateThresholds()
    eos_ids = _get_eos_ids(tokenizer)

    all_kl: list[np.ndarray] = []
    all_agree: list[np.ndarray] = []
    all_conf: list[np.ndarray] = []
    cand_rep_sequences: list[list[int]] = []
    per_prompt_rows: list[dict[str, Any]] = []

    ref_active_list: list[int] = []
    cand_active_list: list[int] = []
    ref_alloc_list: list[int] = []
    cand_alloc_list: list[int] = []
    ref_prefill_ms_list: list[float] = []
    cand_prefill_ms_list: list[float] = []
    ref_decode_steps_total = 0
    ref_decode_s_total = 0.0
    cand_decode_steps_total = 0
    cand_decode_s_total = 0.0
    free_exact_matches = 0

    for idx, prompt in enumerate(prompts):
        prompt_ids = [int(t) for t in tokenizer.encode(prompt)]
        ref_cache = ref_cache_factory()
        ref_run = _run_greedy_sequence(
            model,
            prompt_ids,
            ref_cache,
            max_new_tokens=max_new_tokens,
            eos_ids=eos_ids,
            stop_on_eos=stop_on_eos,
            prefill_chunk_size=prefill_chunk_size,
        )

        cand_cache = cand_cache_factory()
        if decode_mode in ("teacher_forced", "both"):
            cand_run = _run_teacher_forced_sequence(
                model,
                prompt_ids,
                ref_run["token_ids"],
                cand_cache,
                prefill_chunk_size=prefill_chunk_size,
            )
            ref_logits_cmp = ref_run["logits"]
            cand_logits_cmp = cand_run["logits"]
        else:
            cand_run = _run_greedy_sequence(
                model,
                prompt_ids,
                cand_cache,
                max_new_tokens=len(ref_run["token_ids"]),
                eos_ids=eos_ids,
                stop_on_eos=stop_on_eos,
                prefill_chunk_size=prefill_chunk_size,
            )
            common_len = min(int(ref_run["logits"].shape[0]), int(cand_run["logits"].shape[0]))
            ref_logits_cmp = ref_run["logits"][:common_len]
            cand_logits_cmp = cand_run["logits"][:common_len]

        free_run: dict[str, Any] | None = None
        if decode_mode == "both":
            free_cache = cand_cache_factory()
            free_run = _run_greedy_sequence(
                model,
                prompt_ids,
                free_cache,
                max_new_tokens=max_new_tokens,
                eos_ids=eos_ids,
                stop_on_eos=stop_on_eos,
                prefill_chunk_size=prefill_chunk_size,
            )
            rep_seq = free_run["token_ids"]
            if free_run["token_ids"] == ref_run["token_ids"]:
                free_exact_matches += 1
        else:
            rep_seq = cand_run["token_ids"]
            if cand_run["token_ids"] == ref_run["token_ids"]:
                free_exact_matches += 1

        cand_rep_sequences.append(rep_seq)

        # Compute per-position parity once per prompt and build per-prompt report cleanly.
        kl_p, agree_p, conf_p, p_backend, p_shape = _compute_position_metrics(
            ref_logits_cmp,
            cand_logits_cmp,
            conf_threshold=cfg.conf_threshold,
        )
        prompt_report = _build_report_from_position_metrics(
            kl_p,
            agree_p,
            conf_p,
            repeat_4gram_ratio=_compute_repeat_ratio_from_arg(rep_seq, ngram_n=4),
            thresholds=cfg,
            metadata={
                "backend": p_backend,
                "shape": list(p_shape),
                "ngram_n": 4,
                "prompt_index": idx,
                "decode_mode": decode_mode,
                "thresholds": cfg.to_dict(),
            },
        )
        all_kl.append(kl_p)
        all_agree.append(agree_p)
        all_conf.append(conf_p)

        ref_act = int(ref_run["active_kv_bytes"])
        cand_act = int(cand_run["active_kv_bytes"])
        ref_alloc = int(ref_run["allocated_kv_bytes"])
        cand_alloc = int(cand_run["allocated_kv_bytes"])
        ref_active_list.append(ref_act)
        cand_active_list.append(cand_act)
        ref_alloc_list.append(ref_alloc)
        cand_alloc_list.append(cand_alloc)
        ref_prefill_ms_list.append(float(ref_run["prefill_ms"]))
        cand_prefill_ms_list.append(float(cand_run["prefill_ms"]))

        ref_decode_steps_total += int(ref_run["decode_steps"])
        ref_decode_s_total += float(ref_run["decode_elapsed_s"])
        cand_decode_steps_total += int(cand_run["decode_steps"])
        cand_decode_s_total += float(cand_run["decode_elapsed_s"])

        comp_ratio = (float(ref_act) / float(cand_act)) if cand_act > 0 else 1.0
        ref_text = tokenizer.decode(ref_run["token_ids"]) if hasattr(tokenizer, "decode") else ""
        cand_text_ids = free_run["token_ids"] if free_run is not None else cand_run["token_ids"]
        cand_text = tokenizer.decode(cand_text_ids) if hasattr(tokenizer, "decode") else ""

        row: dict[str, Any] = {
            "prompt_index": idx,
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(ref_run["token_ids"]),
            "ref_active_kv_bytes": ref_act,
            "cand_active_kv_bytes": cand_act,
            "ref_allocated_kv_bytes": ref_alloc,
            "cand_allocated_kv_bytes": cand_alloc,
            "compression_ratio": comp_ratio,
            "ref_prefill_ms": float(ref_run["prefill_ms"]),
            "cand_prefill_ms": float(cand_run["prefill_ms"]),
            "ref_decode_tok_s": float(ref_run["decode_tok_s"]),
            "cand_decode_tok_s": float(cand_run["decode_tok_s"]),
            "report": prompt_report.to_dict(),
            "ref_text": ref_text,
            "cand_text": cand_text,
            "exact_token_match": bool(cand_text_ids == ref_run["token_ids"]),
        }
        if free_run is not None:
            row["free_greedy_tokens"] = len(free_run["token_ids"])
            row["free_greedy_decode_tok_s"] = float(free_run["decode_tok_s"])
        per_prompt_rows.append(row)

    agg_kl = np.concatenate(all_kl, axis=0)
    agg_agree = np.concatenate(all_agree, axis=0)
    agg_conf = np.concatenate(all_conf, axis=0)
    agg_repeat = compute_corpus_ngram_repetition(cand_rep_sequences, n=4)

    agg_report = _build_report_from_position_metrics(
        agg_kl,
        agg_agree,
        agg_conf,
        repeat_4gram_ratio=agg_repeat,
        thresholds=cfg,
        metadata={
            "backend": "mlx",
            "decode_mode": decode_mode,
            "num_prompts": len(prompts),
            "max_new_tokens": int(max_new_tokens),
            "prefill_chunk_size": prefill_chunk_size,
            "thresholds": cfg.to_dict(),
        },
    )

    ref_act_sum = sum(ref_active_list)
    cand_act_sum = sum(cand_active_list)
    ref_alloc_sum = sum(ref_alloc_list)
    cand_alloc_sum = sum(cand_alloc_list)
    compression_ratio = (float(ref_act_sum) / float(cand_act_sum)) if cand_act_sum > 0 else 1.0
    alloc_compression_ratio = (
        float(ref_alloc_sum) / float(cand_alloc_sum) if cand_alloc_sum > 0 else 1.0
    )

    ref_tok_s = (
        float(ref_decode_steps_total / ref_decode_s_total)
        if ref_decode_steps_total > 0 and ref_decode_s_total > 0.0
        else float(np.mean([r["ref_decode_tok_s"] for r in per_prompt_rows]))
    )
    cand_tok_s = (
        float(cand_decode_steps_total / cand_decode_s_total)
        if cand_decode_steps_total > 0 and cand_decode_s_total > 0.0
        else float(np.mean([r["cand_decode_tok_s"] for r in per_prompt_rows]))
    )
    decode_speedup = (cand_tok_s / ref_tok_s) if ref_tok_s > 0.0 else 0.0

    return {
        "passed": agg_report.passed,
        "report": agg_report.to_dict(),
        "decode_mode": decode_mode,
        "num_prompts": len(prompts),
        "max_new_tokens": int(max_new_tokens),
        "exact_prompt_match_rate": float(free_exact_matches / len(prompts)),
        "kv_memory": {
            "ref_active_bytes_mean": float(np.mean(ref_active_list)),
            "cand_active_bytes_mean": float(np.mean(cand_active_list)),
            "ref_active_bytes_max": int(max(ref_active_list)),
            "cand_active_bytes_max": int(max(cand_active_list)),
            "ref_allocated_bytes_mean": float(np.mean(ref_alloc_list)),
            "cand_allocated_bytes_mean": float(np.mean(cand_alloc_list)),
            "compression_ratio": compression_ratio,
            "allocated_compression_ratio": alloc_compression_ratio,
        },
        "throughput": {
            "ref_decode_tok_s": ref_tok_s,
            "cand_decode_tok_s": cand_tok_s,
            "decode_speedup": decode_speedup,
            "ref_prefill_ms_mean": float(np.mean(ref_prefill_ms_list)),
            "cand_prefill_ms_mean": float(np.mean(cand_prefill_ms_list)),
            "ref_decode_steps": int(ref_decode_steps_total),
            "cand_decode_steps": int(cand_decode_steps_total),
        },
        "per_prompt": per_prompt_rows,
    }


def _build_exact_length_boundary_prompt(
    tokenizer: Any,
    *,
    target_length: int,
    needle: str,
) -> tuple[str, list[int]]:
    """Construct a needle prompt whose tokenizer.encode(prompt) has exact length target_length."""
    prefix = f"Record KEY: The verification code is {needle}."
    suffix = "\nQuestion: What is the verification code? Reply with only the code.\nAnswer:"
    base_ids = [int(t) for t in tokenizer.encode(prefix + suffix)]
    if len(base_ids) > target_length:
        # Compact fallback if target_length is very small.
        prefix = f"Code={needle}."
        suffix = " Repeat code:"
        base_ids = [int(t) for t in tokenizer.encode(prefix + suffix)]
    if len(base_ids) > target_length:
        raise ValueError(
            f"target_length={target_length} is shorter than minimum needle prompt "
            f"({len(base_ids)} tokens)"
        )
    if len(base_ids) == target_length:
        return prefix + suffix, base_ids

    # Candidate filler units — neutral log words/punctuation that rarely merge across BPE.
    word_units = (" log", " ok", " pad", " tag", " item", " note", " data", " line", " ref", " sec")
    fine_units = (
        " log",
        " ok",
        " .",
        " ,",
        " ;",
        " -",
        " 0",
        " 1",
        " a",
        " x",
        " pad",
        " ref",
        "\n",
    )

    pieces: list[str] = []

    def _encode_cur(extra: str = "") -> list[int]:
        text = prefix + "".join(pieces) + extra + suffix
        return [int(t) for t in tokenizer.encode(text)]

    cur_ids = _encode_cur()
    # Coarse fill while far below target_length.
    step_idx = 0
    max_iters = max(256, target_length * 8)
    while len(cur_ids) < target_length and step_idx < max_iters:
        remaining = target_length - len(cur_ids)
        if remaining > 6:
            unit = word_units[step_idx % len(word_units)]
            cand_ids = _encode_cur(unit)
            if len(cand_ids) <= target_length:
                pieces.append(unit)
                cur_ids = cand_ids
                step_idx += 1
                continue

        # Fine single-token matching near target_length.
        matched_exact = False
        best_unit: str | None = None
        best_ids: list[int] | None = None
        best_delta = -1
        for unit in fine_units:
            cand_ids = _encode_cur(unit)
            delta = len(cand_ids) - len(cur_ids)
            if len(cand_ids) == target_length:
                pieces.append(unit)
                cur_ids = cand_ids
                matched_exact = True
                break
            if 0 < delta <= remaining and delta > best_delta:
                best_delta = delta
                best_unit = unit
                best_ids = cand_ids
        if matched_exact:
            break
        if best_unit is not None and best_ids is not None:
            pieces.append(best_unit)
            cur_ids = best_ids
        else:
            # Backtrack one piece and try a different neutral separator to break any BPE merge.
            if pieces:
                pieces.pop()
                cur_ids = _encode_cur()
                alt = fine_units[(step_idx + 3) % len(fine_units)]
                cand_ids = _encode_cur(alt)
                if len(cand_ids) <= target_length and len(cand_ids) > len(cur_ids):
                    pieces.append(alt)
                    cur_ids = cand_ids
                else:
                    break
            else:
                break
        step_idx += 1

    final_prompt = prefix + "".join(pieces) + suffix
    final_ids = [int(t) for t in tokenizer.encode(final_prompt)]
    if len(final_ids) != target_length:
        raise RuntimeError(
            f"Failed to match exact token length {target_length}; got {len(final_ids)}"
        )
    return final_prompt, final_ids


def build_boundary_needle_cases(
    tokenizer: Any,
    *,
    chunk_size: int = 64,
    boundary_lengths: Sequence[int] = (55, 63, 64, 65),
    record_counts: Sequence[int] = (0, 4, 32),
) -> list[dict[str, Any]]:
    """Build chunk-boundary length and start/middle/end needle retrieval cases.

    Generates two complementary diagnostic families:
    1. ``boundary_length``: prompts whose exact tokenized length equals each
       length in ``boundary_lengths`` (default 55, 63, 64, 65 around chunk_size=64)
       to catch chunk-boundary clipping, RoPE offset, and early-termination bugs.
    2. ``positional_needle``: structured record logs with ``record_counts``
       distractors placing the needle at ``start``, ``middle``, and ``end``
       (or ``only`` when ``record_count == 0``).
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    cases: list[dict[str, Any]] = []
    needle_cursor = 0

    def _next_needle() -> str:
        nonlocal needle_cursor
        tok = _NEEDLE_TOKENS[needle_cursor % len(_NEEDLE_TOKENS)]
        if needle_cursor >= len(_NEEDLE_TOKENS):
            tok = f"{tok}-{needle_cursor}"
        needle_cursor += 1
        return tok

    # 1. Exact chunk-boundary length cases.
    for target_len in boundary_lengths:
        tlen = int(target_len)
        needle = _next_needle()
        prompt, token_ids = _build_exact_length_boundary_prompt(
            tokenizer,
            target_length=tlen,
            needle=needle,
        )
        cases.append(
            {
                "case_id": f"boundary_len_{tlen}",
                "category": "boundary_length",
                "prompt": prompt,
                "token_ids": token_ids,
                "token_length": len(token_ids),
                "target_length": tlen,
                "chunk_size": int(chunk_size),
                "chunk_remainder": int(len(token_ids) % chunk_size),
                "record_count": 0,
                "needle_position": "start",
                "expected_needle": needle,
            }
        )

    # 2. Positional needle retrieval cases across record_counts (start / middle / end).
    for count in record_counts:
        rc = int(count)
        if rc < 0:
            raise ValueError(f"record_count must be >= 0, got {rc}")
        positions: tuple[str, ...] = ("only",) if rc == 0 else ("start", "middle", "end")
        for pos in positions:
            needle = _next_needle()
            distractors = [
                f"Record {j:03d}: sensor_{j:03d} status nominal reading {1000 + j * 17}.\n"
                for j in range(rc)
            ]
            needle_line = f"Record KEY: The verification code is {needle}.\n"
            if pos in ("only", "start"):
                lines = [needle_line, *distractors]
            elif pos == "middle":
                mid = rc // 2
                lines = [*distractors[:mid], needle_line, *distractors[mid:]]
            else:
                lines = [*distractors, needle_line]

            prompt = (
                "System telemetry log:\n"
                + "".join(lines)
                + "Question: What is the verification code? Reply with only the code.\nAnswer:"
            )
            token_ids = [int(t) for t in tokenizer.encode(prompt)]
            cases.append(
                {
                    "case_id": f"needle_rc{rc}_{pos}",
                    "category": "positional_needle",
                    "prompt": prompt,
                    "token_ids": token_ids,
                    "token_length": len(token_ids),
                    "target_length": None,
                    "chunk_size": int(chunk_size),
                    "chunk_remainder": int(len(token_ids) % chunk_size),
                    "record_count": rc,
                    "needle_position": pos,
                    "expected_needle": needle,
                }
            )

    return cases


def _invoke_generate_fn(generate_fn: Callable[..., Any], prompt: str, max_new_tokens: int) -> tuple[str, list[int] | None]:
    """Call generate_fn flexibly with or without max_new_tokens kwarg."""
    accepts_max_new = False
    try:
        sig = inspect.signature(generate_fn)
        for name, param in sig.parameters.items():
            if name == "max_new_tokens" or param.kind == inspect.Parameter.VAR_KEYWORD:
                accepts_max_new = True
                break
    except (TypeError, ValueError):
        accepts_max_new = False

    res = generate_fn(prompt, max_new_tokens=max_new_tokens) if accepts_max_new else generate_fn(prompt)
    if isinstance(res, dict):
        text = str(res.get("text", ""))
        raw_ids = res.get("token_ids")
        tok_ids = [int(t) for t in raw_ids] if raw_ids is not None else None
        return text, tok_ids
    return str(res), None


def run_boundary_needle_suite(
    generate_fn: Callable[..., Any],
    tokenizer: Any,
    *,
    cases: Sequence[dict[str, Any]] | None = None,
    chunk_size: int = 64,
    boundary_lengths: Sequence[int] = (55, 63, 64, 65),
    record_counts: Sequence[int] = (0, 4, 32),
    max_new_tokens: int = 24,
    case_insensitive: bool = True,
) -> dict[str, Any]:
    """Run the chunk-boundary and positional needle retrieval diagnostic suite."""
    eval_cases = (
        list(cases)
        if cases is not None
        else build_boundary_needle_cases(
            tokenizer,
            chunk_size=chunk_size,
            boundary_lengths=boundary_lengths,
            record_counts=record_counts,
        )
    )
    if not eval_cases:
        raise ValueError("Boundary needle suite requires at least one case")

    results: list[dict[str, Any]] = []
    failed_case_ids: list[str] = []
    early_terminations = 0
    by_position_counts: dict[str, list[bool]] = {}
    by_boundary_len: dict[str, dict[str, Any]] = {}

    for case in eval_cases:
        t0 = time.perf_counter()
        output_text, out_ids = _invoke_generate_fn(generate_fn, case["prompt"], max_new_tokens)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if out_ids is None:
            out_ids = [int(t) for t in tokenizer.encode(output_text)] if output_text else []

        empty_output = len(output_text.strip()) == 0
        if empty_output:
            early_terminations += 1

        expected = str(case["expected_needle"])
        if case_insensitive:
            matched = expected.lower() in output_text.lower()
        else:
            matched = expected in output_text

        case_passed = matched and (not empty_output)
        if not case_passed:
            failed_case_ids.append(str(case["case_id"]))

        rep_ratio = compute_ngram_repetition(out_ids, n=4)
        pos = str(case["needle_position"])
        by_position_counts.setdefault(pos, []).append(case_passed)

        row = {
            "case_id": case["case_id"],
            "category": case["category"],
            "token_length": int(case["token_length"]),
            "target_length": case.get("target_length"),
            "chunk_size": int(case["chunk_size"]),
            "chunk_remainder": int(case["chunk_remainder"]),
            "record_count": int(case["record_count"]),
            "needle_position": pos,
            "expected_needle": expected,
            "output_text": output_text,
            "output_tokens": len(out_ids),
            "empty_output": empty_output,
            "matched": matched,
            "passed": case_passed,
            "repeat_4gram_ratio": rep_ratio,
            "latency_ms": latency_ms,
        }
        results.append(row)

        if case["category"] == "boundary_length" and case.get("target_length") is not None:
            by_boundary_len[str(case["target_length"])] = {
                "passed": case_passed,
                "matched": matched,
                "empty_output": empty_output,
                "token_length": int(case["token_length"]),
                "chunk_remainder": int(case["chunk_remainder"]),
                "output_text": output_text,
            }

    total_cases = len(results)
    passed_cases = sum(1 for r in results if r["passed"])
    boundary_rows = [r for r in results if r["category"] == "boundary_length"]
    positional_rows = [r for r in results if r["category"] == "positional_needle"]

    boundary_acc = (
        float(sum(1 for r in boundary_rows if r["passed"]) / len(boundary_rows))
        if boundary_rows
        else 1.0
    )
    positional_acc = (
        float(sum(1 for r in positional_rows if r["passed"]) / len(positional_rows))
        if positional_rows
        else 1.0
    )
    by_position = {
        pos: {
            "passed": sum(1 for v in vals if v),
            "total": len(vals),
            "accuracy": float(sum(1 for v in vals if v) / len(vals)),
        }
        for pos, vals in by_position_counts.items()
    }

    return {
        "passed": len(failed_case_ids) == 0,
        "total_cases": total_cases,
        "passed_cases": passed_cases,
        "accuracy": float(passed_cases / total_cases),
        "boundary_accuracy": boundary_acc,
        "positional_accuracy": positional_acc,
        "early_terminations": early_terminations,
        "failed_case_ids": failed_case_ids,
        "by_position": by_position,
        "by_boundary_length": by_boundary_len,
        "cases": results,
    }


def resolve_cached_model_path(model_id_or_path: str) -> str:
    """Resolve a HuggingFace model ID to its local cached snapshot if available."""
    expanded = os.path.expanduser(model_id_or_path)
    if os.path.exists(expanded):
        return expanded
    if "/" in model_id_or_path:
        hub_dir = os.path.expanduser("~/.cache/huggingface/hub")
        cache_name = "models--" + model_id_or_path.replace("/", "--")
        snaps = sorted(glob.glob(os.path.join(hub_dir, cache_name, "snapshots", "*")))
        for snap in reversed(snaps):
            if os.path.isdir(snap):
                return snap
    return model_id_or_path


def make_kv_cache_factory(
    model: Any,
    mode: str,
    *,
    default_group_size: int = 64,
    default_rotating_max_size: int = 128,
    default_rotating_keep: int = 4,
) -> Callable[[], list[Any]]:
    """Create a zero-arg per-prompt KV cache factory for standard mlx_lm cache modes.

    Supported mode strings:
      - ``"fp16"`` / ``"bf16"`` / ``"raw"``: standard ``KVCache``
      - ``"q8"`` / ``"q4"`` / ``"q2"`` (optional ``:g32`` or ``:g64``): ``QuantizedKVCache``
      - ``"rotating"`` (optional ``:<max_size>`` or ``:<max_size>:<keep>``): ``RotatingKVCache``
    """
    from mlx_lm.models.cache import KVCache, QuantizedKVCache, RotatingKVCache

    num_layers = len(model.layers)
    spec = mode.strip().lower()
    if spec in ("fp16", "bf16", "raw", "kv", "baseline"):
        return lambda: [KVCache() for _ in range(num_layers)]

    if spec.startswith("q"):
        parts = spec.split(":")
        bits = int(parts[0][1:])
        group_size = default_group_size
        if len(parts) > 1:
            g_part = parts[1].lstrip("g")
            group_size = int(g_part)
        return lambda: [QuantizedKVCache(group_size=group_size, bits=bits) for _ in range(num_layers)]

    if spec.startswith("rotating"):
        parts = spec.split(":")
        max_size = int(parts[1]) if len(parts) > 1 else default_rotating_max_size
        keep = int(parts[2]) if len(parts) > 2 else default_rotating_keep
        return lambda: [RotatingKVCache(max_size=max_size, keep=keep) for _ in range(num_layers)]

    raise ValueError(
        f"Unknown KV mode {mode!r}. Expected fp16, q8[:g64], q4[:g64], q2[:g64], or rotating[:max_size[:keep]]."
    )


def make_mlx_generate_fn(
    model: Any,
    tokenizer: Any,
    cache_factory: Callable[[], Any],
    *,
    prefill_chunk_size: int | None = None,
) -> Callable[[str, int], dict[str, Any]]:
    """Build a greedy MLX generate_fn compatible with ``run_boundary_needle_suite``."""
    eos_ids = _get_eos_ids(tokenizer)

    def _generate(prompt: str, max_new_tokens: int = 24) -> dict[str, Any]:
        prompt_ids = [int(t) for t in tokenizer.encode(prompt)]
        cache = cache_factory()
        run = _run_greedy_sequence(
            model,
            prompt_ids,
            cache,
            max_new_tokens=max_new_tokens,
            eos_ids=eos_ids,
            stop_on_eos=True,
            prefill_chunk_size=prefill_chunk_size,
        )
        out_ids = [t for t in run["token_ids"] if t not in eos_ids]
        return {
            "text": tokenizer.decode(out_ids),
            "token_ids": out_ids,
        }

    return _generate


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m inkling_lab.parity_gate",
        description=(
            "MLX + NumPy Logit Parity Gate (epsilon_A) & Chunk-Boundary Needle "
            "Diagnostic Suite for validating KV cache modes."
        ),
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_ID,
        help=f"Local model path or HuggingFace repo ID (default: {DEFAULT_MODEL_ID}).",
    )
    parser.add_argument(
        "--kv-modes",
        type=str,
        default="fp16,q8,q4",
        help=(
            "Comma-separated KV cache modes to benchmark. The first mode is the "
            "reference baseline (default: fp16,q8,q4; also supports rotating:64)."
        ),
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=32,
        help="Maximum decode tokens per prompt for logit parity (default: 32).",
    )
    parser.add_argument(
        "--decode-mode",
        type=str,
        choices=("teacher_forced", "greedy", "both"),
        default="both",
        help="Parity decode alignment mode (default: both).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=64,
        help="Prefill chunk size for boundary needle diagnostics (default: 64).",
    )
    parser.add_argument(
        "--skip-needle-suite",
        action="store_true",
        help="Skip the chunk-boundary needle diagnostic suite.",
    )
    parser.add_argument(
        "--kl-max",
        type=float,
        default=ParityGateThresholds.kl_max,
        help=f"Max allowed mean KL divergence in nats (default: {ParityGateThresholds.kl_max}).",
    )
    parser.add_argument(
        "--top1-min",
        type=float,
        default=ParityGateThresholds.top1_min,
        help=f"Min allowed top-1 agreement (default: {ParityGateThresholds.top1_min}).",
    )
    parser.add_argument(
        "--conf-top1-min",
        type=float,
        default=ParityGateThresholds.conf_top1_min,
        help=f"Min allowed confident top-1 agreement (default: {ParityGateThresholds.conf_top1_min}).",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=ParityGateThresholds.conf_threshold,
        help=f"Confidence threshold max(P_ref) (default: {ParityGateThresholds.conf_threshold}).",
    )
    parser.add_argument(
        "--max-repeat-4gram",
        type=float,
        default=ParityGateThresholds.max_repeat_4gram,
        help=f"Max allowed 4-gram repetition ratio (default: {ParityGateThresholds.max_repeat_4gram}).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output JSON path to write structured benchmark results.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if mx is None:
        raise RuntimeError("mlx is required to run the parity_gate CLI")
    import mlx_lm

    modes = [m.strip() for m in args.kv_modes.split(",") if m.strip()]
    if not modes:
        raise ValueError("--kv-modes must contain at least one KV mode")

    thresholds = ParityGateThresholds(
        kl_max=args.kl_max,
        top1_min=args.top1_min,
        conf_top1_min=args.conf_top1_min,
        conf_threshold=args.conf_threshold,
        max_repeat_4gram=args.max_repeat_4gram,
    )

    resolved_model = resolve_cached_model_path(args.model)
    t_load0 = time.perf_counter()
    model, tokenizer = mlx_lm.load(resolved_model)
    load_s = time.perf_counter() - t_load0

    ref_mode = modes[0]
    ref_factory = make_kv_cache_factory(model, ref_mode)

    kv_results: dict[str, Any] = {}
    for mode in modes:
        cand_factory = make_kv_cache_factory(model, mode)
        kv_results[mode] = evaluate_kv_cache_parity(
            model,
            tokenizer,
            DEFAULT_PARITY_PROMPTS,
            ref_cache_factory=ref_factory,
            cand_cache_factory=cand_factory,
            max_new_tokens=args.max_new_tokens,
            thresholds=thresholds,
            decode_mode=args.decode_mode,
        )

    needle_results: dict[str, Any] | None = None
    if not args.skip_needle_suite:
        needle_results = {}
        boundary_cases = build_boundary_needle_cases(
            tokenizer,
            chunk_size=args.chunk_size,
            boundary_lengths=(55, 63, 64, 65),
            record_counts=(0, 4, 32),
        )
        for mode in modes:
            mode_factory = make_kv_cache_factory(model, mode)
            gen_fn = make_mlx_generate_fn(
                model,
                tokenizer,
                mode_factory,
                prefill_chunk_size=args.chunk_size,
            )
            needle_results[mode] = run_boundary_needle_suite(
                gen_fn,
                tokenizer,
                cases=boundary_cases,
                chunk_size=args.chunk_size,
                max_new_tokens=24,
            )

    payload: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_requested": args.model,
        "model_resolved": resolved_model,
        "model_load_seconds": round(load_s, 4),
        "mlx_version": str(mx.__version__),
        "mlx_lm_version": str(mlx_lm.__version__),
        "device": str(mx.default_device()),
        "active_memory_mb": round(mx.get_active_memory() / 1e6, 2),
        "peak_memory_mb": round(mx.get_peak_memory() / 1e6, 2),
        "reference_mode": ref_mode,
        "kv_modes": modes,
        "max_new_tokens": int(args.max_new_tokens),
        "decode_mode": args.decode_mode,
        "thresholds": thresholds.to_dict(),
        "kv_parity": kv_results,
        "boundary_needle_suite": needle_results,
    }

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(_to_json_safe(payload), indent=2) + "\n", encoding="utf-8")

    # Compact summary to stdout
    summary_lines = [
        f"Model: {args.model} ({payload['device']}, load={load_s:.2f}s, peak={payload['peak_memory_mb']:.1f} MB)",
        f"Reference KV mode: {ref_mode} | decode_mode={args.decode_mode} | max_new_tokens={args.max_new_tokens}",
    ]
    for mode in modes:
        res = kv_results[mode]
        rep = res["report"]
        mem = res["kv_memory"]
        thr = res["throughput"]
        status = "PASS" if res["passed"] else "FAIL"
        summary_lines.append(
            f"  [{status}] {mode:12s} | mean_kl={rep['mean_kl_nats']:.6f} | p95_kl={rep['p95_kl_nats']:.6f} "
            f"| top1={rep['top1_agreement']:.4f} | conf_top1={rep['confident_top1_agreement']:.4f} "
            f"| rep4={rep['repeat_4gram_ratio']:.4f} | comp={mem['compression_ratio']:.2f}x "
            f"| tok/s={thr['cand_decode_tok_s']:.1f}"
        )
    if needle_results is not None:
        summary_lines.append(f"Boundary Needle Suite (chunk_size={args.chunk_size}):")
        for mode in modes:
            nr = needle_results[mode]
            status = "PASS" if nr["passed"] else "FAIL"
            summary_lines.append(
                f"  [{status}] {mode:12s} | acc={nr['passed_cases']}/{nr['total_cases']} ({nr['accuracy']:.2%}) "
                f"| boundary={nr['boundary_accuracy']:.2%} | pos={nr['positional_accuracy']:.2%} "
                f"| early_term={nr['early_terminations']}"
            )
    if args.out:
        summary_lines.append(f"Saved JSON report to: {args.out}")
    print("\n".join(summary_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
