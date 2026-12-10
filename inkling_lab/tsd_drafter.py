"""Shallow 3-5 Layer Non-Looped TSD Block Drafter + MoE-Spec L=16..32 Verification (MLX).

Track V3 — 100% Local Single-Mac Single-Stream Speed Architecture for Apple Silicon
(M5 Max 128 GB & Eco-48 GB M4 Pro):

Design lessons distilled directly from empirical M5 Max silicon benchmarks:
  1. From R2 (`rd_2026_12_10_radical.json`, Basil-1B-TSD):
     - On-policy Temporal Self-Distillation (`KL(p_early || stop_grad(p_commit))`)
       sharpens step-0 parallel confidence from pure mask tokens (`18-35%` of L=32
       at `H <= 0.15`, `43-51%` at `H <= 0.80` -> `TPF = 5.2-6.9` even standalone).
     - However, 29 sequential looped layers hit a `15.0-15.6 ms` B=1 floor, and Q4
       dequantization at `B >= 4` (`128+` tokens/fwd) was 20-66% SLOWER than BF16
       while destroying coding accuracy (`4/4 -> 0/4`).
     - Therefore this drafter is strictly **shallow & non-looped (3-5 layers)** and
       defaults to **BF16/FP32** (`2-4 ms` draft pass vs Basil 15 ms floor).
     - Entropy computation runs strictly in **FP32** with exact `0 * log(0) = 0`
       masking, permanently eliminating R2 PyTorch-MPS BF16 `0 * -inf` underflow
       (`H0 = 0.0` blind parallel commit corruption).
  2. From MoE-Spec (`rd_2026_12_10_moespec.json`, arXiv:2602.16052):
     - Verifying longer blocks `L in {16, 24, 32}` (instead of `L=8`) unlocks
       Apple M5 NAX grouped `gather_qmm` where latency scales linearly with the
       unique expert budget `B_exp` under `prob_sum + substitution` ParityGate
       (`KL <= 0.013`, `Top-1 >= 99.0%` on 256E+shared Qwen3.6/4-35B-A3B).
  3. Runs cleanly on both `mlx.core.cpu` (for isolated unit/convergence tests)
     and `mlx.core.gpu`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

import mlx.core as mx
from mlx import nn

from .moespec import MoESpecConfig, apply_moespec_budget
from .parity_gate import ParityGateReport, ParityGateThresholds, evaluate_logit_parity


_NEG_INF_MASK_VAL = -1e9
_LOG_PROB_FLOOR = -1e9
_MIN_SHALLOW_LAYERS = 3
_MAX_SHALLOW_LAYERS = 5


def _resolve_dtype(name: str) -> mx.Dtype:
    mapping = {
        "bfloat16": mx.bfloat16,
        "bf16": mx.bfloat16,
        "float16": mx.float16,
        "fp16": mx.float16,
        "float32": mx.float32,
        "fp32": mx.float32,
    }
    key = name.strip().lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype {name!r}; expected one of {sorted(mapping)}")
    return mapping[key]


@dataclass(frozen=True)
class TSDDrafterConfig:
    """Configuration for `ShallowTSDBlockDrafter` (3-5 non-looped layers, L=16..32)."""

    target_hidden_size: int = 2048
    draft_hidden_size: int = 2048
    intermediate_size: int = 5632
    vocab_size: int = 151936
    num_layers: int = 4
    num_heads: int = 16
    num_kv_heads: int = 4
    head_dim: int = 128
    num_taps: int = 4
    supported_block_sizes: tuple[int, ...] = (16, 24, 32)
    max_block_size: int = 32
    default_block_size: int = 24
    mask_token_id: int = 0
    attention_mode: str = "block_bidirectional"  # "block_bidirectional" | "causal"
    rms_norm_eps: float = 1e-6
    rope_theta: float = 100000.0
    use_qk_norm: bool = True
    tie_target_lm_head: bool = False
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        if not (_MIN_SHALLOW_LAYERS <= self.num_layers <= _MAX_SHALLOW_LAYERS):
            raise ValueError(
                f"ShallowTSDBlockDrafter requires {_MIN_SHALLOW_LAYERS}..{_MAX_SHALLOW_LAYERS} "
                f"non-looped layers (got {self.num_layers})"
            )
        if self.num_heads <= 0 or self.num_kv_heads <= 0 or self.head_dim <= 0:
            raise ValueError("num_heads, num_kv_heads, and head_dim must be positive")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )
        if self.num_taps <= 0:
            raise ValueError(f"num_taps must be >= 1, got {self.num_taps}")
        if self.attention_mode not in ("block_bidirectional", "causal"):
            raise ValueError(
                f"attention_mode must be 'block_bidirectional' or 'causal', got {self.attention_mode!r}"
            )
        if not self.supported_block_sizes:
            raise ValueError("supported_block_sizes must be non-empty")
        if self.max_block_size < max(self.supported_block_sizes):
            raise ValueError(
                f"max_block_size ({self.max_block_size}) must be >= max(supported_block_sizes) "
                f"({max(self.supported_block_sizes)})"
            )
        if not (0 <= self.mask_token_id < self.vocab_size):
            raise ValueError(
                f"mask_token_id ({self.mask_token_id}) must be in [0, vocab_size={self.vocab_size})"
            )
        _resolve_dtype(self.dtype)

    @property
    def estimated_param_count(self) -> int:
        """Approximate parameter count excluding any tied external target lm_head."""
        d = self.draft_hidden_size
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        per_layer = (
            d * q_dim
            + 2 * d * kv_dim
            + q_dim * d
            + 3 * d * self.intermediate_size
            + 2 * d
            + (2 * self.head_dim if self.use_qk_norm else 0)
        )
        tap_proj = self.num_taps * self.target_hidden_size * d
        embeds = self.vocab_size * d + self.max_block_size * d
        out_head = 0 if self.tie_target_lm_head else self.vocab_size * d
        return int(self.num_layers * per_layer + tap_proj + embeds + out_head + 2 * d)

    @property
    def estimated_active_weight_mb(self) -> float:
        """Estimated forward-pass weight footprint in MB (excluding sparse embeddings)."""
        bytes_per_param = 4.0 if self.dtype.lower() in ("float32", "fp32") else 2.0
        d = self.draft_hidden_size
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        per_layer = d * q_dim + 2 * d * kv_dim + q_dim * d + 3 * d * self.intermediate_size
        tap_proj = self.num_taps * self.target_hidden_size * d
        active_params = self.num_layers * per_layer + tap_proj
        return round((active_params * bytes_per_param) / (1024.0 * 1024.0), 2)

    @classmethod
    def for_qwen4_35b_a3b(
        cls,
        *,
        num_layers: int = 4,
        attention_mode: str = "block_bidirectional",
        tie_target_lm_head: bool = True,
    ) -> "TSDDrafterConfig":
        """Production 4-layer BF16 drafter sized for Qwen4-35B-A3B (`D=2048`, `L=16..32`)."""
        return cls(
            target_hidden_size=2048,
            draft_hidden_size=2048,
            intermediate_size=5632,
            vocab_size=151936,
            num_layers=num_layers,
            num_heads=16,
            num_kv_heads=4,
            head_dim=128,
            num_taps=4,
            supported_block_sizes=(16, 24, 32),
            max_block_size=32,
            default_block_size=24,
            attention_mode=attention_mode,
            tie_target_lm_head=tie_target_lm_head,
            dtype="bfloat16",
        )

    @classmethod
    def for_inkling_2_mini(
        cls,
        *,
        num_layers: int = 4,
        attention_mode: str = "block_bidirectional",
        tie_target_lm_head: bool = True,
    ) -> "TSDDrafterConfig":
        """Production 4-layer BF16 drafter sized for Inkling-2-Mini (`D=2304`, `L=16..32`)."""
        return cls(
            target_hidden_size=2304,
            draft_hidden_size=2304,
            intermediate_size=6912,
            vocab_size=131072,
            num_layers=num_layers,
            num_heads=18,
            num_kv_heads=6,
            head_dim=128,
            num_taps=4,
            supported_block_sizes=(16, 24, 32),
            max_block_size=32,
            default_block_size=24,
            attention_mode=attention_mode,
            tie_target_lm_head=tie_target_lm_head,
            dtype="bfloat16",
        )


def safe_log_softmax_and_probs(logits: mx.array) -> tuple[mx.array, mx.array]:
    """Numerically safe FP32 `(log_probs, probs)` immune to `0 * -inf` and BF16 underflow.

    Explicitly fixes the R2 Basil-1B-TSD PyTorch MPS BF16 bug where underflowing
    probabilities multiplied by `-inf` log-probs produced `NaN` or `H0 = 0.0`.
    """
    z = logits.astype(mx.float32)
    is_finite = mx.isfinite(z)
    z_for_max = mx.where(is_finite, z, mx.array(-3.4e38, dtype=mx.float32))
    row_max = mx.max(z_for_max, axis=-1, keepdims=True)
    any_finite = mx.any(is_finite, axis=-1, keepdims=True)
    safe_max = mx.where(any_finite, row_max, mx.array(0.0, dtype=mx.float32))

    # Clamp shifted finite entries <= 0.0 before exp; map non-finite slots to finite floor.
    shifted = mx.where(is_finite, z - safe_max, mx.array(_LOG_PROB_FLOOR, dtype=mx.float32))
    exp_z = mx.where(
        is_finite,
        mx.exp(mx.minimum(shifted, mx.array(0.0, dtype=mx.float32))),
        mx.array(0.0, dtype=mx.float32),
    )
    sum_exp = mx.maximum(mx.sum(exp_z, axis=-1, keepdims=True), mx.array(1e-38, dtype=mx.float32))
    log_sum_exp = mx.log(sum_exp)

    # Keep log_p strictly finite even on masked (-inf) slots so autograd through
    # mx.where never evaluates 0 * -inf = NaN in the inactive branch.
    raw_log_p = mx.maximum(shifted - log_sum_exp, mx.array(_LOG_PROB_FLOOR, dtype=mx.float32))
    log_p = mx.where(is_finite, raw_log_p, mx.array(_LOG_PROB_FLOOR, dtype=mx.float32))
    probs = mx.where(is_finite, exp_z / sum_exp, mx.array(0.0, dtype=mx.float32))
    return log_p, probs


def safe_token_entropy(logits: mx.array) -> mx.array:
    """Compute exact Shannon entropy `H(p) = -sum(p * log p)` in nats (FP32, zero NaN/Inf)."""
    log_p, probs = safe_log_softmax_and_probs(logits)
    zero = mx.array(0.0, dtype=mx.float32)
    term = mx.where(probs > 0.0, -probs * log_p, zero)
    return mx.maximum(mx.sum(term, axis=-1), zero)


def safe_kl_divergence(
    p_logits: mx.array,
    q_logits: mx.array,
    *,
    stop_grad_p: bool = False,
    stop_grad_q: bool = False,
) -> mx.array:
    """Compute `KL(P || Q) = sum(p * (log p - log q))` in nats (FP32, zero `0 * -inf`)."""
    log_p, probs_p = safe_log_softmax_and_probs(p_logits)
    log_q, _ = safe_log_softmax_and_probs(q_logits)
    if stop_grad_p:
        log_p = mx.stop_gradient(log_p)
        probs_p = mx.stop_gradient(probs_p)
    if stop_grad_q:
        log_q = mx.stop_gradient(log_q)
    zero = mx.array(0.0, dtype=mx.float32)
    term = mx.where(probs_p > 0.0, probs_p * (log_p - log_q), zero)
    return mx.maximum(mx.sum(term, axis=-1), zero)


def build_tsd_block_attention_mask(
    ctx_len: int,
    block_size: int,
    *,
    attention_mode: str = "block_bidirectional",
    dtype: mx.Dtype = mx.float32,
) -> mx.array:
    """Build additive `[1, 1, L, T_ctx + L]` attention mask for context + draft block.

    - Every draft position attends freely to all `T_ctx` target context positions.
    - Within the `L` draft block positions:
        * `"block_bidirectional"`: full bidirectional denoising across all `L` tokens.
        * `"causal"`: standard lower-triangular causal attention (`j <= i`).
    """
    if ctx_len < 0 or block_size <= 0:
        raise ValueError(f"Invalid mask dims: ctx_len={ctx_len}, block_size={block_size}")
    if attention_mode not in ("block_bidirectional", "causal"):
        raise ValueError(f"Unsupported attention_mode: {attention_mode!r}")

    ctx_part = mx.zeros((block_size, ctx_len), dtype=dtype)
    if attention_mode == "block_bidirectional":
        blk_part = mx.zeros((block_size, block_size), dtype=dtype)
    else:
        rows = mx.arange(block_size)[:, None]
        cols = mx.arange(block_size)[None, :]
        blk_part = mx.where(
            cols <= rows,
            mx.array(0.0, dtype=dtype),
            mx.array(_NEG_INF_MASK_VAL, dtype=dtype),
        )
    full = mx.concatenate([ctx_part, blk_part], axis=1) if ctx_len > 0 else blk_part
    return full[None, None, :, :]


class ShallowTSDLayer(nn.Module):
    """Single non-looped GQA Transformer layer for shallow block-diffusion drafting."""

    def __init__(self, config: TSDDrafterConfig):
        super().__init__()
        self.hidden_size = config.draft_hidden_size
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = self.num_heads // self.num_kv_heads
        self.scale = self.head_dim ** -0.5
        self.use_qk_norm = config.use_qk_norm

        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim

        self.input_layernorm = nn.RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(self.hidden_size, eps=config.rms_norm_eps)

        self.q_proj = nn.Linear(self.hidden_size, q_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, kv_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, kv_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, self.hidden_size, bias=False)

        if self.use_qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        self.rope = nn.RoPE(self.head_dim, traditional=False, base=config.rope_theta)

        self.gate_proj = nn.Linear(self.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, self.hidden_size, bias=False)

    def _project_kv(self, x: mx.array, *, rope_offset: int) -> tuple[mx.array, mx.array]:
        B, T, _ = x.shape
        k = self.k_proj(x).reshape(B, T, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, T, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        if self.use_qk_norm:
            k = self.k_norm(k)
        k = self.rope(k, offset=rope_offset)
        return k, v

    def __call__(
        self,
        block_x: mx.array,
        ctx_x: mx.array | None,
        *,
        mask: mx.array,
        rope_offset: int = 0,
    ) -> mx.array:
        B, L, _ = block_x.shape
        h = self.input_layernorm(block_x)

        q = self.q_proj(h).reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        if self.use_qk_norm:
            q = self.q_norm(q)

        ctx_len = int(ctx_x.shape[1]) if ctx_x is not None and ctx_x.shape[1] > 0 else 0
        q = self.rope(q, offset=rope_offset + ctx_len)
        k_blk, v_blk = self._project_kv(h, rope_offset=rope_offset + ctx_len)

        if ctx_len > 0 and ctx_x is not None:
            k_ctx, v_ctx = self._project_kv(ctx_x, rope_offset=rope_offset)
            k = mx.concatenate([k_ctx, k_blk], axis=2)
            v = mx.concatenate([v_ctx, v_blk], axis=2)
        else:
            k, v = k_blk, v_blk

        if self.n_rep > 1:
            S = k.shape[2]
            k = mx.broadcast_to(
                k[:, :, None, :, :],
                (B, self.num_kv_heads, self.n_rep, S, self.head_dim),
            ).reshape(B, self.num_heads, S, self.head_dim)
            v = mx.broadcast_to(
                v[:, :, None, :, :],
                (B, self.num_kv_heads, self.n_rep, S, self.head_dim),
            ).reshape(B, self.num_heads, S, self.head_dim)

        scores = mx.matmul(q.astype(mx.float32), k.astype(mx.float32).transpose(0, 1, 3, 2)) * self.scale
        scores = scores + mask.astype(mx.float32)
        attn_w = mx.softmax(scores, axis=-1)
        attn_out = mx.matmul(attn_w, v.astype(mx.float32)).astype(block_x.dtype)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B, L, self.num_heads * self.head_dim)
        x = block_x + self.o_proj(attn_out)

        m = self.post_attention_layernorm(x)
        mlp_out = self.down_proj(nn.silu(self.gate_proj(m)) * self.up_proj(m))
        return x + mlp_out


class ShallowTSDBlockDrafter(nn.Module):
    """Non-looped 3-5 layer TSD block-diffusion drafter for `L in {16, 24, 32}`."""

    def __init__(self, config: TSDDrafterConfig):
        super().__init__()
        self.config = config
        self.tap_proj = nn.Linear(
            config.num_taps * config.target_hidden_size,
            config.draft_hidden_size,
            bias=False,
        )
        self.ctx_norm = nn.RMSNorm(config.draft_hidden_size, eps=config.rms_norm_eps)
        self.tok_embed = nn.Embedding(config.vocab_size, config.draft_hidden_size)
        self.block_pos_embed = nn.Embedding(config.max_block_size, config.draft_hidden_size)
        self.layers = [ShallowTSDLayer(config) for _ in range(config.num_layers)]
        self.out_norm = nn.RMSNorm(config.draft_hidden_size, eps=config.rms_norm_eps)
        self.use_out_proj = bool(
            config.tie_target_lm_head and config.draft_hidden_size != config.target_hidden_size
        )
        if self.use_out_proj:
            self.out_proj = nn.Linear(config.draft_hidden_size, config.target_hidden_size, bias=False)
        if not config.tie_target_lm_head:
            self.lm_head = nn.Linear(config.draft_hidden_size, config.vocab_size, bias=False)

    def project_target_features(self, target_features: mx.array | None) -> mx.array | None:
        """Fuse multi-tap target hidden features into `[B, T_ctx, draft_hidden_size]`.

        Accepts:
          - `[B, T_ctx, num_taps, target_hidden_size]`
          - `[B, T_ctx, num_taps * target_hidden_size]`
          - `[B, T_ctx, target_hidden_size]` (tiled cleanly across `num_taps`)
        """
        if target_features is None:
            return None
        if target_features.ndim == 4:
            B, T, n_taps, D = target_features.shape
            if n_taps != self.config.num_taps or D != self.config.target_hidden_size:
                raise ValueError(
                    f"Expected target_features [B, T, {self.config.num_taps}, {self.config.target_hidden_size}], "
                    f"got {target_features.shape}"
                )
            flat = target_features.reshape(B, T, n_taps * D)
        elif target_features.ndim == 3:
            B, T, last = target_features.shape
            expected_concat = self.config.num_taps * self.config.target_hidden_size
            if last == expected_concat:
                flat = target_features
            elif last == self.config.target_hidden_size:
                flat = mx.repeat(target_features, self.config.num_taps, axis=-1)
            else:
                raise ValueError(
                    f"Expected last dim {self.config.target_hidden_size} or {expected_concat}, got {last}"
                )
        else:
            raise ValueError(f"target_features must be 3D or 4D, got shape {target_features.shape}")
        return self.ctx_norm(self.tap_proj(flat))

    def build_masked_block(
        self,
        anchor_tokens: mx.array,
        block_size: int,
    ) -> mx.array:
        """Create `[B, L]` step-0 masked block `[anchor, MASK, ..., MASK]`."""
        if block_size < 2 or block_size > self.config.max_block_size:
            raise ValueError(
                f"block_size must be in [2, {self.config.max_block_size}], got {block_size}"
            )
        anchors = anchor_tokens.astype(mx.int32)
        if anchors.ndim == 1:
            anchors = anchors[:, None]
        if anchors.ndim != 2 or anchors.shape[1] != 1:
            raise ValueError(f"anchor_tokens must have shape [B] or [B, 1], got {anchor_tokens.shape}")
        B = anchors.shape[0]
        masks = mx.full((B, block_size - 1), self.config.mask_token_id, dtype=mx.int32)
        return mx.concatenate([anchors, masks], axis=1)

    def forward_block(
        self,
        block_tokens: mx.array,
        target_features: mx.array | None = None,
        *,
        rope_offset: int = 0,
        attention_mode: str | None = None,
        lm_head_fn: Callable[[mx.array], mx.array] | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Run ONE non-looped shallow 3-5L forward pass on a block `[B, L]`.

        Returns `(logits [B, L, V], hidden [B, L, D])`.
        """
        if block_tokens.ndim != 2:
            raise ValueError(f"block_tokens must have shape [B, L], got {block_tokens.shape}")
        _, L = block_tokens.shape
        if L < 1 or L > self.config.max_block_size:
            raise ValueError(f"Block length L={L} out of range [1, {self.config.max_block_size}]")

        mode = attention_mode or self.config.attention_mode
        ctx_x = self.project_target_features(target_features)
        ctx_len = int(ctx_x.shape[1]) if ctx_x is not None else 0

        pos_ids = mx.arange(L, dtype=mx.int32)[None, :]
        x = self.tok_embed(block_tokens.astype(mx.int32)) + self.block_pos_embed(pos_ids)
        mask = build_tsd_block_attention_mask(ctx_len, L, attention_mode=mode, dtype=mx.float32)

        for layer in self.layers:
            x = layer(x, ctx_x, mask=mask, rope_offset=rope_offset)

        hidden = self.out_norm(x)
        proj_h = self.out_proj(hidden) if self.use_out_proj else hidden

        if lm_head_fn is not None:
            logits = lm_head_fn(proj_h)
        elif hasattr(self, "lm_head"):
            logits = self.lm_head(proj_h)
        else:
            raise ValueError("tie_target_lm_head=True requires passing `lm_head_fn`")
        return logits, hidden

    def __call__(
        self,
        block_tokens: mx.array,
        target_features: mx.array | None = None,
        *,
        rope_offset: int = 0,
        attention_mode: str | None = None,
        lm_head_fn: Callable[[mx.array], mx.array] | None = None,
    ) -> tuple[mx.array, mx.array]:
        return self.forward_block(
            block_tokens,
            target_features,
            rope_offset=rope_offset,
            attention_mode=attention_mode,
            lm_head_fn=lm_head_fn,
        )


@dataclass
class TSDBlockDraftResult:
    """Output of `entropy_gated_block_draft` including R2-compatible confidence telemetry."""

    draft_tokens: mx.array
    step0_logits: mx.array
    commit_logits: mx.array
    step0_entropy: mx.array
    commit_entropy: mx.array
    committed_mask: mx.array
    step0_low_ent_015_frac: float
    step0_low_ent_080_frac: float
    step0_mean_entropy: float
    commit_mean_entropy: float
    estimated_tpf: float
    refinement_passes: int


def entropy_gated_block_draft(
    drafter: ShallowTSDBlockDrafter,
    target_features: mx.array | None,
    anchor_tokens: mx.array,
    *,
    block_size: int = 24,
    entropy_threshold: float = 0.80,
    strict_threshold: float = 0.15,
    max_refinement_steps: int = 2,
    rope_offset: int = 0,
    attention_mode: str | None = None,
    lm_head_fn: Callable[[mx.array], mx.array] | None = None,
) -> TSDBlockDraftResult:
    """Entropy-gated parallel block drafting (immune to R2's `0 * -inf` underflow bug).

    Step 0 runs a single shallow 3-5L pass over `[anchor, MASK, ..., MASK]` and
    computes exact FP32 token entropies. Positions with `H <= entropy_threshold`
    commit in parallel immediately; if `max_refinement_steps >= 2`, a second shallow
    pass refines any remaining high-entropy masked slots conditioned on the committed
    tokens before handing the full `L`-token block to MoE-Spec verification.
    """
    if max_refinement_steps < 1:
        raise ValueError(f"max_refinement_steps must be >= 1, got {max_refinement_steps}")

    step0_block = drafter.build_masked_block(anchor_tokens, block_size)
    step0_logits, _ = drafter.forward_block(
        step0_block,
        target_features,
        rope_offset=rope_offset,
        attention_mode=attention_mode,
        lm_head_fn=lm_head_fn,
    )
    step0_entropy = safe_token_entropy(step0_logits)  # [B, L]
    step0_pred = mx.argmax(step0_logits.astype(mx.float32), axis=-1).astype(mx.int32)

    B, L = step0_block.shape
    pos_idx = mx.arange(L, dtype=mx.int32)[None, :]
    is_anchor = pos_idx == 0
    finite_ent = mx.isfinite(step0_entropy)
    gate_commit = finite_ent & (step0_entropy <= float(entropy_threshold))
    committed_mask = is_anchor | gate_commit

    step0_proposed = mx.where(is_anchor, step0_block, step0_pred)
    refinement_passes = 1

    if max_refinement_steps >= 2:
        refined_input = mx.where(
            committed_mask,
            step0_proposed,
            mx.full((B, L), drafter.config.mask_token_id, dtype=mx.int32),
        )
        commit_logits, _ = drafter.forward_block(
            refined_input,
            target_features,
            rope_offset=rope_offset,
            attention_mode=attention_mode,
            lm_head_fn=lm_head_fn,
        )
        commit_entropy = safe_token_entropy(commit_logits)
        commit_pred = mx.argmax(commit_logits.astype(mx.float32), axis=-1).astype(mx.int32)
        final_tokens = mx.where(committed_mask, step0_proposed, commit_pred)
        refinement_passes = 2
    else:
        commit_logits = step0_logits
        commit_entropy = step0_entropy
        final_tokens = step0_proposed

    draft_ent0 = step0_entropy[:, 1:]
    draft_entc = commit_entropy[:, 1:]
    low_015 = mx.mean((draft_ent0 <= float(strict_threshold)).astype(mx.float32))
    low_080 = mx.mean((draft_ent0 <= float(entropy_threshold)).astype(mx.float32))
    mean_h0 = mx.mean(draft_ent0)
    mean_hc = mx.mean(draft_entc)
    est_tpf = mx.array(1.0, dtype=mx.float32) + mx.mean(
        mx.sum((draft_ent0 <= float(entropy_threshold)).astype(mx.float32), axis=-1)
    )
    mx.eval(
        final_tokens,
        step0_logits,
        commit_logits,
        step0_entropy,
        commit_entropy,
        committed_mask,
        low_015,
        low_080,
        mean_h0,
        mean_hc,
        est_tpf,
    )
    return TSDBlockDraftResult(
        draft_tokens=final_tokens,
        step0_logits=step0_logits,
        commit_logits=commit_logits,
        step0_entropy=step0_entropy,
        commit_entropy=commit_entropy,
        committed_mask=committed_mask,
        step0_low_ent_015_frac=float(low_015.item()),
        step0_low_ent_080_frac=float(low_080.item()),
        step0_mean_entropy=float(mean_h0.item()),
        commit_mean_entropy=float(mean_hc.item()),
        estimated_tpf=float(est_tpf.item()),
        refinement_passes=refinement_passes,
    )


def build_on_policy_commit_block(
    target_tokens: mx.array,
    step0_logits: mx.array,
    *,
    mask_token_id: int = 0,
    entropy_threshold: float = 0.80,
    reveal_prefix_frac: float = 0.50,
    reveal_mask: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Construct partially unmasked on-policy block for TSD committed teacher pass.

    Reveals position 0 (anchor), a deterministic prefix fraction (`reveal_prefix_frac`),
    and any positions already confident under step-0 entropy gating, so `p_commit`
    strictly conditions on richer context than step-0 pure mask `p_early`.
    """
    B, L = target_tokens.shape
    pos_idx = mx.arange(L, dtype=mx.int32)[None, :]
    if reveal_mask is None:
        prefix_len = max(2, min(L - 1, int(round(L * reveal_prefix_frac))))
        ent0 = mx.stop_gradient(safe_token_entropy(step0_logits))
        reveal = (pos_idx < prefix_len) | (ent0 <= float(entropy_threshold))
        reveal = reveal & (pos_idx < L)
    else:
        reveal = reveal_mask.astype(mx.bool_) | (pos_idx == 0)

    masked_fill = mx.full((B, L), int(mask_token_id), dtype=mx.int32)
    commit_block = mx.where(reveal, target_tokens.astype(mx.int32), masked_fill)
    return commit_block, reveal


def compute_tsd_loss(
    step0_logits: mx.array,
    commit_logits: mx.array,
    target_tokens: mx.array,
    *,
    target_logits: mx.array | None = None,
    tsd_weight: float = 0.5,
    target_kl_weight: float = 1.0,
    ce_weight: float = 1.0,
    step0_ce_weight: float = 0.75,
    pos_decay: float = 0.96,
    tsd_direction: str = "reverse",
    entropy_threshold: float = 0.80,
    strict_threshold: float = 0.15,
) -> tuple[mx.array, dict[str, mx.array]]:
    """On-policy Temporal Self-Distillation (TSD) + Target-Logit Distillation loss.

    Combines:
      1. Target cross-entropy on both committed (`commit_logits`) and step-0 (`step0_logits`)
         draft slots `1..L-1` with position weights `pos_decay ** j`.
      2. Target-logit forward distillation KL:
         `0.5 * KL(stop_grad(p_target) || p_commit) + 0.5 * KL(stop_grad(p_target) || p_step0)`.
      3. Temporal Self-Distillation consistency:
         - `tsd_direction="reverse"` (default): `KL(p_early || stop_grad(p_commit))`
           — mode-seeking consistency that sharpens step-0 entropy `H0` onto the
           refined committed distribution!
         - `tsd_direction="forward"`: `KL(stop_grad(p_commit) || p_early)`.
    """
    if step0_logits.shape != commit_logits.shape:
        raise ValueError(
            f"step0_logits {step0_logits.shape} and commit_logits {commit_logits.shape} must match"
        )
    if step0_logits.ndim != 3:
        raise ValueError(f"Expected 3D logits [B, L, V], got {step0_logits.shape}")
    if tsd_direction not in ("reverse", "forward"):
        raise ValueError(f"tsd_direction must be 'reverse' or 'forward', got {tsd_direction!r}")

    _, L, _ = step0_logits.shape
    if L < 2:
        raise ValueError(f"Need block length L >= 2 (anchor + >=1 draft slot), got {L}")

    s0_draft = step0_logits[:, 1:, :].astype(mx.float32)
    cm_draft = commit_logits[:, 1:, :].astype(mx.float32)
    tgt_ids = target_tokens[:, 1:].astype(mx.int32)
    K = L - 1

    pos_w = mx.array([float(pos_decay) ** j for j in range(K)], dtype=mx.float32)
    pos_w = pos_w / mx.maximum(mx.mean(pos_w), mx.array(1e-8, dtype=mx.float32))
    pos_w = pos_w[None, :]  # [1, K]

    log_p_s0, _ = safe_log_softmax_and_probs(s0_draft)
    log_p_cm, _ = safe_log_softmax_and_probs(cm_draft)

    nll_s0 = -mx.take_along_axis(log_p_s0, tgt_ids[..., None], axis=-1).squeeze(-1)
    nll_cm = -mx.take_along_axis(log_p_cm, tgt_ids[..., None], axis=-1).squeeze(-1)
    loss_ce_step0 = mx.mean(nll_s0 * pos_w)
    loss_ce_commit = mx.mean(nll_cm * pos_w)

    if target_logits is not None and target_kl_weight > 0.0:
        tgt_draft = target_logits[:, 1:, :].astype(mx.float32)
        kl_tgt_cm = safe_kl_divergence(tgt_draft, cm_draft, stop_grad_p=True, stop_grad_q=False)
        kl_tgt_s0 = safe_kl_divergence(tgt_draft, s0_draft, stop_grad_p=True, stop_grad_q=False)
        loss_target_kl = mx.mean((0.5 * kl_tgt_cm + 0.5 * kl_tgt_s0) * pos_w)
    else:
        loss_target_kl = mx.array(0.0, dtype=mx.float32)

    if tsd_direction == "reverse":
        tsd_per_pos = safe_kl_divergence(s0_draft, cm_draft, stop_grad_p=False, stop_grad_q=True)
    else:
        tsd_per_pos = safe_kl_divergence(cm_draft, s0_draft, stop_grad_p=True, stop_grad_q=False)
    loss_tsd = mx.mean(tsd_per_pos * pos_w)

    total_loss = (
        float(ce_weight) * loss_ce_commit
        + float(step0_ce_weight) * loss_ce_step0
        + float(target_kl_weight) * loss_target_kl
        + float(tsd_weight) * loss_tsd
    )

    ent_s0 = safe_token_entropy(s0_draft)
    ent_cm = safe_token_entropy(cm_draft)
    pred_s0 = mx.argmax(s0_draft, axis=-1).astype(mx.int32)
    pred_cm = mx.argmax(cm_draft, axis=-1).astype(mx.int32)
    acc_s0 = mx.mean((pred_s0 == tgt_ids).astype(mx.float32))
    acc_cm = mx.mean((pred_cm == tgt_ids).astype(mx.float32))

    metrics = {
        "total_loss": total_loss,
        "loss_ce_commit": loss_ce_commit,
        "loss_ce_step0": loss_ce_step0,
        "loss_target_kl": loss_target_kl,
        "loss_tsd": loss_tsd,
        "step0_mean_entropy": mx.mean(ent_s0),
        "commit_mean_entropy": mx.mean(ent_cm),
        "step0_low_ent_015_frac": mx.mean((ent_s0 <= float(strict_threshold)).astype(mx.float32)),
        "step0_low_ent_080_frac": mx.mean((ent_s0 <= float(entropy_threshold)).astype(mx.float32)),
        "step0_top1_acc": acc_s0,
        "commit_top1_acc": acc_cm,
    }
    return total_loss, metrics


class SyntheticMoEVerifier(nn.Module):
    """Lightweight CPU/GPU MLX Sparse-MoE target verifier wired with `inkling_lab.moespec`.

    Routes every verification block `[B, L]` through `apply_moespec_budget` using
    `prob_sum + substitution` plus a shared residual expert (matching Qwen4-35B-A3B's
    `routed + shared` topology), enabling deterministic CPU integration testing of
    `ShallowTSDBlockDrafter -> MoE-Spec (L=16..32) -> ParityGate` without touching GPU.
    """

    def __init__(
        self,
        *,
        vocab_size: int = 128,
        hidden_size: int = 64,
        num_experts: int = 32,
        top_k: int = 4,
        expert_dim: int = 32,
        shared_weight: float = 0.85,
        routed_weight: float = 0.15,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.expert_dim = expert_dim
        self.shared_weight = shared_weight
        self.routed_weight = routed_weight

        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.router = nn.Linear(hidden_size, num_experts, bias=False)
        self.shared_up = nn.Linear(hidden_size, hidden_size, bias=False)
        self.shared_down = nn.Linear(hidden_size, hidden_size, bias=False)
        self.expert_w1 = mx.random.normal((num_experts, hidden_size, expert_dim)) * (hidden_size ** -0.5)
        self.expert_w2 = mx.random.normal((num_experts, expert_dim, hidden_size)) * (expert_dim ** -0.5)
        self.norm = nn.RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.last_routing_telemetry: dict[str, Any] = {}

    def verify_with_taps(
        self,
        token_ids: mx.array,
        *,
        moespec_budget: int = 16,
        ranking: str = "prob_sum",
        policy: str = "substitution",
        min_tokens: int = 16,
    ) -> tuple[mx.array, mx.array, dict[str, Any]]:
        """Run MoE-Spec-budgeted forward pass returning `(logits, hidden, telemetry)`."""
        x = self.embed(token_ids.astype(mx.int32))  # [B, L, D]
        B, L, _ = x.shape
        M = B * L

        gate_logits = self.router(x).astype(mx.float32)
        scores = mx.softmax(gate_logits, axis=-1)
        inds, weights, dummy_expert = apply_moespec_budget(
            scores,
            scores,
            top_k=self.top_k,
            budget=int(moespec_budget),
            route_scale=1.0,
            norm_topk_prob=True,
            ranking=ranking,
            policy=policy,
            min_tokens=int(min_tokens),
        )

        w1 = self.expert_w1[inds]  # [B, L, k, D, expert_dim]
        w2 = self.expert_w2[inds]  # [B, L, k, expert_dim, D]
        x_exp = x[:, :, None, None, :]  # [B, L, 1, 1, D]
        h_mid = nn.silu(mx.matmul(x_exp, w1))
        routed = mx.matmul(h_mid, w2).squeeze(-2)  # [B, L, k, D]
        routed_out = mx.sum(routed * weights[..., None], axis=-2)

        shared_out = self.shared_down(nn.silu(self.shared_up(x)))
        hidden = self.norm(x + self.shared_weight * shared_out + self.routed_weight * routed_out)
        logits = self.lm_head(hidden)

        mx.eval(inds, dummy_expert)
        unique_experts = len(set(int(v) for v in inds.reshape(-1).tolist()))
        moespec_active = bool(moespec_budget > 0 and moespec_budget < self.num_experts and M >= min_tokens)
        telemetry = {
            "moespec_budget": int(moespec_budget),
            "moespec_active": moespec_active,
            "ranking": ranking,
            "policy": policy,
            "min_tokens": int(min_tokens),
            "tokens_verified": int(M),
            "unique_experts_used": unique_experts,
            "dummy_expert": int(dummy_expert.item()),
        }
        self.last_routing_telemetry = telemetry
        return logits, hidden, telemetry

    def __call__(
        self,
        token_ids: mx.array,
        *,
        moespec_budget: int = 16,
        ranking: str = "prob_sum",
        policy: str = "substitution",
        min_tokens: int = 16,
    ) -> mx.array:
        logits, _, _ = self.verify_with_taps(
            token_ids,
            moespec_budget=moespec_budget,
            ranking=ranking,
            policy=policy,
            min_tokens=min_tokens,
        )
        return logits


@dataclass
class MoESpecVerifyResult:
    """Result of verifying a TSD draft block with MoE-Spec + optional ParityGate audit."""

    accepted_counts: list[int]
    committed_tokens: list[list[int]]
    mean_tpf: float
    acceptance_rate: float
    block_size: int
    moespec_budget: int
    moespec_active: bool
    ranking: str
    policy: str
    unique_experts_used: int | None
    parity_report: ParityGateReport | None
    parity_passed: bool | None


def verify_tsd_block_with_moespec(
    draft_tokens: mx.array,
    verifier: Any,
    *,
    moespec_cfg: MoESpecConfig | None = None,
    run_parity_gate: bool = True,
    parity_thresholds: ParityGateThresholds | None = None,
) -> MoESpecVerifyResult:
    """Verify a `[B, L]` TSD block (`L=16..32`) under MoE-Spec `prob_sum + substitution`.

    `verifier` can be a `SyntheticMoEVerifier`, a callable accepting
    `(token_ids, moespec_budget=..., ranking=..., policy=..., min_tokens=...)`, or
    any target model exposing `verify_with_taps(...)`.

    Speculative acceptance rule (exact greedy verification):
      - Verifier logits at position `i` (`0 <= i < L-1`) predict token `i+1`.
      - Accepts the longest contiguous matching prefix `n_match in [0, L-1]` plus
        the bonus verified token at `n_match` (`accepted_count = n_match + 1 in [1, L]`).
    """
    if draft_tokens.ndim != 2:
        raise ValueError(f"draft_tokens must have shape [B, L], got {draft_tokens.shape}")
    B, L = draft_tokens.shape
    if L < 2:
        raise ValueError(f"Block size L must be >= 2, got {L}")

    cfg = moespec_cfg or MoESpecConfig(budget=32, min_tokens=16, ranking="prob_sum", policy="substitution")

    def _run_verifier(budget: int) -> tuple[mx.array, dict[str, Any]]:
        if hasattr(verifier, "verify_with_taps") and callable(verifier.verify_with_taps):
            lg, _, tel = verifier.verify_with_taps(
                draft_tokens,
                moespec_budget=budget,
                ranking=cfg.ranking,
                policy=cfg.policy,
                min_tokens=cfg.min_tokens,
            )
            return lg, tel
        lg = verifier(
            draft_tokens,
            moespec_budget=budget,
            ranking=cfg.ranking,
            policy=cfg.policy,
            min_tokens=cfg.min_tokens,
        )
        tel = getattr(verifier, "last_routing_telemetry", {})
        return lg, tel

    budgeted_logits, tel = _run_verifier(cfg.budget)
    pred_next = mx.argmax(budgeted_logits.astype(mx.float32), axis=-1).astype(mx.int32)
    mx.eval(pred_next, draft_tokens)

    draft_py = draft_tokens.tolist()
    pred_py = pred_next.tolist()

    accepted_counts: list[int] = []
    committed_tokens: list[list[int]] = []
    for b in range(B):
        n_match = 0
        for i in range(L - 1):
            if int(pred_py[b][i]) == int(draft_py[b][i + 1]):
                n_match += 1
            else:
                break
        committed = [int(draft_py[b][i + 1]) for i in range(n_match)] + [int(pred_py[b][n_match])]
        accepted_counts.append(len(committed))
        committed_tokens.append(committed)

    mean_tpf = sum(accepted_counts) / float(B)
    acceptance_rate = (mean_tpf - 1.0) / float(L - 1)

    parity_report: ParityGateReport | None = None
    parity_passed: bool | None = None
    if run_parity_gate:
        ref_logits, _ = _run_verifier(0)
        thresholds = parity_thresholds or ParityGateThresholds(
            kl_max=0.05,
            top1_min=0.95,
            conf_top1_min=0.95,
        )
        parity_report = evaluate_logit_parity(ref_logits, budgeted_logits, thresholds=thresholds)
        parity_passed = bool(parity_report.passed)

    return MoESpecVerifyResult(
        accepted_counts=accepted_counts,
        committed_tokens=committed_tokens,
        mean_tpf=round(mean_tpf, 4),
        acceptance_rate=round(acceptance_rate, 4),
        block_size=L,
        moespec_budget=int(cfg.budget),
        moespec_active=bool(tel.get("moespec_active", cfg.budget > 0 and (B * L) >= cfg.min_tokens)),
        ranking=cfg.ranking,
        policy=cfg.policy,
        unique_experts_used=tel.get("unique_experts_used"),
        parity_report=parity_report,
        parity_passed=parity_passed,
    )


# ---------------------------------------------------------------------------
# Deterministic Apple Silicon Roofline & Single-Stream User-Visible Estimator
# Grounded in empirical M5 Max & M4 Pro measurements:
#   - ApexSwarm/benchmarks/rd_2026_12_10_moespec.json
#   - ApexSwarm/benchmarks/rd_2026_12_10_radical.json
#   - ApexSwarm/benchmarks/rd_2026_12_10_dual_mac_tb.json
#   - ApexSwarm/Benchs.md
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HardwareProfile:
    id: str
    name: str
    ram_gb: int
    bw_peak_gbs: float
    bw_sustained_gbs: float
    fp16_tflops: float
    has_m5_nax: bool
    slc_mb: float

    @property
    def ridge_point_flops_per_byte(self) -> float:
        return round((self.fp16_tflops * 1e3) / self.bw_sustained_gbs, 2)


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "m5_max_128gb": HardwareProfile(
        id="m5_max_128gb",
        name="Apple M5 Max (40-core GPU + Metal 4 NAX, 128 GB)",
        ram_gb=128,
        bw_peak_gbs=614.0,
        bw_sustained_gbs=520.0,
        fp16_tflops=81.0,
        has_m5_nax=True,
        slc_mb=64.0,
    ),
    "m4_pro_48gb": HardwareProfile(
        id="m4_pro_48gb",
        name="Apple M4 Pro (20-core GPU, Eco-48 GB)",
        ram_gb=48,
        bw_peak_gbs=273.0,
        bw_sustained_gbs=230.0,
        fp16_tflops=13.5,
        has_m5_nax=False,
        slc_mb=24.0,
    ),
}


MEASURED_ANCHORS: dict[str, dict[str, Any]] = {
    "qwen4_35b_a3b_4bit_m5max": {
        "source": "rd_2026_12_10_moespec.json (Qwen3.6/4-35B-A3B 256E+shared 40L 4-bit) & Benchs.md",
        "active_params_b": 3.0,
        "num_experts": 256,
        "top_k": 8,
        "num_layers": 40,
        "dense_and_shared_mb": 950.0,
        "per_expert_4bit_all_layers_mb": 66.85,
        "per_expert_2bit_all_layers_mb": 34.50,
        "splash_178_dflash2_l8_1l_tps": (250.0, 320.0),
        "splash_178_dflash2_l8_1l_measured_decode_tps": 299.7,
        "splash_178_dflash2_l8_1l_measured_wall_tps": 293.4,
        "stock_mlx_b1_l1_ms": 8.787,
        "stock_mlx_b1_pad128_ms": {
            (24, 32): 37.314,
            (24, 24): 34.910,
            (24, 16): 32.304,
            (32, 32): 38.039,
            (32, 24): 35.138,
            (32, 16): 32.505,
        },
        "stock_mlx_b1_unbudgeted_ms": {16: 24.988, 24: 31.981, 32: 36.559},
        "quality_prob_sub": {
            (16, 32): (1.000, 0.0027),
            (24, 24): (1.000, 0.0068),
            (32, 48): (0.995, 0.0047),
            (32, 32): (0.990, 0.0130),
            (32, 24): (0.984, 0.0288),
        },
        "draft_4l_bf16_mb": 290.0,
        "draft_4l_mlx_m5_ms": {16: 2.60, 24: 2.90, 32: 3.20},
        "draft_4l_fused_metal_m5_ms": {16: 2.00, 24: 2.25, 32: 2.50},
    },
    "inkling_2_mini_nvfp4_m5max": {
        "source": "rd_2026_12_10_moespec.json (Inkling-2-Mini NVFP4 128E 3-loop 48v & 1-loop p2KV) & Benchs.md",
        "active_params_b": 4.2,
        "active_params_1loop_b": 1.6,
        "num_experts": 128,
        "top_k": 8,
        "layer_visits_3loop": 48,
        "dense_3loop_mb": 1100.0,
        "per_expert_3loop_mb": 214.4,
        "splash_178_dflash2_l8_1l_tps": (141.8, 152.7),
        "mlx_dflash2_l8_1l_unbud_tps": 97.17,
        "mlx_dflash2_l8_1l_b24_tps": 113.42,
        "mlx_dflash2_5l_draft_ms": 5.21,
        "stock_mlx_3loop_ms": {
            (24, 32): 87.209,
            (24, 24): 79.275,
            (24, 20): 75.028,
            (24, 16): 71.098,
            (32, 32): 85.700,
            (32, 24): 77.489,
            (32, 20): 73.214,
            (32, 16): 68.854,
        },
        "stock_mlx_1loop_p2kv_ms": {
            (24, 24): 37.220,
            (24, 16): 32.707,
            (32, 24): 36.235,
            (32, 16): 31.891,
            (32, 32): 41.500,
        },
        "quality_3loop_prob_sub": {
            (16, 24): (0.979, 0.0085),
            (24, 32): (0.979, 0.0110),
            (24, 24): (0.965, 0.0202),
            (32, 32): (0.969, 0.0135),
            (32, 24): (0.943, 0.0568),
        },
        "draft_4l_bf16_mb": 360.0,
        "draft_4l_mlx_m5_ms": {16: 3.10, 24: 3.30, 32: 3.50},
        "draft_4l_fused_metal_m5_ms": {16: 2.30, 24: 2.55, 32: 2.80},
    },
}


@dataclass(frozen=True)
class SingleStreamEstimate:
    """Deterministic single-stream user-visible tok/s estimate on Apple Silicon."""

    model: str
    hardware: str
    engine_regime: str
    block_size: int
    moespec_budget: int
    tpf: float
    draft_ms: float
    verify_ms: float
    step_ms: float
    visible_tps: float
    dram_mb_per_step: float
    mb_per_committed_tok: float
    bottleneck: str
    parity_top1_est: float | None
    parity_kl_est: float | None
    crosses_1000_tps: bool
    crosses_2000_tps: bool
    measured_anchor: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_single_stream_visible_tps(
    *,
    model: str,
    hardware: str = "m5_max_128gb",
    engine_regime: str = "mlx_stock",
    block_size: int = 32,
    moespec_budget: int = 24,
    tpf: float = 10.0,
) -> SingleStreamEstimate:
    """Deterministic single-stream user-visible `tok/s` roofline calibrated to `tb` silicon.

    Supported `model`:
      - `"qwen4_35b_a3b_4bit"`
      - `"qwen4_35b_a3b_2bit_experts"` (4-bit dense/shared + 2-bit routed experts)
      - `"inkling_2_mini_3loop_nvfp4"`
      - `"inkling_2_mini_1loop_p2kv_nvfp4"`

    Supported `hardware`: `"m5_max_128gb"`, `"m4_pro_48gb"`.

    Supported `engine_regime`:
      - `"mlx_stock"`: Stock MLX 0.32.2 (`pad64` on 128E M5, `pad128` on 256E M5, ungrouped on M4)
      - `"mlx_custom_nax"`: Native MLX with lowered grouped-QMM threshold (`M >= 24`, zero `pad128` waste)
      - `"fused_metal"`: Splash/oMLX-Metal-grade fused C++/Metal kernels + MoE-Spec + 4L TSD
    """
    if hardware not in HARDWARE_PROFILES:
        raise ValueError(f"Unknown hardware {hardware!r}; expected {sorted(HARDWARE_PROFILES)}")
    if block_size not in (16, 24, 32):
        raise ValueError(f"block_size must be in (16, 24, 32), got {block_size}")
    if moespec_budget <= 0:
        raise ValueError(f"moespec_budget must be > 0, got {moespec_budget}")
    if tpf <= 0.0 or tpf > float(block_size):
        raise ValueError(f"tpf ({tpf}) must be in (0, block_size={block_size}]")
    if engine_regime not in ("mlx_stock", "mlx_custom_nax", "fused_metal"):
        raise ValueError(
            f"engine_regime must be 'mlx_stock', 'mlx_custom_nax', or 'fused_metal', got {engine_regime!r}"
        )

    hw = HARDWARE_PROFILES[hardware]
    m5 = HARDWARE_PROFILES["m5_max_128gb"]
    bw_scale = m5.bw_sustained_gbs / hw.bw_sustained_gbs  # 1.0 on M5 Max, 2.261 on M4 Pro

    if model in ("qwen4_35b_a3b_4bit", "qwen4_35b_a3b_2bit_experts"):
        anc = MEASURED_ANCHORS["qwen4_35b_a3b_4bit_m5max"]
        is_2bit = model == "qwen4_35b_a3b_2bit_experts"
        per_exp_mb = anc["per_expert_2bit_all_layers_mb"] if is_2bit else anc["per_expert_4bit_all_layers_mb"]
        verify_dram_mb = anc["dense_and_shared_mb"] + float(moespec_budget) * per_exp_mb
        draft_mb = anc["draft_4l_bf16_mb"]
        total_dram_mb = verify_dram_mb + draft_mb
        compute_ms = (2.0 * anc["active_params_b"] * float(block_size)) / hw.fp16_tflops

        if engine_regime == "fused_metal":
            draft_m5 = anc["draft_4l_fused_metal_m5_ms"][block_size]
        else:
            draft_m5 = anc["draft_4l_mlx_m5_ms"][block_size]
        draft_ms = draft_m5 * (1.0 if hw.has_m5_nax else bw_scale)

        if engine_regime == "mlx_stock":
            if (block_size, moespec_budget) in anc["stock_mlx_b1_pad128_ms"]:
                base_v_m5 = anc["stock_mlx_b1_pad128_ms"][(block_size, moespec_budget)]
            else:
                ref_32 = anc["stock_mlx_b1_pad128_ms"].get((block_size, 32), 38.039)
                base_v_m5 = max(25.0, ref_32 + (moespec_budget - 32) * 0.345)
            if is_2bit:
                base_v_m5 = base_v_m5 - (moespec_budget * 0.16)
            if hw.has_m5_nax:
                verify_ms = base_v_m5
                bottleneck = "mlx_nax_threshold_bound"
            else:
                verify_ms = max(base_v_m5 * bw_scale, compute_ms + 8.0)
                bottleneck = "compute_bound" if compute_ms > (verify_dram_mb / hw.bw_sustained_gbs) else "bw_bound"
            anchor_note = "rd_2026_12_10_moespec.json B1_pad128 & stock L=16..32"

        elif engine_regime == "mlx_custom_nax":
            non_moe_m5 = {16: 9.0, 24: 10.2, 32: 11.4}[block_size]
            expert_dram_mb = float(moespec_budget) * per_exp_mb
            expert_ms_m5 = expert_dram_mb / 215.0
            v_m5 = max(non_moe_m5 + expert_ms_m5, compute_ms + 4.0)
            if hw.has_m5_nax:
                verify_ms = v_m5
                bottleneck = "dispatch_and_bw_bound"
            else:
                bw_ms = verify_dram_mb / (hw.bw_sustained_gbs * 0.65)
                verify_ms = max(bw_ms + 7.5, compute_ms + 6.5)
                bottleneck = "compute_bound" if compute_ms >= bw_ms else "bw_bound"
            anchor_note = "rd_2026_12_10_moespec.json M128_grouped_nax microbench slope (0.34ms/exp)"

        else:  # fused_metal
            eff_bw = hw.bw_sustained_gbs * (0.74 if not is_2bit else 0.77)
            fixed_ms = 2.2 if is_2bit else 2.5
            bw_ms = verify_dram_mb / eff_bw
            verify_ms = max(bw_ms, compute_ms) + fixed_ms
            bottleneck = "compute_bound" if compute_ms > bw_ms else "bw_bound"
            anchor_note = "Splash 1.7.8 fused-Metal efficiency + rd_2026_12_10_moespec.json DRAM model"

        q_pair = anc["quality_prob_sub"].get((block_size, moespec_budget))
        top1_est = q_pair[0] if q_pair else (0.984 if moespec_budget >= 24 else 0.965)
        kl_est = q_pair[1] if q_pair else (0.029 if moespec_budget >= 24 else 0.055)

    elif model in ("inkling_2_mini_3loop_nvfp4", "inkling_2_mini_1loop_p2kv_nvfp4"):
        anc = MEASURED_ANCHORS["inkling_2_mini_nvfp4_m5max"]
        is_1loop = model == "inkling_2_mini_1loop_p2kv_nvfp4"
        scale_loop = (16.0 / 48.0) if is_1loop else 1.0
        verify_dram_mb = (anc["dense_3loop_mb"] + float(moespec_budget) * anc["per_expert_3loop_mb"]) * scale_loop
        draft_mb = anc["draft_4l_bf16_mb"]
        total_dram_mb = verify_dram_mb + draft_mb
        active_b = anc["active_params_1loop_b"] if is_1loop else anc["active_params_b"]
        compute_ms = (2.0 * active_b * float(block_size)) / hw.fp16_tflops

        if engine_regime == "fused_metal":
            draft_m5 = anc["draft_4l_fused_metal_m5_ms"][block_size]
        else:
            draft_m5 = anc["draft_4l_mlx_m5_ms"][block_size]
        draft_ms = draft_m5 * (1.0 if hw.has_m5_nax else bw_scale)

        if engine_regime in ("mlx_stock", "mlx_custom_nax"):
            table = anc["stock_mlx_1loop_p2kv_ms"] if is_1loop else anc["stock_mlx_3loop_ms"]
            if (block_size, moespec_budget) in table:
                v_m5 = table[(block_size, moespec_budget)]
            else:
                ref = table.get((block_size, 24), 36.235 if is_1loop else 77.489)
                slope = 0.55 if is_1loop else 1.03
                v_m5 = max(18.0 if is_1loop else 50.0, ref + (moespec_budget - 24) * slope)
            if engine_regime == "mlx_custom_nax":
                v_m5 = v_m5 * (0.82 if block_size == 32 else 0.78)
            if hw.has_m5_nax:
                verify_ms = v_m5
                bottleneck = "bw_and_dispatch_bound"
            else:
                verify_ms = max(v_m5 * bw_scale, compute_ms + 12.0)
                bottleneck = "bw_bound"
            anchor_note = "rd_2026_12_10_moespec.json Inkling-2-Mini NVFP4 measured pad64 roofline"
        else:
            eff_bw = hw.bw_sustained_gbs * 0.72
            fixed_ms = 2.0 if is_1loop else 4.2
            bw_ms = verify_dram_mb / eff_bw
            verify_ms = max(bw_ms, compute_ms) + fixed_ms
            bottleneck = "compute_bound" if compute_ms > bw_ms else "bw_bound"
            anchor_note = "Splash/Metal NVFP4 efficiency + rd_2026_12_10_moespec.json DRAM model"

        if is_1loop:
            top1_est, kl_est = 0.870, 0.085
        else:
            q_pair = anc["quality_3loop_prob_sub"].get((block_size, moespec_budget))
            top1_est = q_pair[0] if q_pair else 0.955
            kl_est = q_pair[1] if q_pair else 0.035
    else:
        raise ValueError(f"Unsupported model {model!r}")

    step_ms = draft_ms + verify_ms
    visible_tps = float(tpf) / (step_ms / 1000.0)
    mb_per_tok = total_dram_mb / float(tpf)

    return SingleStreamEstimate(
        model=model,
        hardware=hardware,
        engine_regime=engine_regime,
        block_size=block_size,
        moespec_budget=moespec_budget,
        tpf=round(float(tpf), 2),
        draft_ms=round(draft_ms, 2),
        verify_ms=round(verify_ms, 2),
        step_ms=round(step_ms, 2),
        visible_tps=round(visible_tps, 1),
        dram_mb_per_step=round(total_dram_mb, 1),
        mb_per_committed_tok=round(mb_per_tok, 1),
        bottleneck=bottleneck,
        parity_top1_est=top1_est,
        parity_kl_est=kl_est,
        crosses_1000_tps=bool(visible_tps >= 1000.0),
        crosses_2000_tps=bool(visible_tps >= 2000.0),
        measured_anchor=anchor_note,
    )


def build_v3_local_speed_blueprint(
    *,
    tpf_grid: Sequence[float] = (6.0, 10.0, 14.0, 18.0),
) -> dict[str, Any]:
    """Generate the complete Track V3 local single-stream speed engineering blueprint."""
    qwen_sweeps: dict[str, list[dict[str, Any]]] = {}
    inkling_sweeps: dict[str, list[dict[str, Any]]] = {}

    for hw_id in ("m5_max_128gb", "m4_pro_48gb"):
        for regime in ("mlx_stock", "mlx_custom_nax", "fused_metal"):
            for model_id in ("qwen4_35b_a3b_4bit", "qwen4_35b_a3b_2bit_experts"):
                for L, B_exp in ((24, 24), (32, 24), (32, 32)):
                    key = f"{model_id}__{hw_id}__{regime}__L{L}_B{B_exp}"
                    qwen_sweeps[key] = [
                        estimate_single_stream_visible_tps(
                            model=model_id,
                            hardware=hw_id,
                            engine_regime=regime,
                            block_size=L,
                            moespec_budget=B_exp,
                            tpf=tpf,
                        ).to_dict()
                        for tpf in tpf_grid
                    ]

            for model_id in ("inkling_2_mini_3loop_nvfp4", "inkling_2_mini_1loop_p2kv_nvfp4"):
                for L, B_exp in ((24, 24), (32, 24), (32, 32)):
                    key = f"{model_id}__{hw_id}__{regime}__L{L}_B{B_exp}"
                    inkling_sweeps[key] = [
                        estimate_single_stream_visible_tps(
                            model=model_id,
                            hardware=hw_id,
                            engine_regime=regime,
                            block_size=L,
                            moespec_budget=B_exp,
                            tpf=tpf,
                        ).to_dict()
                        for tpf in tpf_grid
                    ]

    # Exact reference operating points for Section D prose (guaranteed consistent with tables)
    m5_q4_fm_14 = estimate_single_stream_visible_tps(
        model="qwen4_35b_a3b_4bit", hardware="m5_max_128gb", engine_regime="fused_metal",
        block_size=32, moespec_budget=24, tpf=14.0,
    )
    m5_q2_fm_18_l24 = estimate_single_stream_visible_tps(
        model="qwen4_35b_a3b_2bit_experts", hardware="m5_max_128gb", engine_regime="fused_metal",
        block_size=24, moespec_budget=24, tpf=18.0,
    )
    m5_q2_fm_18_l32_b20 = estimate_single_stream_visible_tps(
        model="qwen4_35b_a3b_2bit_experts", hardware="m5_max_128gb", engine_regime="fused_metal",
        block_size=32, moespec_budget=20, tpf=18.0,
    )
    m4_q4_fm_14_l24 = estimate_single_stream_visible_tps(
        model="qwen4_35b_a3b_4bit", hardware="m4_pro_48gb", engine_regime="fused_metal",
        block_size=24, moespec_budget=24, tpf=14.0,
    )
    m4_q2_fm_18_l24 = estimate_single_stream_visible_tps(
        model="qwen4_35b_a3b_2bit_experts", hardware="m4_pro_48gb", engine_regime="fused_metal",
        block_size=24, moespec_budget=24, tpf=18.0,
    )

    return {
        "schema_version": "1.0",
        "track": "Track V3 — 100% Local Single-Mac Single-Stream Speed Breakthrough (MoE-Spec L=24..32 + Shallow 4L TSD Drafter)",
        "date": "2026-12-10",
        "source_artifacts": [
            "ApexSwarm/benchmarks/rd_2026_12_10_moespec.json",
            "ApexSwarm/benchmarks/rd_2026_12_10_radical.json",
            "ApexSwarm/benchmarks/rd_2026_12_10_dual_mac_tb.json",
            "ApexSwarm/Benchs.md",
        ],
        "hardware_profiles": {k: asdict(v) for k, v in HARDWARE_PROFILES.items()},
        "drafter_architecture": {
            "module": "ApexSwarm/inkling_lab/tsd_drafter.py",
            "class": "ShallowTSDBlockDrafter",
            "qwen4_config": asdict(TSDDrafterConfig.for_qwen4_35b_a3b()),
            "qwen4_active_weight_mb_bf16": TSDDrafterConfig.for_qwen4_35b_a3b().estimated_active_weight_mb,
            "inkling_config": asdict(TSDDrafterConfig.for_inkling_2_mini()),
            "inkling_active_weight_mb_bf16": TSDDrafterConfig.for_inkling_2_mini().estimated_active_weight_mb,
            "why_shallow_non_looped_bf16": (
                "R2 Basil-1B-TSD proved 29 sequential looped blocks floor B=1 at 15.0-15.6 ms "
                "even at 100-190 MB/tok, and Q4 dequantization is 20-66% SLOWER than BF16 at "
                "B>=4 (128+ tok/fwd) while dropping coding accuracy 4/4 -> 0/4. A 4-layer "
                "non-looped BF16 block drafter cuts draft pass latency to ~2.2-3.5 ms on M5 Max "
                "while retaining TSD KL(p_early || stop_grad(p_commit)) step-0 confidence sharpening."
            ),
            "r2_underflow_bug_fix": (
                "All token entropies and TSD KL divergences run strictly in FP32 via "
                "`safe_log_softmax_and_probs` + `mx.where(p > 0, -p * log_p, 0.0)` with finite "
                "masked log-prob floors, eliminating PyTorch-MPS BF16 `0 * -inf -> NaN/0.0` blind commits."
            ),
        },
        "section_a_current_splash_178_dflash2_l8_baselines": {
            "m5_max_128gb": {
                "qwen4_35b_a3b_ud_q4_k_xl_dflash2_l8": {
                    "single_stream_visible_tps_range": [250.0, 320.0],
                    "measured_1l_decode_tps": 299.7,
                    "measured_1l_wall_tps": 293.4,
                    "measured_1l_ar_no_dflash_tps": 137.7,
                    "source": "Benchs.md (Splash 1.7.7/1.7.8 1L..8L shootout) & rd_2026_12_10_dual_mac_tb.json",
                },
                "inkling_2_mini_nvfp4_dflash2_l8": {
                    "splash_1l_visible_tps_range": [141.8, 152.7],
                    "splash_v31_reasoning_tps": 112.0,
                    "native_mlx_1l_unbudgeted_tps": 97.17,
                    "native_mlx_1l_moespec_b24_tps": 113.42,
                    "native_mlx_5l_dflash2_draft_ms": 5.21,
                    "native_mlx_verify_ms_l8": 47.60,
                    "source": "Benchs.md & rd_2026_12_10_moespec.json live_dflash2_L8_ab",
                },
            },
            "m4_pro_48gb": {
                "qwen4_35b_a3b_ud_q4_k_xl_dflash2_l8": {
                    "single_stream_visible_tps_est_range": [110.0, 145.0],
                    "measured_1l_ud_q6_k_xl_decode_tps": 57.61,
                    "measured_1l_ud_q6_k_xl_wall_tps": 52.10,
                    "bw_scaling_vs_m5_max": 0.442,
                    "source": "rd_2026_12_10_dual_mac_tb.json (M4 Pro 48GB) + 230/520 sustained BW ratio",
                },
                "inkling_2_mini_nvfp4_dflash2_l8": {
                    "single_stream_visible_tps_est_range": [62.0, 68.0],
                    "note": "M4 Pro lacks M5 NAX tensor units (`_IS_M5_NAX=False`); pad64 disabled to avoid 1.96x slowdown.",
                },
            },
        },
        "section_b_moespec_plus_shallow_4l_tsd_sweeps": {
            "tpf_grid": list(tpf_grid),
            "headline_single_stream_m5_max_L32_B24": {
                "qwen4_4bit_mlx_stock_pad128": qwen_sweeps["qwen4_35b_a3b_4bit__m5_max_128gb__mlx_stock__L32_B24"],
                "qwen4_4bit_mlx_custom_nax": qwen_sweeps["qwen4_35b_a3b_4bit__m5_max_128gb__mlx_custom_nax__L32_B24"],
                "qwen4_4bit_fused_metal": qwen_sweeps["qwen4_35b_a3b_4bit__m5_max_128gb__fused_metal__L32_B24"],
                "qwen4_2bit_experts_fused_metal": qwen_sweeps["qwen4_35b_a3b_2bit_experts__m5_max_128gb__fused_metal__L32_B24"],
                "inkling_3loop_mlx_stock_pad64": inkling_sweeps["inkling_2_mini_3loop_nvfp4__m5_max_128gb__mlx_stock__L32_B24"],
                "inkling_1loop_p2kv_mlx_stock": inkling_sweeps["inkling_2_mini_1loop_p2kv_nvfp4__m5_max_128gb__mlx_stock__L32_B24"],
            },
            "headline_single_stream_m4_pro_48gb_L24_B24": {
                "qwen4_4bit_mlx_stock": qwen_sweeps["qwen4_35b_a3b_4bit__m4_pro_48gb__mlx_stock__L24_B24"],
                "qwen4_4bit_fused_metal": qwen_sweeps["qwen4_35b_a3b_4bit__m4_pro_48gb__fused_metal__L24_B24"],
                "qwen4_2bit_experts_fused_metal": qwen_sweeps["qwen4_35b_a3b_2bit_experts__m4_pro_48gb__fused_metal__L24_B24"],
                "inkling_3loop_mlx_stock": inkling_sweeps["inkling_2_mini_3loop_nvfp4__m4_pro_48gb__mlx_stock__L24_B24"],
            },
            "full_qwen4_sweeps": qwen_sweeps,
            "full_inkling_sweeps": inkling_sweeps,
        },
        "section_c_host_engine_verdict": {
            "can_splash_178_host_moespec_plus_custom_tsd_L16_32": False,
            "can_tensorfold_1310_host_moespec_plus_custom_tsd_L16_32": False,
            "required_host_engine": "Native MLX (`ApexSwarm/inkling_lab/server.py` / `oMLX` / `apex_mlx`) + custom Metal low-M grouped-NAX kernel",
            "binary_inspection_evidence": {
                "splash_178": (
                    "Closed compiled C++/Metal engine (`engine/splash` + 101.6 MB `splash.metallib`). "
                    "Hard-validates `DFlash2DraftModel` schema (`draft is not a DFlash2 model`) and fixed "
                    "compiled prefill/verify row layouts (`-row KV target+draft prefill [M32]`, `--verify-rows auto|all`). "
                    "Has ZERO MoE-Spec per-block expert budgeting (`--expert-memory` is SSD streaming cache only) "
                    "and ZERO hook for custom TSD entropy-gated drafters or ParityGate verification. Even if a TSD "
                    "drafter were exported in strict DFlash2 format at L=16..32, verifying L=24..32 in Splash without "
                    "MoE-Spec triggers the 256E expert-union DRAM explosion (96-119 unique experts -> 7.9-9.6 GB/step)."
                ),
                "tensorfold_1310": (
                    "Closed compiled Zig/Metal executable (`bin/tensorfold-native`, 25.6 MB with embedded Metal kernels). "
                    "Hardcodes specific released target+drafter pairs (`--drafter` rejects mismatched configs with "
                    "`DraftForAnotherTarget`) and exposes NO MoE-Spec expert budget flag (`--ssd-experts` is SSD residency only)."
                ),
                "native_mlx_action_item": (
                    "Native MLX (`inkling_lab` / `oMLX` / `apex_mlx`) ALREADY wires `moespec.py` (`prob_sum + substitution`) "
                    "and custom drafters. However, stock MLX 0.32.2 gates M5 NAX grouped `gather_qmm` behind `M*k/E >= 4` "
                    "(`M>=128` for 256E Qwen4), penalizing B=1 L=24..32 to 35-38 ms (`pad128`). Lowering that dispatch "
                    "threshold to `M>=24` (via custom `mx.fast.metal_kernel` or MLX C++ patch) is the #1 engine unlock "
                    "cutting B=1 verify latency from 35.1 ms -> ~18.9 ms in MLX (~9.1 ms in fused C++/Metal)."
                ),
            },
        },
        "section_d_scientific_honesty_1000_vs_2000_tps_constraints": {
            "crossing_1000_tps_single_stream_local": {
                "m5_max_128gb": {
                    "achievable_on_qwen4_35b_a3b": True,
                    "achievable_on_inkling_2_mini_3loop": False,
                    "physics_budget": "<= 1.00 ms/tok -> <= 520 MB/tok sustained BW AND (L/TPF)*P_active <= 40.5B",
                    "example_operating_point": m5_q4_fm_14.to_dict(),
                    "required_conditions": [
                        f"Fused Metal / patched low-M grouped-NAX MoE-Spec engine cutting Qwen4 L=32 B=24 verify to {m5_q4_fm_14.verify_ms} ms (stock MLX 35.1 ms pad128 caps at ~365-470 tok/s).",
                        f"Shallow 4L BF16 TSD drafter running in {m5_q4_fm_14.draft_ms} ms and sustaining TPF >= 12-14 on L=24..32 (14 / {m5_q4_fm_14.step_ms} ms = {m5_q4_fm_14.visible_tps} tok/s in 4-bit!).",
                        "Why Inkling-2-Mini 3-loop cannot cross 1,000 tok/s: 48 heavy layer visits read 6,273 MB/step even at B=24 -> hard 12.1 ms BW floor on M5 Max before any drafter or dispatch overhead.",
                    ],
                },
                "m4_pro_48gb": {
                    "achievable_on_qwen4_35b_a3b_4bit": False,
                    "achievable_on_qwen4_35b_a3b_2bit_borderline_high_tpf": bool(m4_q2_fm_18_l24.crosses_1000_tps),
                    "achievable_on_inkling_2_mini_3loop": False,
                    "physics_budget": "<= 230 MB/tok sustained BW AND (L/TPF)*P_active <= 6.75B (13.5 TFLOPS compute wall!)",
                    "example_4bit_point": m4_q4_fm_14_l24.to_dict(),
                    "example_2bit_point": m4_q2_fm_18_l24.to_dict(),
                    "honest_ceiling_qwen4": (
                        f"On M4 Pro 48 GB (230 GB/s sustained, 13.5 TFLOPS, NO NAX), Qwen4-35B-A3B 4-bit L=24 B=24 "
                        f"fused Metal hits {m4_q4_fm_14_l24.visible_tps} tok/s at TPF=14 ({m4_q4_fm_14_l24.step_ms} ms/step) "
                        f"and cannot reach 1,000 tok/s even at TPF=18. With 2-bit routed experts it flips compute-bound "
                        f"(10.7 ms compute at L=24, 14.2 ms at L=32), barely touching {m4_q2_fm_18_l24.visible_tps} tok/s "
                        f"only at extreme TPF=18 ({m4_q2_fm_18_l24.step_ms} ms/step). Reliable >= 1,000 tok/s 1L on M4 Pro "
                        f"requires a <= 1.5-2.0B active 2-bit model."
                    ),
                },
            },
            "crossing_2000_tps_single_stream_local": {
                "m5_max_128gb": {
                    "achievable_on_qwen4_4bit": False,
                    "achievable_on_qwen4_2bit_experts_with_fused_metal": bool(
                        m5_q2_fm_18_l24.crosses_2000_tps or m5_q2_fm_18_l32_b20.crosses_2000_tps
                    ),
                    "physics_budget": "<= 0.50 ms/tok -> <= 260 MB/tok sustained BW AND (L/TPF)*P_active <= 20.25B",
                    "example_operating_points": {
                        "qwen4_2bit_L24_B24_TPF18": m5_q2_fm_18_l24.to_dict(),
                        "qwen4_2bit_L32_B20_TPF18": m5_q2_fm_18_l32_b20.to_dict(),
                    },
                    "required_conditions_all_four": [
                        "1. Sub-4-bit routed experts (2-bit / EXL3-2bpw / Ternary on the 256 routed experts, keeping dense/shared at 4-bit): cuts B=24 verify traffic from 2,554 MB -> 1,778 MB (1,640 MB at B=20).",
                        f"2. Fused C++/Metal engine with native low-M grouped-NAX MoE-Spec (B=20..24, L=24..32): verify {m5_q2_fm_18_l32_b20.verify_ms}-{m5_q2_fm_18_l24.verify_ms} ms + 4L TSD draft {m5_q2_fm_18_l24.draft_ms}-{m5_q2_fm_18_l32_b20.draft_ms} ms -> step {m5_q2_fm_18_l32_b20.step_ms}-{m5_q2_fm_18_l24.step_ms} ms.",
                        f"3. High acceptance TPF >= 18 ({m5_q2_fm_18_l24.visible_tps}-{m5_q2_fm_18_l32_b20.visible_tps} tok/s) — achievable on structured code/JSON/diffs, NOT open-ended creative prose where TPF sits at 8-12 (~900-1,350 tok/s).",
                        "4. To sustain 2,000 tok/s at modest TPF=10-12 on general prose locally requires EITHER a native zero-drafter Block-Diffusion/TiDAR 35B-A3B 2-bit MoE, an ultra-sparse <=1.5B-active MoE, OR higher-BW hardware (>= 800-1,000 GB/s such as M5 Ultra / M6 Max).",
                    ],
                },
                "m4_pro_48gb": {
                    "achievable_on_35b_a3b_class": False,
                    "reason": (
                        "Physically impossible on any 3B-active 35B MoE on M4 Pro 48 GB (115 MB/tok sustained BW wall + "
                        "13.5 TFLOPS compute wall -> ceiling <= ~1,000 tok/s 1L even with 2-bit experts & TPF=18). "
                        "Crossing 2,000 tok/s 1L on M4 Pro requires <= 1.0-1.5B active params at <= 2 bpw and TPF >= 16."
                    ),
                },
            },
        },
    }
