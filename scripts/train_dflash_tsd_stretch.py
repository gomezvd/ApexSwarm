#!/usr/bin/env python3
"""On-Policy TSD Stretch Fine-Tuning (`L=16 -> L=24/32` + Chained `16+16=32`) for Qwen3.6 DFlash.

Warm-starts directly from pretrained `z-lab/Qwen3.6-35B-A3B-DFlash` weights using FP32 master
weights + BF16 compute (`lora`, `top_layers_attn`, or `full` trainable scopes), and optimizes
on-policy Temporal Self-Distillation:

    L_total = w_ce * CE(target)
            + w_tgt_kl * KL(p_target || p_draft)
            + w_tsd * KL(p_early || stop_grad(p_commit))

where:
  - `p_early`  = single-pass draft distribution over `[anchor, MASK * (L - 1)]` (`L in {24, 32}`)
  - `p_commit` = on-policy Pass-2 refined distribution over `[anchor, filled_prefix, MASK_tail]`
                 (simultaneously training single-pass stretched `L=24/32` AND chained `16+16=32`!)

Saves a merged, drop-in 91-tensor BF16 checkpoint (`strict=True` compatible with
`Qwen36DFlashDrafter.from_pretrained`) to `ApexSwarm/output/dflash_qwen36_tsd_L32/`.

Usage (Phase 2 Live GPU on tb):
    python ApexSwarm/scripts/train_dflash_tsd_stretch.py \
        --train-scope lora \
        --steps 200 \
        --block-sizes 24,32 \
        --output-dir ApexSwarm/output/dflash_qwen36_tsd_L32

Usage (CPU-only Dry-Run):
    python ApexSwarm/scripts/train_dflash_tsd_stretch.py --dry-run --steps 4 --output-dir <path>
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

_APEX_ROOT = Path(__file__).resolve().parents[1]
if str(_APEX_ROOT) not in sys.path:
    sys.path.insert(0, str(_APEX_ROOT))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

from inkling_lab.v3_spec_engine import (
    DEFAULT_TARGET_MODEL_DIR,
    Qwen36DFlashConfig,
    Qwen36DFlashDrafter,
    SyntheticHybridTargetModel,
    find_local_qwen36_dflash_dir,
    make_target_cache,
    target_embed_tokens,
    target_forward_with_taps,
    target_lm_head,
)

# ---------------------------------------------------------------------------
# Curated On-Policy Training Prompts (Code, JSON Tool-Calls, Diffs, Prose)
# ---------------------------------------------------------------------------

ON_POLICY_TRAINING_PROMPTS: list[str] = [
    (
        "Write a Python 3.12 async LRU cache with TTL expiration, lock coalescing for "
        "in-flight keys, and clean type hints."
    ),
    (
        "Output a valid JSON object containing an execution plan of 5 agent tool calls "
        "(`rg_search`, `read_file`, `edit_file`, `pytest_run`, `git_diff`) with arguments."
    ),
    (
        "Produce a unified git diff refactoring a blocking requests HTTP client into a "
        "streaming retry-capable httpx client with exponential backoff."
    ),
    (
        "Explain how block-diffusion speculative decoding stretches acceptance length from "
        "L=16 to L=32 using Temporal Self-Distillation and MoE expert budgeting."
    ),
    (
        "Implement a thread-safe ring buffer in Python with O(1) push/pop, batch drain, "
        "and zero-copy memoryview slices for telemetry logs."
    ),
    (
        "Write a JSON schema and two valid example payloads for a distributed build system "
        "artifact manifest including sha256 checksums, platform tags, and dependencies."
    ),
    (
        "Produce a unified git diff fixing an off-by-one bug in a sliding-window KV cache "
        "eviction routine and adding a regression unit test."
    ),
    (
        "Write a concise technical design memo comparing hybrid GatedDeltaNet linear attention "
        "state rollback versus standard softmax KV cache truncation."
    ),
]


# ---------------------------------------------------------------------------
# Mixed-Precision FP32-Master / BF16-Compute Linear & LoRA Wrappers
# ---------------------------------------------------------------------------


class MixedPrecisionLinear(nn.Module):
    """Linear layer keeping FP32 master weights while running compute in `compute_dtype`."""

    def __init__(self, base: nn.Linear, compute_dtype: mx.Dtype = mx.bfloat16):
        super().__init__()
        self.weight = base.weight.astype(mx.float32)
        self.bias = base.bias.astype(mx.float32) if getattr(base, "bias", None) is not None else None
        self.compute_dtype = compute_dtype

    def __call__(self, x: mx.array) -> mx.array:
        x_c = x.astype(self.compute_dtype)
        w_c = self.weight.astype(self.compute_dtype)
        y = mx.matmul(x_c, w_c.T)
        if self.bias is not None:
            y = y + self.bias.astype(self.compute_dtype)
        return y

    def to_standard_linear(self, save_dtype: mx.Dtype = mx.bfloat16) -> nn.Linear:
        out_dim, in_dim = self.weight.shape
        lin = nn.Linear(in_dim, out_dim, bias=(self.bias is not None))
        lin.weight = self.weight.astype(save_dtype)
        if self.bias is not None:
            lin.bias = self.bias.astype(save_dtype)
        return lin


class LoRALinear(nn.Module):
    """Low-rank adapter with frozen base weights and FP32 master LoRA parameters.

    Initialized with `lora_b = 0` so step-0 output is 100% bit-identical to the
    pretrained `z-lab/Qwen3.6-35B-A3B-DFlash` checkpoint. Merges cleanly back into
    standard `nn.Linear` with zero runtime overhead.
    """

    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int = 16,
        alpha: float = 32.0,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ):
        super().__init__()
        out_dim, in_dim = base.weight.shape
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.compute_dtype = compute_dtype

        # Keep frozen base weight compact in compute_dtype; trainable LoRA in FP32 master
        self.base_weight = mx.stop_gradient(base.weight.astype(compute_dtype))
        self.lora_a = mx.random.normal((self.rank, in_dim), dtype=mx.float32) * (
            1.0 / math.sqrt(float(in_dim))
        )
        self.lora_b = mx.zeros((out_dim, self.rank), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        x_c = x.astype(self.compute_dtype)
        base_out = mx.matmul(x_c, self.base_weight.T)
        a_c = self.lora_a.astype(self.compute_dtype)
        b_c = self.lora_b.astype(self.compute_dtype)
        lora_out = mx.matmul(mx.matmul(x_c, a_c.T), b_c.T) * self.scale
        return base_out + lora_out

    def merge_to_linear(self, save_dtype: mx.Dtype = mx.bfloat16) -> nn.Linear:
        out_dim, in_dim = self.base_weight.shape
        merged = self.base_weight.astype(mx.float32) + self.scale * mx.matmul(
            self.lora_b.astype(mx.float32),
            self.lora_a.astype(mx.float32),
        )
        lin = nn.Linear(in_dim, out_dim, bias=False)
        lin.weight = merged.astype(save_dtype)
        return lin


def apply_training_scope(
    drafter: Qwen36DFlashDrafter,
    *,
    scope: str,
    compute_dtype: mx.Dtype,
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    top_k_layers: int = 4,
    lora_include_fc: bool = True,
) -> dict[str, int]:
    """Configure FP32 master weights + BF16 forward and freeze/unfreeze parameters."""
    if scope not in ("lora", "top_layers_attn", "full"):
        raise ValueError(f"Unsupported train scope: {scope!r}")

    if scope == "lora":
        drafter.freeze()
        if lora_include_fc:
            drafter.fc = LoRALinear(
                drafter.fc, rank=lora_rank, alpha=lora_alpha, compute_dtype=compute_dtype
            )
            drafter.fc.freeze(keys=["base_weight"])
            drafter.fc.unfreeze(keys=["lora_a", "lora_b"])
        for layer in drafter.layers:
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                wrapped = LoRALinear(
                    getattr(layer.self_attn, attr),
                    rank=lora_rank,
                    alpha=lora_alpha,
                    compute_dtype=compute_dtype,
                )
                wrapped.freeze(keys=["base_weight"])
                wrapped.unfreeze(keys=["lora_a", "lora_b"])
                setattr(layer.self_attn, attr, wrapped)
            for attr in ("gate_proj", "up_proj", "down_proj"):
                wrapped = LoRALinear(
                    getattr(layer.mlp, attr),
                    rank=lora_rank,
                    alpha=lora_alpha,
                    compute_dtype=compute_dtype,
                )
                wrapped.freeze(keys=["base_weight"])
                wrapped.unfreeze(keys=["lora_a", "lora_b"])
                setattr(layer.mlp, attr, wrapped)
    else:
        # Promote master weights to FP32 and wrap Linear projections for BF16 forward
        drafter.fc = MixedPrecisionLinear(drafter.fc, compute_dtype=compute_dtype)
        drafter.hidden_norm.weight = drafter.hidden_norm.weight.astype(mx.float32)
        drafter.norm.weight = drafter.norm.weight.astype(mx.float32)
        for layer in drafter.layers:
            layer.input_layernorm.weight = layer.input_layernorm.weight.astype(mx.float32)
            layer.post_attention_layernorm.weight = layer.post_attention_layernorm.weight.astype(
                mx.float32
            )
            layer.self_attn.q_norm.weight = layer.self_attn.q_norm.weight.astype(mx.float32)
            layer.self_attn.k_norm.weight = layer.self_attn.k_norm.weight.astype(mx.float32)
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(
                    layer.self_attn,
                    attr,
                    MixedPrecisionLinear(getattr(layer.self_attn, attr), compute_dtype=compute_dtype),
                )
            for attr in ("gate_proj", "up_proj", "down_proj"):
                setattr(
                    layer.mlp,
                    attr,
                    MixedPrecisionLinear(getattr(layer.mlp, attr), compute_dtype=compute_dtype),
                )

        if scope == "top_layers_attn":
            drafter.freeze()
            drafter.fc.unfreeze()
            drafter.hidden_norm.unfreeze()
            drafter.norm.unfreeze()
            n_layers = len(drafter.layers)
            start_top = max(0, n_layers - int(top_k_layers))
            for i, layer in enumerate(drafter.layers):
                # Always train full-block attention across all layers for L=16->32 context stretch
                layer.self_attn.unfreeze()
                layer.input_layernorm.unfreeze()
                if i >= start_top:
                    layer.unfreeze()
        else:
            drafter.unfreeze()

    total_params = sum(int(v.size) for _, v in tree_flatten(drafter.parameters()))
    trainable_params = sum(int(v.size) for _, v in tree_flatten(drafter.trainable_parameters()))
    return {"total_params": total_params, "trainable_params": trainable_params}


def merge_and_unwrap_drafter(
    drafter: Qwen36DFlashDrafter,
    *,
    save_dtype: mx.Dtype = mx.bfloat16,
) -> Qwen36DFlashDrafter:
    """Merge LoRA / unwrap MixedPrecisionLinear back to exact 91-key `Qwen36DFlashDrafter`."""

    def _unwrap(mod: Any) -> Any:
        if isinstance(mod, LoRALinear):
            return mod.merge_to_linear(save_dtype=save_dtype)
        if isinstance(mod, MixedPrecisionLinear):
            return mod.to_standard_linear(save_dtype=save_dtype)
        return mod

    drafter.fc = _unwrap(drafter.fc)
    drafter.hidden_norm.weight = drafter.hidden_norm.weight.astype(save_dtype)
    drafter.norm.weight = drafter.norm.weight.astype(save_dtype)
    for layer in drafter.layers:
        layer.input_layernorm.weight = layer.input_layernorm.weight.astype(save_dtype)
        layer.post_attention_layernorm.weight = layer.post_attention_layernorm.weight.astype(
            save_dtype
        )
        layer.self_attn.q_norm.weight = layer.self_attn.q_norm.weight.astype(save_dtype)
        layer.self_attn.k_norm.weight = layer.self_attn.k_norm.weight.astype(save_dtype)
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(layer.self_attn, attr, _unwrap(getattr(layer.self_attn, attr)))
        for attr in ("gate_proj", "up_proj", "down_proj"):
            setattr(layer.mlp, attr, _unwrap(getattr(layer.mlp, attr)))

    drafter.unfreeze()
    mx.eval(drafter.parameters())
    return drafter


# ---------------------------------------------------------------------------
# On-Policy Trajectory Collection (Compact Top-K Teacher Distillation)
# ---------------------------------------------------------------------------


@dataclass
class OnPolicyTrajectory:
    """Single on-policy target rollout with hidden taps and compact Top-K teacher logits."""

    prompt_name: str
    token_ids: mx.array  # [T] int32
    taps: mx.array  # [1, T, N_taps * D] bfloat16/float32
    topk_ids: mx.array  # [T, K] int32 (predicts token t+1 at row t)
    topk_logprobs: mx.array  # [T, K] float32


def _extract_topk_teacher(logits_2d: mx.array, top_k: int) -> tuple[mx.array, mx.array]:
    """Compute exact normalized Top-K teacher indices & log-probs from `[T, V]` logits."""
    V = int(logits_2d.shape[-1])
    K = min(int(top_k), V)
    lg = logits_2d.astype(mx.float32)
    lse = mx.logsumexp(lg, axis=-1, keepdims=True)
    log_p = lg - lse
    # argpartition is O(V) vs O(V log V) full sort
    if K < V:
        part_idx = mx.argpartition(-log_p, kth=K - 1, axis=-1)[:, :K]
        part_lp = mx.take_along_axis(log_p, part_idx, axis=-1)
    else:
        part_idx = mx.broadcast_to(mx.arange(V, dtype=mx.int32)[None, :], log_p.shape)
        part_lp = log_p
    return part_idx.astype(mx.int32), part_lp.astype(mx.float32)


def collect_on_policy_trajectories(
    target_model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    target_layer_ids: tuple[int, ...],
    gen_tokens_per_prompt: int = 128,
    top_k: int = 64,
    compute_dtype: mx.Dtype = mx.bfloat16,
) -> list[OnPolicyTrajectory]:
    """Generate greedy on-policy trajectories from target model and capture taps + Top-K logits."""
    trajectories: list[OnPolicyTrajectory] = []
    for idx, prompt in enumerate(prompts):
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                p_ids = list(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}],
                        tokenize=True,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
            except TypeError:
                p_ids = list(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}],
                        tokenize=True,
                        add_generation_prompt=True,
                    )
                )
        else:
            p_ids = list(tokenizer.encode(prompt))

        cache = make_target_cache(target_model)
        seq_ids = [int(x) for x in p_ids]
        prompt_arr = mx.array([seq_ids], dtype=mx.int32)
        prefill_logits, _ = target_forward_with_taps(
            target_model,
            prompt_arr,
            cache,
            target_layer_ids=(),
            lm_head_last_only=True,
        )
        cur_tok = int(mx.argmax(prefill_logits[:, -1, :], axis=-1).item())
        seq_ids.append(cur_tok)

        eos_id = getattr(tokenizer, "eos_token_id", None)
        for _ in range(max(0, int(gen_tokens_per_prompt) - 1)):
            step_logits, _ = target_forward_with_taps(
                target_model,
                mx.array([[cur_tok]], dtype=mx.int32),
                cache,
                target_layer_ids=(),
                lm_head_last_only=True,
            )
            cur_tok = int(mx.argmax(step_logits[:, -1, :], axis=-1).item())
            seq_ids.append(cur_tok)
            if eos_id is not None and cur_tok == int(eos_id):
                break

        # One clean full-sequence pass to capture aligned taps + Top-K teacher distributions
        full_arr = mx.array([seq_ids], dtype=mx.int32)
        fresh_cache = make_target_cache(target_model)
        full_logits, full_taps = target_forward_with_taps(
            target_model,
            full_arr,
            fresh_cache,
            target_layer_ids=target_layer_ids,
            lm_head_last_only=False,
        )
        assert full_logits is not None and full_taps is not None
        topk_ids, topk_lp = _extract_topk_teacher(full_logits[0], top_k=top_k)
        tok_arr = mx.array(seq_ids, dtype=mx.int32)
        taps_cast = full_taps.astype(compute_dtype)
        mx.eval(tok_arr, taps_cast, topk_ids, topk_lp)
        trajectories.append(
            OnPolicyTrajectory(
                prompt_name=f"prompt_{idx}",
                token_ids=tok_arr,
                taps=taps_cast,
                topk_ids=topk_ids,
                topk_logprobs=topk_lp,
            )
        )
    return trajectories


# ---------------------------------------------------------------------------
# On-Policy TSD Stretched Loss (`KL(target) + KL(p_early || stop_grad(p_commit))`)
# ---------------------------------------------------------------------------


def build_commit_input_ids(
    anchor_id: int,
    step0_logits: mx.array,
    *,
    mask_token_id: int,
    block_size: int,
    commit_prefix_len: int = 16,
    confidence_threshold: float = 0.65,
) -> mx.array:
    """Build on-policy partially committed Pass-2 input block `[1, L]`.

    Fills the first half (`1 .. commit_prefix_len - 1`, matching chained `16+16=32`!)
    with stop-gradient on-policy `argmax(step0_logits)` predictions whenever confidence
    exceeds `confidence_threshold` (always filling at least the top-confidence prefix so
    Pass-2 sees realistic chained conditioning), while keeping the stretched tail
    (`commit_prefix_len .. L - 1`) as `mask_token_id`.
    """
    lg = mx.stop_gradient(step0_logits[0].astype(mx.float32))  # [L-1, V]
    log_p = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    probs = mx.exp(log_p)
    top_ids = mx.argmax(lg, axis=-1).astype(mx.int32)  # [L-1]
    top_prob = mx.max(probs, axis=-1)  # [L-1]

    mx.eval(top_ids, top_prob)
    pred_list = [int(x) for x in top_ids.tolist()]
    prob_list = [float(x) for x in top_prob.tolist()]

    n_slots = block_size - 1
    max_fill = min(max(1, commit_prefix_len - 1), max(1, n_slots - 1))

    ids = [int(anchor_id)] + [int(mask_token_id)] * n_slots
    for j in range(max_fill):
        # Always fill slot 1..min(15, max_fill) if confident OR in immediate chained prefix
        if prob_list[j] >= confidence_threshold or j < min(max_fill, block_size // 2):
            ids[1 + j] = pred_list[j]
    return mx.array([ids], dtype=mx.int32)


def compute_stretched_tsd_loss(
    step0_logits: mx.array,
    commit_logits: mx.array,
    target_block_ids: mx.array,
    target_topk_ids: mx.array,
    target_topk_logprobs: mx.array,
    *,
    ce_weight: float = 0.50,
    target_kl_weight: float = 1.00,
    tsd_kl_weight: float = 0.50,
    pos_decay: float = 0.98,
    tail_boost: float = 1.25,
    tail_start_slot: int = 15,
) -> tuple[mx.array, dict[str, mx.array]]:
    """Compute stretched on-policy TSD loss over draft slots `1 .. L - 1`.

    Combines:
      1. Position-weighted Cross-Entropy on `step0_logits` and `commit_logits`
      2. Exact full-vocab-normalized Sparse Top-K Target KL:
         `0.5 * KL(p_target || p_step0) + 0.5 * KL(p_target || p_commit)`
      3. Reverse Mode-Seeking TSD Consistency:
         `KL(p_early || stop_grad(p_commit))`
         — sharpens single-pass `L=24/32` distribution onto the chained Pass-2 distribution!
    """
    s0 = step0_logits.astype(mx.float32)  # [1, K_slots, V]
    cm = commit_logits.astype(mx.float32)  # [1, K_slots, V]
    K_slots = int(s0.shape[1])

    # Position weights: preserve L=1..15 sharpness while boosting stretched tail 16..31
    raw_w = [
        (float(pos_decay) ** j) * (float(tail_boost) if j >= tail_start_slot else 1.0)
        for j in range(K_slots)
    ]
    pos_w = mx.array(raw_w, dtype=mx.float32)
    pos_w = pos_w / mx.maximum(mx.mean(pos_w), mx.array(1e-8, dtype=mx.float32))
    pos_w = pos_w[None, :]  # [1, K_slots]

    log_p_s0 = s0 - mx.logsumexp(s0, axis=-1, keepdims=True)
    log_p_cm = cm - mx.logsumexp(cm, axis=-1, keepdims=True)

    # 1. Target Cross-Entropy on exact next tokens
    tgt_ids = target_block_ids[:, 1:].astype(mx.int32)  # [1, K_slots]
    nll_s0 = -mx.take_along_axis(log_p_s0, tgt_ids[..., None], axis=-1).squeeze(-1)
    nll_cm = -mx.take_along_axis(log_p_cm, tgt_ids[..., None], axis=-1).squeeze(-1)
    loss_ce = 0.5 * mx.mean(nll_s0 * pos_w) + 0.5 * mx.mean(nll_cm * pos_w)

    # 2. Target Distillation KL(p_target || p_draft) using exact full-vocab log_p
    p_tgt = mx.softmax(target_topk_logprobs.astype(mx.float32), axis=-1)
    log_p_tgt = mx.log(mx.maximum(p_tgt, mx.array(1e-12, dtype=mx.float32)))
    s0_at_topk = mx.take_along_axis(log_p_s0, target_topk_ids.astype(mx.int32), axis=-1)
    cm_at_topk = mx.take_along_axis(log_p_cm, target_topk_ids.astype(mx.int32), axis=-1)
    kl_tgt_s0 = mx.maximum(mx.sum(p_tgt * (log_p_tgt - s0_at_topk), axis=-1), mx.array(0.0))
    kl_tgt_cm = mx.maximum(mx.sum(p_tgt * (log_p_tgt - cm_at_topk), axis=-1), mx.array(0.0))
    loss_target_kl = 0.5 * mx.mean(kl_tgt_s0 * pos_w) + 0.5 * mx.mean(kl_tgt_cm * pos_w)

    # 3. Temporal Self-Distillation KL(p_early || stop_grad(p_commit))
    p_early = mx.exp(log_p_s0)
    log_p_cm_sg = mx.stop_gradient(log_p_cm)
    kl_tsd = mx.maximum(mx.sum(p_early * (log_p_s0 - log_p_cm_sg), axis=-1), mx.array(0.0))
    loss_tsd = mx.mean(kl_tsd * pos_w)

    total = (
        float(ce_weight) * loss_ce
        + float(target_kl_weight) * loss_target_kl
        + float(tsd_kl_weight) * loss_tsd
    )

    # Greedy top-1 match proxies (for live acceptance monitoring)
    s0_pred = mx.argmax(s0, axis=-1).astype(mx.int32)
    cm_pred = mx.argmax(cm, axis=-1).astype(mx.int32)
    acc_step0 = mx.mean((s0_pred == tgt_ids).astype(mx.float32))
    acc_commit = mx.mean((cm_pred == tgt_ids).astype(mx.float32))

    metrics = {
        "loss_total": total,
        "loss_ce": loss_ce,
        "loss_target_kl": loss_target_kl,
        "loss_tsd": loss_tsd,
        "top1_step0": acc_step0,
        "top1_commit": acc_commit,
    }
    return total, metrics


def _clip_grad_norm(grads: Any, max_norm: float) -> tuple[Any, float]:
    flat = [g.astype(mx.float32) for _, g in tree_flatten(grads)]
    if not flat:
        return grads, 0.0
    sq_sum = sum(mx.sum(g * g) for g in flat)
    norm = mx.sqrt(mx.maximum(sq_sum, mx.array(1e-12, dtype=mx.float32)))
    mx.eval(norm)
    norm_val = float(norm.item())
    if max_norm > 0.0 and norm_val > max_norm:
        scale = float(max_norm) / (norm_val + 1e-8)
        grads = tree_map(lambda g: g * scale, grads)
    return grads, norm_val


@dataclass
class TrainStepRecord:
    step: int
    block_size: int
    lr: float
    loss_total: float
    loss_ce: float
    loss_target_kl: float
    loss_tsd: float
    top1_step0: float
    top1_commit: float
    grad_norm: float
    step_ms: float


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    block_sizes = [int(x.strip()) for x in args.block_sizes.split(",") if x.strip()]
    if not block_sizes or any(b < 2 for b in block_sizes):
        raise ValueError(f"Invalid --block-sizes: {args.block_sizes!r}")

    compute_dtype = mx.bfloat16 if args.compute_dtype == "bf16" else mx.float32
    rng = random.Random(int(args.seed))
    prev_device = mx.default_device()
    if args.dry_run:
        mx.set_default_device(mx.cpu)

    try:
        mx.random.seed(int(args.seed))

        if args.dry_run:
            # Lightweight synthetic target + drafter strictly on CPU
            target_model = SyntheticHybridTargetModel(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=8,
                full_attention_interval=4,
            )
            dcfg = Qwen36DFlashConfig(
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                vocab_size=256,
                block_size=16,
                mask_token_id=255,
                target_layer_ids=(1, 3, 5, 6, 7),
                num_target_layers=8,
                rope_scaling=None,
            )
            drafter = Qwen36DFlashDrafter(dcfg)
            mx.eval(target_model.parameters(), drafter.parameters())

            class _TinyTok:
                eos_token_id = 0

                def encode(self, s: str) -> list[int]:
                    return [1 + (b % 250) for b in s.encode("utf-8")[:16]] or [1]

            tokenizer: Any = _TinyTok()
            prompts = ON_POLICY_TRAINING_PROMPTS[:2]
            gen_len = max(max(block_sizes) + 12, 48)
            top_k = 16
            source_dflash = "synthetic_cpu_dflash"
        else:
            from inkling_lab.moespec_nax import ensure_mlx_lm_gather_qmm_compat
            ensure_mlx_lm_gather_qmm_compat()
            from mlx_lm import load as mlx_lm_load

            print(f"[train_tsd] Loading target model: {args.target_model}", flush=True)
            target_model, tokenizer = mlx_lm_load(args.target_model)

            dflash_dir = (
                Path(args.dflash_model).expanduser()
                if args.dflash_model
                else find_local_qwen36_dflash_dir()
            )
            if dflash_dir is None:
                raise FileNotFoundError(
                    "Could not find z-lab/Qwen3.6-35B-A3B-DFlash; pass --dflash-model."
                )
            source_dflash = str(dflash_dir)
            print(f"[train_tsd] Warm-starting drafter from: {source_dflash}", flush=True)
            drafter = Qwen36DFlashDrafter.from_pretrained(dflash_dir, strict=True)
            prompts = ON_POLICY_TRAINING_PROMPTS[: int(args.num_prompts)]
            gen_len = int(args.gen_tokens_per_prompt)
            top_k = int(args.teacher_topk)

        # Configure FP32 master weights + BF16 forward & trainable parameter scope
        scope_stats = apply_training_scope(
            drafter,
            scope=args.train_scope,
            compute_dtype=compute_dtype,
            lora_rank=int(args.lora_rank),
            lora_alpha=float(args.lora_alpha),
            top_k_layers=int(args.top_k_layers),
        )
        print(
            f"[train_tsd] Scope={args.train_scope} | trainable="
            f"{scope_stats['trainable_params'] / 1e6:.2f}M / "
            f"{scope_stats['total_params'] / 1e6:.2f}M | compute={args.compute_dtype}",
            flush=True,
        )

        # Collect on-policy trajectories from target model
        t_col = time.perf_counter()
        trajectories = collect_on_policy_trajectories(
            target_model,
            tokenizer,
            prompts,
            target_layer_ids=drafter.target_layer_ids,
            gen_tokens_per_prompt=gen_len,
            top_k=top_k,
            compute_dtype=compute_dtype,
        )
        collect_sec = time.perf_counter() - t_col
        print(
            f"[train_tsd] Collected {len(trajectories)} on-policy trajectories in {collect_sec:.2f}s",
            flush=True,
        )

        optimizer = optim.AdamW(
            learning_rate=float(args.lr),
            weight_decay=float(args.weight_decay),
        )

        def _embed_sg(ids: mx.array) -> mx.array:
            return mx.stop_gradient(target_embed_tokens(target_model, ids)).astype(compute_dtype)

        def _lm_head_fn(h: mx.array) -> mx.array:
            return target_lm_head(target_model, h.astype(compute_dtype))

        def _loss_and_metrics(
            model: Qwen36DFlashDrafter,
            ctx_taps: mx.array,
            step0_emb: mx.array,
            commit_emb: mx.array,
            block_ids: mx.array,
            tgt_topk_ids: mx.array,
            tgt_topk_lp: mx.array,
        ) -> tuple[mx.array, dict[str, mx.array]]:
            proj_ctx = model.project_target_taps(ctx_taps)
            h_s0 = model(step0_emb, projected_target_hidden=proj_ctx, cache=None)
            h_cm = model(commit_emb, projected_target_hidden=proj_ctx, cache=None)
            lg_s0 = _lm_head_fn(h_s0[:, 1:, :])
            lg_cm = _lm_head_fn(h_cm[:, 1:, :])
            return compute_stretched_tsd_loss(
                lg_s0,
                lg_cm,
                block_ids,
                tgt_topk_ids,
                tgt_topk_lp,
                ce_weight=float(args.ce_weight),
                target_kl_weight=float(args.target_kl_weight),
                tsd_kl_weight=float(args.tsd_kl_weight),
                pos_decay=float(args.pos_decay),
                tail_boost=float(args.tail_boost),
            )

        value_and_grad_fn = nn.value_and_grad(drafter, _loss_and_metrics)

        history: list[TrainStepRecord] = []
        total_steps = int(args.steps)
        warmup_steps = min(int(args.warmup_steps), max(0, total_steps // 4))

        for step in range(total_steps):
            t_s0 = time.perf_counter()
            L = block_sizes[step % len(block_sizes)]
            traj = trajectories[step % len(trajectories)]
            T_total = int(traj.token_ids.shape[0])

            # Pick an anchor index leaving at least 4 context tokens and L block tokens
            min_anchor = min(max(4, T_total // 4), max(1, T_total - L))
            max_anchor = max(min_anchor, T_total - L)
            if max_anchor <= 0 or T_total < L + 1:
                raise RuntimeError(
                    f"Trajectory length {T_total} too short for block_size={L}"
                )
            anchor_pos = rng.randint(min_anchor, max_anchor)

            ctx_start = max(0, anchor_pos - int(args.max_ctx_len))
            ctx_taps = mx.stop_gradient(traj.taps[:, ctx_start:anchor_pos, :])
            block_ids = traj.token_ids[anchor_pos : anchor_pos + L][None, :]  # [1, L]
            # Teacher logits at positions [anchor_pos .. anchor_pos + L - 2] predict tokens [anchor_pos+1 .. anchor_pos+L-1]
            tgt_topk_ids = traj.topk_ids[anchor_pos : anchor_pos + L - 1][None, :, :]
            tgt_topk_lp = traj.topk_logprobs[anchor_pos : anchor_pos + L - 1][None, :, :]

            anchor_tok = int(block_ids[0, 0].item())
            step0_ids = mx.array(
                [[anchor_tok] + [drafter.mask_token_id] * (L - 1)],
                dtype=mx.int32,
            )
            step0_emb = _embed_sg(step0_ids)

            # Build on-policy Pass-2 committed input block (stop-grad) for TSD + chained 16+16!
            with_no_grad_h0 = mx.stop_gradient(
                drafter(step0_emb, target_taps=ctx_taps, cache=None)
            )
            step0_preview_logits = mx.stop_gradient(_lm_head_fn(with_no_grad_h0[:, 1:, :]))
            commit_ids = build_commit_input_ids(
                anchor_tok,
                step0_preview_logits,
                mask_token_id=drafter.mask_token_id,
                block_size=L,
                commit_prefix_len=min(16, max(2, L // 2)),
                confidence_threshold=float(args.commit_confidence),
            )
            commit_emb = _embed_sg(commit_ids)

            lr_now = _cosine_lr(step, total_steps, float(args.lr), warmup_steps)
            optimizer.learning_rate = lr_now

            (loss_val, metrics), grads = value_and_grad_fn(
                drafter,
                ctx_taps,
                step0_emb,
                commit_emb,
                block_ids,
                tgt_topk_ids,
                tgt_topk_lp,
            )
            grads, grad_norm = _clip_grad_norm(grads, float(args.grad_clip))
            optimizer.update(drafter, grads)
            mx.eval(
                drafter.parameters(),
                optimizer.state,
                loss_val,
                metrics["loss_ce"],
                metrics["loss_target_kl"],
                metrics["loss_tsd"],
                metrics["top1_step0"],
                metrics["top1_commit"],
            )

            rec = TrainStepRecord(
                step=step + 1,
                block_size=L,
                lr=lr_now,
                loss_total=float(loss_val.item()),
                loss_ce=float(metrics["loss_ce"].item()),
                loss_target_kl=float(metrics["loss_target_kl"].item()),
                loss_tsd=float(metrics["loss_tsd"].item()),
                top1_step0=float(metrics["top1_step0"].item()),
                top1_commit=float(metrics["top1_commit"].item()),
                grad_norm=grad_norm,
                step_ms=(time.perf_counter() - t_s0) * 1000.0,
            )
            if not math.isfinite(rec.loss_total):
                raise RuntimeError(f"Non-finite loss detected at step {rec.step}: {rec}")
            history.append(rec)

            if (step + 1) == 1 or (step + 1) % max(1, int(args.log_every)) == 0 or (step + 1) == total_steps:
                print(
                    f"[train_tsd] step {rec.step:>4}/{total_steps} | L={rec.block_size} | "
                    f"loss={rec.loss_total:.4f} (ce={rec.loss_ce:.4f} tgt_kl={rec.loss_target_kl:.4f} "
                    f"tsd={rec.loss_tsd:.4f}) | top1(s0/cm)={rec.top1_step0:.3f}/{rec.top1_commit:.3f} | "
                    f"gnorm={rec.grad_norm:.2f} | lr={rec.lr:.2e} | {rec.step_ms:.1f}ms",
                    flush=True,
                )

        # Merge LoRA / unwrap FP32 wrappers & save clean drop-in 91-key BF16 checkpoint
        merge_and_unwrap_drafter(drafter, save_dtype=mx.bfloat16)
        drafter.config.block_size = max(block_sizes)
        drafter.block_size = max(block_sizes)
        drafter.config.extra_dflash_config["stretched_block_sizes"] = sorted(set([16, *block_sizes]))
        drafter.config.extra_dflash_config["tsd_stretched"] = True

        out_dir = drafter.save_pretrained(args.output_dir, save_dtype=mx.bfloat16)

        summary = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dry_run": bool(args.dry_run),
            "source_dflash": source_dflash,
            "target_model": "synthetic_hybrid_cpu" if args.dry_run else str(args.target_model),
            "output_dir": str(out_dir),
            "train_scope": args.train_scope,
            "compute_dtype": args.compute_dtype,
            "block_sizes": block_sizes,
            "steps": total_steps,
            "scope_stats": scope_stats,
            "collect_sec": round(collect_sec, 3),
            "initial_loss": history[0].loss_total if history else None,
            "final_loss": history[-1].loss_total if history else None,
            "history": [asdict(r) for r in history],
        }
        with open(out_dir / "training_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")

        print(f"[train_tsd] Saved merged TSD-stretched checkpoint -> {out_dir}", flush=True)
        return summary
    finally:
        mx.set_default_device(prev_device)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Warm-start z-lab/Qwen3.6-35B-A3B-DFlash with on-policy TSD stretch (L=24/32)."
    )
    p.add_argument("--target-model", type=str, default=str(DEFAULT_TARGET_MODEL_DIR))
    p.add_argument("--dflash-model", type=str, default=None)
    p.add_argument(
        "--output-dir",
        type=str,
        default="ApexSwarm/output/dflash_qwen36_tsd_L32",
    )
    p.add_argument(
        "--train-scope",
        type=str,
        default="lora",
        choices=("lora", "top_layers_attn", "full"),
    )
    p.add_argument("--compute-dtype", type=str, default="bf16", choices=("bf16", "fp32"))
    p.add_argument("--block-sizes", type=str, default="24,32")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--top-k-layers", type=int, default=4)
    p.add_argument("--ce-weight", type=float, default=0.50)
    p.add_argument("--target-kl-weight", type=float, default=1.00)
    p.add_argument("--tsd-kl-weight", type=float, default=0.50)
    p.add_argument("--pos-decay", type=float, default=0.98)
    p.add_argument("--tail-boost", type=float, default=1.25)
    p.add_argument("--commit-confidence", type=float, default=0.65)
    p.add_argument("--num-prompts", type=int, default=8)
    p.add_argument("--gen-tokens-per-prompt", type=int, default=128)
    p.add_argument("--max-ctx-len", type=int, default=256)
    p.add_argument("--teacher-topk", type=int, default=64)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run CPU-only training smoke test on synthetic hybrid model (ZERO GPU).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
