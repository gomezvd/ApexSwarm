"""Clean-Room KVA 75% Split Prefill + Byte-Engram Co-Refresh for Inkling-2-Mini (Vía 2).

Accelerates cold long-context prefills (T >= 4096) on 48-visit looped MoE architectures
(`pre[6] + 3 x core[12] + coda[6]`) while preserving exact suffix & sliding-window states:

Modes:
  1. `moe_tail_prune` (Soft KVA 75%): cold prefix runs full top_k=8 through early visits
     (`pre + p0 + p1`) and reduced top_k=2 experts in late visits (`p2 + coda`), then runs
     100% full top_k=8 across all 48 visits on `exact_suffix`.
  2. `moe_aggressive_prune` (Soft KVA 62.5%): cold prefix uses `k_schedule=(8, 4, 2, 2, 2)`,
     then 100% full `(8, 8, 8, 8, 8)` on `exact_suffix`.
  3. `coda_slide_skip` (Hard KVA 87.5%): cold prefix before `T - window - exact_suffix`
     skips the 5 evicted coda Sliding MoE layers (`layers 18..22`), running only the
     surviving global coda layer `L23`, then executes all 48 visits 100% exact on
     `tail_window (1024) + exact_suffix`.
  4. `kva_75_slide_skip` (Hard KVA 75%): cold prefix before `T - window - exact_suffix`
     skips all 10 evicted Sliding MoE visits in the top 25% (`visits 36..46`), executing
     only the 2 surviving global visits (`L17_p2` + `L23_coda`), then runs all 48 visits
     100% exact on `tail_window (1024) + exact_suffix` (+ optional Byte-Engram Co-Refresh
     re-injecting rescued evidence spans cleanly before the question suffix!).

Guardrails: automatically disabled on warm continuations (`start_pos > 0`), multimodal
image prompts, and short prompts (`prompt_tokens < min_prompt`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any, Literal, Sequence

import mlx.core as mx

from .layers import FullDecoderLayer, SlidingDecoderLayer, unweighted_rms_norm
from .photon_context import ByteEngramIndex, chunk_text_for_engram, snap_span_to_boundary

KVAMode = Literal[
    "exact",
    "moe_tail_prune",
    "moe_aggressive_prune",
    "coda_slide_skip",
    "coda_slide_skip_moe4",
    "kva_75_slide_skip",
    "kva_75_corefresh",
]


@dataclass(frozen=True)
class KVAPrefillPlan:
    """Decision plan describing whether KVA Split Prefill activates and its exact boundaries."""

    enabled: bool
    reason: str
    mode: str
    prompt_tokens: int
    split_visit: int
    total_visits: int
    cold_prefix_tokens: int
    exact_tail_tokens: int
    exact_suffix_tokens: int
    sliding_window: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def plan_kva_prefill(
    prompt_tokens: int,
    *,
    mode: KVAMode = "kva_75_slide_skip",
    total_visits: int = 48,
    sliding_window: int = 1024,
    exact_suffix: int = 512,
    min_prompt: int = 4096,
    is_cold_read: bool = True,
    has_images: bool = False,
) -> KVAPrefillPlan:
    """Decide whether KVA Split Prefill should activate and compute exact cold/exact token splits."""
    p_len = max(0, int(prompt_tokens))
    win = max(0, int(sliding_window))
    suf = max(64, int(exact_suffix))
    tot_v = max(1, int(total_visits))

    if mode == "exact":
        return KVAPrefillPlan(False, "mode=exact", mode, p_len, tot_v, tot_v, 0, p_len, suf, win)
    if not is_cold_read:
        return KVAPrefillPlan(False, "warm continuation (start_pos > 0)", mode, p_len, tot_v, tot_v, 0, p_len, suf, win)
    if has_images:
        return KVAPrefillPlan(False, "multimodal image prompt", mode, p_len, tot_v, tot_v, 0, p_len, suf, win)
    if p_len < int(min_prompt):
        return KVAPrefillPlan(False, f"prompt_tokens={p_len} < min_prompt={min_prompt}", mode, p_len, tot_v, tot_v, 0, p_len, suf, win)

    if mode in ("moe_tail_prune", "moe_aggressive_prune"):
        exact_tail = suf
        split_v = (tot_v * 3) // 4 if mode == "moe_tail_prune" else (tot_v * 5) // 8
    elif mode in ("coda_slide_skip", "coda_slide_skip_moe4"):
        exact_tail = win + suf
        split_v = max(1, tot_v - 6)  # 42 / 48 (87.5%)
    else:
        exact_tail = win + suf
        split_v = (tot_v * 3) // 4  # 36 / 48 (75.0%)

    if p_len <= exact_tail + 256:
        return KVAPrefillPlan(
            False,
            f"prompt_tokens={p_len} <= exact_tail+256 ({exact_tail + 256})",
            mode,
            p_len,
            split_v,
            tot_v,
            0,
            p_len,
            suf,
            win,
        )

    cold_len = p_len - exact_tail
    return KVAPrefillPlan(
        enabled=True,
        reason="ok",
        mode=mode,
        prompt_tokens=p_len,
        split_visit=split_v,
        total_visits=tot_v,
        cold_prefix_tokens=cold_len,
        exact_tail_tokens=exact_tail,
        exact_suffix_tokens=suf,
        sliding_window=win,
    )


def _forward_cold_chunk_with_slide_skip(
    model: Any,
    x_chunk: mx.array,
    caches: list[Any],
    *,
    skip_sliding_from_visit: int,
    k_schedule: tuple[int, int, int, int, int] | None = None,
) -> mx.array:
    """Run one cold prefix chunk through Inkling `TextModel`, skipping evicted Sliding visits >= `skip_sliding_from_visit`.

    All Global (`FullDecoderLayer`) visits still execute faithfully so global KV caches stay populated,
    while evicted Sliding-1024 MoE visits in the top 12.5%-25% are skipped completely (zero wasted FLOPs!).
    """
    lm = model.language_model
    args = lm.args
    n_passes = args.num_passes
    core = args.loop_core

    hidden_states = lm.embed(x_chunk)
    conv_mask = caches[0][1].make_mask(hidden_states.shape[1]) if caches[0] is not None else None
    block_states = None
    c_idx = 0

    k_pre = k_schedule[0] if k_schedule is not None else None
    k_passes = k_schedule[1:4] if k_schedule is not None else (None, None, None)
    k_coda = k_schedule[4] if k_schedule is not None else None

    # 1. Prelude: layers[0 : core.start] (visits 0..5)
    for layer in lm.layers[: core.start]:
        hidden_states, block_states = layer(
            hidden_states,
            block_states,
            cache=caches[c_idx],
            conv_mask=conv_mask,
            top_k=k_pre,
        )
        c_idx += 1

    prelude = (hidden_states, block_states)

    # 2. Looped core: layers[core.start : core.stop] x n_passes
    for loop_pass in range(n_passes):
        bank = None
        if loop_pass > 0:
            bank = (
                block_states[prelude[1].shape[0] + 1 :],
                unweighted_rms_norm(hidden_states.astype(mx.float32)),
            )
            hidden_states, block_states = prelude

        kp = k_passes[min(loop_pass, len(k_passes) - 1)]
        for i, layer in enumerate(lm.layers[core.start : core.stop]):
            if c_idx >= skip_sliding_from_visit and isinstance(layer, SlidingDecoderLayer):
                c_idx += 1
                continue
            messages = None if bank is None else lm.message_input(bank, i)
            hidden_states, block_states = layer(
                hidden_states,
                block_states,
                cache=caches[c_idx],
                conv_mask=conv_mask,
                messages=messages,
                top_k=kp,
            )
            c_idx += 1

    # 3. Coda: layers[core.stop :] (visits 42..47)
    coda_len = len(lm.layers) - core.stop
    coda_caches = caches[-coda_len:]
    for j, layer in enumerate(lm.layers[core.stop :]):
        if c_idx >= skip_sliding_from_visit and isinstance(layer, SlidingDecoderLayer):
            c_idx += 1
            continue
        hidden_states, block_states = layer(
            hidden_states,
            block_states,
            cache=coda_caches[j],
            conv_mask=conv_mask,
            top_k=k_coda,
        )
        c_idx += 1

    return hidden_states


def extract_corefresh_token_ids(
    prompt_ids: Sequence[int],
    cold_prefix_len: int,
    tokenizer: Any,
    query_text: str,
    *,
    block_tokens: int = 64,
    max_refresh_tokens: int = 256,
    top_k_blocks: int = 3,
) -> list[int]:
    """Use Track A ByteEngramIndex to extract compact rescued evidence spans from cold prefix for Co-Refresh."""
    if not query_text or not query_text.strip() or cold_prefix_len <= block_tokens or max_refresh_tokens <= 0:
        return []
    n_blks = cold_prefix_len // block_tokens
    if n_blks <= 0:
        return []
    blk_texts = [
        tokenizer.decode(list(prompt_ids[b * block_tokens : (b + 1) * block_tokens]))
        for b in range(n_blks)
    ]
    idx = ByteEngramIndex(blk_texts)
    scores = idx.score_blocks(query_text)
    if not any(s > 0.0 for s in scores):
        return []
    ranked = [i for i in sorted(range(n_blks), key=lambda b: -scores[b]) if scores[i] > 0.0][:top_k_blocks]
    # Emit selected spans in chronological order with +/- 16 token halo so entities aren't sliced
    spans: list[tuple[int, int]] = []
    for b in sorted(ranked):
        s0 = max(0, b * block_tokens - 16)
        e0 = min(cold_prefix_len, (b + 1) * block_tokens + 16)
        if spans and s0 <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], e0))
        else:
            spans.append((s0, e0))
    sep = tokenizer.encode("\n...\n")
    out: list[int] = []
    for s0, e0 in spans:
        piece = list(prompt_ids[s0:e0])
        if out and len(out) + len(sep) + len(piece) > max_refresh_tokens:
            rem = max_refresh_tokens - len(out) - len(sep)
            if rem > 16:
                out.extend(sep)
                out.extend(piece[:rem])
            break
        if out:
            out.extend(sep)
        out.extend(piece)
        if len(out) >= max_refresh_tokens:
            out = out[:max_refresh_tokens]
            break
    return out


def prefill_inkling_kva(
    model: Any,
    prompt_ids: Sequence[int],
    caches: list[Any],
    *,
    mode: KVAMode = "kva_75_slide_skip",
    chunk_size: int = 512,
    exact_suffix: int = 512,
    min_prompt: int = 4096,
    has_images: bool = False,
    tokenizer: Any | None = None,
    query_text: str | None = None,
    max_refresh_tokens: int = 192,
) -> tuple[mx.array, KVAPrefillPlan, dict[str, Any]]:
    """Execute cold prefill on Inkling-2-Mini with optional KVA Split Prefill + Byte-Engram Co-Refresh.

    Returns:
        `(final_logits [1, L_last, V], plan, telemetry_dict)`.
    """
    t0 = time.perf_counter()
    start_pos = int(caches[0][0].offset) if caches and caches[0] is not None else 0
    args = model.args.text
    n_visits = len(model.language_model.layer_visits_for(args.num_passes))
    plan = plan_kva_prefill(
        len(prompt_ids),
        mode=mode,
        total_visits=n_visits,
        sliding_window=args.sliding_window_size,
        exact_suffix=exact_suffix,
        min_prompt=min_prompt,
        is_cold_read=(start_pos == 0),
        has_images=has_images,
    )

    x = mx.array([list(prompt_ids)], dtype=mx.int32)
    n_toks = len(prompt_ids)
    corefresh_tokens = 0

    # Exact fallback if KVA guardrails disabled activation
    if not plan.enabled:
        logits = None
        for s0 in range(0, n_toks, chunk_size):
            logits = model(x[:, s0 : min(n_toks, s0 + chunk_size)], cache=caches)
            mx.eval(logits)
        mx.synchronize()
        return logits, plan, {"prefill_sec": round(time.perf_counter() - t0, 4), "corefresh_tokens": 0}

    cold_end = plan.cold_prefix_tokens
    # Phase 1: Cold prefix chunks
    if mode == "moe_tail_prune":
        ks = (8, 8, 8, 2, 2)
        for s0 in range(0, cold_end, chunk_size):
            lg = model(x[:, s0 : min(cold_end, s0 + chunk_size)], cache=caches, k_schedule=ks)
            mx.eval(lg)
    elif mode == "moe_aggressive_prune":
        ks = (8, 4, 2, 2, 2)
        for s0 in range(0, cold_end, chunk_size):
            lg = model(x[:, s0 : min(cold_end, s0 + chunk_size)], cache=caches, k_schedule=ks)
            mx.eval(lg)
    elif mode in ("coda_slide_skip", "coda_slide_skip_moe4", "kva_75_slide_skip", "kva_75_corefresh"):
        skip_from = plan.split_visit
        if mode == "coda_slide_skip_moe4":
            ks = (8, 8, 8, 4, 8)
        elif mode == "kva_75_corefresh":
            ks = (8, 8, 4, 2, 2)
        else:
            ks = None
        for s0 in range(0, cold_end, chunk_size):
            h_cold = _forward_cold_chunk_with_slide_skip(
                model,
                x[:, s0 : min(cold_end, s0 + chunk_size)],
                caches,
                skip_sliding_from_visit=skip_from,
                k_schedule=ks,
            )
            mx.eval(h_cold)

    # Optional Byte-Engram Co-Refresh before exact tail/suffix (only in kva_75_corefresh)
    if mode == "kva_75_corefresh" and tokenizer is not None and query_text:
        ref_ids = extract_corefresh_token_ids(
            prompt_ids,
            cold_end,
            tokenizer,
            query_text,
            max_refresh_tokens=max_refresh_tokens,
        )
        if ref_ids:
            corefresh_tokens = len(ref_ids)
            x_ref = mx.array([ref_ids], dtype=mx.int32)
            lg_ref = model(x_ref, cache=caches)
            mx.eval(lg_ref)

    # Phase 2: Exact tail (sliding window + exact suffix) through ALL 48 visits at full top_k=8!
    logits = None
    for s0 in range(cold_end, n_toks, chunk_size):
        logits = model(x[:, s0 : min(n_toks, s0 + chunk_size)], cache=caches)
        mx.eval(logits)
    mx.synchronize()
    return logits, plan, {
        "prefill_sec": round(time.perf_counter() - t0, 4),
        "corefresh_tokens": corefresh_tokens,
    }


__all__ = [
    "KVAMode",
    "KVAPrefillPlan",
    "extract_corefresh_token_ids",
    "plan_kva_prefill",
    "prefill_inkling_kva",
]
