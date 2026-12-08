"""Lossless speculative decoding engine for Inkling-2-Mini on Apple Silicon (MLX).

Combines:
1. Official DSpark (mtp.safetensors) drafter tapping logical layers [4, 22, 40, 48]
2. Top-256 (base_logits + fold_b) vocab-pruned folded Markov head (~3.6ms draft)
3. Bayes-optimal M5-Max T(L)-calibrated dynamic draft length stopping
4. Exact lossless verification for BOTH greedy (T=0) AND stochastic (T>0, top_p) via Leviathan rejection sampling
5. 100% bit-exact rollback across Global Hadamard-Quantized KV, Rotating SWA rings, and 4x ShortConv
6. Clean Inkling thinking_token_budget cutoff (<|end_message|><|message_model|><|content_text|>)
"""

from __future__ import annotations

from dataclasses import dataclass
import random
import time
from typing import Any, Iterator

import mlx.core as mx
import numpy as np

from .dspark import (
    DSparkDrafter,
    SuffixDrafter,
    rollback_inkling_cache_exact,
    snapshot_sliding_rings,
)
from .loopcd import CTRL_TOKEN_END, CTRL_TOKEN_START, LoopCDConfig, LoopCDGuardState
from .model import Model

DEFAULT_TAPS = (4, 22, 40, 48)


def resolve_taps_for_passes(num_passes: int) -> tuple[int, int, int, int]:
    """Map semantic DFlash2 tap positions across 1, 2, or 3 recurrent passes."""
    if num_passes == 3:
        return DEFAULT_TAPS
    if num_passes == 2:
        return (4, 10, 28, 36)
    if num_passes == 1:
        return (4, 10, 16, 24)
    raise ValueError(f"Unsupported num_passes={num_passes} for DFlash2 tap mapping")

# Inkling-2-Mini verified special token IDs
TOK_MESSAGE_MODEL = 200001
TOK_CONTENT_TEXT = 200004
TOK_END_SAMPLING = 200006
TOK_CONTENT_THINKING = 200008
TOK_END_MESSAGE = 200010


@dataclass
class GenStats:
    prompt_tokens: int = 0
    generated_tokens: int = 0
    thinking_tokens: int = 0
    ttft_ms: float = 0.0
    decode_sec: float = 0.0
    verify_steps: int = 0
    dspark_drafts: int = 0
    dspark_accepted: int = 0
    suffix_drafts: int = 0
    suffix_accepted: int = 0
    splice_drafts: int = 0
    splice_accepted: int = 0
    photon_drafts: int = 0
    photon_accepted: int = 0
    draft_ms_total: float = 0.0
    verify_ms_total: float = 0.0
    budget_cut: bool = False

    @property
    def decode_tok_s(self) -> float:
        return (self.generated_tokens - 1) / self.decode_sec if self.decode_sec > 0 and self.generated_tokens > 1 else 0.0

    @property
    def mean_tokens_per_step(self) -> float:
        return self.generated_tokens / self.verify_steps if self.verify_steps > 0 else 0.0


def _target_probs(logits_row: mx.array, temperature: float, top_p: float | None) -> mx.array:
    """Compute exact target sampling probabilities [V] in float32."""
    scaled = logits_row.astype(mx.float32) / temperature
    p = mx.softmax(scaled, axis=-1)
    if top_p is not None and 0.0 < top_p < 1.0:
        # Fast top-2048 nucleus filter (prob mass outside top-2048 at T<=1.0 is <1e-7)
        K = min(2048, p.shape[-1])
        top_idx = mx.argpartition(-p, kth=K - 1)[:K]
        top_p_vals = p[top_idx]
        order = mx.argsort(-top_p_vals)
        sorted_vals = top_p_vals[order]
        sorted_idx = top_idx[order]
        cum = mx.cumsum(sorted_vals)
        keep = (cum - sorted_vals) < top_p
        kept_vals = mx.where(keep, sorted_vals, 0.0)
        kept_vals = kept_vals / mx.maximum(mx.sum(kept_vals), 1e-12)
        out = mx.zeros_like(p)
        out = out.at[sorted_idx].add(kept_vals)
        return out
    return p


def _sample_token(logits_row: mx.array, temperature: float = 0.0, top_p: float | None = None) -> int:
    if temperature <= 0.0:
        return int(mx.argmax(logits_row).item())
    p = _target_probs(logits_row, temperature, top_p)
    return int(mx.random.categorical(mx.log(mx.maximum(p, 1e-30))).item())


def _verify_stochastic(
    target_logits: mx.array,
    draft_toks: list[int],
    cand_ids: mx.array,
    cand_q: mx.array,
    temperature: float,
    top_p: float | None,
) -> tuple[int, int]:
    """Exact lossless Leviathan et al. rejection sampling for T > 0.
    Returns (n_match, next_token) where next_token is either the residual-sampled correction
    token at position n_match, or the bonus token sampled from target_logits[len(draft_toks)].
    """
    k = len(draft_toks)
    # Compute target probs for all k+1 positions
    p_rows = [_target_probs(target_logits[j], temperature, top_p) for j in range(k + 1)]
    mx.eval(*p_rows)
    cand_ids_np = np.array(cand_ids[:k])
    cand_q_np = np.array(cand_q[:k])

    for j in range(k):
        tok_j = draft_toks[j]
        p_j = np.array(p_rows[j])
        p_val = float(p_j[tok_j])
        # Find q_j[tok_j] from sparse top-256 cand_ids_np[j]
        matches = np.where(cand_ids_np[j] == tok_j)[0]
        q_val = float(cand_q_np[j, matches[0]]) if len(matches) > 0 else 0.0
        accept_prob = 1.0 if q_val <= 1e-12 else min(1.0, p_val / q_val)
        if random.random() < accept_prob:
            continue
        # Reject! Sample exact residual distribution norm(max(0, p_j - q_j))
        q_dense = np.zeros_like(p_j)
        q_dense[cand_ids_np[j]] = cand_q_np[j]
        diff = np.maximum(0.0, p_j - q_dense)
        s = float(diff.sum())
        if s > 1e-12:
            diff /= s
            corr = int(np.random.choice(len(diff), p=diff))
        else:
            corr = int(np.random.choice(len(p_j), p=p_j / p_j.sum()))
        return j, corr

    # All k accepted! Sample bonus token from position k
    p_bonus = np.array(p_rows[k])
    p_bonus = p_bonus / p_bonus.sum()
    bonus = int(np.random.choice(len(p_bonus), p=p_bonus))
    return k, bonus


def generate_stream(
    model: Model,
    prompt_ids: list[int],
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float | None = None,
    kv_mode: str = "tiered",
    sliding_kv_mode: str = "bf16",
    dspark: DSparkDrafter | None = None,
    use_suffix: bool = False,
    adaptive_draft: bool = True,
    max_draft: int = 7,
    tap_ids: tuple[int, ...] = DEFAULT_TAPS,
    bank_extrap_alpha: float = 0.0,
    k_schedule: tuple[int, int, int, int, int] | None = None,
    moe_top_k: int | None = None,
    expert_bias_masks: dict[str | int, mx.array] | None = None,
    loop_cd: LoopCDConfig | None = None,
    tok_decoder: Any = None,
    thinking_token_budget: int | None = None,
    thinking_close_cue_ids: list[int] | None = None,
    soft_boundary_token_ids: set[int] | None = None,
    soft_boundary_grace: int = 48,
    eos_token_ids: set[int] | None = None,
    stats: GenStats | None = None,
    photon_drafter: Any | None = None,
    phrase_drafter: Any | None = None,
    drafter_kind: str = "auto",
    photon_adaptive_k: bool = False,
    use_splice: bool = False,
    source_tokens: Sequence[int] | None = None,
) -> Iterator[int]:
    """Stream generated token IDs with optional lossless DSpark (+ Suffix) or PHOTON-Draft speculation."""
    if stats is None:
        stats = GenStats()
    if drafter_kind not in ("auto", "dspark", "photon", "phrase", "splice"):
        raise ValueError(
            f"Unsupported drafter_kind={drafter_kind!r}; expected 'auto', 'dspark', 'photon', 'phrase', or 'splice'"
        )
    is_mlx_lm_model = (not hasattr(model, "make_cache")) and hasattr(model, "model")
    if drafter_kind == "splice" and is_mlx_lm_model:
        from .phrase_draft import PhraseGenStats, splice_speculative_stream

        pstats = PhraseGenStats()
        try:
            yield from splice_speculative_stream(
                model,
                prompt_ids,
                source_tokens=source_tokens,
                drafter=phrase_drafter,
                max_tokens=max_tokens,
                eos_token_ids=eos_token_ids,
                stats=pstats,
            )
        finally:
            stats.prompt_tokens = pstats.prompt_tokens
            stats.generated_tokens = pstats.generated_tokens
            stats.ttft_ms = pstats.ttft_ms
            stats.decode_sec = pstats.decode_sec
            stats.verify_steps = pstats.verify_steps
            stats.splice_drafts = max(0, pstats.total_tree_nodes - pstats.verify_steps)
            stats.splice_accepted = pstats.splice_accepted_extra
            stats.photon_drafts = pstats.total_tree_nodes
            stats.photon_accepted = pstats.total_accepted_extra
            stats.draft_ms_total = pstats.draft_ms_total
            stats.verify_ms_total = pstats.verify_ms_total
        return
    if drafter_kind == "phrase" or (
        drafter_kind == "auto" and phrase_drafter is not None and photon_drafter is None and dspark is None
    ):
        if phrase_drafter is None:
            raise ValueError("drafter_kind='phrase' requires phrase_drafter to be provided")
        from .phrase_draft import PhraseGenStats, phrase_speculative_stream, splice_speculative_stream

        pstats = PhraseGenStats()
        try:
            if use_splice:
                yield from splice_speculative_stream(
                    model,
                    prompt_ids,
                    source_tokens=source_tokens,
                    drafter=phrase_drafter,
                    max_tokens=max_tokens,
                    eos_token_ids=eos_token_ids,
                    stats=pstats,
                )
            else:
                yield from phrase_speculative_stream(
                    model,
                    phrase_drafter,
                    prompt_ids,
                    max_tokens=max_tokens,
                    eos_token_ids=eos_token_ids,
                    stats=pstats,
                )
        finally:
            stats.prompt_tokens = pstats.prompt_tokens
            stats.generated_tokens = pstats.generated_tokens
            stats.ttft_ms = pstats.ttft_ms
            stats.decode_sec = pstats.decode_sec
            stats.verify_steps = pstats.verify_steps
            stats.splice_accepted = pstats.splice_accepted_extra
            stats.photon_drafts = pstats.total_tree_nodes
            stats.photon_accepted = pstats.total_accepted_extra
            stats.draft_ms_total = pstats.draft_ms_total
            stats.verify_ms_total = pstats.verify_ms_total
        return
    if drafter_kind == "photon" or (
        drafter_kind == "auto" and photon_drafter is not None and dspark is None
    ):
        if photon_drafter is None:
            raise ValueError("drafter_kind='photon' requires photon_drafter to be provided")
        yield from generate_stream_photon(
            model,
            prompt_ids,
            photon_drafter,
            max_tokens=max_tokens,
            block_size=max_draft,
            adaptive_k=photon_adaptive_k,
            temperature=temperature,
            top_p=top_p,
            eos_token_ids=eos_token_ids,
            stats=stats,
        )
        return
    if eos_token_ids is None:
        eos_token_ids = {model.args.eos_token_id, TOK_END_SAMPLING}
    stats.prompt_tokens = len(prompt_ids)

    splice_active = (drafter_kind == "splice" or use_splice) and temperature <= 0.0
    use_spec = dspark is not None or (use_suffix and temperature <= 0.0) or splice_active
    tap_set = set(tap_ids) if dspark is not None and use_spec else None

    cache = model.make_cache(kv_mode=kv_mode, sliding_kv_mode=sliding_kv_mode)
    if dspark is not None:
        dspark.reset()
    suffix = SuffixDrafter(min_gram=10, max_gram=14, max_draft=12) if (use_suffix and temperature <= 0.0) else None
    if suffix is not None:
        suffix.reset(prompt_ids)
    splice_cursor = None
    splice_history: list[int] | None = None
    if splice_active:
        from .phrase_draft import SourceSpliceCursor

        splice_cursor = SourceSpliceCursor(
            prompt_ids if source_tokens is None else source_tokens,
            min_splice_len=8,
            max_splice_len=max(8, min(15, max_draft if max_draft >= 8 else 15)),
        )
        splice_history = list(prompt_ids)

    # Thinking state tracker for clean thinking_token_budget enforcement
    in_thinking = False
    thinking_closed = False
    last_think_tok = -1

    guard_state = LoopCDGuardState(loop_cd) if (loop_cd is not None and loop_cd.is_active) else None
    if guard_state is not None and prompt_ids:
        for pid in prompt_ids[-8:]:
            guard_state.advance_token(int(pid))

    def _advance_guard(tid: int):
        if guard_state is None:
            return
        txt = ""
        if tok_decoder is not None and not (CTRL_TOKEN_START <= int(tid) <= CTRL_TOKEN_END):
            if guard_state.state.value in ("S4_JSON_STRUCT", "S5_JSON_VAL_STR"):
                txt = tok_decoder.decode([int(tid)], skip_special_tokens=False)
        guard_state.advance_token(int(tid), txt)

    def _track_thinking(tid: int):
        nonlocal in_thinking, thinking_closed, last_think_tok
        if tid == TOK_CONTENT_THINKING:
            in_thinking = True
        elif in_thinking and tid == TOK_END_MESSAGE:
            in_thinking = False
            thinking_closed = True
        elif in_thinking:
            stats.thinking_tokens += 1
            last_think_tok = tid
        _advance_guard(tid)

    def _should_close_thinking() -> bool:
        if thinking_token_budget is None or not in_thinking or thinking_closed:
            return False
        if stats.thinking_tokens < thinking_token_budget:
            return False
        if soft_boundary_token_ids and stats.thinking_tokens < thinking_token_budget + soft_boundary_grace:
            return last_think_tok in soft_boundary_token_ids
        return True

    # ---- Prefill (chunked, ZERO wasted lm_head matmuls on intermediate tokens!) ----
    t0 = time.perf_counter()
    chunk_size = 512
    n_prompt = len(prompt_ids)
    last_logits = None
    for s0 in range(0, n_prompt, chunk_size):
        s1 = min(n_prompt, s0 + chunk_size)
        is_last = s1 >= n_prompt
        chunk = prompt_ids[s0:s1]
        xc = mx.array([chunk], dtype=mx.int32)
        taps: dict[int, mx.array] = {}
        prefill_pol = [guard_state.step_policy()] if (is_last and guard_state is not None) else None
        lg = model(
            xc,
            cache=cache,
            tap_indices=tap_set,
            taps=taps if tap_set else None,
            bank_extrap_alpha=bank_extrap_alpha,
            k_schedule=k_schedule,
            moe_top_k=moe_top_k,
            expert_bias_masks=expert_bias_masks,
            loop_cd=loop_cd if is_last else None,
            loop_cd_policies=prefill_pol,
            return_logits=is_last,
            last_token_only=is_last,
        )
        if dspark is not None and tap_set is not None:
            taps_4 = mx.stack([taps[k] for k in tap_ids], axis=2)
            dspark.add_ctx(taps_4)
        if is_last:
            last_logits = lg[:, -1, :]
            mx.eval(last_logits, cache)
        else:
            mx.eval(cache)

    first_tok = _sample_token(last_logits[0], temperature, top_p)
    stats.ttft_ms = (time.perf_counter() - t0) * 1000.0
    stats.generated_tokens = 1
    _track_thinking(first_tok)
    if suffix is not None:
        suffix.extend([first_tok])
    if splice_history is not None:
        splice_history.append(first_tok)
    yield first_tok
    if first_tok in eos_token_ids or max_tokens <= 1:
        return

    def _inject_close_thinking(cur_anchor: int) -> tuple[int, list[int]]:
        """Force-close <|content_thinking|> -> optional cue + <|end_message|><|message_model|><|content_text|> cleanly."""
        nonlocal in_thinking, thinking_closed
        in_thinking = False
        thinking_closed = True
        stats.budget_cut = True
        cue = list(thinking_close_cue_ids) if thinking_close_cue_ids else []
        seq = [cur_anchor] + cue + [TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT]
        taps_c: dict[int, mx.array] = {}
        cut_pol = guard_state.preview_chunk_policies(seq, tok_decoder) if guard_state is not None else None
        lg_c = model(
            mx.array([seq], dtype=mx.int32),
            cache=cache,
            tap_indices=tap_set,
            taps=taps_c if tap_set else None,
            bank_extrap_alpha=bank_extrap_alpha,
            k_schedule=k_schedule,
            moe_top_k=moe_top_k,
            expert_bias_masks=expert_bias_masks,
            loop_cd=loop_cd,
            loop_cd_policies=cut_pol,
        )
        if dspark is not None and tap_set is not None:
            taps_4 = mx.stack([taps_c[k] for k in tap_ids], axis=2)
            dspark.add_ctx(taps_4)
        nxt = _sample_token(lg_c[0, -1], temperature, top_p)
        emitted_cut = cue + [TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT, nxt]
        for ct_id in emitted_cut:
            _advance_guard(ct_id)
        if suffix is not None:
            suffix.extend(emitted_cut)
        return nxt, emitted_cut

    # ---- Plain decode path (when speculation is off) ----
    t_dec0 = time.perf_counter()
    if not use_spec:
        try:
            cur_id = first_tok
            while stats.generated_tokens < max_tokens:
                if _should_close_thinking():
                    cur_id, cut_toks = _inject_close_thinking(cur_id)
                    hit_end = False
                    for ct in cut_toks:
                        stats.generated_tokens += 1
                        yield ct
                        if ct in eos_token_ids or stats.generated_tokens >= max_tokens:
                            hit_end = True
                            break
                    if hit_end:
                        break
                    continue
                step_pol = guard_state.preview_chunk_policies([cur_id], tok_decoder) if guard_state is not None else None
                lg = model(
                    mx.array([[cur_id]], dtype=mx.int32),
                    cache=cache,
                    bank_extrap_alpha=bank_extrap_alpha,
                    k_schedule=k_schedule,
                    moe_top_k=moe_top_k,
                    expert_bias_masks=expert_bias_masks,
                    loop_cd=loop_cd,
                    loop_cd_policies=step_pol,
                )
                tid = _sample_token(lg[0, -1], temperature, top_p)
                stats.generated_tokens += 1
                stats.verify_steps += 1
                _track_thinking(tid)
                yield tid
                if tid in eos_token_ids or stats.generated_tokens >= max_tokens:
                    break
                cur_id = tid
        finally:
            stats.decode_sec = time.perf_counter() - t_dec0
        return

    # ---- Lossless Speculative Decode Loop (Adaptive DSpark + Optional High-Precision Suffix) ----
    try:
        anchor = first_tok
        while stats.generated_tokens < max_tokens:
            # Check clean thinking budget cutoff before next draft!
            if _should_close_thinking():
                anchor, cut_toks = _inject_close_thinking(anchor)
                hit_end = False
                for ct in cut_toks:
                    stats.generated_tokens += 1
                    yield ct
                    if ct in eos_token_ids or stats.generated_tokens >= max_tokens:
                        hit_end = True
                        break
                if hit_end:
                    break
                continue

            rem = max_tokens - stats.generated_tokens
            if thinking_token_budget is not None and in_thinking and not thinking_closed:
                if stats.thinking_tokens >= thinking_token_budget and soft_boundary_token_ids:
                    # Inside soft-boundary grace window: step 1 token at a time to land cleanly on '\n' or '.'
                    rem = min(rem, 1)
                else:
                    think_rem = max(1, thinking_token_budget - stats.thinking_tokens)
                    rem = min(rem, think_rem + 1)

            td0 = time.perf_counter()
            source = "none"
            draft_toks: list[int] = []

            # 0. Optional lossless Splice Editor cursor (arXiv:2612.09699) for fast aligned code-edit copying
            if splice_cursor is not None and splice_history is not None and rem >= 2:
                scand, _ssrc = splice_cursor.propose_linear(splice_history, max_len=min(rem - 1, 15))
                if scand:
                    draft_toks = scand
                    source = "splice"

            # 1. Optional ultra-high-precision Suffix Automaton (10+ token verbatim code/JSON matches only)
            if not draft_toks and suffix is not None and rem >= 8:
                cand = suffix.propose(min_match_len=8)
                if cand:
                    draft_toks = cand[: min(len(cand), rem - 1, 12)]
                    source = "suffix"

            # 2. Official DSpark drafter with Bayes-optimal stopping (both T=0 & T>0!)
            if not draft_toks and dspark is not None and rem >= 2:
                k_cap = min(max_draft, rem - 1)
                draft_toks, _ = dspark.draft(
                    anchor,
                    model,
                    max_draft=k_cap,
                    adaptive=adaptive_draft,
                    temperature=temperature,
                    top_p=top_p,
                )
                source = "dspark"

            stats.draft_ms_total += (time.perf_counter() - td0) * 1000.0

            chunk_ids = [anchor] + draft_toks
            L = len(chunk_ids)

            ring_snaps = snapshot_sliding_rings(cache, L)
            conv_wins: list[tuple[Any, ...]] = []
            taps = {}

            tv0 = time.perf_counter()
            chunk_pol = guard_state.preview_chunk_policies(chunk_ids, tok_decoder) if guard_state is not None else None
            logits = model(
                mx.array([chunk_ids], dtype=mx.int32),
                cache=cache,
                tap_indices=tap_set,
                taps=taps if tap_set else None,
                bank_extrap_alpha=bank_extrap_alpha,
                record_conv_windows=conv_wins,
                k_schedule=k_schedule,
                moe_top_k=moe_top_k,
                expert_bias_masks=expert_bias_masks,
                loop_cd=loop_cd,
                loop_cd_policies=chunk_pol,
            )
            if temperature <= 0.0:
                preds = mx.argmax(logits[0], axis=-1)
                mx.eval(preds)
                pred_list = preds.tolist()
                n_match = 0
                for j in range(len(draft_toks)):
                    if pred_list[j] == draft_toks[j]:
                        n_match += 1
                    else:
                        break
                next_tok = pred_list[n_match]
            else:
                if draft_toks and dspark is not None and dspark.last_stochastic is not None:
                    c_ids, c_q = dspark.last_stochastic
                    n_match, next_tok = _verify_stochastic(
                        logits[0], draft_toks, c_ids, c_q, temperature, top_p
                    )
                else:
                    n_match = 0
                    next_tok = _sample_token(logits[0, 0], temperature, top_p)

            stats.verify_ms_total += (time.perf_counter() - tv0) * 1000.0
            stats.verify_steps += 1

            n_reject = len(draft_toks) - n_match
            if source == "dspark":
                stats.dspark_drafts += len(draft_toks)
                stats.dspark_accepted += n_match
            elif source == "splice":
                stats.splice_drafts += len(draft_toks)
                stats.splice_accepted += n_match
                if splice_cursor is not None:
                    splice_cursor.observe_verification(draft_toks[:n_match], next_tok)
            elif source == "suffix":
                stats.suffix_drafts += len(draft_toks)
                stats.suffix_accepted += n_match

            if n_reject > 0:
                rollback_inkling_cache_exact(cache, conv_wins, ring_snaps, n_reject, L)

            # Feed committed taps (1 + n_match tokens) to DSpark context KV!
            if dspark is not None and tap_set is not None:
                n_commit = 1 + n_match
                taps_4 = mx.stack([taps[k][:, :n_commit, :] for k in tap_ids], axis=2)
                dspark.add_ctx(taps_4)

            emitted = draft_toks[:n_match] + [next_tok]
            if suffix is not None:
                suffix.extend(emitted)
            if splice_history is not None:
                if source != "splice" and splice_cursor is not None:
                    splice_cursor.observe_verification((), next_tok)
                splice_history.extend(emitted)

            hit_eos = False
            for tid in emitted:
                stats.generated_tokens += 1
                _track_thinking(tid)
                yield tid
                if tid in eos_token_ids or stats.generated_tokens >= max_tokens:
                    hit_eos = True
                    break
            if hit_eos:
                break
            anchor = emitted[-1]
    finally:
        stats.decode_sec = time.perf_counter() - t_dec0


def generate_stream_photon(
    model: Any,
    prompt_ids: list[int],
    photon_drafter: Any,
    *,
    max_tokens: int = 256,
    block_size: int | None = None,
    adaptive_k: bool = False,
    temperature: float = 0.0,
    top_p: float | None = None,
    eos_token_ids: set[int] | None = None,
    use_compile: bool = True,
    stats: GenStats | None = None,
) -> Iterator[int]:
    """Opt-in PHOTON-Draft (`D = G o U`) lossless streaming speculative decoder."""
    from .photon_draft import PhotonGenStats, photon_speculative_stream

    if stats is None:
        stats = GenStats()
    if eos_token_ids is None:
        model_args = getattr(model, "args", None)
        eos_id = getattr(model_args, "eos_token_id", None)
        eos_token_ids = {int(eos_id)} if isinstance(eos_id, int) else set()

    pstats = PhotonGenStats()
    try:
        yield from photon_speculative_stream(
            model,
            photon_drafter,
            prompt_ids,
            max_tokens=max_tokens,
            block_size=block_size,
            adaptive_k=adaptive_k,
            temperature=temperature,
            top_p=top_p,
            eos_token_ids=eos_token_ids,
            use_compile=use_compile,
            stats=pstats,
        )
    finally:
        stats.prompt_tokens = pstats.prompt_tokens
        stats.generated_tokens = pstats.generated_tokens
        stats.ttft_ms = pstats.ttft_ms
        stats.decode_sec = pstats.decode_sec
        stats.verify_steps = pstats.verify_steps
        stats.photon_drafts = pstats.total_drafted
        stats.photon_accepted = pstats.total_accepted
        stats.draft_ms_total = pstats.draft_ms_total
        stats.verify_ms_total = pstats.verify_ms_total
