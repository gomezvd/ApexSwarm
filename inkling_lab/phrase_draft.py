"""Clean-Room MLX Phrase-Level Prefix-Tree Speculative Drafter (Vía 1 · arXiv:2611.12464).

Complements PHOTON-Draft v2 (`inkling_lab/photon_draft.py`) by keeping the target model 100% frozen
and proposing deduplicated multi-token phrase prefix trees (N <= 16 nodes) from a tiny MLP head
(`hidden + root_emb -> bottleneck -> V_phrase + 1` with calibrated <NO_PHRASE> abstention) plus
optional dynamic prompt/history n-gram branches.

Every tree batch is verified in ONE target forward pass with exact per-node depth RoPE and an
exact ancestor causal attention mask, followed by in-place KV slice compaction along the longest
accepted path -> 100.0% lossless greedy equivalence to autoregressive decoding!
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Iterator, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .photon_draft import (
    extract_target_embeddings,
    make_target_cache,
    resolve_mlx_dtype,
    target_forward_with_hidden,
)


@dataclass
class PhraseDraftConfig:
    """Configuration for Frozen-Target Phrase-Level Prefix-Tree Drafter."""

    target_hidden_size: int = 1536
    bottleneck_dim: int = 256
    phrase_vocab_size: int = 4096  # Number of real phrases (output dim = phrase_vocab_size + 1 with class 0 = <NO_PHRASE>)
    max_phrase_len: int = 6
    min_phrase_len: int = 2
    max_tree_nodes: int = 16
    top_k_phrases: int = 6
    min_confidence: float = 0.38
    use_context_ngrams: bool = True
    max_ngram_branches: int = 3
    ngram_max_len: int = 8
    target_model_id: str = "mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit"
    dtype: str = "bfloat16"

    @property
    def num_classes(self) -> int:
        return int(self.phrase_vocab_size) + 1

    @property
    def mlx_dtype(self) -> mx.Dtype:
        return resolve_mlx_dtype(self.dtype)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PhraseDraftConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in valid})

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> "PhraseDraftConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class PhraseTreeBatch:
    """Packed deduplicated prefix-tree candidate batch for single-pass target verification."""

    token_ids: list[int]  # length N (1 <= N <= max_tree_nodes); index 0 is committed root_tok
    parent_idx: list[int]  # parent index in [0..N-1] (-1 for root 0)
    depths: list[int]  # tree depth (0 for root 0)
    children: dict[int, dict[int, int]]  # node_idx -> {child_tok_id: child_node_idx}
    ancestor_mask: mx.array  # (N, N) bool True iff j is ancestor of i (or j == i)
    source: str = "neural"  # "early_exit", "neural", "ngram", "neural+ngram"

    @property
    def num_nodes(self) -> int:
        return len(self.token_ids)

    @property
    def max_depth(self) -> int:
        return max(self.depths) if self.depths else 0


@dataclass
class PhraseGenStats:
    """Detailed lossless telemetry for Phrase-Tree speculative decoding."""

    prompt_tokens: int = 0
    generated_tokens: int = 0
    ttft_ms: float = 0.0
    decode_sec: float = 0.0
    verify_steps: int = 0
    total_tree_nodes: int = 0
    total_accepted_extra: int = 0  # Extra accepted tokens beyond the 1 guaranteed root/bonus token per step
    early_exit_steps: int = 0
    neural_steps: int = 0
    ngram_only_steps: int = 0
    hybrid_steps: int = 0
    splice_cursor_steps: int = 0
    splice_realign_steps: int = 0
    splice_accepted_extra: int = 0
    draft_ms_total: float = 0.0
    verify_ms_total: float = 0.0
    depth_histogram: dict[int, int] = field(default_factory=dict)

    @property
    def decode_tok_s(self) -> float:
        dec = max(0, self.generated_tokens - 1)
        return float(dec / self.decode_sec) if self.decode_sec > 0 else 0.0

    @property
    def mean_tokens_per_step(self) -> float:
        return float(self.generated_tokens / self.verify_steps) if self.verify_steps > 0 else 0.0

    @property
    def mean_draft_ms(self) -> float:
        return float(self.draft_ms_total / self.verify_steps) if self.verify_steps > 0 else 0.0

    @property
    def mean_verify_ms(self) -> float:
        return float(self.verify_ms_total / self.verify_steps) if self.verify_steps > 0 else 0.0

    @property
    def mean_tree_nodes(self) -> float:
        return float(self.total_tree_nodes / self.verify_steps) if self.verify_steps > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "ttft_ms": round(self.ttft_ms, 3),
            "decode_sec": round(self.decode_sec, 4),
            "decode_tok_s": round(self.decode_tok_s, 2),
            "verify_steps": self.verify_steps,
            "mean_tokens_per_step": round(self.mean_tokens_per_step, 4),
            "mean_tree_nodes": round(self.mean_tree_nodes, 2),
            "total_accepted_extra": self.total_accepted_extra,
            "early_exit_steps": self.early_exit_steps,
            "neural_steps": self.neural_steps,
            "ngram_only_steps": self.ngram_only_steps,
            "hybrid_steps": self.hybrid_steps,
            "splice_cursor_steps": self.splice_cursor_steps,
            "splice_realign_steps": self.splice_realign_steps,
            "splice_accepted_extra": self.splice_accepted_extra,
            "mean_draft_ms": round(self.mean_draft_ms, 4),
            "mean_verify_ms": round(self.mean_verify_ms, 4),
            "depth_histogram": {str(k): int(v) for k, v in sorted(self.depth_histogram.items())},
        }


def mine_phrase_vocab(
    token_sequences: Sequence[Sequence[int]],
    *,
    vocab_size: int = 4096,
    min_len: int = 2,
    max_len: int = 6,
    min_count: int = 3,
) -> list[tuple[int, ...]]:
    """Mine top-`vocab_size` highest-utility multi-token phrases strictly from training sequences.

    Scores candidate phrases by `count * (len(phrase) - 0.5)` so both frequent 2-3 token code
    idioms and recurring 4-6 token JSON/tool-call templates get strong coverage.
    """
    counts: Counter[tuple[int, ...]] = Counter()
    lo_l = max(2, int(min_len))
    hi_l = max(lo_l, int(max_len))
    for seq in token_sequences:
        n = len(seq)
        if n < lo_l:
            continue
        t_seq = tuple(int(t) for t in seq)
        for length in range(lo_l, hi_l + 1):
            for i in range(0, n - length + 1):
                counts[t_seq[i : i + length]] += 1

    scored = [
        (cnt * (len(phr) - 0.5), cnt, len(phr), phr)
        for phr, cnt in counts.items()
        if cnt >= int(min_count)
    ]
    scored.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))
    return [item[3] for item in scored[: int(vocab_size)]]


class PhraseTrieLabeler:
    """Fast prefix trie mapping any suffix `tokens[pos:]` to its longest matching phrase class ID (1..V)."""

    def __init__(self, phrases: Sequence[Sequence[int]]) -> None:
        self.root: dict[int, Any] = {}
        self.max_len = 0
        for idx, phr in enumerate(phrases):
            cls_id = idx + 1  # class 0 reserved for <NO_PHRASE>
            node = self.root
            for tok in phr:
                t = int(tok)
                if t not in node:
                    node[t] = {}
                node = node[t]
            node[-1] = cls_id
            if len(phr) > self.max_len:
                self.max_len = len(phr)

    def longest_match(self, tokens: Sequence[int], start: int) -> tuple[int, int]:
        """Return `(class_id, matched_len)` for longest phrase starting at `tokens[start]`, or `(0, 0)`."""
        node = self.root
        best_cls = 0
        best_len = 0
        end = min(len(tokens), start + self.max_len)
        for i in range(start, end):
            t = int(tokens[i])
            nxt = node.get(t)
            if nxt is None:
                break
            node = nxt
            cid = node.get(-1)
            if cid is not None:
                best_cls = cid
                best_len = i - start + 1
        return best_cls, best_len


def find_context_ngram_continuations(
    history_tokens: Sequence[int],
    *,
    max_branches: int = 3,
    max_cont_len: int = 8,
    anchor_lens: tuple[int, ...] = (4, 3, 2),
) -> list[tuple[int, ...]]:
    """Find most recent exact n-gram continuations from prompt/generated history ending at `history_tokens[-1]`.

    Zero-cost lossless complement to neural phrase predictions for prompt-specific variable names,
    JSON schema fields, and repeated code structures.
    """
    n = len(history_tokens)
    if n < 4 or max_branches <= 0:
        return []
    seen: set[tuple[int, ...]] = set()
    out: list[tuple[int, ...]] = []
    # Search backward (most recent match first) over a bounded window for O(1) cost
    scan_start = max(0, n - 1536)
    for k in anchor_lens:
        if n < k + 2:
            continue
        anchor = tuple(int(t) for t in history_tokens[n - k : n])
        last_tok = anchor[-1]
        for pos in range(n - k - 1, scan_start - 1, -1):
            if int(history_tokens[pos + k - 1]) != last_tok:
                continue
            if tuple(int(t) for t in history_tokens[pos : pos + k]) == anchor:
                c_start = pos + k
                c_end = min(n - 1, c_start + max_cont_len)
                if c_end <= c_start:
                    continue
                cand = tuple(int(t) for t in history_tokens[c_start:c_end])
                if cand not in seen:
                    seen.add(cand)
                    out.append(cand)
                    if len(out) >= max_branches:
                        return out
    return out


def build_prefix_tree(
    root_token_id: int,
    candidate_phrases: Sequence[Sequence[int]],
    *,
    max_tree_nodes: int = 16,
    source: str = "neural",
) -> PhraseTreeBatch:
    """Build a deduplicated prefix tree capped at `max_tree_nodes` with exact ancestor causal mask."""
    cap = max(1, int(max_tree_nodes))
    token_ids: list[int] = [int(root_token_id)]
    parent_idx: list[int] = [-1]
    depths: list[int] = [0]
    children: dict[int, dict[int, int]] = {0: {}}

    for phrase in candidate_phrases:
        if len(token_ids) >= cap:
            break
        cur = 0
        for raw_tok in phrase:
            tok = int(raw_tok)
            cmap = children.setdefault(cur, {})
            existing = cmap.get(tok)
            if existing is not None:
                cur = existing
                continue
            if len(token_ids) >= cap:
                break
            nid = len(token_ids)
            token_ids.append(tok)
            parent_idx.append(cur)
            depths.append(depths[cur] + 1)
            cmap[tok] = nid
            children[nid] = {}
            cur = nid

    n = len(token_ids)
    mask_np = np.zeros((n, n), dtype=np.bool_)
    for i in range(n):
        c = i
        while c != -1:
            mask_np[i, c] = True
            c = parent_idx[c]

    return PhraseTreeBatch(
        token_ids=token_ids,
        parent_idx=parent_idx,
        depths=depths,
        children=children,
        ancestor_mask=mx.array(mask_np),
        source=source if n > 1 else "early_exit",
    )


class PhraseTreeDrafter(nn.Module):
    """Tiny frozen-target MLP draft head predicting multi-token phrases conditioned on `(h_anchor, root_emb)`."""

    def __init__(
        self,
        config: PhraseDraftConfig,
        phrase_vocab: Sequence[Sequence[int]],
    ) -> None:
        super().__init__()
        self.config = config
        self.phrase_vocab: tuple[tuple[int, ...], ...] = tuple(
            tuple(int(t) for t in p) for p in phrase_vocab
        )
        if len(self.phrase_vocab) != config.phrase_vocab_size:
            self.config.phrase_vocab_size = len(self.phrase_vocab)

        d_in = int(config.target_hidden_size)
        d_b = int(config.bottleneck_dim)
        n_cls = int(self.config.num_classes)

        self.h_norm = nn.RMSNorm(d_in, eps=1e-6)
        self.e_norm = nn.RMSNorm(d_in, eps=1e-6)
        self.down_h = nn.Linear(d_in, d_b, bias=True)
        self.down_e = nn.Linear(d_in, d_b, bias=False)
        self.mid_norm = nn.RMSNorm(d_b, eps=1e-6)
        self.head = nn.Linear(d_b, n_cls, bias=True)

        self._compiled_forward: Any | None = None

    def __call__(self, h_anchor: mx.array, root_emb: mx.array) -> mx.array:
        """Compute phrase logits `(..., V_phrase + 1)` from target hidden state & root token embedding."""
        dtype = self.down_h.weight.dtype
        hn = self.h_norm(h_anchor.astype(dtype))
        en = self.e_norm(root_emb.astype(dtype))
        z = nn.silu(self.down_h(hn) + self.down_e(en))
        return self.head(self.mid_norm(z))

    def predict_top_phrases(
        self,
        h_anchor: mx.array,
        root_emb: mx.array,
        *,
        top_k: int | None = None,
    ) -> tuple[float, list[tuple[int, ...]], list[float]]:
        """Run fast compiled forward returning `(p_match, phrases, probs)`."""
        if self._compiled_forward is None:
            self._compiled_forward = mx.compile(self.__call__)
        k = self.config.top_k_phrases if top_k is None else int(top_k)
        h_in = h_anchor.reshape(1, -1)
        e_in = root_emb.reshape(1, -1)
        logits = self._compiled_forward(h_in, e_in)[0].astype(mx.float32)  # (V + 1,)
        probs = mx.softmax(logits, axis=-1)
        p_no_phrase = probs[0]
        phrase_probs = probs[1:]
        k_eff = min(max(1, k), int(phrase_probs.shape[0]))
        top_idx = mx.argpartition(-phrase_probs, kth=k_eff - 1)[:k_eff]
        top_vals = phrase_probs[top_idx]
        order = mx.argsort(-top_vals)
        top_idx = top_idx[order]
        top_vals = top_vals[order]
        mx.eval(p_no_phrase, top_idx, top_vals)

        p_match = float(1.0 - float(p_no_phrase.item()))
        idxs = [int(i) for i in top_idx.tolist()]
        vals = [float(v) for v in top_vals.tolist()]
        phrases = [self.phrase_vocab[i] for i in idxs]
        return p_match, phrases, vals

    def propose_prefix_tree(
        self,
        h_anchor: mx.array,
        root_emb: mx.array,
        root_token_id: int,
        *,
        history_tokens: Sequence[int] | None = None,
        min_confidence: float | None = None,
        top_k: int | None = None,
        max_tree_nodes: int | None = None,
        use_context_ngrams: bool | None = None,
    ) -> PhraseTreeBatch:
        """Propose a deduplicated `<= max_tree_nodes` prefix tree combining context n-grams + neural phrases."""
        thresh = self.config.min_confidence if min_confidence is None else float(min_confidence)
        cap = self.config.max_tree_nodes if max_tree_nodes is None else int(max_tree_nodes)
        use_ng = self.config.use_context_ngrams if use_context_ngrams is None else bool(use_context_ngrams)

        ngram_phrases: list[tuple[int, ...]] = []
        if use_ng and history_tokens is not None:
            ngram_phrases = find_context_ngram_continuations(
                history_tokens,
                max_branches=self.config.max_ngram_branches,
                max_cont_len=self.config.ngram_max_len,
            )

        p_match, neural_phrases, neural_probs = self.predict_top_phrases(
            h_anchor, root_emb, top_k=top_k
        )
        # Keep only neural phrases with meaningful probability when model is confident
        selected_neural: list[tuple[int, ...]] = []
        if p_match >= thresh:
            for phr, prob in zip(neural_phrases, neural_probs):
                if prob >= max(0.03, thresh * 0.15) or not selected_neural:
                    selected_neural.append(phr)

        # Prioritize exact context n-grams first (highest precision on prompt identifiers),
        # then fill remaining tree budget with top neural phrases!
        combined: list[tuple[int, ...]] = []
        seen: set[tuple[int, ...]] = set()
        for phr in ngram_phrases:
            if phr not in seen:
                seen.add(phr)
                combined.append(phr)
        for phr in selected_neural:
            if phr not in seen:
                seen.add(phr)
                combined.append(phr)

        if not combined:
            return build_prefix_tree(root_token_id, [], max_tree_nodes=1, source="early_exit")
        if ngram_phrases and selected_neural:
            src = "neural+ngram"
        elif ngram_phrases:
            src = "ngram"
        else:
            src = "neural"
        return build_prefix_tree(root_token_id, combined, max_tree_nodes=cap, source=src)

    def save_pretrained(self, output_dir: str | Path) -> tuple[Path, Path, Path]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        cfg_path = self.config.save_json(out / "config.json")
        vocab_path = out / "phrase_vocab.json"
        vocab_path.write_text(
            json.dumps([list(p) for p in self.phrase_vocab]) + "\n", encoding="utf-8"
        )
        weights_path = out / "phrase_head.safetensors"
        self.save_weights(str(weights_path))
        return weights_path, vocab_path, cfg_path

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: str | Path,
        *,
        dtype: str | None = None,
    ) -> "PhraseTreeDrafter":
        ckpt = Path(checkpoint_dir)
        cfg = PhraseDraftConfig.load_json(ckpt / "config.json")
        if dtype is not None:
            cfg.dtype = dtype
        vocab = json.loads((ckpt / "phrase_vocab.json").read_text(encoding="utf-8"))
        mod = cls(cfg, vocab)
        mod.set_dtype(cfg.mlx_dtype)
        mod.load_weights(str(ckpt / "phrase_head.safetensors"))
        mod._compiled_forward = None
        mod.eval()
        mx.eval(mod.parameters())
        return mod


def find_local_phrase_draft_dir(preferred: str | Path | None = None) -> Path | None:
    """Locate a trained Phrase-Tree Drafter checkpoint directory."""
    import os

    cands: list[Path] = []
    if preferred:
        cands.append(Path(preferred).expanduser())
    env_dir = os.environ.get("APEX_PHRASE_DRAFT_DIR", "").strip()
    if env_dir:
        cands.append(Path(env_dir).expanduser())
    repo_root = Path(__file__).resolve().parent.parent
    cands.extend([
        repo_root / "output" / "photon_phrase_draft",
        repo_root / "assets" / "photon_phrase_draft",
    ])
    for cand in cands:
        if (
            (cand / "phrase_head.safetensors").is_file()
            and (cand / "phrase_vocab.json").is_file()
            and (cand / "config.json").is_file()
        ):
            return cand.resolve()
    return None


# ---------------------------------------------------------------------------
# Exact Per-Node Depth RoPE & Single-Forward Tree Verification (100% Lossless)
# ---------------------------------------------------------------------------


def _apply_rope_at_positions(
    x: mx.array,
    positions: mx.array,
    rope_mod: Any,
) -> mx.array:
    """Apply exact RoPE at arbitrary per-token integer `positions` `(L,)` matching `nn.RoPE`.

    Args:
        x: `(B, H, L, D)`
        positions: `(L,)` int32/float32 absolute positions (e.g. `S_past + depths`)
        rope_mod: Target attention layer's `nn.RoPE` module
    """
    dims = int(getattr(rope_mod, "dims", x.shape[-1]))
    base = float(getattr(rope_mod, "base", 10000.0))
    scale = float(getattr(rope_mod, "scale", 1.0))
    traditional = bool(getattr(rope_mod, "traditional", False))
    freqs = getattr(rope_mod, "_freqs", None)

    orig_dtype = x.dtype
    x_f = x.astype(mx.float32)
    pos_f = positions.astype(mx.float32) * scale  # (L,)
    if freqs is not None:
        inv_freq = 1.0 / freqs.astype(mx.float32)
    else:
        half = dims // 2
        inv_freq = mx.exp(-mx.arange(0, half, dtype=mx.float32) * (math.log(base) / float(half)))

    angles = pos_f[:, None] * inv_freq[None, :]  # (L, dims // 2)
    cos = mx.cos(angles)[None, None, :, :]  # (1, 1, L, dims // 2)
    sin = mx.sin(angles)[None, None, :, :]  # (1, 1, L, dims // 2)

    x_rot = x_f[..., :dims]
    if traditional:
        x1 = x_rot[..., 0::2]
        x2 = x_rot[..., 1::2]
        r1 = x1 * cos - x2 * sin
        r2 = x1 * sin + x2 * cos
        rotated = mx.stack([r1, r2], axis=-1).reshape(x_rot.shape)
    else:
        half = dims // 2
        x1 = x_rot[..., :half]
        x2 = x_rot[..., half:]
        rotated = mx.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)

    if dims < x.shape[-1]:
        out = mx.concatenate([rotated, x_f[..., dims:]], axis=-1)
    else:
        out = rotated
    return out.astype(orig_dtype)


def verify_phrase_tree_forward(
    target_model: Any,
    tree: PhraseTreeBatch,
    cache: list[Any],
) -> tuple[mx.array, mx.array]:
    """Run ONE target forward pass over all `N` tree nodes with exact per-depth RoPE & ancestor mask.

    Returns:
        `(logits [1, N, V], final_hidden [1, N, D])` with `cache` temporarily extended by `N` nodes
        (caller compacts the accepted path via `compact_accepted_tree_kv`).
    """
    inner = target_model.model
    n = tree.num_nodes
    x_ids = mx.array([tree.token_ids], dtype=mx.int32)  # (1, N)

    # Fast linear-chain path (N == 1 or single-branch splice/phrase chain):
    # standard causal mask + contiguous RoPE is mathematically identical to tree attention,
    # unlocking MLX native fused mx.fast.rope + mask="causal" FlashAttention kernels.
    is_linear_chain = (n == 1) or all(
        tree.parent_idx[i] == i - 1 and tree.depths[i] == i for i in range(1, n)
    )
    if is_linear_chain:
        logits, h_out, _ = target_forward_with_hidden(
            target_model, x_ids, cache=cache, tap_layers=()
        )
        return logits, h_out

    s_past = int(cache[0].offset)
    positions = mx.array([s_past + d for d in tree.depths], dtype=mx.int32)

    # Build (1, 1, N, S_past + N) additive float32 mask: 0.0 for all past + ancestors, -inf otherwise
    past_zeros = mx.zeros((n, s_past), dtype=mx.float32)
    tree_add = mx.where(tree.ancestor_mask, 0.0, -1e9).astype(mx.float32)
    full_mask = mx.concatenate([past_zeros, tree_add], axis=1)[None, None, :, :]

    h = inner.embed_tokens(x_ids)
    for li, layer in enumerate(inner.layers):
        c = cache[li]
        ln_x = layer.input_layernorm(h)
        attn = layer.self_attn
        B, L, _ = ln_x.shape
        q = attn.q_proj(ln_x).reshape(B, L, attn.n_heads, -1).transpose(0, 2, 1, 3)
        k = attn.k_proj(ln_x).reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        v = attn.v_proj(ln_x).reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)

        # Optional QK norms (e.g. Qwen3)
        if hasattr(attn, "q_norm") and attn.q_norm is not None:
            q = attn.q_norm(q)
        if hasattr(attn, "k_norm") and attn.k_norm is not None:
            k = attn.k_norm(k)

        q = _apply_rope_at_positions(q, positions, attn.rope)
        k = _apply_rope_at_positions(k, positions, attn.rope)
        k_all, v_all = c.update_and_fetch(k, v)

        attn_out = mx.fast.scaled_dot_product_attention(
            q, k_all, v_all, scale=attn.scale, mask=full_mask.astype(q.dtype)
        )
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        h = h + attn.o_proj(attn_out)
        h = h + layer.mlp(layer.post_attention_layernorm(h))

    h_norm = inner.norm(h)
    if getattr(target_model.args, "tie_word_embeddings", False):
        logits = inner.embed_tokens.as_linear(h_norm)
    else:
        logits = target_model.lm_head(h_norm)
    return logits, h_norm


def compact_accepted_tree_kv(
    cache: list[Any],
    s_past: int,
    accepted_node_indices: Sequence[int],
) -> None:
    """Compact only the accepted tree path KV slices into `[s_past : s_past + L_acc]` in-place."""
    l_acc = len(accepted_node_indices)
    # Fast contiguous prefix check (e.g. [0] or [0, 1, 2, 3]) avoids slice copies!
    is_contiguous = all(int(idx) == i for i, idx in enumerate(accepted_node_indices))
    if is_contiguous:
        for c in cache:
            c.offset = s_past + l_acc
        return
    gather_idx = mx.array([s_past + int(idx) for idx in accepted_node_indices], dtype=mx.int32)
    for c in cache:
        c.keys[:, :, s_past : s_past + l_acc, :] = c.keys[:, :, gather_idx, :]
        c.values[:, :, s_past : s_past + l_acc, :] = c.values[:, :, gather_idx, :]
        c.offset = s_past + l_acc


def phrase_speculative_stream(
    target_model: Any,
    drafter: PhraseTreeDrafter,
    prompt_ids: Sequence[int],
    *,
    max_tokens: int = 128,
    min_confidence: float | None = None,
    top_k: int | None = None,
    max_tree_nodes: int | None = None,
    use_context_ngrams: bool | None = None,
    eos_token_ids: set[int] | None = None,
    stats: PhraseGenStats | None = None,
) -> Iterator[int]:
    """Stream tokens with 100% lossless Phrase-Level Prefix-Tree speculative verification."""
    if stats is None:
        stats = PhraseGenStats()
    stats.prompt_tokens = len(prompt_ids)
    eos_set = set(eos_token_ids) if eos_token_ids is not None else set()
    if max_tokens <= 0:
        return

    cache = make_target_cache(target_model)
    t0 = time.perf_counter()
    x0 = mx.array([list(prompt_ids)], dtype=mx.int32)
    logits0, h_pre, _ = target_forward_with_hidden(target_model, x0, cache=cache, tap_layers=())
    next_tok_arr = mx.argmax(logits0[:, -1, :], axis=-1)
    h_anchor = h_pre[:, -1, :]  # (1, D)
    mx.eval(next_tok_arr, h_anchor)
    t_first = time.perf_counter()
    stats.ttft_ms = (t_first - t0) * 1000.0

    root_tok = int(next_tok_arr.item())
    history: list[int] = list(prompt_ids) + [root_tok]
    emitted = 1
    stats.generated_tokens = 1
    yield root_tok
    if root_tok in eos_set or emitted >= max_tokens:
        stats.decode_sec = max(0.0, time.perf_counter() - t_first)
        return

    t_dec0 = time.perf_counter()
    while emitted < max_tokens:
        remaining = max_tokens - emitted
        # 1. Propose deduplicated prefix tree conditioned on (h_anchor, embed(root_tok)) + history n-grams
        td0 = time.perf_counter()
        root_emb = extract_target_embeddings(target_model, mx.array([[root_tok]], dtype=mx.int32))[:, 0, :]
        tree = drafter.propose_prefix_tree(
            h_anchor,
            root_emb,
            root_tok,
            history_tokens=history,
            min_confidence=min_confidence,
            top_k=top_k,
            max_tree_nodes=min(
                drafter.config.max_tree_nodes if max_tree_nodes is None else int(max_tree_nodes),
                remaining + 1,
            ),
            use_context_ngrams=use_context_ngrams,
        )
        stats.draft_ms_total += (time.perf_counter() - td0) * 1000.0
        stats.total_tree_nodes += tree.num_nodes
        if tree.source == "early_exit":
            stats.early_exit_steps += 1
        elif tree.source == "neural":
            stats.neural_steps += 1
        elif tree.source == "ngram":
            stats.ngram_only_steps += 1
        else:
            stats.hybrid_steps += 1

        # 2. Single-pass target tree verification
        tv0 = time.perf_counter()
        s_past = int(cache[0].offset)
        tree_logits, tree_hidden = verify_phrase_tree_forward(target_model, tree, cache)
        preds = mx.argmax(tree_logits[0], axis=-1)  # (N,)
        mx.eval(preds, tree_hidden)
        pred_list = [int(p) for p in preds.tolist()]

        # 3. Traverse exact greedy accepted path starting at root node 0
        cur = 0
        accepted_nodes = [0]
        new_tokens: list[int] = []
        bonus_tok = pred_list[0]
        while True:
            pred = pred_list[cur]
            new_tokens.append(pred)
            if pred in eos_set or (emitted + len(new_tokens)) >= max_tokens:
                bonus_tok = pred
                break
            nxt_node = tree.children.get(cur, {}).get(pred)
            if nxt_node is not None:
                cur = nxt_node
                accepted_nodes.append(cur)
                bonus_tok = pred_list[cur]
            else:
                bonus_tok = pred
                break

        # Compact KV strictly to accepted path nodes (excluding bonus_tok which becomes next step's root!)
        compact_accepted_tree_kv(cache, s_past, accepted_nodes)
        if drafter is not None:
            h_anchor = tree_hidden[:, accepted_nodes[-1], :]
            mx.eval(h_anchor)
        stats.verify_ms_total += (time.perf_counter() - tv0) * 1000.0
        stats.verify_steps += 1

        n_extra = len(accepted_nodes) - 1
        stats.total_accepted_extra += n_extra
        stats.depth_histogram[len(new_tokens)] = stats.depth_histogram.get(len(new_tokens), 0) + 1

        hit_eos = False
        for tok in new_tokens:
            history.append(tok)
            emitted += 1
            stats.generated_tokens = emitted
            yield tok
            if tok in eos_set or emitted >= max_tokens:
                hit_eos = True
                break
        if hit_eos:
            break
        root_tok = bonus_tok

    stats.decode_sec = max(0.0, time.perf_counter() - t_dec0)


def phrase_speculative_generate(
    target_model: Any,
    drafter: PhraseTreeDrafter,
    prompt_ids: Sequence[int],
    **kwargs: Any,
) -> tuple[list[int], PhraseGenStats]:
    """Collect full lossless token list and `PhraseGenStats`."""
    stats = PhraseGenStats()
    toks = list(phrase_speculative_stream(target_model, drafter, prompt_ids, stats=stats, **kwargs))
    return toks, stats


__all__ = [
    "PhraseDraftConfig",
    "PhraseGenStats",
    "PhraseTreeBatch",
    "PhraseTreeDrafter",
    "PhraseTrieLabeler",
    "build_prefix_tree",
    "compact_accepted_tree_kv",
    "find_context_ngram_continuations",
    "find_local_phrase_draft_dir",
    "mine_phrase_vocab",
    "phrase_speculative_generate",
    "phrase_speculative_stream",
    "verify_phrase_tree_forward",
]


# ---------------------------------------------------------------------------
# Splice Editor (arXiv:2612.09699): 100% Lossless Source-Aligned Cursor Splicing
# ---------------------------------------------------------------------------


class SourceSpliceCursor:
    """Training-free lossless cursor-splice drafter for code edits (arXiv:2612.09699).

    Maintains a monotonic cursor into the source/prompt token buffer so unchanged
    regions are bulk-copied at up to `max_splice_len` tokens per target forward
    pass, seamlessly re-aligning forward after inserted/modified edit hunks.
    """

    def __init__(
        self,
        source_tokens: Sequence[int],
        *,
        min_splice_len: int = 8,
        max_splice_len: int = 15,
        realign_forward_window: int = 2048,
        max_anchor_positions: int = 32,
    ) -> None:
        self.source: tuple[int, ...] = tuple(int(t) for t in source_tokens)
        self.min_splice_len = max(2, int(min_splice_len))
        self.max_splice_len = max(self.min_splice_len, int(max_splice_len))
        self.realign_forward_window = max(128, int(realign_forward_window))
        self._max_pos = max(4, int(max_anchor_positions))

        # O(|source|) 3-gram and 2-gram anchor tables -> positions immediately AFTER the anchor
        self._anchor3: dict[tuple[int, int, int], list[int]] = {}
        self._anchor2: dict[tuple[int, int], list[int]] = {}
        n = len(self.source)
        for i in range(n - 2):
            pos2 = i + 2
            if pos2 < n:
                k2 = (self.source[i], self.source[i + 1])
                lst2 = self._anchor2.setdefault(k2, [])
                if len(lst2) < self._max_pos:
                    lst2.append(pos2)
            pos3 = i + 3
            if pos3 < n:
                k3 = (self.source[i], self.source[i + 1], self.source[i + 2])
                lst3 = self._anchor3.setdefault(k3, [])
                if len(lst3) < self._max_pos:
                    lst3.append(pos3)

        self.cursor: int | None = None
        self.last_aligned_cursor: int = 0
        self.aligned_streak: int = 0
        self._last_proposed_starts: dict[tuple[int, ...], int] = {}

        # Diagnostics
        self.cursor_steps: int = 0
        self.realign_steps: int = 0
        self.diverged_steps: int = 0
        self.total_accepted_extra: int = 0

    def reset(self) -> None:
        self.cursor = None
        self.last_aligned_cursor = 0
        self.aligned_streak = 0
        self._last_proposed_starts.clear()

    def _rank_positions(self, positions: Sequence[int]) -> list[int]:
        """Rank candidate re-alignment positions favoring nearest forward continuation from last_aligned_cursor."""
        anchor = self.last_aligned_cursor

        def _score(pos: int) -> tuple[int, int]:
            delta = pos - anchor
            if 0 <= delta <= self.realign_forward_window:
                return (0, delta)
            if delta > self.realign_forward_window:
                return (1, delta)
            return (2, abs(delta))

        return sorted(positions, key=_score)

    def _effective_splice_len(self, cap: int) -> int:
        k = min(
            self.max_splice_len,
            self.min_splice_len + min(self.max_splice_len - self.min_splice_len, self.aligned_streak * 2),
        )
        return max(1, min(k, int(cap)))

    def propose_continuations(
        self,
        history_tokens: Sequence[int],
        *,
        max_len: int | None = None,
        max_branches: int = 2,
    ) -> tuple[list[tuple[int, ...]], str]:
        """Return `(candidate_phrases, source_tag)` in {'splice_cursor','splice_realign','none'}."""
        n_src = len(self.source)
        cap = self.max_splice_len if max_len is None else min(self.max_splice_len, max(1, int(max_len)))
        self._last_proposed_starts.clear()
        if n_src < 4 or cap < 1:
            return [], "none"

        # 1. Fast path: live monotonic cursor aligned with unchanged source region
        if self.cursor is not None and 0 <= self.cursor < n_src:
            k_eff = self._effective_splice_len(cap)
            end = min(n_src, self.cursor + k_eff)
            if end > self.cursor:
                cand = self.source[self.cursor : end]
                self._last_proposed_starts[cand] = self.cursor
                self.cursor_steps += 1
                return [cand], "splice_cursor"

        # 2. Re-alignment path: locate nearest forward 3-gram (or 2-gram) anchor in source
        if len(history_tokens) >= 3:
            k3 = (int(history_tokens[-3]), int(history_tokens[-2]), int(history_tokens[-1]))
            pos_list = self._anchor3.get(k3)
            if pos_list:
                out: list[tuple[int, ...]] = []
                seen: set[tuple[int, ...]] = set()
                k_eff = min(cap, max(self.min_splice_len, 12))
                for pos in self._rank_positions(pos_list):
                    end = min(n_src, pos + k_eff)
                    if end <= pos:
                        continue
                    cand = self.source[pos:end]
                    if cand not in seen:
                        seen.add(cand)
                        self._last_proposed_starts[cand] = pos
                        out.append(cand)
                        if len(out) >= max(1, int(max_branches)):
                            break
                if out:
                    self.realign_steps += 1
                    return out, "splice_realign"

        if len(history_tokens) >= 2:
            k2 = (int(history_tokens[-2]), int(history_tokens[-1]))
            pos_list2 = self._anchor2.get(k2)
            if pos_list2:
                out2: list[tuple[int, ...]] = []
                seen2: set[tuple[int, ...]] = set()
                k_eff2 = min(cap, self.min_splice_len)
                for pos in self._rank_positions(pos_list2):
                    if self.last_aligned_cursor > 0 and not (0 <= (pos - self.last_aligned_cursor) <= self.realign_forward_window):
                        continue
                    end = min(n_src, pos + k_eff2)
                    if end <= pos:
                        continue
                    cand = self.source[pos:end]
                    if cand not in seen2:
                        seen2.add(cand)
                        self._last_proposed_starts[cand] = pos
                        out2.append(cand)
                        if len(out2) >= max(1, int(max_branches)):
                            break
                if out2:
                    self.realign_steps += 1
                    return out2, "splice_realign"

        self.diverged_steps += 1
        return [], "none"

    def propose_linear(self, history_tokens: Sequence[int], *, max_len: int | None = None) -> tuple[list[int], str]:
        """Return single best linear continuation for linear-chain verifiers (e.g. Inkling-2-Mini spec_decode)."""
        cands, src_tag = self.propose_continuations(history_tokens, max_len=max_len, max_branches=1)
        if not cands:
            return [], "none"
        return list(cands[0]), src_tag

    def observe_verification(self, accepted_extra: Sequence[int], bonus_token: int) -> None:
        """Advance or detach the monotonic source cursor based on exact target verification outcome."""
        n_extra = len(accepted_extra)
        self.total_accepted_extra += n_extra
        n_src = len(self.source)
        if n_extra <= 0:
            self.cursor = None
            self.aligned_streak = 0
            return

        matched_start: int | None = None
        acc_tup = tuple(int(t) for t in accepted_extra)
        for cand, start_pos in self._last_proposed_starts.items():
            if len(cand) >= n_extra and cand[:n_extra] == acc_tup:
                matched_start = start_pos
                break

        if matched_start is None:
            self.cursor = None
            self.aligned_streak = 0
            return

        after_extra = matched_start + n_extra
        self.last_aligned_cursor = min(n_src, after_extra)
        if after_extra < n_src and self.source[after_extra] == int(bonus_token):
            self.cursor = after_extra + 1
            self.aligned_streak += 1
        else:
            self.cursor = None
            self.aligned_streak = 0


def splice_speculative_stream(
    target_model: Any,
    prompt_ids: Sequence[int],
    *,
    source_tokens: Sequence[int] | None = None,
    drafter: PhraseTreeDrafter | None = None,
    max_tokens: int = 256,
    max_tree_nodes: int = 16,
    min_confidence: float | None = None,
    top_k: int | None = None,
    use_context_ngrams: bool = True,
    eos_token_ids: set[int] | None = None,
    stats: PhraseGenStats | None = None,
) -> Iterator[int]:
    """100% lossless Splice Editor speculative stream (with optional PhraseTreeDrafter fallback on edits)."""
    if stats is None:
        stats = PhraseGenStats()
    stats.prompt_tokens = len(prompt_ids)
    eos_set = set(eos_token_ids) if eos_token_ids is not None else set()
    if max_tokens <= 0:
        return

    cursor = SourceSpliceCursor(
        prompt_ids if source_tokens is None else source_tokens,
        min_splice_len=min(8, max(2, max_tree_nodes - 1)),
        max_splice_len=max(2, max_tree_nodes - 1),
    )

    cache = make_target_cache(target_model)
    t0 = time.perf_counter()
    x0 = mx.array([list(prompt_ids)], dtype=mx.int32)
    logits0, h_pre, _ = target_forward_with_hidden(target_model, x0, cache=cache, tap_layers=())
    next_tok_arr = mx.argmax(logits0[:, -1, :], axis=-1)
    h_anchor = h_pre[:, -1, :]
    mx.eval(next_tok_arr, h_anchor)
    t_first = time.perf_counter()
    stats.ttft_ms = (t_first - t0) * 1000.0

    root_tok = int(next_tok_arr.item())
    history: list[int] = list(prompt_ids) + [root_tok]
    emitted = 1
    stats.generated_tokens = 1
    yield root_tok
    if root_tok in eos_set or emitted >= max_tokens:
        stats.decode_sec = max(0.0, time.perf_counter() - t_first)
        return

    t_dec0 = time.perf_counter()
    while emitted < max_tokens:
        remaining = max_tokens - emitted
        node_cap = min(max(1, int(max_tree_nodes)), remaining + 1)

        td0 = time.perf_counter()
        splice_cands, splice_src = cursor.propose_continuations(
            history,
            max_len=max(1, node_cap - 1),
            max_branches=2,
        )
        if splice_cands:
            if splice_src == "splice_cursor":
                tree = build_prefix_tree(root_tok, splice_cands, max_tree_nodes=node_cap, source="splice_cursor")
                stats.splice_cursor_steps += 1
            else:
                combined = list(splice_cands)
                if drafter is not None and len(combined) < 4:
                    root_emb = extract_target_embeddings(target_model, mx.array([[root_tok]], dtype=mx.int32))[:, 0, :]
                    p_match, neural_phrases, _ = drafter.predict_top_phrases(h_anchor, root_emb, top_k=top_k)
                    thresh = drafter.config.min_confidence if min_confidence is None else float(min_confidence)
                    if p_match >= thresh:
                        for phr in neural_phrases[:2]:
                            if phr not in combined:
                                combined.append(phr)
                tree = build_prefix_tree(root_tok, combined, max_tree_nodes=node_cap, source="splice_realign")
                stats.splice_realign_steps += 1
        elif drafter is not None:
            root_emb = extract_target_embeddings(target_model, mx.array([[root_tok]], dtype=mx.int32))[:, 0, :]
            tree = drafter.propose_prefix_tree(
                h_anchor,
                root_emb,
                root_tok,
                history_tokens=history,
                min_confidence=min_confidence,
                top_k=top_k,
                max_tree_nodes=node_cap,
                use_context_ngrams=use_context_ngrams,
            )
            if tree.source == "early_exit":
                stats.early_exit_steps += 1
            elif tree.source == "neural":
                stats.neural_steps += 1
            elif tree.source == "ngram":
                stats.ngram_only_steps += 1
            else:
                stats.hybrid_steps += 1
        else:
            ng = (
                find_context_ngram_continuations(history, max_branches=2, max_cont_len=min(8, max(1, node_cap - 1)))
                if use_context_ngrams
                else []
            )
            tree = build_prefix_tree(root_tok, ng, max_tree_nodes=node_cap, source="ngram" if ng else "early_exit")
            if tree.source == "early_exit":
                stats.early_exit_steps += 1
            else:
                stats.ngram_only_steps += 1

        stats.draft_ms_total += (time.perf_counter() - td0) * 1000.0
        stats.total_tree_nodes += tree.num_nodes

        tv0 = time.perf_counter()
        s_past = int(cache[0].offset)
        tree_logits, tree_hidden = verify_phrase_tree_forward(target_model, tree, cache)
        preds = mx.argmax(tree_logits[0], axis=-1)
        if drafter is not None:
            mx.eval(preds, tree_hidden)
        else:
            mx.eval(preds)
        pred_list = [int(p) for p in preds.tolist()]

        cur = 0
        accepted_nodes = [0]
        new_tokens: list[int] = []
        bonus_tok = pred_list[0]
        while True:
            pred = pred_list[cur]
            new_tokens.append(pred)
            if pred in eos_set or (emitted + len(new_tokens)) >= max_tokens:
                bonus_tok = pred
                break
            nxt_node = tree.children.get(cur, {}).get(pred)
            if nxt_node is not None:
                cur = nxt_node
                accepted_nodes.append(cur)
                bonus_tok = pred_list[cur]
            else:
                bonus_tok = pred
                break

        compact_accepted_tree_kv(cache, s_past, accepted_nodes)
        h_anchor = tree_hidden[:, accepted_nodes[-1], :]
        mx.eval(h_anchor)
        stats.verify_ms_total += (time.perf_counter() - tv0) * 1000.0
        stats.verify_steps += 1

        n_extra = len(accepted_nodes) - 1
        accepted_extra_toks = new_tokens[:n_extra]
        if splice_cands:
            cursor.observe_verification(accepted_extra_toks, bonus_tok)
            stats.splice_accepted_extra += n_extra
        else:
            cursor.observe_verification((), bonus_tok)

        stats.total_accepted_extra += n_extra
        stats.depth_histogram[len(new_tokens)] = stats.depth_histogram.get(len(new_tokens), 0) + 1

        hit_eos = False
        for tid in new_tokens:
            history.append(tid)
            emitted += 1
            stats.generated_tokens = emitted
            yield tid
            if tid in eos_set or emitted >= max_tokens:
                hit_eos = True
                break
        if hit_eos:
            break
        root_tok = bonus_tok

    stats.decode_sec = max(0.0, time.perf_counter() - t_dec0)


def splice_speculative_generate(
    target_model: Any,
    prompt_ids: Sequence[int],
    *,
    source_tokens: Sequence[int] | None = None,
    drafter: PhraseTreeDrafter | None = None,
    max_tokens: int = 256,
    max_tree_nodes: int = 16,
    eos_token_ids: set[int] | None = None,
) -> tuple[list[int], PhraseGenStats]:
    """Collect full lossless token sequence and timing stats from `splice_speculative_stream`."""
    stats = PhraseGenStats()
    out = list(
        splice_speculative_stream(
            target_model,
            prompt_ids,
            source_tokens=source_tokens,
            drafter=drafter,
            max_tokens=max_tokens,
            max_tree_nodes=max_tree_nodes,
            eos_token_ids=eos_token_ids,
            stats=stats,
        )
    )
    return out, stats
