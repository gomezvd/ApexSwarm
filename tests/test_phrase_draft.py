"""Tests for Clean-Room Phrase-Level Prefix-Tree Drafter (Vía 1 · inkling_lab/phrase_draft.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
import pytest

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from inkling_lab.photon_draft import vanilla_autoregressive_generate
from inkling_lab.phrase_draft import (
    PhraseDraftConfig,
    PhraseTreeDrafter,
    PhraseTrieLabeler,
    _apply_rope_at_positions,
    build_prefix_tree,
    find_context_ngram_continuations,
    mine_phrase_vocab,
    phrase_speculative_generate,
)


def test_phrase_vocab_mining_and_trie_longest_match():
    seqs = [
        [10, 20, 30, 40, 50, 10, 20, 30, 40, 99],
        [10, 20, 30, 40, 50, 1, 2, 10, 20, 30, 40],
        [10, 20, 30, 40, 50, 7, 8, 10, 20, 30],
    ]
    vocab = mine_phrase_vocab(seqs, vocab_size=32, min_len=2, max_len=5, min_count=3)
    assert (10, 20, 30, 40) in vocab
    assert (10, 20, 30, 40, 50) in vocab
    trie = PhraseTrieLabeler(vocab)
    cid, mlen = trie.longest_match([10, 20, 30, 40, 50, 99], 0)
    assert cid > 0 and mlen == 5
    assert trie.longest_match([999, 888, 777], 0) == (0, 0)


def test_prefix_tree_dedup_node_cap_and_ancestor_mask():
    tree = build_prefix_tree(
        root_token_id=100,
        candidate_phrases=[
            [1, 2, 3, 4],
            [1, 2, 5, 6],
            [7, 8, 9],
        ],
        max_tree_nodes=10,
    )
    assert tree.num_nodes == 10
    assert tree.token_ids[0] == 100
    assert tree.depths[0] == 0
    # Shared prefix [1, 2] deduplicated -> nodes 1 and 2 have single entries
    assert tree.token_ids[1:3] == [1, 2]
    assert tree.parent_idx[3] == 2  # token 3
    assert tree.parent_idx[5] == 2  # token 5 (branch sibling of 3!)
    mask = tree.ancestor_mask
    # Node 5 (depth 3, path 0->1->2->5) must attend to 0, 1, 2, 5 and NOT to sibling branch 3 or 4!
    assert bool(mask[5, 0].item()) and bool(mask[5, 1].item()) and bool(mask[5, 2].item()) and bool(mask[5, 5].item())
    assert not bool(mask[5, 3].item()) and not bool(mask[5, 4].item())


def test_context_ngram_continuations_and_checkpoint_roundtrip(tmp_path):
    hist = [1, 2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4]
    conts = find_context_ngram_continuations(hist, max_branches=2, max_cont_len=4)
    assert conts and conts[0] == (5, 6, 7, 8)

    cfg = PhraseDraftConfig(target_hidden_size=64, bottleneck_dim=32, phrase_vocab_size=4, dtype="float32")
    dr = PhraseTreeDrafter(cfg, [[1, 2], [3, 4, 5], [6, 7], [8, 9]])
    ckpt = tmp_path / "phrase_mini"
    dr.save_pretrained(ckpt)
    loaded = PhraseTreeDrafter.from_pretrained(ckpt)
    assert loaded.phrase_vocab == dr.phrase_vocab
    h = mx.random.normal((1, 64))
    e = mx.random.normal((1, 64))
    assert float(mx.max(mx.abs(dr(h, e) - loaded(h, e))).item()) < 1e-5


def test_rope_at_positions_matches_nn_rope_exact():
    mx.random.seed(0)
    rope = nn.RoPE(dims=64, traditional=False, base=1000000.0)
    x = mx.random.normal((1, 4, 5, 64), dtype=mx.float32)
    ref = rope(x, offset=17)
    pos = mx.arange(17, 22, dtype=mx.int32)
    got = _apply_rope_at_positions(x, pos, rope)
    assert float(mx.max(mx.abs(ref - got)).item()) < 1e-5


def test_real_mlx_phrase_tree_100pct_lossless_vs_ar():
    hub = Path.home() / ".cache/huggingface/hub"
    snaps = sorted((hub / "models--mlx-community--Qwen2.5-Coder-0.5B-Instruct-4bit/snapshots").glob("*"))
    if not snaps:
        pytest.skip("Cached Qwen2.5-Coder-0.5B-Instruct-4bit not found")
    model, tok = mlx_lm.load(str(snaps[-1]))
    d_h = int(model.args.hidden_size)
    # Build tiny drafter with real Python idioms (even untrained head + context n-grams MUST be 100% lossless!)
    idioms = [tok.encode(s) for s in ["    return ", "def ", "self.", " == ", "\n    ", "for i in range("]]
    idioms = [p for p in idioms if len(p) >= 2]
    cfg = PhraseDraftConfig(
        target_hidden_size=d_h,
        bottleneck_dim=64,
        phrase_vocab_size=len(idioms),
        max_tree_nodes=16,
        min_confidence=0.0,  # Force neural tree proposals every step to stress-test tree verification!
        use_context_ngrams=True,
        dtype="bfloat16",
    )
    dr = PhraseTreeDrafter(cfg, idioms)
    dr.set_dtype(mx.bfloat16)
    mx.eval(dr.parameters())

    prompt = "def merge_sorted(a: list[int], b: list[int]) -> list[int]:\n    out = []\n    i = j = 0\n"
    pids = tok.encode(prompt)
    eos_ids = set(getattr(tok, "eos_token_ids", set()) or set())
    ar_toks, _ = vanilla_autoregressive_generate(model, pids, max_tokens=48, temperature=0.0, eos_token_ids=eos_ids)
    sp_toks, st = phrase_speculative_generate(model, dr, pids, max_tokens=48, eos_token_ids=eos_ids)
    assert sp_toks == ar_toks, f"Tree verification must be 100% lossless!\nAR={ar_toks}\nSP={sp_toks}"
    assert st.verify_steps > 0


def test_trained_phrase_checkpoint_lossless_and_speedup():
    ckpt = Path(_ROOT) / "output" / "photon_phrase_draft"
    if not (ckpt / "phrase_head.safetensors").is_file():
        pytest.skip("Trained output/photon_phrase_draft checkpoint not present")
    hub = Path.home() / ".cache/huggingface/hub"
    snaps = sorted((hub / "models--mlx-community--Qwen2.5-Coder-1.5B-Instruct-4bit/snapshots").glob("*"))
    if not snaps:
        pytest.skip("Cached Qwen2.5-Coder-1.5B-Instruct-4bit not found")
    model, tok = mlx_lm.load(str(snaps[-1]))
    dr = PhraseTreeDrafter.from_pretrained(ckpt)
    eos_ids = set(getattr(tok, "eos_token_ids", set()) or set())
    prompt = '{"tool_calls": [{"name": "read_file", "arguments": {"path": "inkling_lab/convex_kv.py", "start_line": 1}}]}'
    pids = tok.encode(prompt)
    ar_toks, _ = vanilla_autoregressive_generate(model, pids, max_tokens=64, temperature=0.0, eos_token_ids=eos_ids)
    sp_toks, st = phrase_speculative_generate(model, dr, pids, max_tokens=64, eos_token_ids=eos_ids)
    assert sp_toks == ar_toks
    assert st.mean_tokens_per_step >= 2.0
