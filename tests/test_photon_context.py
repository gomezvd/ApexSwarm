"""Unit & integration tests for PHOTON RecGen Context Compaction & Table-5 Diversification."""
from __future__ import annotations

import ast
import asyncio
import json
import os
from pathlib import Path
import sys
from unittest.mock import AsyncMock

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if _SCRIPTS_DIR.is_dir() and str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from inkling_lab.photon_context import (
    MetaSummary,
    RecGenContextCompactor,
    aggregate_self_consistency,
    build_perturbed_variants,
    build_perturbed_variants_with_meta,
    extract_protected_spans,
    normalize_board_post_to_message,
    photon_perturb_prompt,
    verify_protected_invariants,
)


# ---------------------------------------------------------------------------
# 1. RecGenContextCompactor Tests
# ---------------------------------------------------------------------------


def _build_synthetic_tool_trace(n_pairs: int = 20) -> list[dict]:
    """Build a realistic multi-turn agent trace with verbose tool dumps and key facts."""
    msgs: list[dict] = [
        {"role": "system", "content": "SYSTEM_INVARIANT_HEADER: You are a rigorous coding agent."},
        {"role": "user", "content": "GOAL_INVARIANT: Implement RecGenKVPool in inkling_lab/kv_pool.py and make pytest pass."},
    ]
    for i in range(n_pairs):
        fname = f"inkling_lab/module_{i % 4}.py"
        sym = f"RecGenHelper_{i}"
        msgs.append(
            {
                "role": "assistant",
                "content": f"Step {i}: implementing `{sym}` in {fname} and running verification.",
                "tool_calls": [
                    {
                        "id": f"call_{i}",
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps({"command": f"pytest -q tests/test_mod_{i % 4}.py"}),
                        },
                    }
                ],
            }
        )
        noisy_dump = "\n".join(f"  line {k}: verbose debug output padding value={k * 17}" for k in range(60))
        if i == 3:
            tail = "AssertionError: RecGenHelper_3 mismatch on chunk boundary\n1 failed, 11 passed in 0.42s"
        elif i == 7:
            tail = "Committed [main 9f8e7d6] fixed RecGenHelper_3 boundary\n12 passed in 0.39s"
        elif i == 12:
            tail = "ModuleNotFoundError: No module named 'fake_dep'\nexit code 1"
        else:
            tail = f"def {sym}(x): return x\n12 passed in 0.35s"
        msgs.append(
            {
                "role": "tool",
                "toolName": "bash",
                "isError": i in (3, 12),
                "content": f"Running on {fname}\n{noisy_dump}\n{tail}",
            }
        )
    return msgs


def test_recgen_compaction_reduction_and_fact_preservation():
    msgs = _build_synthetic_tool_trace(n_pairs=24)  # 50 messages total
    comp = RecGenContextCompactor(chunk_size=4, local_conditioning=2, local_window=4)
    res = comp.compact(msgs)

    # Strong char/token reduction on verbose tool traces
    assert res.stats["char_reduction_pct"] > 75.0
    assert res.stats["token_reduction_pct"] > 75.0
    assert res.stats["original_messages"] == 50
    # Prefix (system + user goal) + 1 meta summary + bounded local window (<= 6)
    assert res.stats["local_window_count"] <= 6
    assert res.stats["compacted_messages"] <= 9
    assert len(res.meta_summaries) >= 8

    # Critical invariants: system prompt & initial user goal preserved verbatim
    assert res.messages[0]["role"] == "system"
    assert "SYSTEM_INVARIANT_HEADER" in res.messages[0]["content"]
    assert res.messages[1]["role"] == "user"
    assert "GOAL_INVARIANT" in res.messages[1]["content"]

    # Critical technical facts preserved in top-level RecGen meta-summary
    meta_blob = res.messages[2]["content"]
    assert "<recgen_meta_context" in meta_blob
    assert "inkling_lab/module_0.py" in meta_blob
    assert "inkling_lab/module_3.py" in meta_blob
    assert "AssertionError" in meta_blob
    assert "ModuleNotFoundError" in meta_blob
    assert "9f8e7d6" in meta_blob
    assert "12 passed" in meta_blob
    assert "RecGenHelper_3" in meta_blob
    # Verbose raw stdout dump lines dropped
    assert "verbose debug output padding value=55" not in meta_blob


def test_recgen_short_history_untouched():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "run tests"},
    ]
    comp = RecGenContextCompactor(chunk_size=4, local_conditioning=2, local_window=4)
    res = comp.compact(msgs)
    assert res.messages == msgs
    assert res.meta_summaries == []
    assert res.stats["meta_chunks_count"] == 0


def test_recgen_strict_causality_and_incremental_reuse():
    msgs_a = _build_synthetic_tool_trace(n_pairs=13)  # 2 prefix + 26 body -> 20 older (5x4) + 6 local
    msgs_b = _build_synthetic_tool_trace(n_pairs=13)
    # Mutate future tail messages only
    msgs_b[-1] = {**msgs_b[-1], "content": "FUTURE_ONLY_SECRET_ERROR RuntimeError: boom"}
    msgs_b[-2] = {**msgs_b[-2], "content": "FUTURE_ONLY_DECISION switched to mode X"}

    comp = RecGenContextCompactor(chunk_size=4, local_conditioning=2, local_window=4)
    res_a = comp.compact(msgs_a)
    res_b = comp.compact(msgs_b)

    # All earlier sealed meta-chunks must be byte-for-byte identical (strict causality)
    assert len(res_a.meta_summaries) == len(res_b.meta_summaries)
    for ma, mb in zip(res_a.meta_summaries, res_b.meta_summaries):
        assert ma.summary_text == mb.summary_text
        assert "FUTURE_ONLY_SECRET_ERROR" not in ma.summary_text

    # Incremental RecGen reuse: spy summarizer_fn is ONLY invoked for newly sealed chunks
    calls: list[int] = []

    def spy_summarizer(chunk_msgs, chunk_idx):
        calls.append(chunk_idx)
        return f"custom_summary_{chunk_idx}"

    comp_spy = RecGenContextCompactor(
        chunk_size=4, local_conditioning=2, local_window=4, summarizer_fn=spy_summarizer
    )
    res_step1 = comp_spy.compact(msgs_a[:-4])
    first_call_count = len(calls)
    assert first_call_count == len(res_step1.meta_summaries)

    res_step2 = comp_spy.compact(msgs_a, incremental_state=res_step1.meta_summaries)
    # Only the 1 newly sealed chunk should have triggered the summarizer hook!
    assert len(calls) == first_call_count + 1
    assert res_step2.meta_summaries[0] is res_step1.meta_summaries[0]
    assert res_step2.stats["latency_ms"] < 5.0


def test_recgen_summarizer_exception_fallback_and_recursive_fold():
    msgs = _build_synthetic_tool_trace(n_pairs=40)  # 82 messages

    def broken_summarizer(_chunk, _idx):
        raise RuntimeError("LLM backend unavailable")

    comp = RecGenContextCompactor(
        chunk_size=4,
        local_conditioning=2,
        local_window=4,
        max_total_meta_chars=2400,
        summarizer_fn=broken_summarizer,
    )
    res = comp.compact(msgs)
    meta_content = res.messages[2]["content"]
    # Graceful fallback + Level-2 recursive SuperMeta folding kept total bounded
    assert "[SuperMeta#0.." in meta_content
    assert len(meta_content) <= 2700
    # Boundary invariant: local active window never starts with an orphaned tool message
    first_local = res.messages[3]
    assert first_local["role"] not in ("tool", "toolResult", "tool_result")


def test_recgen_board_post_compaction():
    posts = [
        {"id": "p0", "author": "user", "kind": "goal", "content": "@coordinator implement track 1"},
    ]
    for i in range(1, 20):
        posts.append(
            {
                "id": f"p{i}",
                "author": "worker-a" if i % 2 else "worker-b",
                "kind": "message",
                "content": f"@coordinator milestone {i}: updated inkling_lab/photon_context.py, 18 passed in 0.5s. " + ("detail " * 30),
            }
        )
    comp = RecGenContextCompactor(chunk_size=4, local_conditioning=2, local_window=4)
    res = comp.compact_board_posts(posts, goal="Implement Track 1", title="PHOTON Swarm")
    assert res.stats["meta_chunks_count"] >= 3
    assert res.stats["char_reduction_pct"] > 45.0
    assert "inkling_lab/photon_context.py" in res.messages[2]["content"]


# ---------------------------------------------------------------------------
# 2. Table-5 Perturbed Parallel Query Diversifier Tests
# ---------------------------------------------------------------------------


_RICH_CODE_JSON_PROMPT = (
    "You are asked to optimize the cache routine in `inkling_lab/photon_context.py` for the "
    "class RecGenContextCompactor and function build_perturbed_variants. Read the reference "
    "implementation carefully and verify every boundary condition before returning your output.\n\n"
    "```python\n"
    "def compute_ratio(raw_bytes: int, kv_bytes: int) -> float:\n"
    "    if raw_bytes <= 0:\n"
    "        return 0.0\n"
    "    return round(1.0 - kv_bytes / raw_bytes, 4)\n"
    "```\n\n"
    "Return a single JSON object matching this exact schema: "
    '{"ratio": 0.9375, "file_path": "/Users/dev/project/kv_cache.py", "status": "ok"} '
    "and ensure the value for `compute_ratio(1600, 100)` equals 0.9375 exactly."
)


@pytest.mark.parametrize("strategy", ["token_insert", "span_insert", "paraphrase"])
def test_table5_perturbation_preserves_code_json_paths_identifiers_and_numbers(strategy: str):
    for seed in (1, 7, 42, 99, 2026):
        perturbed = photon_perturb_prompt(_RICH_CODE_JSON_PROMPT, strategy=strategy, seed=seed)
        assert perturbed != _RICH_CODE_JSON_PROMPT
        assert verify_protected_invariants(_RICH_CODE_JSON_PROMPT, perturbed)

        # Explicitly verify every sensitive artifact byte-for-byte
        assert "```python\ndef compute_ratio(raw_bytes: int, kv_bytes: int) -> float:\n    if raw_bytes <= 0:\n        return 0.0\n    return round(1.0 - kv_bytes / raw_bytes, 4)\n```" in perturbed
        assert '{"ratio": 0.9375, "file_path": "/Users/dev/project/kv_cache.py", "status": "ok"}' in perturbed
        assert "`inkling_lab/photon_context.py`" in perturbed
        assert "RecGenContextCompactor" in perturbed
        assert "build_perturbed_variants" in perturbed
        assert "0.9375" in perturbed


def test_table5_span_insert_bounded_to_15_tokens():
    prose_prompt = (
        "A delivery robot traverses a rectangular city grid from the western depot to the eastern warehouse. "
        "At each intersection the robot records local traffic density, estimates energy consumption across "
        "adjacent avenues, and updates its dynamic programming table to select the fastest feasible route "
        "without violating battery constraints along the corridor."
    )
    orig_words = prose_prompt.split()
    for seed in range(10, 30):
        pert = photon_perturb_prompt(prose_prompt, strategy="span_insert", seed=seed, max_span_tokens=15)
        added = len(pert.split()) - len(orig_words)
        assert 1 <= added <= 15


def test_table5_pure_code_and_pure_json_prompts_safe_fallback():
    pure_code = "```python\ndef fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n```"
    pure_json = '{"task": "sort", "values": [9, 3, 1, 5], "ascending": true}'

    for raw in (pure_code, pure_json):
        variants = build_perturbed_variants(raw, n=5, strategy="mixed", seed=42)
        assert len(variants) == 5
        assert variants[0] == raw
        assert len(set(variants)) == 5
        for v in variants:
            assert verify_protected_invariants(raw, v)
            assert raw in v  # untouched verbatim payload

    # Corrupting custom paraphrase_fn must be rejected cleanly by invariant guard
    def bad_paraphraser(_p, _i):
        return '{"task": "CORRUPTED", "values": [0]}'

    safe = photon_perturb_prompt(pure_json, strategy="paraphrase", paraphrase_fn=bad_paraphraser)
    assert verify_protected_invariants(pure_json, safe)
    assert pure_json in safe


def test_build_perturbed_variants_determinism_and_table5_q0_invariant():
    prompt = (
        "Compute the number of integer solutions to the equation x + y + z = 12 where "
        "each variable is positive and strictly bounded above by 7. Verify your count carefully."
    )
    v1 = build_perturbed_variants_with_meta(prompt, n=6, strategy="mixed", seed=123)
    v2 = build_perturbed_variants_with_meta(prompt, n=6, strategy="mixed", seed=123)
    assert len(v1) == 6
    assert v1[0].prompt == prompt
    assert v1[0].strategy == "original"
    assert [x.prompt for x in v1] == [x.prompt for x in v2]
    # Diversity: distinct perturbed variants
    assert len({x.prompt for x in v1}) == 6
    assert all(x.protected_spans_preserved for x in v1)
    assert any(x.strategy == "span_insert" for x in v1[1:])
    assert any(x.strategy == "token_insert" for x in v1[1:])


def test_aggregate_self_consistency_majority_and_max_logprob():
    agg_maj = aggregate_self_consistency(["42", "41", "42", "42", "43"], scores=[-0.5, -0.1, -0.4, -0.6, -0.8], mode="majority")
    assert agg_maj["winner"] == "42"
    assert agg_maj["unique_answers"] == 3
    assert agg_maj["agreement_ratio"] == 0.6

    agg_lp = aggregate_self_consistency(["42", "41", "42"], scores=[-0.5, -0.05, -0.4], mode="max_logprob")
    assert agg_lp["winner"] == "41"


# ---------------------------------------------------------------------------
# 3. ApexSwarm Opt-In Hook Smoke Tests
# ---------------------------------------------------------------------------


def test_apex_swarm_photon_perturb_hook_opt_in_and_auto(monkeypatch):
    import apex_swarm

    prob = apex_swarm.Problem(
        contract="Return JSON only.",
        prompt=(
            "Compute the sum of all prime numbers below 50 and return the result as JSON "
            'matching {"sum_primes": 328} using clean Python code.'
        ),
        kind_override="json",
    )

    # 1a. Explicit "0" -> strictly disabled
    monkeypatch.setenv("APEX_PHOTON_PERTURB", "0")
    sw_off = apex_swarm.Swarm(None, "http://127.0.0.1:18923", "test-model", prob, lanes=8)
    assert sw_off._photon_variant_prompt(0, 8) is None
    assert sw_off._photon_variant_prompt(1, 8) is None

    # 1b. Default ("auto") -> disabled for <4 lanes, enabled (lane >= 1) for >=4 lanes
    monkeypatch.delenv("APEX_PHOTON_PERTURB", raising=False)
    sw_def = apex_swarm.Swarm(None, "http://127.0.0.1:18923", "test-model", prob, lanes=6)
    assert sw_def.photon_perturb_mode == "auto"
    assert sw_def._photon_variant_prompt(0, 6) is None
    assert sw_def._photon_variant_prompt(1, 6) is not None

    # 2. "auto" with lanes=2 -> disabled (requires n_lanes >= 4)
    monkeypatch.setenv("APEX_PHOTON_PERTURB", "auto")
    sw_small = apex_swarm.Swarm(None, "http://127.0.0.1:18923", "test-model", prob, lanes=2)
    assert sw_small._photon_variant_prompt(1, 2) is None

    # 3. "auto" with lanes=6 -> lane 0 untouched (None), lanes 1..5 receive protected variants
    sw_auto = apex_swarm.Swarm(None, "http://127.0.0.1:18923", "test-model", prob, lanes=6)
    assert sw_auto._photon_variant_prompt(0, 6) is None
    seen = {prob.prompt}
    for lane in range(1, 6):
        v = sw_auto._photon_variant_prompt(lane, 6)
        assert v is not None
        assert v != prob.prompt
        assert verify_protected_invariants(prob.prompt, v)
        assert '{"sum_primes": 328}' in v
        seen.add(v)
    assert len(seen) == 6
    perturb_traces = [r for r in sw_auto.trace if r.get("stage") == "photon_perturb"]
    assert len(perturb_traces) == 5
    assert all(r["protected_ok"] is True for r in perturb_traces)


def test_apex_swarm_structured_passes_prompt_override_when_enabled(monkeypatch):
    import apex_swarm

    monkeypatch.setenv("APEX_PHOTON_PERTURB", "mixed")
    prob = apex_swarm.Problem(
        contract="Return JSON only.",
        prompt=(
            "Calculate the exact count of distinct subsets of size 3 drawn from a set of 8 labeled "
            'elements and print JSON matching {"count": 56} with zero extra text.'
        ),
        kind_override="json",
    )
    sw = apex_swarm.Swarm(None, "http://127.0.0.1:18923", "test-model", prob, lanes=4)
    sw.warm_prefix = AsyncMock(return_value=True)

    captured_overrides: list[str | None] = []

    async def fake_ask(stage, operation, limit, budget=96, **kwargs):
        captured_overrides.append(kwargs.get("prompt_override"))
        return '```python\nimport json\nprint(json.dumps({"count": 56}))\n```'

    sw.ask = fake_ask
    ans = asyncio.run(sw.structured(["direct formula", "enumeration"]))
    assert json.loads(ans) == {"count": 56}
    # Lane 0 got None (unmodified q_0), lanes 1..3 got Table-5 perturbed prompt_overrides
    assert captured_overrides[0] is None
    non_none = [p for p in captured_overrides[1:] if p is not None]
    assert len(non_none) >= 3
    for p in non_none:
        assert p != prob.prompt
        assert verify_protected_invariants(prob.prompt, p)
        assert '{"count": 56}' in p


# ---------------------------------------------------------------------------
# Clean-Room Track A Tests: Byte-Engram (F_{2^61-1}), 2-Hop Proximity +
# Uncovered-Term Rescue, Boundary Snapping, KKT Water-Filling & Chunk-Boundary Needles
# ---------------------------------------------------------------------------


def test_byte_engram_f61_rolling_hash_exactness_and_packing():
    from inkling_lab.photon_context import (
        ByteEngramIndex,
        pack_engram_entry,
        poly_hash_f61,
        rolling_hashes_f61,
        unpack_engram_entry,
    )

    data = b"\x00\x00alpha_beta_gamma_12345_delta_omega"
    win = 10
    rh = rolling_hashes_f61(data, win)
    assert len(rh) == len(data) - win + 1
    for i, h in enumerate(rh):
        assert h == poly_hash_f61(data[i : i + win])
    # Non-zero byte shift (b + 1) prevents leading 0x00 collisions
    assert poly_hash_f61(b"\x00abc") != poly_hash_f61(b"abc")

    packed = pack_engram_entry(0x123456789AB, 4219)
    fp, bid = unpack_engram_entry(packed)
    assert fp == (0x123456789AB & ((1 << 40) - 1))
    assert bid == 4219

    blocks = [
        f"def filler_helper_{i}(x):\n    return x + {i}\n"
        for i in range(40)
    ]
    blocks[17] = "def compute_phoenix_checksum(payload: bytes) -> str:\n    return 'PHX-7741-Z'\n"
    idx = ByteEngramIndex(blocks)
    scores = idx.score_blocks("Where is compute_phoenix_checksum defined and what PHX-7741-Z does it return?")
    assert scores[17] == max(scores) and scores[17] > 0.0


def test_two_hop_proximity_and_uncovered_term_rescue():
    from inkling_lab.photon_context import two_hop_proximity_boost

    # Block 10 has dominant term A, block 25 has rare secondary term B, blocks 4 & 6 have A & B around bridge 5
    base = [0.0] * 30
    base[4] = 2.0
    base[6] = 2.0
    base[10] = 9.0
    base[25] = 1.0
    postings = {
        "AlphaEngine": [4, 10],
        "BetaGuard": [6, 15],
        "RareTokenZ": [25],
    }
    boosted, rescued = two_hop_proximity_boost(
        base, postings, proximity_radius=2, top_k_budget=2
    )
    # 2-hop bridge block 5 sits between 4 (AlphaEngine) and 6 (BetaGuard) -> gets positive bridge credit
    assert boosted[5] > 0.0
    # RareTokenZ at block 25 must be rescued above the top-2 floor!
    assert "raretokenz" in rescued
    top3 = sorted(range(len(boosted)), key=lambda i: -boosted[i])[:3]
    assert 25 in top3


def test_boundary_snapping_and_kkt_water_filling():
    from inkling_lab.photon_context import kkt_water_filling_budget, snap_span_to_boundary

    code = (
        "def alpha():\n    return 1\n\n"
        "def target_fn(x):\n    key = 'VAULT-991'\n    return key\n\n"
        "def omega():\n    return 2\n"
    )
    mid = code.index("VAULT-991")
    s, e = snap_span_to_boundary(code, mid, mid + 5, halo=80)
    snapped = code[s:e]
    assert "def target_fn(x):" in snapped
    assert "return key" in snapped

    # KKT water-filling: sharp needle concentrates budget; flat scores spread evenly
    sharp_alloc = kkt_water_filling_budget([0.0, 0.0, 10.0, 0.0, 0.0], total_budget=1000, max_alloc=600)
    assert sum(sharp_alloc) <= 1000
    assert sharp_alloc[2] == 600 and sharp_alloc[0] == 0

    flat_alloc = kkt_water_filling_budget([1.0, 1.0, 1.0, 1.0, 1.0], total_budget=1000, max_alloc=600)
    assert sum(flat_alloc) == 1000
    assert max(flat_alloc) - min(flat_alloc) <= 1


def test_recgen_query_compaction_and_chunk_boundary_needles():
    from inkling_lab.photon_context import RecGenContextCompactor

    # Chunk-boundary needle stress test across start / middle / end & 55/63/64/65-word boundaries
    comp = RecGenContextCompactor(chunk_size=4, local_conditioning=1, local_window=2)
    for pos_name, target_idx in [("start", 0), ("middle", 14), ("end", 27)]:
        msgs = [{"role": "system", "content": "You are a precise code analyst."}]
        msgs.append({"role": "user", "content": "Track all locker codes in this repository."})
        secret = f"LOCKER-{pos_name.upper()}-8392"
        for i in range(30):
            body = f"Record {i}: routine inspection ok. " + ("padding_word " * (55 + (i % 11)))
            if i == target_idx:
                body += f"\ndef get_green_locker_code():\n    return '{secret}'\n"
            msgs.append({"role": "assistant" if i % 2 == 0 else "tool", "content": body})
        res = comp.compact(
            msgs,
            query="What code does get_green_locker_code return?",
            query_evidence_chars=1800,
        )
        full_out = "\n".join(str(m.get("content") or "") for m in res.messages)
        assert secret in full_out, f"Needle lost at position={pos_name}"
        assert "query_retrieval" in res.stats

    # Direct compact_for_query on a large 60K+ multi-function codebase
    chunks = [
        f"def module_{i:03d}(n: int) -> int:\n    return (n * {i + 3}) % 997\n\n"
        for i in range(900)
    ]
    chunks[333] = (
        "def compute_strata_parity_gate(kl: float, top1: float) -> bool:\n"
        "    # MAGIC_TAG_STRATA_4096\n"
        "    return kl <= 0.05 and top1 >= 0.90\n\n"
    )
    big_doc = "".join(chunks)
    qres = comp.compact_for_query(
        big_doc,
        "Explain compute_strata_parity_gate and MAGIC_TAG_STRATA_4096 thresholds",
        max_chars=3000,
    )
    assert "compute_strata_parity_gate" in qres["compacted_text"]
    assert "MAGIC_TAG_STRATA_4096" in qres["compacted_text"]
    assert qres["stats"]["char_reduction_pct"] >= 90.0
