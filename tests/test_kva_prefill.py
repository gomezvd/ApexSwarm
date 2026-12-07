"""Tests for Clean-Room KVA 75% Split Prefill + Byte-Engram Co-Refresh (Vía 2)."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from inkling_lab.kva_prefill import extract_corefresh_token_ids, plan_kva_prefill


def test_kva_prefill_plan_guardrails():
    # Cold long prompt activates cleanly
    p = plan_kva_prefill(16384, mode="kva_75_slide_skip")
    assert p.enabled is True
    assert p.split_visit == 36
    assert p.cold_prefix_tokens == 16384 - (1024 + 512)
    assert p.exact_tail_tokens == 1536

    # Warm continuation must disable KVA
    p_warm = plan_kva_prefill(16384, mode="kva_75_slide_skip", is_cold_read=False)
    assert p_warm.enabled is False and "warm" in p_warm.reason

    # Multimodal images must disable KVA
    p_img = plan_kva_prefill(16384, mode="kva_75_slide_skip", has_images=True)
    assert p_img.enabled is False and "multimodal" in p_img.reason

    # Short prompt must disable KVA
    p_short = plan_kva_prefill(2048, mode="kva_75_slide_skip", min_prompt=4096)
    assert p_short.enabled is False

    # Soft MoE prune split at 75% uses exact_suffix=512
    p_moe = plan_kva_prefill(8192, mode="moe_tail_prune", exact_suffix=512)
    assert p_moe.enabled is True
    assert p_moe.cold_prefix_tokens == 8192 - 512
    assert p_moe.split_visit == 36


def test_extract_corefresh_token_ids_rescues_cold_needle():
    class _ToyTok:
        def encode(self, s):
            return [ord(c) for c in s]

        def decode(self, ids):
            return " ".join(
                "def get_kva_vault_key(): return KVA_7721_OMEGA" if i == 999 else f"filler_{i}"
                for i in ids
            )

    ids = list(range(512))
    ids[3 * 64 + 10] = 999
    ref = extract_corefresh_token_ids(
        ids,
        cold_prefix_len=512,
        tokenizer=_ToyTok(),
        query_text="What does get_kva_vault_key return?",
        block_tokens=64,
        max_refresh_tokens=128,
        top_k_blocks=1,
    )
    assert 999 in ref
    assert len(ref) <= 128
