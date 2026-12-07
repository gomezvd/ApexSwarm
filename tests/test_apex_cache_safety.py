"""Tests for cache-safe Zone-4 PHOTON perturbation & Byte-Engram prior-turn compaction."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import apex_swarm
from inkling_lab.photon_context import compact_text_with_engram


def test_compact_text_with_engram_rescues_deep_needle():
    head = "START_HEADER_INFO\n" + ("alpha boilerplate line\n" * 80)
    needle = "\nCRITICAL_BUG_TRACE: Function validate_checksum_v9 failed with code ERR-88412-Z\n"
    tail = ("omega boilerplate line\n" * 80) + "FINAL_EXIT_CODE=1"
    big = head + needle + tail
    assert len(big) > 3000

    out = compact_text_with_engram(big, query="Why did validate_checksum_v9 fail with ERR-88412-Z?", max_chars=1200)
    assert len(out) <= 1300
    assert "START_HEADER_INFO" in out
    assert "ERR-88412-Z" in out
    assert "FINAL_EXIT_CODE=1" in out


def test_zone4_cache_safe_perturbation_preserves_long_prefix_and_short_table5(monkeypatch):
    monkeypatch.setenv("APEX_PHOTON_PERTURB", "auto")
    monkeypatch.setenv("APEX_PHOTON_PERTURB_CACHE_SAFE", "1")

    async def _dummy_ask(stage, op, limit, budget=96, prompt_override=None, **kw):
        return ""

    # Long prompt (>= 1200 chars): <problem> MUST remain untouched (prompt_override=None),
    # while Zone-4 diversity frames activate for lanes 1..7!
    long_prompt = "def solve(x):\n" + ("    # detailed context line for prefix caching\n" * 45)
    assert len(long_prompt) >= 1200
    prob_long = apex_swarm.Problem(contract="Return Python.", prompt=long_prompt, kind_override="python")
    sw_long = apex_swarm.Swarm(None, "http://127.0.0.1:18920", "test-model", prob_long, 8)
    assert sw_long._photon_variant_prompt(0, 8) is None
    assert sw_long._photon_variant_prompt(1, 8) is None
    assert sw_long._photon_variant_prompt(5, 8) is None
    assert sw_long._photon_zone4_suffix(0, 8) == ""
    s1 = sw_long._photon_zone4_suffix(1, 8)
    s2 = sw_long._photon_zone4_suffix(2, 8)
    assert s1.startswith("\nDiversity lens:") and s2.startswith("\nDiversity lens:") and s1 != s2

    # Short prompt (< 1200 chars): full Table-5 prompt perturbation remains active!
    short_prompt = "Write a Python function fib(n) that computes the n-th Fibonacci number modulo 1000000007."
    prob_short = apex_swarm.Problem(contract="Return Python.", prompt=short_prompt, kind_override="python")
    sw_short = apex_swarm.Swarm(None, "http://127.0.0.1:18920", "test-model", prob_short, 8)
    assert sw_short._photon_variant_prompt(0, 8) is None
    v1 = sw_short._photon_variant_prompt(1, 8)
    assert v1 is not None and "1000000007" in v1
    assert sw_short._photon_zone4_suffix(1, 8) == ""
