"""Unit tests for 48 GB Exclusive-Swap Metal coordination & 4-slot Eco-VRAM cascade."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

import apex_swarm  # noqa: E402
from inkling_lab import metal_swap  # noqa: E402


class _FakeResp:
    def __init__(self, status: int = 200) -> None:
        self.status = status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def read(self) -> bytes:
        return b'{"released": true}'


class _FakeSession:
    def __init__(self) -> None:
        self.released_urls: list[str] = []

    def post(self, url: str, **kwargs):
        self.released_urls.append(url)
        return _FakeResp(200)


def test_metal_swap_coordinator_allows_parallel_same_role_and_drains_before_switch():
    coord = metal_swap.MetalSwapCoordinator()
    sess = _FakeSession()
    events: list[str] = []

    async def _run():
        async def _primary(i: int):
            async with coord.lease("primary", sess, peer_base_url="http://127.0.0.1:18982", enabled=True):
                events.append(f"p_start_{i}")
                await asyncio.sleep(0.03)
                events.append(f"p_end_{i}")

        async def _spec():
            await asyncio.sleep(0.01)
            async with coord.lease("specialist", sess, peer_base_url="http://127.0.0.1:18981", enabled=True):
                events.append("s_start")
                await asyncio.sleep(0.01)
                events.append("s_end")

        await asyncio.gather(_primary(0), _primary(1), _spec())

    asyncio.run(_run())
    # Both primary lanes overlap before specialist starts; specialist only runs after BOTH primaries end.
    assert events.index("p_start_0") < events.index("p_end_0")
    assert events.index("p_start_1") < events.index("p_end_0")
    assert events.index("p_end_0") < events.index("s_start")
    assert events.index("p_end_1") < events.index("s_start")
    assert sess.released_urls == ["http://127.0.0.1:18981/v1/memory/release"]
    assert coord.stats()["swaps"] == 1
    assert coord.stats()["active_role"] == "specialist"


def test_metal_swap_falls_back_to_strata_v1_unload_on_404():
    class _StrataSession:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def post(self, url: str, **kwargs):
            self.calls.append(url)
            return _FakeResp(404 if url.endswith("/v1/memory/release") else 200)

    coord = metal_swap.MetalSwapCoordinator()
    sess = _StrataSession()

    async def _run():
        async with coord.lease("primary", sess, peer_base_url="http://127.0.0.1:18888", enabled=True):
            pass
        async with coord.lease("specialist", sess, peer_base_url="http://127.0.0.1:18970", enabled=True):
            pass

    asyncio.run(_run())
    assert sess.calls == [
        "http://127.0.0.1:18970/v1/memory/release",
        "http://127.0.0.1:18970/v1/unload",
    ]
    assert coord.stats()["swaps"] == 1
    assert coord.stats()["last_release_status"] == 200


def test_eco48_4slot_cascade_runs_stage_a_and_skips_specialist_on_primary_consensus(monkeypatch):
    monkeypatch.setenv("APEX_EXCLUSIVE_SWAP", "1")
    monkeypatch.setenv("APEX_ECO48_CASCADE", "1")
    swarm = apex_swarm.Swarm(
        None,
        "http://127.0.0.1:18981",
        "thinkingmachines/Inkling-2-Mini",
        apex_swarm.Problem("Python", "Write add1(x) returning x + 1."),
        4,
        specialist_endpoint="http://127.0.0.1:18982",
        specialist_model="qwen38-27b-q4g64-dflash2",
    )
    assert swarm.exclusive_swap is True
    assert swarm.parallel_specialist is False
    assert swarm.eco_4slot_cascade is True

    calls: list[tuple[str, bool]] = []

    bt_i = 0

    async def fake_ask(stage, *args, use_specialist=False, **kwargs):
        nonlocal bt_i
        calls.append((stage, bool(use_specialist)))
        if stage in ("fast_solver", "solver"):
            return "```python\ndef add1(x):\n    return x + 1\n```"
        if stage == "blind_test":
            bt_i += 1
            if bt_i == 1:
                return "```python\nassert add1(0) == 1\nassert add1(5) == 6\n```"
            return "```python\nassert add1(-1) == 0\nassert add1(10) == 11\n```"
        return "VALID"

    with patch.object(swarm, "ask", fake_ask):
        winner = asyncio.run(swarm.code(["direct"]))

    assert "return x + 1" in winner
    # Stage A ran 2 fast_solvers + 2 blind_tests (= 4 exact slots) and closed with ZERO specialist swaps!
    assert sum(1 for st, _ in calls if st == "fast_solver") == 2
    assert sum(1 for st, _ in calls if st == "blind_test") == 2
    assert not any(sp for _, sp in calls)
    assert swarm.matrix[-1]["stage"] == "cascade_fast_hit"


def test_eco48_4slot_cascade_escalates_and_swaps_to_specialist_on_primary_failure(monkeypatch):
    monkeypatch.setenv("APEX_EXCLUSIVE_SWAP", "1")
    monkeypatch.setenv("APEX_ECO48_CASCADE", "1")
    swarm = apex_swarm.Swarm(
        None,
        "http://127.0.0.1:18981",
        "thinkingmachines/Inkling-2-Mini",
        apex_swarm.Problem("Python", "Write add1(x) returning x + 1."),
        4,
        specialist_endpoint="http://127.0.0.1:18982",
        specialist_model="qwen38-27b-q4g64-dflash2",
    )
    calls: list[tuple[str, bool]] = []

    async def fake_ask(stage, *args, use_specialist=False, **kwargs):
        calls.append((stage, bool(use_specialist)))
        if use_specialist and stage == "solver":
            return "```python\ndef add1(x):\n    return x + 1\n```"
        if stage in ("fast_solver", "solver"):
            return "```python\ndef add1(x):\n    return x\n```"
        if stage == "blind_test":
            return "```python\nassert add1(0) == 1\nassert add1(5) == 6\n```"
        if stage == "audit_test":
            return "VALID"
        return "VALID"

    with patch.object(swarm, "ask", fake_ask):
        winner = asyncio.run(swarm.code(["direct"]))

    assert "return x + 1" in winner
    # Escalated to Stage B (3 deep solvers + 1 test) AND swapped to specialist ONLY after primary failed!
    assert sum(1 for st, sp in calls if st == "solver" and not sp) == 3
    assert sum(1 for st, sp in calls if st == "solver" and sp) >= 1
    # Audit test stayed on primary (no mid-audit swap!)
    assert not any(st == "audit_test" and sp for st, sp in calls)


def test_eco48_structured_uses_fast_pair_at_4_lanes(monkeypatch):
    monkeypatch.setenv("APEX_EXCLUSIVE_SWAP", "1")
    monkeypatch.setenv("APEX_ECO48_CASCADE", "1")
    swarm = apex_swarm.Swarm(
        None,
        "http://127.0.0.1:18981",
        "thinkingmachines/Inkling-2-Mini",
        apex_swarm.Problem("JSON", "Compute 6*7."),
        4,
        specialist_endpoint="http://127.0.0.1:18982",
        specialist_model="qwen38-27b-q4g64-dflash2",
    )
    calls: list[str] = []

    async def fake_ask(stage, *args, **kwargs):
        calls.append(stage)
        idx = len(calls)
        if idx == 1:
            return '```python\nimport json\nprint(json.dumps({"ans": 6 * 7}))\n```'
        return '```python\nimport json\nval = sum([7] * 6)\nprint(json.dumps({"ans": val}))\n```'

    with patch.object(swarm, "ask", fake_ask):
        ans = asyncio.run(swarm.structured(["p1", "p2"]))

    assert '"ans": 42' in ans or '"ans":42' in ans
    assert len(calls) == 2  # Instant 2-call Fast-Pair exit at 4L!


def test_qwen4_selective_thinking_and_qwen27b_loop_guard():
    """Verify Qwen4 Primary uses Direct on minimal/none stages and bounded Thinking on medium/low stages,
    while Qwen3.8-27B effort=none receives presence_penalty safeguard."""
    import asyncio
    import scripts.apex_swarm as apex_swarm

    captured = []

    class _FakeResp:
        status = 200
        headers = {"Content-Type": "application/json"}
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def json(self):
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 5}}

    class _FakeSession:
        def post(self, url, json=None, timeout=None):
            captured.append(dict(json or {}))
            return _FakeResp()

    async def _run():
        prob = apex_swarm.Problem("contract", "Solve x+1=2")
        sw_q4 = apex_swarm.Swarm(
            _FakeSession(),
            "http://127.0.0.1:18979/v1/chat/completions",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K_XL",
            prob,
            lanes=8,
        )
        sw_q4._caps = {"thinking_switch": True, "thinking_budget": True}
        await sw_q4.ask("blind_test", "Write tests", 4096, 256)
        await sw_q4.ask("solver", "Solve deeply", 24576, 1024, effort="medium")

        sw_q27 = apex_swarm.Swarm(
            _FakeSession(),
            "http://127.0.0.1:18962/v1/chat/completions",
            "qwen38-27b-q4g64-dflash2",
            prob,
            lanes=4,
        )
        sw_q27._caps = {"thinking_switch": True}
        await sw_q27.ask("solver", "Direct solve", 4096, 0, effort="none")

    asyncio.run(_run())
    assert len(captured) == 3
    q4_min, q4_med, q27_none = captured
    assert q4_min.get("chat_template_kwargs", {}).get("enable_thinking") is False
    assert "reasoning_effort" not in q4_min
    assert q4_min.get("presence_penalty") == 1.5

    assert q4_med.get("reasoning_effort") == "medium"
    assert q4_med.get("max_tokens", 99999) <= 12288
    assert q4_med.get("presence_penalty") == 0.5

    assert q27_none.get("chat_template_kwargs", {}).get("enable_thinking") is False
    assert q27_none.get("presence_penalty") == 1.2
