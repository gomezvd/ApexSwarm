"""Unit and E2E integration tests for System-1 Jev 3-way Cascade Router."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import aiohttp
from aiohttp import web
import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from inkling_lab import apex_server, jev_router


def test_compact_router_state_bounded_and_sentinel():
    huge = "x" * 80000 + " end_marker_xyz.'"
    body = {
        "messages": [
            {"role": "system", "content": "You are a coding assistant."},
            {"role": "user", "content": huge},
        ],
        "tools": [{"type": "function", "function": {"name": "read_file"}}],
    }
    st = jev_router.build_compact_router_state(body)
    assert len(st) < 2800
    assert "chars=80017" in st
    assert "has_tools=True" in st
    assert "end_marker_xyz.'" in st
    assert st.endswith("\n---END---")


def test_is_small_fast_model_distinguishes_profiles():
    assert jev_router.is_small_fast_model("qwen35-4b") is True
    assert jev_router.is_small_fast_model("Qwen3.5-4B-4bit") is True
    assert jev_router.is_small_fast_model("Qwen3.5-2B-4bit") is True
    assert jev_router.is_small_fast_model("nemotron-labs-dory1.0-4b") is True
    assert jev_router.is_small_fast_model("qwen3.6-35b-a3b") is False
    assert jev_router.is_small_fast_model("clover-35b-a3b") is False
    assert jev_router.is_small_fast_model("qwen35-9b") is True
    assert jev_router.is_small_fast_model("qwen4-35b-a3b") is False


def test_decide_jev_route_three_way_and_policies():
    # Trivial greeting
    p_fast = {
        "complexity": {"L1_trivial": 0.99, "L2_standard": 0.01, "L3_hard": 0.0, "L4_extreme": 0.0},
        "verifiability": {"OBJECTIVE_ORACLE": 0.05, "OPEN_SUBJECTIVE": 0.95},
    }
    route, ed, pv = jev_router.decide_jev_route(p_fast, policy="balanced")
    assert route == "fast_direct"
    assert ed == pytest.approx(1.01, abs=0.01)

    # Medium verifiable code task (IntervalSet / LRU)
    p_hyb = {
        "complexity": {"L1_trivial": 0.0, "L2_standard": 0.65, "L3_hard": 0.35, "L4_extreme": 0.0},
        "verifiability": {"OBJECTIVE_ORACLE": 0.98, "OPEN_SUBJECTIVE": 0.02},
    }
    route_b, ed_b, pv_b = jev_router.decide_jev_route(p_hyb, policy="balanced")
    assert route_b == "hybrid_cascade"
    assert ed_b == pytest.approx(2.35, abs=0.01)
    assert pv_b >= 0.95

    # Medium NON-verifiable open prose/design -> must go strong_direct, NOT hybrid!
    p_open = {
        "complexity": {"L1_trivial": 0.0, "L2_standard": 0.55, "L3_hard": 0.45, "L4_extreme": 0.0},
        "verifiability": {"OBJECTIVE_ORACLE": 0.15, "OPEN_SUBJECTIVE": 0.85},
    }
    assert jev_router.decide_jev_route(p_open, policy="balanced")[0] == "strong_direct"

    # Short math trap (2^n + 1 divisible by n^2 -> E[diff]=2.92) -> strong_direct
    p_trap = {
        "complexity": {"L1_trivial": 0.0, "L2_standard": 0.10, "L3_hard": 0.88, "L4_extreme": 0.02},
        "verifiability": {"OBJECTIVE_ORACLE": 0.32, "OPEN_SUBJECTIVE": 0.68},
    }
    assert jev_router.decide_jev_route(p_trap, policy="balanced")[0] == "strong_direct"

    # Empty/corrupt probabilities -> safe fallback strong_direct
    assert jev_router.decide_jev_route({}, policy="balanced")[0] == "strong_direct"


def test_should_skip_jev_respects_overrides():
    # Explicit /fast
    b_fast = {"model": "apex-swarm-fast", "messages": [{"role": "user", "content": "Solve hard algorithm"}]}
    assert jev_router.should_skip_jev(b_fast, apex_server.classify_turn(b_fast)) is True

    # Explicit /apex
    b_max = {"model": "apex-swarm-max", "messages": [{"role": "user", "content": "hi"}]}
    assert jev_router.should_skip_jev(b_max, apex_server.classify_turn(b_max)) is True

    # Error recovery tool turn
    b_err = {
        "model": "apex-swarm-auto",
        "tools": [{"type": "function", "function": {"name": "run_tests"}}],
        "messages": [
            {"role": "user", "content": "Fix bug"},
            {"role": "tool", "name": "run_tests", "content": "Traceback (most recent call last): AssertionError"},
        ],
    }
    assert jev_router.should_skip_jev(b_err, apex_server.classify_turn(b_err)) is True

    # Normal auto turn -> eligible for Jev
    b_norm = {
        "model": "apex-swarm-auto",
        "messages": [{"role": "user", "content": "Prove whether 2^n + 1 is divisible by n^2 for infinitely many n."}],
    }
    assert jev_router.should_skip_jev(b_norm, apex_server.classify_turn(b_norm)) is False


def test_apply_jev_override_profile_a_vs_profile_b():
    body = {"model": "apex-swarm-auto", "messages": [{"role": "user", "content": "Implement IntervalSet in Python"}]}
    heur = apex_server.classify_turn(body)
    j_hyb = jev_router.JevRouteResult(
        route="hybrid_cascade", e_diff=2.30, p_verifiable=0.99, latency_ms=150.0, policy="balanced"
    )
    # Profile A (qwen35-4b): hybrid_cascade must NOT run 4B in Wave 1A!
    dec_a = jev_router.apply_jev_override(
        heur, j_hyb, body,
        is_hybrid=True, fast_backend_model="qwen35-4b",
        default_deep_lanes=12, default_tool_lanes=6,
        route_decision_cls=apex_server.RouteDecision,
    )
    assert dec_a.tier == "apex_deep"
    assert dec_a.route_mode == "hybrid_cascade"
    assert dec_a.use_fast_wave1a is False
    assert dec_a.lanes == 8

    # Profile B (qwen3.6-35b-a3b): hybrid_cascade allows 35B Wave 1A!
    dec_b = jev_router.apply_jev_override(
        heur, j_hyb, body,
        is_hybrid=True, fast_backend_model="qwen3.6-35b-a3b",
        default_deep_lanes=12, default_tool_lanes=6,
        route_decision_cls=apex_server.RouteDecision,
    )
    assert dec_b.tier == "apex_deep"
    assert dec_b.route_mode == "hybrid_cascade"
    assert dec_b.use_fast_wave1a is True

    # STRONG_DIRECT skips fast Wave 1A even on Profile B!
    j_str = jev_router.JevRouteResult(
        route="strong_direct", e_diff=3.60, p_verifiable=0.30, latency_ms=150.0, policy="balanced"
    )
    dec_s = jev_router.apply_jev_override(
        heur, j_str, body,
        is_hybrid=True, fast_backend_model="qwen3.6-35b-a3b",
        default_deep_lanes=12, default_tool_lanes=6,
        route_decision_cls=apex_server.RouteDecision,
    )
    assert dec_s.tier == "apex_deep"
    assert dec_s.route_mode == "strong_direct"
    assert dec_s.use_fast_wave1a is False


def test_e2e_jev_proxy_three_way_and_failopen():
    asyncio.run(_run_e2e_jev_proxy_three_way_and_failopen())


async def _run_e2e_jev_proxy_three_way_and_failopen():
    """Spin up mock Strong backend + Fast backend + Jev SemIf server and test all 3 routes + fail-open."""
    calls = {"strong": [], "fast": [], "jev": []}
    jev_mode = {"fail": False}

    async def handle_strong(request: web.Request) -> web.Response:
        if request.path.endswith("/models"):
            return web.json_response({"data": [{"id": "thinkingmachines/Inkling-2-Mini"}]})
        payload = await request.json()
        calls["strong"].append(payload)
        return web.json_response({
            "id": "cmpl-strong",
            "object": "chat.completion",
            "model": payload.get("model", "inkling"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "STRONG_ANSWER 42"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        })

    async def handle_fast(request: web.Request) -> web.Response:
        if request.path.endswith("/models"):
            return web.json_response({"data": [{"id": "qwen3.6-35b-a3b"}]})
        payload = await request.json()
        calls["fast"].append(payload)
        return web.json_response({
            "id": "cmpl-fast",
            "object": "chat.completion",
            "model": payload.get("model", "qwen3.6-35b-a3b"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "FAST_ANSWER 42"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
        })

    async def handle_jev(request: web.Request) -> web.Response:
        payload = await request.json()
        calls["jev"].append(payload)
        if jev_mode["fail"]:
            return web.Response(status=503, text="SemIf busy")
        st = payload.get("state", "")
        if "TRIVIAL_TAG" in st:
            comp = [0.98, 0.02, 0.0, 0.0]
            ver = [0.1, 0.9]
        elif "HYBRID_TAG" in st:
            comp = [0.0, 0.70, 0.30, 0.0]
            ver = [0.95, 0.05]
        else:
            comp = [0.0, 0.02, 0.28, 0.70]
            ver = [0.20, 0.80]
        return web.json_response({
            "results": [
                {"id": "complexity", "option_ids": ["L1_trivial", "L2_standard", "L3_hard", "L4_extreme"], "probabilities": comp},
                {"id": "verifiability", "option_ids": ["OBJECTIVE_ORACLE", "OPEN_SUBJECTIVE"], "probabilities": ver},
            ]
        })

    async def start_srv(handler):
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        return runner, f"http://127.0.0.1:{port}"

    r_str, url_str = await start_srv(handle_strong)
    r_fst, url_fst = await start_srv(handle_fast)
    r_jev, url_jev = await start_srv(handle_jev)

    try:
        # 1. Profile B (35B fast backend) + Jev router
        proxy = apex_server.ApexSwarmProxy(
            url_str,
            "thinkingmachines/Inkling-2-Mini",
            default_deep_lanes=4,
            default_tool_lanes=4,
            backend_engine="hybrid",
            fast_backend_url=url_fst,
            fast_backend_model="qwen3.6-35b-a3b",
            jev_router_url=url_jev,
            jev_mode="semif",
            jev_policy="balanced",
        )
        app = apex_server.create_app(proxy)

        async def _post(body):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                return (await client.post("/v1/chat/completions", json=body)).json()

        # Route 1: FAST_DIRECT (even on a long >200 char prompt that heuristic would send to apex_deep!)
        long_trivial = "TRIVIAL_TAG: Summarize this short deployment note in one sentence. " + ("info ok. " * 25)
        out1 = await _post({"model": "apex-swarm-auto", "messages": [{"role": "user", "content": long_trivial}]})
        assert out1["x_apex"]["tier"] == "fast"
        assert out1["x_apex"]["route_mode"] == "fast_direct"
        assert len(calls["fast"]) == 1
        assert len(calls["strong"]) == 0
        assert len(calls["jev"]) == 1

        # Exact same prompt hits Jev LRU cache (no second HTTP call to Jev!)
        out1b = await _post({"model": "apex-swarm-auto", "messages": [{"role": "user", "content": long_trivial}]})
        assert out1b["x_apex"]["route_mode"] == "fast_direct"
        assert len(calls["jev"]) == 1
        assert len(calls["fast"]) == 2

        # Route 2: STRONG_DIRECT (short trap <100 chars that heuristic would send to fast -> Jev escalates directly to strong!)
        calls["fast"].clear()
        calls["strong"].clear()
        out2 = await _post({
            "model": "apex-swarm-auto",
            "messages": [{"role": "user", "content": "STRONG_TRAP: Prove infinitely many n divide 2^n + 1."}],
        })
        assert out2["x_apex"]["tier"] == "apex_deep"
        assert out2["x_apex"]["route_mode"] == "strong_direct"
        assert len(calls["fast"]) == 0  # Skipped fast Wave 1A completely!
        assert len(calls["strong"]) >= 2

        # Route 3: HYBRID_CASCADE on Profile B -> uses fast Stage A1 + strong cross-verify!
        calls["fast"].clear()
        calls["strong"].clear()
        out3 = await _post({
            "model": "apex-swarm-auto",
            "messages": [{"role": "user", "content": "HYBRID_TAG: Compute the exact number of valid paths in a 4x4 grid."}],
        })
        assert out3["x_apex"]["tier"] == "apex_deep"
        assert out3["x_apex"]["route_mode"] == "hybrid_cascade"
        assert len(calls["fast"]) >= 2  # Fast Wave A1 ran on 35B!
        assert len(calls["strong"]) >= 1  # Strong cross-verified!

        # Route 4: Fail-open when Jev returns 503
        jev_mode["fail"] = True
        proxy.jev_router.cooldown_s = 0.0
        out4 = await _post({
            "model": "apex-swarm-auto",
            "messages": [{"role": "user", "content": "UNCACHED_FAILOPEN: Hello there!"}],
        })
        assert out4["x_apex"]["tier"] == "fast"
        assert proxy.stats.jev_fallbacks >= 1

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            health = (await client.get("/health")).json()
        assert health["jev_router"]["enabled"] is True
        assert health["stats"]["jev_routed"] >= 4
        assert health["stats"]["jev_fast_direct"] >= 2
        assert health["stats"]["jev_hybrid_cascade"] >= 1
        assert health["stats"]["jev_strong_direct"] >= 1
        assert health["stats"]["jev_fallbacks"] >= 1

        await proxy.close()

        # 2. Profile A (compact qwen35-4b fast backend) + Jev router:
        #    FAST_DIRECT -> qwen35-4b (0 strong calls), HYBRID_CASCADE -> Inkling only (0 fast Wave 1A calls!)
        jev_mode["fail"] = False
        calls["fast"].clear()
        calls["strong"].clear()
        calls["jev"].clear()
        proxy_a = apex_server.ApexSwarmProxy(
            url_str,
            "thinkingmachines/Inkling-2-Mini",
            default_deep_lanes=12,
            default_tool_lanes=6,
            backend_engine="hybrid",
            fast_backend_url=url_fst,
            fast_backend_model="qwen35-4b",
            jev_router_url=url_jev,
            jev_mode="semif",
            jev_policy="balanced",
        )
        app_a = apex_server.create_app(proxy_a)
        async def _post_a(body):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_a), base_url="http://test") as client:
                return (await client.post("/v1/chat/completions", json=body)).json()

        out_a_fast = await _post_a({"model": "apex-swarm-auto", "messages": [{"role": "user", "content": "TRIVIAL_TAG: Quick greeting"}]})
        assert out_a_fast["x_apex"]["tier"] == "fast"
        assert out_a_fast["x_apex"]["route_mode"] == "fast_direct"
        assert len(calls["fast"]) == 1
        assert len(calls["strong"]) == 0

        calls["fast"].clear()
        calls["strong"].clear()
        out_a_hyb = await _post_a({"model": "apex-swarm-auto", "messages": [{"role": "user", "content": "HYBRID_TAG: Compute paths in 4x4 grid"}]})
        assert out_a_hyb["x_apex"]["tier"] == "apex_deep"
        assert out_a_hyb["x_apex"]["route_mode"] == "hybrid_cascade"
        assert out_a_hyb["x_apex"]["lanes"] == 8
        assert len(calls["fast"]) == 0  # Compact 4B NEVER contaminates Wave 1A!
        assert len(calls["strong"]) >= 2
        await proxy_a.close()
    finally:
        await r_str.cleanup()
        await r_fst.cleanup()
        await r_jev.cleanup()


def test_e2e_unified_self_openai_1tok_mode():
    asyncio.run(_run_e2e_unified_self_openai_1tok())


async def _run_e2e_unified_self_openai_1tok():
    """Verify single-process unified mode (`jev_router_url="self"` + `openai_1tok`) with ZERO extra sidecar."""
    calls = {"strong": [], "fast_chat": [], "fast_jev": []}

    async def handle_strong(request: web.Request) -> web.Response:
        if request.path.endswith("/models"):
            return web.json_response({"data": [{"id": "thinkingmachines/Inkling-2-Mini"}]})
        payload = await request.json()
        calls["strong"].append(payload)
        return web.json_response({
            "id": "cmpl-strong",
            "object": "chat.completion",
            "model": payload.get("model", "inkling"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "STRONG_OK"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 15, "completion_tokens": 6, "total_tokens": 21},
        })

    async def handle_unified_fast(request: web.Request) -> web.Response:
        if request.path.endswith("/models"):
            return web.json_response({"data": [{"id": "qwen35-4b"}]})
        payload = await request.json()
        if payload.get("max_tokens") == 1:
            calls["fast_jev"].append(payload)
            u_txt = (payload.get("messages") or [{}])[-1].get("content", "")
            if "verified objectively" in u_txt:
                ans = "A" if "HYBRID_TAG" in u_txt else "B"
            elif "TRIVIAL_TAG" in u_txt:
                ans = "A"
            elif "HYBRID_TAG" in u_txt:
                ans = "B"
            else:
                ans = "C"
            return web.json_response({
                "id": "cmpl-jev1",
                "object": "chat.completion",
                "model": "qwen35-4b",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": ans}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 1, "total_tokens": 41},
            })
        calls["fast_chat"].append(payload)
        return web.json_response({
            "id": "cmpl-fast",
            "object": "chat.completion",
            "model": "qwen35-4b",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "FAST_4B_OK"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
        })

    async def start_srv(handler):
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        return runner, f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"

    r_str, url_str = await start_srv(handle_strong)
    r_fst, url_fst = await start_srv(handle_unified_fast)
    try:
        proxy = apex_server.ApexSwarmProxy(
            url_str,
            "thinkingmachines/Inkling-2-Mini",
            default_deep_lanes=12,
            default_tool_lanes=6,
            backend_engine="hybrid",
            fast_backend_url=url_fst,
            fast_backend_model="qwen35-4b",
            jev_router_url="self",
            jev_mode="openai_1tok",
            jev_policy="balanced",
        )
        app = apex_server.create_app(proxy)
        assert proxy.jev_router is not None
        assert proxy.jev_router.endpoint == url_fst
        assert proxy.jev_router.mode == "openai_1tok"

        async def _post(body):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                return (await client.post("/v1/chat/completions", json=body)).json()

        # 1. FAST_DIRECT -> routed by fast_jev (1 token) + answered by fast_chat (0 strong calls!)
        o1 = await _post({"model": "apex-swarm-auto", "messages": [{"role": "user", "content": "TRIVIAL_TAG: Hola!"}]})
        assert o1["x_apex"]["tier"] == "fast"
        assert o1["x_apex"]["route_mode"] == "fast_direct"
        assert len(calls["fast_jev"]) in (1, 2)
        assert len(calls["fast_chat"]) == 1
        assert calls["fast_chat"][0].get("reasoning_effort") == "none"
        assert len(calls["strong"]) == 0

        # 2. HYBRID_CASCADE -> fast_jev (2x 1-tok) -> Inkling 8L (0 fast_chat Wave 1A calls!)
        calls["fast_chat"].clear()
        calls["strong"].clear()
        o2 = await _post({"model": "apex-swarm-auto", "messages": [{"role": "user", "content": "HYBRID_TAG: Build IntervalSet"}]})
        assert o2["x_apex"]["tier"] == "apex_deep"
        assert o2["x_apex"]["route_mode"] == "hybrid_cascade"
        assert o2["x_apex"]["lanes"] == 8
        assert len(calls["fast_chat"]) == 0
        assert len(calls["strong"]) >= 2

        # 3. STRONG_DIRECT -> fast_jev (1x 1-tok) -> Inkling 12L (0 fast_chat calls!)
        calls["fast_chat"].clear()
        calls["strong"].clear()
        o3 = await _post({"model": "apex-swarm-auto", "messages": [{"role": "user", "content": "FRONTIER_TAG: Prove 2^n + 1"}]})
        assert o3["x_apex"]["tier"] == "apex_deep"
        assert o3["x_apex"]["route_mode"] == "strong_direct"
        assert o3["x_apex"]["lanes"] == 12
        assert len(calls["fast_chat"]) == 0
        assert len(calls["strong"]) >= 2

        await proxy.close()
    finally:
        await r_str.cleanup()
        await r_fst.cleanup()


def test_v51_thought_harvest_recovers_from_empty_thinking_overflow():
    asyncio.run(_test_v51_thought_harvest())


async def _test_v51_thought_harvest():
    """When all code solvers exhaust max_tokens inside reasoning_content, Thought-Harvest emits valid code with effort=none."""
    import aiohttp
    from aiohttp import web
    import apex_swarm

    seen_efforts = []
    seen_harvest = []

    async def handle_backend(request):
        body = await request.json()
        msgs = body.get("messages") or []
        user_txt = msgs[-1].get("content") or ""
        eff = body.get("reasoning_effort")
        seen_efforts.append(eff)
        if "<partial_analysis>" in user_txt:
            seen_harvest.append((eff, user_txt))
            return web.json_response({
                "choices": [{
                    "message": {"role": "assistant", "content": "```python\ndef add(a, b):\n    return a + b\n```"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
            })
        if "blind_test" in user_txt or "assert" in user_txt:
            return web.json_response({
                "choices": [{
                    "message": {"role": "assistant", "content": "```python\nassert add(2, 3) == 5\n```"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            })
        # Simulate solver hitting max_tokens inside <think> (empty content, non-empty reasoning_content)
        return web.json_response({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "To implement add(a, b), simply return a + b directly in O(1).",
                },
                "finish_reason": "length",
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4096, "total_tokens": 4106},
        })

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handle_backend)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    try:
        prob = apex_swarm.Problem("Write Python code only.", "Write def add(a, b) returning a + b.", kind_override="python")
        async with aiohttp.ClientSession() as sess:
            sw = apex_swarm.Swarm(sess, url, "mock-inkling", prob, lanes=4, strict_fast_hit=True)
            out = await sw.solve()
        assert "def add(a, b):" in out
        assert "return a + b" in out
        assert len(seen_harvest) == 1
        assert seen_harvest[0][0] == "none"
        assert any(r.get("stage") == "thought_harvest_hit" for r in sw.trace)
    finally:
        await runner.cleanup()


def test_v51_low_effort_passthrough_blocks_small_fast_on_code():
    asyncio.run(_test_v51_low_effort_passthrough())


async def _test_v51_low_effort_passthrough():
    """Explicit reasoning_effort=none on coding prompts stays on Inkling rather than degrading to 4B."""
    import httpx
    from aiohttp import web

    calls = {"strong": [], "fast": []}

    async def handle_strong(request):
        body = await request.json()
        calls["strong"].append(body)
        return web.json_response({
            "id": "s1",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "def solve(): return 1"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        })

    async def handle_fast(request):
        body = await request.json()
        calls["fast"].append(body)
        return web.json_response({
            "id": "f1",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hola!"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        })

    async def start_srv(handler):
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        return runner, f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"

    r_str, url_str = await start_srv(handle_strong)
    r_fst, url_fst = await start_srv(handle_fast)
    try:
        proxy = apex_server.ApexSwarmProxy(
            url_str,
            "thinkingmachines/Inkling-2-Mini",
            default_deep_lanes=12,
            default_tool_lanes=6,
            backend_engine="hybrid",
            fast_backend_url=url_fst,
            fast_backend_model="qwen35-4b",
            jev_router_url="self",
            jev_mode="openai_1tok",
        )
        app = apex_server.create_app(proxy)

        async def _post(body):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                return (await client.post("/v1/chat/completions", json=body)).json()

        # Coding task with explicit reasoning_effort=none -> MUST hit strong (Inkling), NOT 4B!
        o_code = await _post({
            "model": "apex-swarm-auto",
            "reasoning_effort": "none",
            "messages": [{"role": "user", "content": "Write a Python function def solve(n): that computes the nth Fibonacci number modulo 10**9+7."}],
        })
        assert o_code["x_apex"]["reason"] == "low_effort_passthrough"
        assert len(calls["strong"]) == 1
        assert len(calls["fast"]) == 0

        # Short greeting with explicit reasoning_effort=none -> still flies on fast 4B!
        o_hi = await _post({
            "model": "apex-swarm-auto",
            "reasoning_effort": "none",
            "messages": [{"role": "user", "content": "Hola!"}],
        })
        assert o_hi["x_apex"]["reason"] == "low_effort_passthrough"
        assert len(calls["fast"]) == 1

        await proxy.close()
    finally:
        await r_str.cleanup()
        await r_fst.cleanup()


def test_v51_anytime_deadline_and_repl_early_stop():
    asyncio.run(_test_v51_anytime_deadline())


async def _test_v51_anytime_deadline():
    """Heavy Stage-B 28K escalation cancels slow prose when 1 verified REPL matches Stage-A OR hits soft deadline."""
    proxy = apex_server.ApexSwarmProxy(
        "http://127.0.0.1:9",
        "thinkingmachines/Inkling-2-Mini",
        default_deep_lanes=12,
        default_tool_lanes=6,
        backend_engine="splash",
    )
    proxy.soft_deadline_s = 120.0
    call_n = {"n": 0}
    prose_cancelled = {"flag": False}

    async def fake_backend_chat(payload, use_fast=False):
        call_n["n"] += 1
        max_tok = int(payload.get("max_tokens") or 0)
        # Stage A: 2 lanes both truncate at length (triggers Headroom Escalation)
        if call_n["n"] <= 2:
            return {
                "choices": [{
                    "message": {"role": "assistant", "content": "", "reasoning_content": "Answer is \\boxed{42}"},
                    "finish_reason": "length",
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 100, "total_tokens": 110},
            }
        # 28K prose lane: simulate hanging until cancelled by Anytime Deadline / REPL
        if max_tok >= 20000:
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                prose_cancelled["flag"] = True
                raise
        return {
            "choices": [{"message": {"role": "assistant", "content": "Final answer: \\boxed{42}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        }

    async def fake_repl(prompt, on_progress, agg_usage, n_lanes=2, max_turns=3):
        await asyncio.sleep(0.05)
        return [("print(42)", "42")], ["The exact answer is \\boxed{42}", "Verified: \\boxed{42}"]

    proxy._backend_chat = fake_backend_chat  # type: ignore[method-assign]
    proxy._run_python_verifier_lanes = fake_repl  # type: ignore[method-assign]

    progress_msgs = []
    async def on_prog(m):
        progress_msgs.append(m)

    dec = apex_server.RouteDecision("apex_deep", 12, "jev:strong_direct", "general", "strong_direct")
    msg, fin, _ = await proxy.run_apex_deep(
        {"model": "apex-swarm-auto", "messages": [{"role": "user", "content": "Find the positive integer remainder modulo 1000. Put your answer in \\boxed{}."}]},
        dec,
        on_prog,
    )
    assert "42" in msg["content"]
    assert fin == "stop"
    assert prose_cancelled["flag"] is True


def test_hybrid_cascade_keeps_strict_gate_by_default():
    import pathlib as _pl
    srv = _pl.Path(__file__).resolve().parents[1] / "inkling_lab" / "apex_server.py"
    sw = _pl.Path(__file__).resolve().parents[1] / "scripts" / "apex_swarm.py"
    srv_src = srv.read_text(encoding="utf-8")
    sw_src = sw.read_text(encoding="utf-8")
    assert "strict_fast_hit=(" in srv_src
    assert 'else (decision.route_mode in ("strong_direct", "hybrid_cascade"))' in srv_src
    assert "APEX_AGGRESSIVE_CASCADE_EXIT" in srv_src
    assert "APEX_AGGRESSIVE_CASCADE_EXIT" in sw_src


def test_v51_scratchpad_recovery_rejects_placeholder_boxed():
    asyncio.run(_test_v51_scratchpad_placeholder())


async def _test_v51_scratchpad_placeholder():
    proxy = apex_server.ApexSwarmProxy(
        "http://127.0.0.1:9",
        "thinkingmachines/Inkling-2-Mini",
        default_deep_lanes=12,
        default_tool_lanes=6,
        backend_engine="splash",
    )
    replies = iter(["\\boxed{...}", "\\boxed{?}", "Therefore the answer is \\boxed{240}."])
    seen_prompts = []

    async def fake_chat(payload, use_fast=False):
        seen_prompts.append(payload["messages"][0]["content"])
        return {
            "choices": [{"message": {"role": "assistant", "content": next(replies)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

    proxy._backend_chat = fake_chat  # type: ignore[method-assign]
    u = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    r1 = await proxy._recover_truncated_scratchpad("Compute N.", "x" * 100, u)
    r2 = await proxy._recover_truncated_scratchpad("Compute N.", "x" * 100, u)
    r3 = await proxy._recover_truncated_scratchpad("Compute N.", "x" * 100, u)
    assert r1 == ""
    assert r2 == ""
    assert "240" in r3
    assert "\\boxed{...}" not in seen_prompts[0]


def test_v51_tools_fast_turn_stays_on_inkling_not_small_4b():
    asyncio.run(_test_v51_tools_fast_stays_inkling())


async def _test_v51_tools_fast_stays_inkling():
    import httpx
    from aiohttp import web

    calls = {"strong": [], "fast": []}

    async def handle_strong(request):
        calls["strong"].append(await request.json())
        return web.json_response({
            "id": "s_tool",
            "object": "chat.completion",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "tc1",
                        "type": "function",
                        "function": {"name": "search_grep", "arguments": "{\"pattern\": \"foo\", \"case_sensitive\": true}"},
                    }],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        })

    async def handle_fast(request):
        calls["fast"].append(await request.json())
        return web.json_response({
            "id": "f_tool",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "wrong"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        })

    async def start_srv(handler):
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        return runner, f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"

    r_str, url_str = await start_srv(handle_strong)
    r_fst, url_fst = await start_srv(handle_fast)
    try:
        proxy = apex_server.ApexSwarmProxy(
            url_str,
            "thinkingmachines/Inkling-2-Mini",
            default_deep_lanes=12,
            default_tool_lanes=6,
            backend_engine="hybrid",
            fast_backend_url=url_fst,
            fast_backend_model="qwen35-4b",
            jev_router_url="off",
        )
        app = apex_server.create_app(proxy)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/v1/chat/completions", json={
                "model": "apex-swarm-auto",
                "tools": [{"type": "function", "function": {"name": "search_grep", "parameters": {"type": "object"}}}],
                "messages": [{"role": "user", "content": "Search for foo"}],
            })
            data = resp.json()
        assert data["x_apex"]["tier"] == "fast"
        assert len(calls["strong"]) == 1
        assert len(calls["fast"]) == 0
        await proxy.close()
    finally:
        await r_str.cleanup()
        await r_fst.cleanup()


def test_jev_never_downgrades_svg_or_web_app_in_auto_mode():
    for prompt, expected_kind in [
        ("Hazme un svg de un pelicano en bicicleta", "svg"),
        ("Crea una app html interactiva de una isla griega en 3D", "web_app"),
    ]:
        body = {"model": "apex-swarm-auto", "messages": [{"role": "user", "content": prompt}]}
        heur = apex_server.classify_turn(body)
        assert heur.tier == "apex_deep"
        assert heur.problem_kind == expected_kind
        assert jev_router.should_skip_jev(body, heur) is True
        j_fast = jev_router.JevRouteResult(
            route="fast_direct", e_diff=1.0, p_verifiable=0.1, latency_ms=20.0, policy="balanced"
        )
        overridden = jev_router.apply_jev_override(
            heur,
            j_fast,
            body,
            is_hybrid=True,
            fast_backend_model="qwen35-4b",
            default_deep_lanes=8,
            default_tool_lanes=4,
            route_decision_cls=apex_server.RouteDecision,
        )
        assert overridden.tier == "apex_deep"
        assert overridden.problem_kind == expected_kind


def test_jev_semantic_intent_routing():
    async def _run():
        from aiohttp import web

        async def handle_jev(request: web.Request) -> web.Response:
            payload = await request.json()
            u_txt = ((payload.get("messages") or [{}])[-1].get("content", "")).splitlines()[0]
            if "Pollock" in u_txt and "dibujo" in u_txt:
                ans = "1"
            elif "cafetería" in u_txt:
                ans = "2"
            elif "SVG" in u_txt:
                ans = "3"
            elif "investigación" in u_txt:
                ans = "4"
            elif "GARBAGE" in u_txt:
                ans = "HOLA!"
            else:
                ans = "5"
            return web.json_response({
                "id": "cmpl-intent",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": ans}, "finish_reason": "stop"}],
            })

        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", handle_jev)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        try:
            router = jev_router.JevRouterClient(endpoint=url, model="qwen35-4b", mode="openai_1tok")
            assert await router.classify_intent({"messages": [{"role": "user", "content": "Crerame un dibujo de Mickey en Pollock"}]}) == "image_gen"
            assert await router.classify_intent({"messages": [{"role": "user", "content": "Hazme una web para una cafetería"}]}) == "web_app"
            assert await router.classify_intent({"messages": [{"role": "user", "content": "Diseña un logo SVG"}]}) == "svg"
            assert await router.classify_intent({"messages": [{"role": "user", "content": "Haz una investigación profunda"}]}) == "research"
            assert await router.classify_intent({"messages": [{"role": "user", "content": "Hola, ¿qué tal?"}]}) == "general"
            # Non-digit reply like "HOLA!" must fail-open to None (never match A inside HOLA!)
            assert await router.classify_intent({"messages": [{"role": "user", "content": "GARBAGE"}]}) is None
        finally:
            await runner.cleanup()

    asyncio.run(_run())

