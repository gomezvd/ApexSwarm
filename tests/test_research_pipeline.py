"""Tests for Deep Research pipeline, routing, anti-loop protection, and citation grounding."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inkling_lab import jev_router, research_pipeline, routing, tool_swarm


def test_classify_turn_detects_research_en_and_es():
    d_en = routing.classify_turn({
        "model": "apex-swarm-auto",
        "messages": [{"role": "user", "content": "Do deep research on KV cache quantization trade-offs."}],
    })
    assert d_en.tier == "apex_deep"
    assert d_en.problem_kind == "research"
    assert d_en.reason == "deep_research_turn"

    d_es = routing.classify_turn({
        "model": "apex-swarm-auto",
        "messages": [{"role": "user", "content": "Investiga a fondo el estado del arte en speculative decoding."}],
    })
    assert d_es.tier == "apex_deep"
    assert d_es.problem_kind == "research"

    d_tag = routing.classify_turn({
        "model": "apex-swarm-auto",
        "messages": [{"role": "user", "content": "/research Compare Raft vs Paxos"}],
    })
    assert d_tag.tier == "apex_deep"
    assert d_tag.problem_kind == "research"
    assert d_tag.reason == "explicit_research_tag"

    d_tag_tools = routing.classify_turn({
        "model": "apex-swarm-auto",
        "messages": [{"role": "user", "content": "/investiga arquitectura de oMLX"}],
        "tools": [{"type": "function", "function": {"name": "web_search", "parameters": {"type": "object"}}}],
    })
    assert d_tag_tools.tier == "tool_swarm"
    assert d_tag_tools.problem_kind == "research"
    assert d_tag_tools.reason == "explicit_research_with_tools"


def test_classify_turn_does_not_steal_python_or_web_app():
    d_py = routing.classify_turn({
        "model": "apex-swarm-auto",
        "messages": [{"role": "user", "content": "Implement a Python 3 algorithm for segment tree."}],
    })
    assert d_py.problem_kind == "python"

    d_web = routing.classify_turn({
        "model": "apex-swarm-auto",
        "messages": [{"role": "user", "content": "Build an interactive HTML5 dashboard for research metrics."}],
    })
    assert d_web.problem_kind == "web_app"


def test_jev_router_skips_research_and_death_spiral_rescue():
    for reason in ("explicit_research_tag", "explicit_research_with_tools", "deep_research_turn", "death_spiral_rescue:bash:x3"):
        dec = routing.RouteDecision("apex_deep", 8, reason, "research")
        assert jev_router.should_skip_jev({"messages": [{"role": "user", "content": "x"}]}, dec) is True


def test_antiloop_does_not_sabotage_distinct_research_reads():
    tools = [
        {"type": "function", "function": {"name": "web_search", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}},
    ]
    messages = [{"role": "user", "content": "Investiga a fondo los motores de inferencia MLX en este repo."}]
    # 10 distinct search/read calls — normal deep research exploration!
    for i in range(10):
        messages.append({
            "role": "assistant",
            "tool_calls": [{"id": f"tc_{i}", "function": {"name": "read_file", "arguments": f'{{"path": "file_{i}.py"}}'}}],
        })
        messages.append({"role": "tool", "tool_call_id": f"tc_{i}", "name": "read_file", "content": f"content {i}"})

    out = routing._maybe_inject_antiloop_nudge({"messages": messages, "tools": tools})
    assert "[Efficiency note:" not in out["messages"][-1]["content"]

    # Now add a duplicate identical call -> SHOULD nudge with research-appropriate text (NOT "concrete edit now")
    messages.append({
        "role": "assistant",
        "tool_calls": [{"id": "tc_dup", "function": {"name": "read_file", "arguments": '{"path": "file_9.py"}'}}],
    })
    messages.append({"role": "tool", "tool_call_id": "tc_dup", "name": "read_file", "content": "content 9"})
    out_dup = routing._maybe_inject_antiloop_nudge({"messages": messages, "tools": tools})
    last_txt = out_dup["messages"][-1]["content"]
    assert "[Efficiency note:" in last_txt
    assert "concrete edit" not in last_txt
    assert "synthesize" in last_txt


def test_tool_swarm_research_guidance_injection_and_idempotency():
    tools = [{"type": "function", "function": {"name": "web_search", "parameters": {"type": "object"}}}]
    body = {
        "messages": [
            {"role": "system", "content": "You are a helpful agent."},
            {"role": "user", "content": "Deep research on speculative decoding."},
        ],
        "tools": tools,
    }
    injected = tool_swarm._maybe_inject_research_guidance(body)
    sys_msg = injected["messages"][0]["content"]
    assert research_pipeline.RESEARCH_GUIDANCE_HEADER in sys_msg

    # Idempotent
    injected2 = tool_swarm._maybe_inject_research_guidance(injected)
    assert injected2["messages"][0]["content"].count(research_pipeline.RESEARCH_GUIDANCE_HEADER) == 1

    # Non-research coding session should NOT get research guidance
    coding_body = {
        "messages": [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Fix the off-by-one bug in parser.py"},
        ],
        "tools": [{"type": "function", "function": {"name": "edit_file", "parameters": {"type": "object"}}}],
    }
    untouched = tool_swarm._maybe_inject_research_guidance(coding_body)
    assert research_pipeline.RESEARCH_GUIDANCE_HEADER not in untouched["messages"][0]["content"]


def test_citation_audit_strips_fabricated_urls_and_keeps_grounded_urls():
    msgs = [
        {"role": "user", "content": "Analyze https://arxiv.org/abs/2401.12345 and summarize."},
        {"role": "tool", "content": "Fetched https://docs.python.org/3/library/asyncio.html"},
    ]
    allowed = research_pipeline.extract_context_urls(msgs)
    report = (
        "Grounded: [Paper](https://arxiv.org/abs/2401.12345) and https://docs.python.org/3/library/asyncio.html.\n"
        "Fake md: [Made Up Study](https://fake-journal.org/2026/study).\n"
        "Fake bare: see https://hallucinated.invalid/report.\n"
        "Example: http://localhost:8080/health"
    )
    cleaned, removed = research_pipeline.audit_fabricated_citations(report, allowed)
    assert "https://arxiv.org/abs/2401.12345" in cleaned
    assert "https://docs.python.org/3/library/asyncio.html" in cleaned
    assert "http://localhost:8080/health" in cleaned
    assert "https://fake-journal.org/2026/study" not in cleaned
    assert "Made Up Study" in cleaned
    assert "https://hallucinated.invalid/report" not in cleaned
    assert len(removed) == 2


def test_run_research_pipeline_shared_prefix_and_high_effort_synth():
    calls = []

    class FakeProxy:
        backend_model = "test-model"
        is_hybrid = True

        async def _backend_chat(self, payload, *, use_fast=False):
            calls.append((payload, use_fast))
            sys_c = payload["messages"][0]["content"]
            if "principal research strategist" in sys_c:
                return {
                    "choices": [{
                        "message": {
                            "content": '{"sub_questions":["Q1","Q2","Q3"],"evaluation_criteria":["C1"],"pitfalls_and_biases":["P1"]}'
                        },
                        "finish_reason": "stop",
                    }],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 40, "total_tokens": 90},
                }
            if "senior research editor" in sys_c:
                return {
                    "choices": [{
                        "message": {
                            "content": "## Executive Summary\nVerified findings. See [Fake](https://invented.example.biz/x) and https://real.org/doc."
                        },
                        "finish_reason": "stop",
                    }],
                    "usage": {"prompt_tokens": 300, "completion_tokens": 120, "total_tokens": 420},
                }
            return {
                "choices": [{
                    "message": {"content": "Detailed axis analysis."},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 120, "completion_tokens": 80, "total_tokens": 200},
            }

    progress = []

    async def on_prog(msg):
        progress.append(msg)

    messages = [{"role": "user", "content": "Deep research comparing https://real.org/doc approaches"}]
    cprof = routing.resolve_compute_profile({"model": "apex-swarm-auto"})
    msg, finish, usage = asyncio.run(
        research_pipeline.run_research_pipeline(
            FakeProxy(),
            {"model": "apex-swarm-auto", "messages": messages},
            messages,
            messages[0]["content"],
            "",
            cprof,
            on_prog,
        )
    )

    assert finish == "stop"
    assert "https://real.org/doc" in msg["content"]
    assert "https://invented.example.biz/x" not in msg["content"]
    assert usage["total_tokens"] > 0

    # Verify Phase 1 used fast model, Phase 2 lanes shared identical prefix before axis suffix, Phase 3 != minimal
    assert calls[0][1] is True
    lane_prompts = [p["messages"][-1]["content"] for p, _ in calls[1:-1]]
    assert len(lane_prompts) == 3
    prefixes = [lp.split("[Assigned research axis:", 1)[0] for lp in lane_prompts]
    assert len(set(prefixes)) == 1  # 100% Zero-Copy KV shared prefix!
    synth_payload = calls[-1][0]
    assert synth_payload["reasoning_effort"] in ("medium", "high")


def test_select_general_angles_by_domain():
    algo = ("algo_1", "algo_2")
    assert routing.select_general_angles("Describe this chart", has_images=True, algo_angles=algo) == routing.VISION_ANGLES
    assert routing.select_general_angles("Compute the probability of 3 heads", has_images=False, algo_angles=algo) == algo
    assert routing.select_general_angles("Demuestra el teorema por inducción", has_images=False, algo_angles=algo) == algo
    assert routing.select_general_angles("Design a B2B SaaS onboarding strategy", has_images=False, algo_angles=algo) == routing.GENERAL_ANALYTICAL_ANGLES


def test_should_skip_english_pivot_for_spanish_prose():
    assert routing.should_skip_english_pivot("Redacta un correo formal para un cliente explicando el retraso.") is True
    assert routing.should_skip_english_pivot("Escribe un cuento corto sobre un relojero en Madrid.") is True
    assert routing.should_skip_english_pivot("Crea un juego HTML5 de Pac-Man con neón.") is False
    assert routing.should_skip_english_pivot("Calcula la probabilidad de obtener dos ases.") is False


def test_spanish_hard_and_quant_and_typescript_routing():
    d_es_hard = routing.classify_turn({
        "model": "apex-swarm-auto",
        "messages": [{"role": "user", "content": "Demuestra por qué falla este protocolo de concurrencia."}],
    })
    assert d_es_hard.tier == "apex_deep"

    assert routing._looks_quantitative_reasoning("Calcula el interés compuesto y la TIR de esta serie.") is True
    assert routing._looks_quantitative_reasoning("Compute the CAGR and standard deviation of revenue.") is True

    d_ts = routing.classify_turn({
        "model": "apex-swarm-auto",
        "messages": [{"role": "user", "content": "Implement a TypeScript function with generic types for LRU cache."}],
    })
    assert d_ts.tier == "apex_deep"
    assert d_ts.problem_kind == "general"  # Not misrouted to `node --check` plain JS sandbox


def test_muse_text_only_vision_routing_and_image_strip():
    from inkling_lab import apex_server

    proxy = apex_server.ApexSwarmProxy(
        backend_url="http://127.0.0.1:18944",
        backend_model="muse-spark-open-816b-a42b-nvfp4",
        backend_engine="hybrid",
        fast_backend_url="http://127.0.0.1:18944",
        fast_backend_model="qwen3-6-35b-a3b",
    )
    assert proxy._primary_model_is_text_only() is True
    assert proxy._fast_model_supports_vision() is True

    # Multimodal payload sent to use_fast=False strips raw image_url blocks for text-only Muse
    mm_payload = {
        "model": proxy.backend_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Build layout"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            }
        ],
    }
    prepped_primary = proxy._prepare_backend_payload(mm_payload, use_fast=False)
    assert isinstance(prepped_primary["messages"][0]["content"], str)
    assert "Build layout" in prepped_primary["messages"][0]["content"]

    # Multimodal payload sent via vision_backend_chat routes to fast vision lane (preserving image_url!)
    routed_flags = []

    async def fake_backend_chat(pl, *, use_fast=False):
        routed_flags.append(use_fast)
        prepped = proxy._prepare_backend_payload(pl, use_fast=use_fast)
        return {"prepped": prepped}

    proxy._backend_chat = fake_backend_chat  # type: ignore[method-assign]
    res = asyncio.run(proxy.vision_backend_chat(mm_payload))
    assert routed_flags == [True]
    assert isinstance(res["prepped"]["messages"][0]["content"], list)


def test_research_html_dossier_low_effort_and_truncation_guard(monkeypatch):
    async def fake_live_web(_queries, _on_prog):
        return "[Live Web Search Results]\n1. [News] RSA Test\n   URL: https://real.org/rsa", {"https://real.org/rsa"}

    monkeypatch.setattr(research_pipeline, "_live_web_search_grounding", fake_live_web)
    calls = []

    class TruncatingHtmlProxy:
        backend_model = "muse-spark-open-816b"
        is_hybrid = False

        async def _backend_chat(self, payload, *, use_fast=False):
            calls.append((payload, use_fast))
            sys_c = payload["messages"][0]["content"]
            if "principal research strategist" in sys_c:
                return {
                    "choices": [{"message": {"content": '{"sub_questions":["Q1","Q2"]}'}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 20, "total_tokens": 40},
                }
            if "senior research editor" in sys_c:
                return {
                    "choices": [{
                        "message": {
                            "content": "```html\n<!DOCTYPE html><html><body><h1>RSA-2048</h1><p>See https://real.org/rsa"
                        },
                        "finish_reason": "length",
                    }],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 500, "total_tokens": 700},
                }
            if "completing a truncated self-contained HTML5 research dossier" in sys_c:
                return {
                    "choices": [{
                        "message": {"content": "</p></body></html>"},
                        "finish_reason": "stop",
                    }],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
                }
            return {
                "choices": [{"message": {"content": "Analytical notes."}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 40, "total_tokens": 90},
            }

    async def on_prog(_m):
        pass

    messages = [{"role": "user", "content": "Investiga RSA-2048 y genera un informe HTML completo"}]
    cprof = routing.resolve_compute_profile({"model": "apex-swarm-max", "reasoning_effort": "high"})
    msg, finish, _usage = asyncio.run(
        research_pipeline.run_research_pipeline(
            TruncatingHtmlProxy(),
            {"model": "apex-swarm-max", "messages": messages},
            messages,
            messages[0]["content"],
            "",
            cprof,
            on_prog,
        )
    )
    assert finish == "stop"
    assert "</html>" in msg["content"].lower()
    assert "https://real.org/rsa" in msg["content"]
    synth_call = next(p for p, _ in calls if "senior research editor" in p["messages"][0]["content"])
    assert synth_call["reasoning_effort"] == "low"
    assert synth_call["max_tokens"] >= 24576

