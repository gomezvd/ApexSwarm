"""End-to-end tests for ApexSwarm Harness Integration (OpenCode 2, Pi, Oh My Pi / omp).

Verifies:
  1. Compute-optimal 3-tier turn router (`classify_turn`) across OpenCode/Pi/omp patterns
  2. Deterministic JSON Schema + Python AST tool_call validator (`validate_tool_calls`)
  3. Inkling-2-Mini `chat_template.jinja` round-trip with `tools` & canonicalized `tool_calls`
  4. Inkling `<|content_invoke_tool_json|>` parser
  5. IALocal metadata contract (`/v1/models` <-> `ialocal_client_metadata.metadata_from_row`)
  6. Live FastAPI HTTP + SSE streaming through `inkling_lab.apex_server` for Tier 0, Tier 1
     (rejecting malformed tool_calls & selecting valid consensus), and Tier 2 (streaming progress
     deltas in `reasoning_content` + final verified answer + `[DONE]`)!
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from aiohttp import web
import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from inkling_lab import apex_server
from inkling_lab.apex_server import (
    ApexSwarmProxy,
    MODEL_AUTO,
    MODEL_FAST,
    MODEL_MAX,
    classify_turn,
    create_app,
    looks_non_english,
    validate_tool_calls,
    validate_web_artifact,
)
from inkling_lab.server import _canonicalize_messages, _parse_inkling_tool_json
import ialocal_client_metadata


SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
]


class TestApexHarness(unittest.TestCase):
    def test_general_synthesis_reserves_output_and_preserves_finish_reason(self):
        prompt = (
            "For a local streaming test, write 80 short numbered statements about the water cycle. "
            "Give each statement its own line. Finish with a final line containing exactly APEX-QA-2876."
        )
        body = {
            "model": MODEL_AUTO,
            "reasoning_effort": "medium",
            "max_tokens": 8192,
            "stream": True,
            "messages": [{"role": "user", "content": prompt}],
        }
        route = classify_turn(body)
        self.assertEqual((route.tier, route.problem_kind), ("apex_deep", "general"))

        async def run(finish):
            proxy = ApexSwarmProxy(
                "http://backend.invalid", "inkling-test", backend_engine="hybrid",
                fast_backend_url="http://draft.invalid", fast_backend_model="clover-test",
            )
            synthesis = []

            async def backend(payload, **kwargs):
                if payload["messages"][0]["role"] == "system":
                    synthesis.append(payload)
                    text = "The final answer." if finish == "stop" else "The partial answer"
                    result = finish
                else:
                    text = (
                        "Water evaporates from lakes and oceans. Moist air rises and cools.\n\n"
                        "Water vapor condenses, forming cloud droplets that can fall as precipitation."
                    )
                    result = "stop"
                return {"choices": [{"message": {"content": text}, "finish_reason": result}]}

            try:
                transport = httpx.ASGITransport(app=create_app(proxy))
                with patch.object(proxy, "_backend_chat", backend):
                    async with httpx.AsyncClient(transport=transport, base_url="http://apex-test") as client:
                        response = await client.post("/v1/chat/completions", json=body)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(len(synthesis), 1)
                self.assertEqual(synthesis[0]["max_tokens"], 10240)
                self.assertEqual(synthesis[0]["thinking_token_budget"], 2048)
                self.assertEqual(synthesis[0]["reasoning_effort"], "minimal")
                events = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
                self.assertEqual(events[-1], "[DONE]")
                choices = [c for event in events[:-1] for c in json.loads(event).get("choices", [])]
                content = "".join((choice.get("delta") or {}).get("content", "") for choice in choices)
                self.assertEqual(content, "The final answer." if finish == "stop" else "The partial answer")
                self.assertEqual(choices[-1]["finish_reason"], finish)
            finally:
                await proxy.close()

        for finish in ("stop", "length"):
            with self.subTest(finish=finish):
                asyncio.run(run(finish))

    def test_deep_usage_counts_context_once_even_with_nested_plans(self):
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        apex_server._add_swarm_usage(usage, {"prompt_tokens": 40, "completion_tokens": 5, "swarm_total_tokens": 85})
        apex_server._add_swarm_usage(usage, {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50})
        self.assertEqual(
            usage,
            {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50, "swarm_total_tokens": 135},
        )

    def test_web_smoke_requires_os_isolation(self):
        script = "throw new TypeError('canvas initialization');"
        response = subprocess.CompletedProcess([], 1, "", "TypeError: canvas initialization\n")
        with (
            patch.object(apex_server, "_NODE_BIN", "node"),
            patch.object(apex_server.apex_sandbox, "supports_os_isolation", return_value=True) as isolation,
            patch.object(apex_server.apex_sandbox, "execute", return_value=response) as execute,
        ):
            self.assertEqual(apex_server._node_web_runtime_smoke(script), "TypeError: canvas initialization")
            self.assertIn(script, execute.call_args.args[0])
            self.assertTrue(execute.call_args.kwargs["require_isolation"])
            execute.reset_mock()
            isolation.return_value = False
            self.assertIsNone(apex_server._node_web_runtime_smoke(script))
            execute.assert_not_called()

    def test_router_tiers(self):
        # 1. Explicit fast model -> Tier 0
        d = classify_turn({"model": MODEL_FAST, "messages": [{"role": "user", "content": "Implement Tarjan SCC in Python"}]})
        self.assertEqual(d.tier, "fast")

        # 2. Title generation turn (OpenCode agents.title) -> Tier 0
        d = classify_turn(
            {
                "model": MODEL_AUTO,
                "messages": [{"role": "user", "content": "Generate a concise title (4 words or fewer) for this chat."}],
                "max_tokens": 64,
            }
        )
        self.assertEqual(d.tier, "fast")

        # 3. Routine read_file tool continuation (no error) -> Tier 0 fast!
        d = classify_turn(
            {
                "model": MODEL_AUTO,
                "tools": SAMPLE_TOOLS,
                "messages": [
                    {"role": "user", "content": "Inspect main.py and fix the bug"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"main.py"}'}}
                        ],
                    },
                    {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "def add(a, b):\n    return a - b\n"},
                ],
            }
        )
        self.assertEqual(d.tier, "fast")

        # 4. Tool error / traceback recovery -> Tier 1 Tool-Swarm!
        d = classify_turn(
            {
                "model": MODEL_AUTO,
                "tools": SAMPLE_TOOLS,
                "messages": [
                    {"role": "user", "content": "Run tests"},
                    {"role": "tool", "name": "bash", "content": "FAILED tests/test_x.py::test_edge - AssertionError: 3 != 4"},
                ],
            }
        )
        self.assertEqual(d.tier, "tool_swarm")

        # 5. Substantive user task with tools -> Tier 1 Tool-Swarm!
        d = classify_turn(
            {
                "model": MODEL_AUTO,
                "tools": SAMPLE_TOOLS,
                "messages": [
                    {
                        "role": "user",
                        "content": "Refactor the transaction manager to fix the MVCC phantom read race condition and add tests.",
                    }
                ],
            }
        )
        self.assertEqual(d.tier, "tool_swarm")

        # 6. Executable coding prompt without tools -> Tier 2 Apex-Deep!
        d = classify_turn(
            {
                "model": MODEL_AUTO,
                "messages": [
                    {"role": "system", "content": "Return only self-contained Python 3 code."},
                    {"role": "user", "content": "Implement a lazy segment tree supporting range add and first-index walk."},
                ],
            }
        )
        self.assertEqual(d.tier, "apex_deep")
        self.assertEqual(d.problem_kind, "python")

        # 7. Explicit /apex tag forces deep mode even on short prompt
        d = classify_turn({"model": MODEL_AUTO, "messages": [{"role": "user", "content": "/apex Count bracelets with 2,3,4"}]})
        self.assertEqual(d.tier, "apex_deep")

        # 8. Clean non-error bash continuation flies at Tier 0 fast; repeated read-only calls trigger anti-loop nudge
        from inkling_lab.apex_server import _maybe_inject_antiloop_nudge

        d_clean_bash = classify_turn(
            {
                "model": MODEL_AUTO,
                "tools": SAMPLE_TOOLS,
                "messages": [
                    {"role": "user", "content": "Inspect and polish pacman.html"},
                    {"role": "assistant", "content": None, "tool_calls": [{"id": "b1", "type": "function", "function": {"name": "bash", "arguments": '{"command":"grep -n \\"<script>\\" pacman.html"}'}}]},
                    {"role": "tool", "tool_call_id": "b1", "name": "bash", "content": "82:<script>"},
                ],
            }
        )
        self.assertEqual(d_clean_bash.tier, "fast")

        loop_msgs = [{"role": "user", "content": "Inspect pacman.html"}]
        for k in range(6):
            arg = '{"path":"pacman.html:1-50"}' if k % 2 == 0 else '{"path":"pacman.html:51-100"}'
            loop_msgs.append({"role": "assistant", "content": None, "tool_calls": [{"id": f"r{k}", "type": "function", "function": {"name": "read_file", "arguments": arg}}]})
            loop_msgs.append({"role": "tool", "tool_call_id": f"r{k}", "name": "read_file", "content": "line content"})
        nudged = _maybe_inject_antiloop_nudge({"tools": SAMPLE_TOOLS, "messages": loop_msgs})
        self.assertIn("[Efficiency note:", nudged["messages"][-1]["content"])

    def test_validate_tool_calls(self):
        # Valid write_file with valid Python syntax -> passes with syntax bonus!
        ok, errs, bonus = validate_tool_calls(
            [{"function": {"name": "write_file", "arguments": json.dumps({"path": "a.py", "content": "def f(x):\n    return x + 1\n"})}}],
            SAMPLE_TOOLS,
        )
        self.assertTrue(ok, errs)
        self.assertGreater(bonus, 0.0)

        # Invalid Python syntax in .py write_file -> rejected!
        ok, errs, _ = validate_tool_calls(
            [{"function": {"name": "write_file", "arguments": json.dumps({"path": "a.py", "content": "def f(:\n pass"})}}],
            SAMPLE_TOOLS,
        )
        self.assertFalse(ok)
        self.assertTrue(any("syntax error" in e.lower() for e in errs))

        # Unknown tool name -> rejected!
        ok, errs, _ = validate_tool_calls(
            [{"function": {"name": "rm_rf", "arguments": "{}"}}],
            SAMPLE_TOOLS,
        )
        self.assertFalse(ok)

        # Missing required parameter -> rejected!
        ok, errs, _ = validate_tool_calls(
            [{"function": {"name": "read_file", "arguments": "{}"}}],
            SAMPLE_TOOLS,
        )
        self.assertFalse(ok)

        # Valid HTML with valid JS in write_file -> passes with web bonus!
        good_html = "<!doctype html><html><head><style>body{margin:0}</style></head><body><canvas id='c'></canvas><script>const x = 1 + 2; console.log(x);</script></body></html>"
        ok, errs, bonus = validate_tool_calls(
            [{"function": {"name": "write_file", "arguments": json.dumps({"path": "app.html", "content": good_html})}}],
            SAMPLE_TOOLS,
        )
        self.assertTrue(ok, errs)
        self.assertGreater(bonus, 0.0)

        # Broken inline JS syntax inside HTML write_file -> rejected!
        bad_html = "<!doctype html><html><body><script>function broken( { return 1; }</script></body></html>"
        ok, errs, _ = validate_tool_calls(
            [{"function": {"name": "write_file", "arguments": json.dumps({"path": "app.html", "content": bad_html})}}],
            SAMPLE_TOOLS,
        )
        self.assertFalse(ok)
        self.assertTrue(any("syntax" in e.lower() for e in errs))

        # Truncated HTML missing </html> -> rejected!
        trunc_html = "<!doctype html><html><body><script>const a = 1;</script>"
        ok, errs, _ = validate_web_artifact(trunc_html, "index.html")
        self.assertFalse(ok)
        self.assertTrue(any("truncated" in e.lower() for e in errs))

        # Runtime TypeError (const reassignment inside rAF loop — passes syntax check but crashes live!) -> rejected!
        const_bug_html = "<!doctype html><html><body><canvas id='c'></canvas><script>function loop(){ const x = 1; x += 2; requestAnimationFrame(loop); } requestAnimationFrame(loop);</script></body></html>"
        ok, errs, _ = validate_web_artifact(const_bug_html, "hex.html")
        self.assertFalse(ok)
        self.assertTrue(any("runtime" in e.lower() or "constant" in e.lower() for e in errs))

        # Non-English hint + generic English web_app routing
        self.assertTrue(looks_non_english("Crea un juego de Tetris espacial con planetas orbitando"))
        self.assertFalse(looks_non_english("Create an interactive budget dashboard in HTML"))
        d_web = classify_turn(
            {"model": MODEL_AUTO, "messages": [{"role": "user", "content": "Create an interactive budget dashboard web app in HTML"}]}
        )
        self.assertEqual(d_web.tier, "apex_deep")
        self.assertEqual(d_web.problem_kind, "web_app")

        d_svg = classify_turn(
            {"model": MODEL_AUTO, "messages": [{"role": "user", "content": "Generate a standalone SVG illustration of a lighthouse"}]}
        )
        self.assertEqual(d_svg.tier, "apex_deep")
        self.assertEqual(d_svg.problem_kind, "svg")

        # Verify universal compute-depth parameterization (balanced / deep / ultra)
        from inkling_lab.apex_server import resolve_compute_profile
        self.assertEqual(resolve_compute_profile({"model": MODEL_AUTO})["level"], "balanced")
        self.assertEqual(resolve_compute_profile({"model": MODEL_MAX})["level"], "deep")
        self.assertTrue(resolve_compute_profile({"model": MODEL_MAX})["plan_web_app"])
        self.assertEqual(resolve_compute_profile({"model": MODEL_AUTO, "reasoning_effort": "xhigh"})["level"], "ultra")

    def test_inkling_tool_canonicalization_and_parsing(self):
        msgs = _canonicalize_messages(
            [
                {"role": "developer", "content": "System rules"},
                {"role": "user", "content": "Read foo.py"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"foo.py"}'}}
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"},
            ]
        )
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIsInstance(msgs[2]["tool_calls"][0]["function"]["arguments"], dict)
        self.assertEqual(msgs[2]["tool_calls"][0]["function"]["arguments"]["path"], "foo.py")

        parsed = _parse_inkling_tool_json('{"name":"read_file","args":{"path":"foo.py"}}')
        self.assertEqual(parsed, ("read_file", {"path": "foo.py"}))

    def test_live_proxy_models_metadata_and_tool_swarm_sse(self):
        # Spin up a tiny in-process mock backend that simulates:
        # - 1 lane returning invalid Python syntax in write_file
        # - 3 lanes returning valid Python syntax in write_file
        call_counter = {"n": 0}

        async def _mock_health(_req):
            return web.json_response({"status": "ok", "active_lanes": 0})

        async def _mock_chat(req):
            body = await req.json()
            idx = call_counter["n"]
            call_counter["n"] += 1
            if body.get("stream"):
                resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
                await resp.prepare(req)
                ev = {
                    "id": "mock-fast",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "mock",
                    "choices": [{"index": 0, "delta": {"content": "fast-ok"}, "finish_reason": None}],
                }
                end = {
                    "id": "mock-fast",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "mock",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                await resp.write(f"data: {json.dumps(ev)}\n\ndata: {json.dumps(end)}\n\ndata: [DONE]\n\n".encode())
                return resp

            # For Tool-Swarm lanes: lane 0 outputs broken Python syntax; lanes 1..3 output clean Python!
            if idx == 0:
                tc_args = json.dumps({"path": "fix.py", "content": "def broken(:\n  pass"})
            else:
                tc_args = json.dumps({"path": "fix.py", "content": "def fixed(x):\n    return x * 2\n"})
            return web.json_response(
                {
                    "id": f"mock-{idx}",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "mock",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {"id": f"call_{idx}", "type": "function", "function": {"name": "write_file", "arguments": tc_args}}
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
                }
            )

        async def _run_integration():
            app_mock = web.Application()
            app_mock.router.add_get("/health", _mock_health)
            app_mock.router.add_post("/v1/chat/completions", _mock_chat)
            runner = web.AppRunner(app_mock)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]

            proxy = ApexSwarmProxy(f"http://127.0.0.1:{port}", "mock", default_deep_lanes=4, default_tool_lanes=4)
            fapp = create_app(proxy)
            transport = httpx.ASGITransport(app=fapp)
            async with httpx.AsyncClient(transport=transport, base_url="http://apex.local") as client:
                # 1. Verify /v1/models matches ialocal_client_metadata contract for all 3 models!
                r_models = await client.get("/v1/models")
                self.assertEqual(r_models.status_code, 200)
                rows = r_models.json()["data"]
                self.assertEqual([r["id"] for r in rows], [MODEL_AUTO, MODEL_MAX, MODEL_FAST])
                for row in rows:
                    meta = ialocal_client_metadata.metadata_from_row(row)
                    self.assertGreaterEqual(meta["context"], 131072)
                    self.assertIn("high", meta["efforts"])

                # 2. Verify Tier 1 Tool-Swarm SSE: rejects lane 0 syntax error, streams reasoning progress + valid tool_call!
                resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": MODEL_AUTO,
                        "stream": True,
                        "tools": SAMPLE_TOOLS,
                        "messages": [
                            {"role": "user", "content": "Fix the bug in fix.py and write the clean implementation now."}
                        ],
                    },
                )
                self.assertEqual(resp.status_code, 200)
                reasoning_chunks = []
                tool_calls_seen = []
                saw_done = False
                finish_reason = None
                for line in resp.text.splitlines():
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:].strip()
                    if payload == "[DONE]":
                        saw_done = True
                        break
                    ev = json.loads(payload)
                    ch = ev["choices"][0]
                    d0 = ch.get("delta") or {}
                    if d0.get("reasoning_content"):
                        reasoning_chunks.append(d0["reasoning_content"])
                    if d0.get("tool_calls"):
                        tool_calls_seen.extend(d0["tool_calls"])
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]

                self.assertTrue(saw_done)
                self.assertEqual(finish_reason, "tool_calls")
                self.assertTrue(any("Tool-Swarm" in r for r in reasoning_chunks))
                self.assertEqual(len(tool_calls_seen), 1)
                win_args = json.loads(tool_calls_seen[0]["function"]["arguments"])
                self.assertIn("def fixed(x):", win_args["content"])
                self.assertEqual(proxy.stats.invalid_tool_calls_rejected, 1)
                # Ensure OpenAI `usage.prompt_tokens` reports single-lane context size (50), NEVER N× summed!
                usage_ev = [
                    json.loads(ln[6:])["usage"]
                    for ln in resp.text.splitlines()
                    if ln.startswith("data: ") and ln[6:].strip().startswith("{") and "usage" in json.loads(ln[6:])
                ]
                self.assertTrue(usage_ev)
                self.assertEqual(usage_ev[-1]["prompt_tokens"], 50)
                self.assertEqual(usage_ev[-1]["total_tokens"], 70)
                self.assertGreaterEqual(usage_ev[-1].get("swarm_total_tokens", 0), 210)

                # 3. Verify Tier 0 Fast SSE passthrough!
                resp_fast = await client.post(
                    "/v1/chat/completions",
                    json={"model": MODEL_FAST, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(resp_fast.status_code, 200)
                self.assertIn("fast-ok", resp_fast.text)
                self.assertIn("[DONE]", resp_fast.text)

                # 4. Verify Unified + Detailed Telemetry endpoint & Offline Sandbox Runner!
                r_tel = await client.get("/v1/apex/telemetry")
                self.assertEqual(r_tel.status_code, 200)
                tel = r_tel.json()
                self.assertIn("unified", tel)
                self.assertIn("detail", tel)
                if sys.platform == "darwin":
                    actual_gib = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / (1024 ** 3)
                    self.assertEqual(tel["unified"]["total_memory_gb"], actual_gib)

                r_sb = await client.post(
                    "/v1/apex/sandbox/run",
                    json={"language": "python", "code": "print(6 * 7)"},
                )
                self.assertEqual(r_sb.status_code, 200)
                sb = r_sb.json()
                self.assertTrue(sb["ok"], sb)
                self.assertEqual(sb["stdout"].strip(), "42")

                # 5. Verify /v1/apex/visual_audit endpoint (forces ok=False whenever console_errors exist!)
                r_va = await client.post(
                    "/v1/apex/visual_audit",
                    json={
                        "image_data_url": "data:image/jpeg;base64,/9j/4AAQ",
                        "prompt": "Crea un Pac-Man",
                        "console_errors": ["TypeError: cannot read property 'x' of undefined"],
                    },
                )
                self.assertEqual(r_va.status_code, 200)
                va = r_va.json()
                self.assertFalse(va["ok"], va)
                self.assertLessEqual(va["score"], 5)
                self.assertTrue(any("TypeError" in x for x in va["issues"]))
                r_va = await client.post("/v1/apex/visual_audit", json={})
                self.assertEqual(r_va.json()["status"], "unavailable")
                self.assertIsNone(r_va.json()["ok"])

            await proxy.close()
            await runner.cleanup()

        asyncio.run(_run_integration())

    def test_splash_native_telemetry_no_metrics_poll(self):
        """Splash 1.7.2 mode must never poll /v1/metrics and must read timings + /v1/models cleanly."""
        metrics_hits = {"n": 0}

        async def _mock_metrics(_req):
            metrics_hits["n"] += 1
            return web.Response(status=404, text="Not Found")

        async def _mock_models(_req):
            return web.json_response(
                {"object": "list", "data": [{"id": "thinkingmachines/Inkling-2-Mini", "owned_by": "splash"}]}
            )

        async def _mock_chat(_req):
            return web.json_response(
                {
                    "id": "sp-1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "thinkingmachines/Inkling-2-Mini",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 120, "total_tokens": 150},
                    "timings": {
                        "predicted_n": 120,
                        "predicted_ms": 600.0,
                        "predicted_per_second": 200.0,
                        "draft_n": 100,
                        "draft_n_accepted": 80,
                    },
                }
            )

        async def _run():
            app_mock = web.Application()
            app_mock.router.add_get("/v1/metrics", _mock_metrics)
            app_mock.router.add_get("/v1/models", _mock_models)
            app_mock.router.add_post("/v1/chat/completions", _mock_chat)
            runner = web.AppRunner(app_mock)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]

            proxy = ApexSwarmProxy(
                f"http://127.0.0.1:{port}",
                "thinkingmachines/Inkling-2-Mini",
                backend_engine="splash",
            )
            fapp = create_app(proxy)
            transport = httpx.ASGITransport(app=fapp)
            async with httpx.AsyncClient(transport=transport, base_url="http://apex.local") as client:
                r1 = await client.post(
                    "/v1/chat/completions",
                    json={"model": MODEL_FAST, "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(r1.status_code, 200)
                rt = await client.get("/v1/apex/telemetry")
                self.assertEqual(rt.status_code, 200)
                tel = rt.json()
                self.assertTrue(tel["backend_ok"])
                self.assertEqual(tel["backend_engine"], "splash")
                self.assertEqual(tel["unified"]["max_lanes"], 8)
                self.assertAlmostEqual(tel["unified"]["last_aggregate_tps"], 200.0, places=1)
                self.assertAlmostEqual(tel["unified"]["dflash2_speedup_x"], 3.0, places=2)
                self.assertEqual(metrics_hits["n"], 0)
            await proxy.close()
            await runner.cleanup()

        asyncio.run(_run())

    def test_multimodal_vision_routing_and_image_preservation(self):
        """Image-only Q&A routes to fast 1L vision; image + Active HTML Studio Artifact routes to web_app preserving image_url."""
        img_part = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ"}}
        d_qa = classify_turn(
            {
                "model": MODEL_AUTO,
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "What color is the button?"}, img_part]}
                ],
            }
        )
        self.assertEqual(d_qa.tier, "fast")
        self.assertEqual(d_qa.reason, "multimodal_vision_turn")

        d_vis_fix = classify_turn(
            {
                "model": MODEL_AUTO,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Fix visual overlap\n\n[Active Studio Artifact v1 (HTML5 / App)]:\n```html\n<html></html>\n```",
                            },
                            img_part,
                        ],
                    }
                ],
            }
        )
        self.assertEqual(d_vis_fix.tier, "apex_deep")
        self.assertEqual(d_vis_fix.problem_kind, "web_app")

    def test_hybrid_dual_brain_routing(self):
        """Hybrid mode routes plain Tier 0 to fast Clover, vision to Splash, and Stage A across BOTH brains."""
        hits = {"primary": 0, "fast": 0}

        async def _primary_models(_req):
            return web.json_response({"data": [{"id": "thinkingmachines/Inkling-2-Mini", "owned_by": "splash"}]})

        async def _fast_models(_req):
            return web.json_response({"data": [{"id": "clover-35b-a3b", "owned_by": "kapitsa"}]})

        async def _primary_chat(req):
            hits["primary"] += 1
            return web.json_response(
                {
                    "id": "p1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "thinkingmachines/Inkling-2-Mini",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": r"\boxed{42}"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                }
            )

        async def _fast_chat(req):
            hits["fast"] += 1
            body = await req.json()
            assert body.get("reasoning_effort") == "none"
            return web.json_response(
                {
                    "id": "f1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "clover-35b-a3b",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": r"\boxed{42}"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
                }
            )

        async def _run():
            app_p = web.Application()
            app_p.router.add_get("/v1/models", _primary_models)
            app_p.router.add_post("/v1/chat/completions", _primary_chat)
            app_f = web.Application()
            app_f.router.add_get("/v1/models", _fast_models)
            app_f.router.add_post("/v1/chat/completions", _fast_chat)
            rp, rf = web.AppRunner(app_p), web.AppRunner(app_f)
            await rp.setup()
            await rf.setup()
            sp_site, sf_site = web.TCPSite(rp, "127.0.0.1", 0), web.TCPSite(rf, "127.0.0.1", 0)
            await sp_site.start()
            await sf_site.start()
            p_port = sp_site._server.sockets[0].getsockname()[1]
            f_port = sf_site._server.sockets[0].getsockname()[1]

            proxy = ApexSwarmProxy(
                f"http://127.0.0.1:{p_port}",
                "thinkingmachines/Inkling-2-Mini",
                backend_engine="hybrid",
                fast_backend_url=f"http://127.0.0.1:{f_port}",
                fast_backend_model="clover-35b-a3b",
            )
            fapp = create_app(proxy)
            transport = httpx.ASGITransport(app=fapp)
            async with httpx.AsyncClient(transport=transport, base_url="http://apex.local") as client:
                # 1. Plain Tier 0 fast -> Clover
                r1 = await client.post("/v1/chat/completions", json={"model": MODEL_FAST, "stream": False, "messages": [{"role": "user", "content": "hi"}]})
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(hits["fast"], 1)
                self.assertEqual(hits["primary"], 0)

                # 2. Vision Tier 0 -> Primary Splash
                r2 = await client.post(
                    "/v1/chat/completions",
                    json={"model": MODEL_AUTO, "stream": False, "messages": [{"role": "user", "content": [{"type": "text", "text": "describe"}, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ"}}]}]},
                )
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(hits["primary"], 1)

                # 3. General Stage A -> Zero-contention sequential Dual-Brain (2 Clover -> 1 Inkling verify -> Fast-Hit!)
                r3 = await client.post(
                    "/v1/chat/completions",
                    json={"model": MODEL_AUTO, "stream": False, "messages": [{"role": "user", "content": "Compute the exact value of 6 * 7 and put your final answer inside \\boxed{}."}]},
                )
                self.assertEqual(r3.status_code, 200)
                self.assertIn("42", r3.json()["choices"][0]["message"]["content"])
                self.assertEqual(hits["fast"], 3)
                self.assertEqual(hits["primary"], 2)

            await proxy.close()
            await rp.cleanup()
            await rf.cleanup()

        asyncio.run(_run())



    def test_death_spiral_detection_and_rescue_routing(self):
        from inkling_lab.apex_server import (
            ApexSwarmProxy,
            MODEL_AUTO,
            classify_turn,
            detect_death_spiral,
        )

        tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}}]
        msgs_spiral = [
            {"role": "user", "content": "Fix failing tests"},
            {"role": "assistant", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "bash", "arguments": '{"cmd":"pytest"}'}}]},
            {"role": "tool", "tool_call_id": "1", "content": "FAILED tests/test_a.py - AssertionError: 1 != 2"},
            {"role": "assistant", "tool_calls": [{"id": "2", "type": "function", "function": {"name": "bash", "arguments": '{"cmd":"pytest"}'}}]},
            {"role": "tool", "tool_call_id": "2", "content": "Traceback (most recent call last):\nValueError: bad state"},
        ]
        is_sp, streak, excerpt = detect_death_spiral(msgs_spiral)
        self.assertTrue(is_sp)
        self.assertEqual(streak, 2)
        self.assertIn("ValueError", excerpt)

        dec = classify_turn({"model": MODEL_AUTO, "tools": tools, "messages": msgs_spiral}, default_tool_lanes=6)
        self.assertEqual(dec.tier, "tool_swarm")
        self.assertTrue(dec.reason.startswith("death_spiral_rescue:"))
        self.assertGreaterEqual(dec.lanes, 3)

        # Verify run_tool_swarm injects backtracking directive on majority lanes and keeps clean-room lanes
        seen_bodies = []

        async def _run():
            proxy = ApexSwarmProxy("http://127.0.0.1:18888", "thinkingmachines/Inkling-2-Mini")

            async def fake_chat(sub, use_fast=False):
                seen_bodies.append(sub)
                return {
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Let us inspect root cause."}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
                }

            proxy._backend_chat = fake_chat
            prog = []

            async def on_prog(s):
                prog.append(s)

            await proxy.run_tool_swarm({"model": MODEL_AUTO, "tools": tools, "messages": msgs_spiral}, 3, on_prog)
            self.assertEqual(proxy.stats.death_spiral_rescues, 1)
            self.assertTrue(any("Death-Spiral Rescue" in p for p in prog))
            await proxy.close()

        asyncio.run(_run())
        rescued = [b for b in seen_bodies if any("Death-Spiral Rescue" in str(m.get("content", "")) for m in b["messages"])]
        clean = [b for b in seen_bodies if not any("Death-Spiral Rescue" in str(m.get("content", "")) for m in b["messages"])]
        self.assertEqual(len(rescued), 2)
        self.assertEqual(len(clean), 1)

if __name__ == "__main__":
    unittest.main()
