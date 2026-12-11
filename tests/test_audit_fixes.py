"""Focused regression tests for all ApexSwarm audit fixes."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import threading
import typing
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import apex_swarm  # noqa: E402
from inkling_lab import (  # noqa: E402
    __version__ as apex_version,
    apex_server,
    design_craft,
    mcp_server,
    studio_browser_lab,
    swarm_board,
    tool_swarm,
    web_fast_race,
    web_playtester,
    web_slot_swarm,
)


def test_mcp_resolve_safe_path_rejects_traversal_and_absolute_escape(monkeypatch: pytest.MonkeyPatch) -> None:
    ws = REPO_ROOT / ".tmp" / "pytest_audit_mcp_ws"
    shutil.rmtree(ws, ignore_errors=True)
    ws.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("APEX_WORKSPACE_DIR", str(ws))
    try:
        inside = mcp_server._resolve_safe_path("sub/index.html")
        assert inside.is_relative_to(ws.resolve())

        for bad in ("/etc/passwd", "~/.zshrc", "../../outside_escape.txt", str(REPO_ROOT / "pyproject.toml")):
            with pytest.raises(ValueError, match="workspace"):
                mcp_server._resolve_safe_path(bad)

        with pytest.raises(ValueError, match="transient"):
            mcp_server._resolve_safe_path("/tmp/not_allowed.html")
    finally:
        shutil.rmtree(ws, ignore_errors=True)


def test_mcp_tools_spec_and_version_032() -> None:
    assert apex_version == "0.6.0"
    assert mcp_server.SERVER_VERSION == "0.6.0"
    synth = next(t for t in mcp_server.TOOLS_SPEC if t["name"] == "apex_synthesize_artifact")
    props = synth["inputSchema"]["properties"]
    assert "research" in props["kind"]["enum"]
    assert props["research"]["type"] == "boolean"
    assert props["eco"]["type"] == "boolean"
    assert props["max_tokens"]["type"] == "integer"


def test_apex_swarm_specialist_runtime_error_fallback_no_nameerror() -> None:
    calls: list[dict[str, Any]] = []

    class FakeResp:
        def __init__(self, status: int, body: Any) -> None:
            self.status = status
            self._body = body
            self.headers = {"Content-Type": "application/json"}

        async def __aenter__(self) -> "FakeResp":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def text(self) -> str:
            return str(self._body)

        async def json(self) -> Any:
            return self._body

    class FakeSession:
        def post(self, url: str, json: dict[str, Any]) -> FakeResp:  # noqa: A002
            calls.append({"url": url, "json": dict(json)})
            if "18962" in url:
                return FakeResp(400, "prompt exceeds specialist 16K context")
            return FakeResp(
                200,
                {
                    "choices": [{"message": {"content": "FALLBACK_OK"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
                },
            )

    prob = apex_swarm.Problem(kind_override="python", prompt="Solve x+1", contract="Python 3")
    sw = apex_swarm.Swarm(
        session=FakeSession(),
        endpoint="http://127.0.0.1:18888",
        model="thinkingmachines/Inkling-2-Mini",
        problem=prob,
        lanes=2,
        specialist_endpoint="http://127.0.0.1:18962",
        specialist_model="qwen38-27b-q4g64-dflash2",
        max_tokens_cap=4096,
    )
    sw.v4_enabled = True
    sw.arbiter_model = "qwen38-27b-q4g64-dflash2"
    sw._probe_server_caps = lambda *_a, **_kw: asyncio.sleep(0, result={})  # type: ignore[method-assign]

    out = asyncio.run(sw.ask("judge", "Pick best candidate", 8192, budget=128))
    assert out == "FALLBACK_OK"
    assert len(calls) == 2
    assert "18962" in calls[0]["url"]
    assert "18888" in calls[1]["url"]
    assert calls[1]["json"]["model"] == "thinkingmachines/Inkling-2-Mini"
    assert calls[1]["json"]["max_tokens"] <= 4096


def test_web_slot_swarm_path4_art_direction_passes_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    async def spy_choose_art_direction(prompt: str, proxy_obj: Any, *, domain: str = "interactive_app") -> dict[str, Any]:
        captured["prompt"] = prompt
        captured["domain"] = domain
        captured["has_backend_chat"] = hasattr(proxy_obj, "_backend_chat")
        captured["backend_model"] = getattr(proxy_obj, "backend_model", None)
        res = await proxy_obj._backend_chat({"messages": [{"role": "user", "content": "art"}]}, use_fast=True)
        captured["chat_res"] = res
        return {"direction_key": "swiss_data", "font_pairing": "swiss_grotesk"}

    monkeypatch.setattr(design_craft, "choose_art_direction", spy_choose_art_direction)

    async def fake_backend_chat(payload: dict[str, Any]) -> dict[str, Any]:
        sys_txt = str((payload.get("messages") or [{}])[0].get("content") or "")
        if "Output ONLY a compact valid JSON object" in sys_txt:
            return {"choices": [{"message": {"content": '{"title": "Metric Studio"}'}}], "usage": {}}
        return {"choices": [{"message": {"content": "```javascript\nfunction slotWorld(){}\n```"}}], "usage": {}}

    async def fake_fast_chat(payload: dict[str, Any]) -> dict[str, Any]:
        return {"choices": [{"message": {"content": '{"direction_key":"swiss_data"}'}}], "usage": {}}

    res = asyncio.run(
        web_slot_swarm.run_path4_slot_tournament(
            fake_backend_chat,
            "inkling-test-model",
            "Build an editorial metrics explorer dashboard",
            fast_backend_chat=fake_fast_chat,
            domain_override="interactive_app",
            run_playtest_guard=False,
        )
    )
    assert res["domain"] == "interactive_app"
    assert captured["has_backend_chat"] is True
    assert captured["backend_model"] == "inkling-test-model"
    assert captured["domain"] == "interactive_app"
    assert "choices" in captured["chat_res"]


def test_web_svg_pipeline_accepts_both_fast_cloud_race_names() -> None:
    src = (REPO_ROOT / "inkling_lab" / "web_svg_pipeline.py").read_text(encoding="utf-8")
    assert '"fast_cloud_race"' in src
    assert '"fast_cloud_web_race"' in src


def test_web_fast_race_html_closed_allows_script_string_literal() -> None:
    valid_with_js_str = (
        '<!DOCTYPE html><html><head><style>body{color:#fff}</style></head>'
        '<body><script>const tpl = "<script>console.log(1)"; const css = "<style>";</script></body></html>'
    )
    assert web_fast_race._is_html_structurally_closed(valid_with_js_str) is True

    unclosed_script = "<!DOCTYPE html><html><body><script>const x = 1;</body></html>"
    assert web_fast_race._is_html_structurally_closed(unclosed_script) is False

    stray_close = "<!DOCTYPE html><html><body></script></body></html>"
    assert web_fast_race._is_html_structurally_closed(stray_close) is False

    truncated_html = "<!DOCTYPE html><html><body><script>1</script></body>"
    assert web_fast_race._is_html_structurally_closed(truncated_html) is False


def test_sse_x_apex_includes_playtest_verified_problem_kind_route_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    proxy = apex_server.ApexSwarmProxy(
        "http://127.0.0.1:18888",
        "thinkingmachines/Inkling-2-Mini",
        backend_engine="splash",
    )

    def fake_classify_turn(*_a: Any, **_kw: Any) -> apex_server.RouteDecision:
        return apex_server.RouteDecision("apex_deep", 8, "test-web", "web_app", "strong_direct")

    async def fake_run_deep(_body: dict[str, Any], _dec: Any, _on_prog: Any) -> tuple[dict[str, Any], str, dict[str, int]]:
        return (
            {"role": "assistant", "content": "```html\n<html></html>\n```", "x_playtest_verified": True},
            "stop",
            {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        )

    monkeypatch.setattr(apex_server, "classify_turn", fake_classify_turn)
    monkeypatch.setattr(proxy, "run_apex_deep", fake_run_deep)

    client = TestClient(apex_server.create_app(proxy))
    resp = client.post(
        "/v1/chat/completions",
        json={"model": "apex-swarm-auto", "stream": True, "messages": [{"role": "user", "content": "Build an HTML app"}]},
    )
    assert resp.status_code == 200
    x_apex_chunks: list[dict[str, Any]] = []
    for line in resp.text.splitlines():
        if line.startswith("data: ") and line[6:].strip() != "[DONE]":
            obj = json.loads(line[6:])
            if "x_apex" in obj:
                x_apex_chunks.append(obj["x_apex"])
    assert len(x_apex_chunks) == 1
    xa = x_apex_chunks[0]
    assert xa["playtest_verified"] is True
    assert xa["problem_kind"] == "web_app"
    assert xa["route_mode"] == "strong_direct"


def test_apex_logs_config_and_stack_action_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_file = tmp_path / "config.json"
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    (log_dir / "apex-proxy.log").write_text("line1\nline2\nline3\n", encoding="utf-8")
    monkeypatch.setenv("APEX_CONFIG_PATH", str(cfg_file))
    monkeypatch.setenv("APEX_LOG_DIR", str(log_dir))

    proxy = apex_server.ApexSwarmProxy(
        "http://127.0.0.1:18888",
        "thinkingmachines/Inkling-2-Mini",
        default_deep_lanes=12,
        default_tool_lanes=6,
        backend_engine="splash",
    )
    client = TestClient(apex_server.create_app(proxy))

    r_logs = client.get("/v1/apex/logs?lines=2")
    assert r_logs.status_code == 200
    d_logs = r_logs.json()
    assert d_logs["ok"] is True
    assert d_logs["lines"] == ["line2", "line3"]

    r_get = client.get("/v1/apex/config")
    assert r_get.status_code == 200
    assert r_get.json()["config"]["deep_lanes"] == 12

    r_post = client.post(
        "/v1/apex/config",
        json={"eco_mode": True, "auto_visual_qa": False, "deep_lanes": 8, "tool_lanes": 4, "engine": "tensorfold"},
    )
    assert r_post.status_code == 200
    d_post = r_post.json()
    assert d_post["ok"] is True
    assert d_post["restart_required"] is True
    assert proxy.eco_mode is True
    assert proxy.auto_visual_qa is False
    assert proxy.default_deep_lanes == 8
    assert proxy.default_tool_lanes == 4
    persisted = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert persisted["engine"] == "tensorfold"
    assert persisted["eco_mode"] is True

    r_act = client.post("/v1/apex/stack/action", json={"action": "restart"})
    assert r_act.status_code == 200
    assert r_act.json()["ok"] is True
    assert r_act.json()["dry_run"] is True

    r_bad = client.post("/v1/apex/stack/action", json={"action": "explode"})
    assert r_bad.status_code == 400


def test_enable_thinking_false_enforced_on_qwen_tool_calls() -> None:
    tools = [{"type": "function", "function": {"name": "write_file", "parameters": {"type": "object", "properties": {}}}}]
    base_payload = {
        "messages": [{"role": "user", "content": "Write a file"}],
        "tools": tools,
        "reasoning_effort": "medium",
        "thinking_token_budget": 512,
    }

    p_qwen = apex_server.ApexSwarmProxy(
        "http://127.0.0.1:18888",
        "mlx-community/Qwen3.8-27B-4bit",
        backend_engine="splash",
    )
    prep_primary = p_qwen._prepare_backend_payload(base_payload, use_fast=False)
    assert prep_primary["chat_template_kwargs"]["enable_thinking"] is False
    assert "reasoning_effort" not in prep_primary
    assert "thinking_token_budget" not in prep_primary
    assert "thinking_budget" not in prep_primary

    p_hyb = apex_server.ApexSwarmProxy(
        "http://127.0.0.1:18888",
        "thinkingmachines/Inkling-2-Mini",
        backend_engine="hybrid",
        fast_backend_url="http://127.0.0.1:18970",
        fast_backend_model="unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL",
    )
    prep_fast = p_hyb._prepare_backend_payload(base_payload, use_fast=True)
    assert prep_fast["chat_template_kwargs"]["enable_thinking"] is False
    assert "reasoning_effort" not in prep_fast
    assert "thinking_token_budget" not in prep_fast

    seen_tool_payloads: list[dict[str, Any]] = []

    async def fake_backend_chat(sub: dict[str, Any]) -> dict[str, Any]:
        seen_tool_payloads.append(dict(sub))
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": "{}"}}
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

    p_qwen._backend_chat = fake_backend_chat  # type: ignore[method-assign]
    async def noop_prog(_s: str) -> None:
        return None

    asyncio.run(tool_swarm.run_tool_swarm(p_qwen, base_payload, 2, noop_prog))
    assert len(seen_tool_payloads) >= 1
    for sub in seen_tool_payloads:
        assert sub.get("chat_template_kwargs", {}).get("enable_thinking") is False
        assert "reasoning_effort" not in sub
        assert "thinking_token_budget" not in sub


def test_swarm_board_windows_path_and_git_bin(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "git" in Path(swarm_board._git_bin()).name.lower()
    monkeypatch.delenv("APEX_SWARM_STORE_DIR", raising=False)
    monkeypatch.delenv("APEX_ACC_APP_SUPPORT_OVERRIDE", raising=False)
    monkeypatch.setattr(swarm_board.sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", r"C:\Users\tester\AppData\Local")
    d = swarm_board._default_store_dir()
    assert d.as_posix().endswith("ApexSwarm/swarms")


def test_swarm_board_thread_safety_and_cross_thread_emit(tmp_path: Path) -> None:
    mgr = swarm_board.SwarmManager(store_dir=tmp_path / "store")
    ws = tmp_path / "ws"
    sw = mgr.create_swarm(goal="Test concurrency", workspace_path=str(ws))
    sid = sw["id"]

    async def _run() -> list[dict[str, Any]]:
        q = mgr.subscribe(sid)
        errors: list[Exception] = []

        def _worker(idx: int) -> None:
            try:
                for j in range(5):
                    mgr.add_post(sid, author="coordinator", content=f"msg-{idx}-{j}")
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        await asyncio.sleep(0.05)
        events: list[dict[str, Any]] = []
        while not q.empty():
            events.append(q.get_nowait())
        mgr.unsubscribe(sid, q)
        return events

    events = asyncio.run(_run())
    assert len(events) == 20
    assert len(mgr.get_swarm(sid)["posts"]) == 21


def test_swarm_board_preserves_git_identity_and_non_destructive_merge(tmp_path: Path) -> None:
    ws = tmp_path / "existing_repo"
    ws.mkdir()
    git = swarm_board._git_bin()
    subprocess.run([git, "init", "-q", "-b", "main"], cwd=str(ws), check=True)
    subprocess.run([git, "config", "user.name", "Alice Real"], cwd=str(ws), check=True)
    subprocess.run([git, "config", "user.email", "alice@example.org"], cwd=str(ws), check=True)
    (ws / "app.txt").write_text("base\n", encoding="utf-8")
    subprocess.run([git, "add", "app.txt"], cwd=str(ws), check=True)
    subprocess.run([git, "commit", "-q", "-m", "init"], cwd=str(ws), check=True)

    mgr = swarm_board.SwarmManager(store_dir=tmp_path / "store")
    sw = mgr.create_swarm(goal="Check non-destructive merge", workspace_path=str(ws))
    sid = sw["id"]

    _, uname, _ = swarm_board._run_git(ws, ["config", "--get", "user.name"])
    _, uemail, _ = swarm_board._run_git(ws, ["config", "--get", "user.email"])
    assert uname == "Alice Real"
    assert uemail == "alice@example.org"

    members = mgr.add_workers(sid, name="builder", role="Dev", brief="edit app.txt", workspace_mode="share")
    wt = Path(members[0]["workspace_path"])
    assert members[0]["workspace_mode"] == "share"

    (ws / ".env.secret").write_text("SECRET_KEY=do_not_commit\n", encoding="utf-8")

    (ws / "app.txt").write_text("main version\n", encoding="utf-8")
    subprocess.run([git, "add", "app.txt"], cwd=str(ws), check=True)
    subprocess.run([git, "commit", "-q", "-m", "main edit"], cwd=str(ws), check=True)

    (wt / "app.txt").write_text("worker conflicting version\n", encoding="utf-8")
    res = mgr.merge_worker_worktree(sid, "builder")
    assert res["ok"] is False
    assert res.get("conflict") is True
    assert (ws / "app.txt").read_text(encoding="utf-8") == "main version\n"
    _, tracked_secret, _ = swarm_board._run_git(ws, ["ls-files", ".env.secret"])
    assert tracked_secret == ""


def test_bootstrap_and_stack_scripts_v52_profiles_and_syntax() -> None:
    zsh = shutil.which("zsh")
    if not zsh:
        pytest.skip("zsh not available")

    bs = REPO_ROOT / "scripts" / "bootstrap_apexswarm.sh"
    st = REPO_ROOT / "scripts" / "start_apexswarm_stack.sh"
    assert subprocess.run([zsh, "-n", str(bs)], check=False).returncode == 0
    assert subprocess.run([zsh, "-n", str(st)], check=False).returncode == 0

    for prof, expected_engine in (
        ("48gb_v52", "splash"),
        ("128gb_turbo", "tensorfold"),
        ("128gb_maxiq", "splash"),
        ("128gb_council", "splash"),
    ):
        proc = subprocess.run([zsh, str(bs), "--check", "--profile", prof], capture_output=True, text=True, check=True)
        info = json.loads(proc.stdout.strip())
        assert info["model_profile"] == prof
        assert info["engine_profile"] == expected_engine
        assert "specialist_ok" in info

    st_src = st.read_text(encoding="utf-8")
    assert "18970 18962 18964" in st_src
    assert "proxy_matches_config" in st_src


def test_three_js_parents1_first_resolution() -> None:
    expected_first = (REPO_ROOT / "assets" / "webgl" / "three-r160" / "three.min.js").resolve()
    assert web_slot_swarm._THREE_JS_LOCAL_CANDIDATES[0].resolve() == expected_first
    assert studio_browser_lab._THREE_JS_CANDIDATES[0].resolve() == expected_first
    assert web_playtester._DEFAULT_THREE_JS_PATHS[0].resolve() == expected_first


def test_convex_kv_sequence_type_hints_and_registry_schema() -> None:
    from inkling_lab import convex_kv  # noqa: PLC0415

    hints = typing.get_type_hints(convex_kv.promote_convex_blocks_for_query)
    assert "caches" in hints and "prompt_ids" in hints

    reg = json.loads((REPO_ROOT / "benchmarks" / "bench_results.json").read_text(encoding="utf-8"))
    runs = reg["runs"]
    assert len(runs) >= 120
    for r in runs[-2:]:
        assert "apexswarm_version" in r["software"]
        assert "score" in r["metrics"]
        assert "wall_sec" in r["metrics"]
        assert "tasks_count" in r["suite"]


def test_x12_runtime_judge_runs_in_isolated_subprocess_with_timeout() -> None:
    import x_viral_strict_judge  # noqa: E402

    # Infinite loop must be killed cleanly by subprocess timeout without hanging pytest
    pts, notes = x_viral_strict_judge.execute_x12_runtime_tests("while True:\n    pass\n", timeout_sec=0.5)
    assert pts == 0.0
    assert any("TimeoutExpired" in n for n in notes)

    good_code = """
import asyncio

class AsyncMetricsWorker:
    def __init__(self):
        self._tasks = set()
        self._cache = {}
        self._locks = {}

    async def ingest(self, metric, batch=None):
        if batch is None:
            batch = []
        batch.append(metric)
        t = asyncio.create_task(self._flush_later())
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)
        return batch

    async def _flush_later(self):
        await asyncio.sleep(0.001)

    async def get_or_compute(self, key, fn):
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            if key not in self._cache:
                self._cache[key] = await fn(key)
            return self._cache[key]
"""
    pts_ok, notes_ok = x_viral_strict_judge.execute_x12_runtime_tests(good_code, max_pts=8.0, timeout_sec=5.0)
    assert pts_ok == 8.0
    assert "rt_mutable_default_ok" in notes_ok
    assert "rt_lock_stampede_ok(calls=1)" in notes_ok
