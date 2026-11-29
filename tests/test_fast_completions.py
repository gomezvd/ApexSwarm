"""Unit tests for `inkling_lab.fast_completions` & warm `POST /unload` in `mflux_server` / `visual_ref_gen`."""

from __future__ import annotations

import asyncio
import base64
from http.server import HTTPServer
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

from aiohttp import web
from PIL import Image
import pytest

_APEX_ROOT = Path(__file__).resolve().parent.parent
_MONO_ROOT = _APEX_ROOT.parent
if str(_APEX_ROOT) not in sys.path:
    sys.path.insert(0, str(_APEX_ROOT))

from inkling_lab.fast_completions import (  # noqa: E402
    INKLING_END_TOKENS,
    format_inkling_plan_injected_prompt,
    gather_slots_with_quorum,
    is_inkling_model,
    plan_injected_code_completion,
)
from inkling_lab.visual_ref_gen import VisualRefGenerator  # noqa: E402


def _load_mflux_server_module() -> Any:
    script_path = _MONO_ROOT / "scripts" / "mflux_server.py"
    spec = importlib.util.spec_from_file_location("_test_mflux_server_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_format_inkling_plan_injected_prompt_exact_tokens_and_fence() -> None:
    prompt = format_inkling_plan_injected_prompt(
        system="You are a pure JS slot builder.",
        user="Implement initWorld(state, api).",
        injected_plan="  1. Build sky dome.\n2. Add terrain grid.  ",
        code_fence_lang="javascript",
    )
    expected = (
        "<|message_system|><|content_text|>You are a pure JS slot builder.<|end_message|>"
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>Implement initWorld(state, api).<|end_message|>"
        "<|message_model|><|content_thinking|>1. Build sky dome.\n2. Add terrain grid.<|end_message|>"
        "<|message_model|><|content_text|>```javascript\n"
    )
    assert prompt == expected

    un_fenced = format_inkling_plan_injected_prompt(
        system="sys",
        user="usr",
        injected_plan="plan",
        code_fence_lang="",
    )
    assert un_fenced.endswith("<|message_model|><|content_text|>")
    assert "```" not in un_fenced


def test_is_inkling_model_and_env_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APEX_FAST_COMPLETIONS", raising=False)
    assert is_inkling_model("thinkingmachines/Inkling-2-Mini") is True
    assert is_inkling_model("inkling-2-mini-mlx") is True
    assert is_inkling_model("Qwen/Qwen3-Coder-30B") is False
    assert is_inkling_model("") is False

    for disabled in ("0", "false", "FALSE", "no"):
        monkeypatch.setenv("APEX_FAST_COMPLETIONS", disabled)
        assert is_inkling_model("thinkingmachines/Inkling-2-Mini") is False

    monkeypatch.setenv("APEX_FAST_COMPLETIONS", "1")
    assert is_inkling_model("thinkingmachines/Inkling-2-Mini") is True


def test_plan_injected_code_completion_http_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APEX_FAST_COMPLETIONS", "1")
    recorded_http: list[dict[str, Any]] = []
    recorded_chat: list[dict[str, Any]] = []
    mode: dict[str, Any] = {"status": 200, "delay": 0.0}

    async def handle_completions(req: web.Request) -> web.Response:
        body = await req.json()
        recorded_http.append(body)
        if mode["delay"] > 0:
            await asyncio.sleep(mode["delay"])
        if mode["status"] != 200:
            return web.json_response(
                {"error": f"simulated {mode['status']}"},
                status=int(mode["status"]),
            )
        return web.json_response(
            {
                "id": "cmpl-test-1",
                "choices": [
                    {
                        "index": 0,
                        "text": "function initWorld(state, api) { state.ready = true; }",
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 16,
                    "total_tokens": 136,
                },
            }
        )

    async def fake_backend_chat(payload: dict[str, Any]) -> dict[str, Any]:
        recorded_chat.append(payload)
        return {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "```javascript\nfunction fallbackWorld() {}\n```",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 80, "completion_tokens": 12, "total_tokens": 92},
        }

    async def _run() -> None:
        app = web.Application()
        app.router.add_post("/v1/completions", handle_completions)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        base_url = f"http://127.0.0.1:{port}"

        try:
            # 1. Native /v1/completions fast path
            res = await plan_injected_code_completion(
                backend_url=base_url,
                backend_chat=fake_backend_chat,
                model="thinkingmachines/Inkling-2-Mini",
                system="SYS",
                user="USR",
                injected_plan="Step 1: build grid",
                code_fence_lang="javascript",
                max_tokens=1600,
                temperature=0.4,
                _allow_in_pytest=True,
            )
            assert res.get("x_fast_completion") is True
            assert len(recorded_http) == 1
            assert len(recorded_chat) == 0
            sent = recorded_http[0]
            assert sent["stop"] == ["\n```", *INKLING_END_TOKENS]
            assert sent["max_tokens"] == 1600
            assert sent["temperature"] == pytest.approx(0.4)
            assert "<|content_thinking|>Step 1: build grid<|end_message|>" in sent["prompt"]
            content = res["choices"][0]["message"]["content"]
            assert content == (
                "```javascript\n"
                "function initWorld(state, api) { state.ready = true; }\n"
                "```"
            )
            assert res["usage"]["total_tokens"] == 136

            # 2. Default pytest mock guard (_allow_in_pytest=False while PYTEST_CURRENT_TEST set)
            res_pytest_guard = await plan_injected_code_completion(
                backend_url=base_url,
                backend_chat=fake_backend_chat,
                model="thinkingmachines/Inkling-2-Mini",
                system="SYS",
                user="USR",
                injected_plan="Plan hint",
            )
            assert res_pytest_guard.get("x_fast_completion") is not True
            assert len(recorded_http) == 1
            assert len(recorded_chat) == 1
            assert "Plan hint" in recorded_chat[-1]["messages"][1]["content"]

            # 3. HTTP 404 fallback to backend_chat
            mode["status"] = 404
            res_404 = await plan_injected_code_completion(
                backend_url=base_url,
                backend_chat=fake_backend_chat,
                model="thinkingmachines/Inkling-2-Mini",
                system="SYS",
                user="USR",
                injected_plan="Fallback plan",
                _allow_in_pytest=True,
            )
            assert len(recorded_http) == 2
            assert len(recorded_chat) == 2
            assert "fallbackWorld" in res_404["choices"][0]["message"]["content"]

            # 4. Non-Inkling model bypasses /v1/completions directly to backend_chat
            mode["status"] = 200
            res_other = await plan_injected_code_completion(
                backend_url=base_url,
                backend_chat=fake_backend_chat,
                model="Qwen/Qwen3-32B",
                system="SYS",
                user="USR",
                injected_plan="Qwen plan",
                _allow_in_pytest=True,
            )
            assert len(recorded_http) == 2
            assert len(recorded_chat) == 3
            assert res_other["choices"][0]["finish_reason"] == "stop"

            # 5. Cancellation aborts HTTP request without invoking backend_chat fallback
            mode["delay"] = 5.0
            chat_before = len(recorded_chat)
            inflight_task = asyncio.create_task(
                plan_injected_code_completion(
                    backend_url=base_url,
                    backend_chat=fake_backend_chat,
                    model="thinkingmachines/Inkling-2-Mini",
                    system="SYS",
                    user="USR",
                    injected_plan="Cancel plan",
                    _allow_in_pytest=True,
                )
            )
            await asyncio.sleep(0.04)
            inflight_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await inflight_task
            assert len(recorded_chat) == chat_before
        finally:
            await runner.cleanup()

    asyncio.run(_run())


def test_gather_slots_with_quorum_cancels_straggler_and_preserves_7_variants() -> None:
    async def _run() -> None:
        straggler_state = {"cancelled": False}

        async def fast_lane(slot_id: str, variant_idx: int) -> dict[str, Any]:
            await asyncio.sleep(0.02)
            return {"slot": slot_id, "variant": variant_idx, "ok": True}

        async def slow_straggler(slot_id: str, variant_idx: int) -> dict[str, Any]:
            try:
                await asyncio.sleep(10.0)
                return {"slot": slot_id, "variant": variant_idx, "ok": True}
            except asyncio.CancelledError:
                straggler_state["cancelled"] = True
                raise

        slots = ["SLOT_WORLD", "SLOT_ENTITIES", "SLOT_SIMULATION", "SLOT_FX_HUD"]
        tasks: list[tuple[str, int, Any]] = []
        for s_idx, slot_name in enumerate(slots):
            for v_idx in (0, 1):
                if s_idx == 3 and v_idx == 1:
                    tasks.append((slot_name, v_idx, slow_straggler(slot_name, v_idx)))
                else:
                    tasks.append((slot_name, v_idx, fast_lane(slot_name, v_idx)))

        t0 = time.perf_counter()
        results = await gather_slots_with_quorum(
            tasks,
            validator_fn=lambda _s, _v, r: bool(r.get("ok")),
            grace_sec=0.08,
        )
        elapsed = time.perf_counter() - t0

        assert elapsed < 0.45, f"Quorum gather took too long: {elapsed:.3f}s"
        assert straggler_state["cancelled"] is True
        assert len(results) == 7
        covered_slots = {slot_name for slot_name, _, _ in results}
        assert covered_slots == set(slots)

        # Also verify zero extra wait when all 8 lanes complete rapidly
        all_fast = [
            (slot_name, v_idx, fast_lane(slot_name, v_idx))
            for slot_name in slots
            for v_idx in (0, 1)
        ]
        t1 = time.perf_counter()
        results_all = await gather_slots_with_quorum(
            all_fast,
            validator_fn=lambda _s, _v, r: bool(r.get("ok")),
            grace_sec=5.0,
        )
        elapsed_all = time.perf_counter() - t1
        assert len(results_all) == 8
        assert elapsed_all < 0.35

    asyncio.run(_run())


def test_mflux_server_unload_and_lazy_reload_cycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mflux_mod = _load_mflux_server_module()
    build_calls: list[tuple[str, int | None, str | None]] = []

    class _DummyGenerated:
        def __init__(self, img: Image.Image) -> None:
            self.image = img

        def save(self, path: str | Path, **_kwargs: Any) -> None:
            self.image.save(Path(path), format="PNG")

    class _DummyModel:
        def generate_image(self, **kwargs: Any) -> _DummyGenerated:
            w = int(kwargs.get("width", 64))
            h = int(kwargs.get("height", 64))
            return _DummyGenerated(Image.new("RGB", (w, h), (40, 160, 220)))

    def fake_build_model(
        model_name: str,
        quantize: int | None,
        model_path: str | None = None,
    ) -> tuple[Any, str, str | None, int | None]:
        build_calls.append((model_name, quantize, model_path))
        return _DummyModel(), "flux2", model_path or "/cached/flux2", quantize

    monkeypatch.setattr(mflux_mod, "_build_model", fake_build_model)
    mflux_mod._CONFIGURED_MODEL_NAME = "flux2-klein-4b"
    mflux_mod._CONFIGURED_MODEL_PATH = "/cached/flux2"
    mflux_mod._CONFIGURED_QUANTIZE = 8
    mflux_mod._ensure_loaded("flux2-klein-4b", 8, "/cached/flux2")
    assert len(build_calls) == 1
    assert mflux_mod._MODEL is not None

    httpd = HTTPServer(("127.0.0.1", 0), mflux_mod._Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    async def _run() -> None:
        monkeypatch.setenv("APEX_FLUX_ENABLED", "1")
        monkeypatch.setenv("APEX_FLUX_WARM_DAEMON", "1")
        monkeypatch.setenv("APEX_IMAGE_MODEL", "flux2-klein-4b")
        gen = VisualRefGenerator(
            repo_root=tmp_path,
            server_url=f"http://127.0.0.1:{port}",
        )
        assert await gen.ensure_server() is True

        # Unload weights via release_metal_memory() -> HTTP 200 {"status": "unloaded", "loaded": False}
        unloaded = await gen.release_metal_memory()
        assert unloaded is True
        assert mflux_mod._MODEL is None

        # Server remains healthy on GET /health even while weights are unloaded!
        assert await gen.ensure_server() is True

        # Next generation lazy-reloads weights in-process without restarting Python!
        sheet = await gen.generate_concept_sheet(
            "floating zen garden",
            domain="3d_scene",
            width=128,
            height=128,
            steps=2,
        )
        assert sheet is not None
        assert len(build_calls) == 2
        assert mflux_mod._MODEL is not None

        # Default aclose() with APEX_FLUX_WARM_DAEMON=1 also unloads weights cleanly
        await gen.aclose()
        assert mflux_mod._MODEL is None

    try:
        asyncio.run(_run())
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2.0)


def test_visual_ref_gen_release_keeps_warm_proc_or_falls_back_on_404(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APEX_FLUX_ENABLED", "1")
    monkeypatch.setenv("APEX_FLUX_WARM_DAEMON", "1")
    unload_state = {"allow_unload": True, "unload_hits": 0}

    async def handle_health(_req: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "loaded": False, "ok": True, "ready": True})

    async def handle_unload(_req: web.Request) -> web.Response:
        unload_state["unload_hits"] += 1
        if not unload_state["allow_unload"]:
            return web.json_response({"ok": False, "error": "not found"}, status=404)
        return web.json_response({"ok": True, "status": "unloaded", "loaded": False})

    async def _run() -> None:
        app = web.Application()
        app.router.add_get("/health", handle_health)
        app.router.add_post("/unload", handle_unload)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            gen = VisualRefGenerator(
                repo_root=tmp_path,
                server_url=f"http://127.0.0.1:{port}",
            )
            gen._proc = proc

            # 1. /unload succeeds -> returns True and keeps warm Python process alive!
            ok = await gen.release_metal_memory()
            assert ok is True
            assert unload_state["unload_hits"] == 1
            assert proc.poll() is None
            assert gen._proc is proc

            # 2. /unload returns 404 -> falls back to aclose(force_kill=True) and terminates process!
            unload_state["allow_unload"] = False
            ok_fallback = await gen.release_metal_memory()
            assert ok_fallback is False
            assert unload_state["unload_hits"] == 2
            assert proc.poll() is not None
            assert gen._proc is None
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2.0)
            await runner.cleanup()

    asyncio.run(_run())
