from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inkling_lab import design_craft, web_fast_race, web_parallel_paths, web_playtester  # noqa: E402


def test_classify_web_domain_ignores_mcp_deliver_boilerplate() -> None:
    raw = "creame el mejor clon que puedas de PacMan"
    with_webgl_tag = f"{raw}\n\n[Deliver as a self-contained interactive HTML5/WebGL application in index.html]"
    with_html_tag = f"{raw}\n\n[Deliver as a self-contained interactive HTML5 application in index.html]"
    for p in (raw, with_webgl_tag, with_html_tag):
        assert design_craft.classify_web_domain(p) == "game_2d"
        assert web_parallel_paths.classify_web_domain(p) == "game_2d"
    assert design_craft.classify_web_domain("Build a Three.js 3D pagoda diorama") == "3d_scene"
    assert web_parallel_paths.classify_web_domain("Build a Three.js 3D pagoda diorama") == "3d_scene"


def test_score_playtested_candidate_disqualifies_truncated_html() -> None:
    trunc = "<!DOCTYPE html><html><body><canvas id='c'></canvas><script>const x = 1;"
    pt = web_playtester.PlaytestReport(ok=True, is_blank=False, frame_delta=2.0, color_std=35.0, canvas_non_zero_px=500, canvas_moved=True)
    sc, clean = web_fast_race.score_playtested_candidate(trunc, False, pt, "game_2d")
    assert sc == -1000.0
    assert clean is False

    valid = "<!DOCTYPE html><html><head><style>.hidden{display:none!important}</style></head><body><canvas id='c'></canvas><script>new AudioContext();</script></body></html>"
    sc_ok, clean_ok = web_fast_race.score_playtested_candidate(valid, True, pt, "game_2d")
    assert clean_ok is True
    assert sc_ok > 450.0


def test_assemble_3layer_app_embeds_engine_and_view() -> None:
    shell = "<!DOCTYPE html><html><head><style>body{margin:0}</style></head><body><div id='app'></div><!--APEX_APP_SCRIPTS--></body></html>"
    html = web_fast_race._assemble_3layer_app(
        shell,
        "window.AppEngine = { state: {}, init(){} }; window.AppEngine.init();",
        "window.AppView = { mount(){} }; window.AppView.mount();",
    )
    assert ".hidden{display:none!important;}" in html
    assert "window.AppEngine" in html
    assert "window.AppView.mount();" in html
    assert web_fast_race._is_html_structurally_closed(html)


def test_cloud_fast_web_race_early_quorum_cancels_straggler(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APEX_FAST_WEB_GRACE_SEC", "0.15")
    monkeypatch.setenv("APEX_FAST_WEB_CAP_SEC", "2.0")

    good_html = (
        "<!DOCTYPE html><html><head><style>.hidden{display:none!important}</style></head>"
        "<body><canvas id='c' width='400' height='400'></canvas>"
        "<script>const c=document.getElementById('c');const x=c.getContext('2d');x.fillRect(0,0,50,50);</script></body></html>"
    )
    cancelled_slow = False

    async def fast_spec(payload: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0.05)
        return {"choices": [{"message": {"content": good_html}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}}

    async def slow_lane(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal cancelled_slow
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            cancelled_slow = True
            raise
        return {"choices": [{"message": {"content": good_html}, "finish_reason": "stop"}]}

    async def fake_pt(html: str, **kwargs: Any) -> web_playtester.PlaytestReport:
        return web_playtester.PlaytestReport(
            ok=True, is_blank=False, frame_delta=3.5, color_std=42.0,
            canvas_non_zero_px=1200, canvas_moved=True, elapsed_ms=15.0,
        )

    monkeypatch.setattr(web_playtester, "interactive_playtest", fake_pt)

    t0 = time.perf_counter()
    res = asyncio.run(
        web_fast_race.run_cloud_fast_web_race(
            slow_lane,
            "muse-spark-open-816b",
            "Create a Pac-Man clone",
            "game_2d",
            fast_backend_chat=slow_lane,
            fast_backend_model="deepseek-v4-1-flash",
            specialist_backend_chat=fast_spec,
            specialist_backend_model="beam-1-0-501b",
        )
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.5
    assert cancelled_slow is True
    assert res["stats"]["playtest_verified"] is True
    assert res["stats"]["clean_visual_winner"] is True
    assert "<!DOCTYPE html>" in res["html"]


def test_score_playtested_candidate_rejects_blank_canvas_in_interactive_app() -> None:
    html = "<!DOCTYPE html><html><head><style>.hidden{display:none!important}</style></head><body><canvas id=\"c\" width=\"400\" height=\"200\"></canvas><script>console.log(1);</script></body></html>"
    pt_blank = web_playtester.PlaytestReport(ok=True, is_blank=False, frame_delta=0.0, color_std=20.0, canvas_non_zero_px=0, canvas_moved=False)
    _sc0, clean0 = web_fast_race.score_playtested_candidate(html, True, pt_blank, "interactive_app")
    assert clean0 is False

    pt_painted = web_playtester.PlaytestReport(ok=True, is_blank=False, frame_delta=0.2, color_std=28.0, canvas_non_zero_px=850, canvas_moved=False)
    sc1, clean1 = web_fast_race.score_playtested_candidate(html, True, pt_painted, "interactive_app")
    assert clean1 is True
    assert sc1 > 400.0


def test_local_hetero_2stage_fast_web_swarm_wires_exact_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    shell_html = (
        "<!DOCTYPE html><html><head><style>body{margin:0}</style></head>"
        "<body><canvas id=\"mcChart\" width=\"640\" height=\"300\"></canvas>"
        "<button id=\"runBtn\">Run</button><!--APEX_APP_SCRIPTS--></body></html>"
    )
    app_js = (
        "const $=id=>document.getElementById(id);"
        "const c=$(\"mcChart\");if(c){const x=c.getContext(\"2d\");x.fillRect(0,0,100,100);}"
    )
    seen_shell_in_js_prompt = False

    async def fake_fast_shell(payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "choices": [{"message": {"content": shell_html}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 15, "completion_tokens": 35, "total_tokens": 50},
        }

    async def fake_plan_comp(**kwargs: Any) -> dict[str, Any]:
        nonlocal seen_shell_in_js_prompt
        if "mcChart" in str(kwargs.get("user") or ""):
            seen_shell_in_js_prompt = True
        return {
            "choices": [{"message": {"content": f"```javascript\n{app_js}\n```"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 50, "total_tokens": 80},
        }

    async def fake_pt(html: str, **kwargs: Any) -> web_playtester.PlaytestReport:
        return web_playtester.PlaytestReport(
            ok=True, is_blank=False, frame_delta=0.5, color_std=32.0,
            canvas_non_zero_px=1500, canvas_moved=False, elapsed_ms=10.0,
        )

    monkeypatch.setattr(web_fast_race.fast_completions, "plan_injected_code_completion", fake_plan_comp)
    monkeypatch.setattr(web_playtester, "interactive_playtest", fake_pt)

    res = asyncio.run(
        web_fast_race.run_local_fast_web_swarm(
            fake_fast_shell,
            "thinkingmachines/Inkling-2-Mini",
            "Construye un dashboard financiero con Monte Carlo",
            "interactive_app",
            backend_url="http://127.0.0.1:18951",
            fast_backend_chat=fake_fast_shell,
        )
    )
    assert seen_shell_in_js_prompt is True
    assert res["path"] == "fast_local_hetero_2stage"
    assert res["stats"]["playtest_verified"] is True
    assert res["stats"]["clean_visual_winner"] is True
    assert ".hidden{display:none!important;}" in res["html"]
    assert "mcChart" in res["html"]
    assert "<script>" in res["html"]


def test_classify_web_domain_keeps_space_tetris_with_optional_webgl_bg_as_game_2d() -> None:
    from inkling_lab import web_slot_swarm

    expanded_prompt = (
        "Crea un juego de Tetris completo con inspiración espacial. Requisitos:\n"
        "- Tetris clásico funcional: matriz 10x20, las 7 piezas.\n"
        "- Estética espacial: fondo de canvas WebGL o canvas 2D con una galaxia espiral "
        "con cientos de estrellas rotando lentamente y planetas orbitando."
    )
    assert design_craft.classify_web_domain(expanded_prompt) == "game_2d"
    assert web_parallel_paths.classify_web_domain(expanded_prompt) == "game_2d"
    assert web_slot_swarm.classify_web_domain(expanded_prompt) == "game_2d"

    # Bare WebGL mention inside a 2D game still stays game_2d unless explicit 3D/Three.js is requested
    bare_webgl_tetris = "Crea un Tetris espacial con fondo WebGL de estrellas y planetas orbitando"
    assert design_craft.classify_web_domain(bare_webgl_tetris) == "game_2d"
    assert web_parallel_paths.classify_web_domain(bare_webgl_tetris) == "game_2d"
    assert web_slot_swarm.classify_web_domain(bare_webgl_tetris) == "game_2d"
    g_space = design_craft.build_web_craft_guidance(expanded_prompt, domain="game_2d")
    assert "THREE." not in g_space and "Three.js" not in g_space

    # Explicit 3D Tetris DOES remain 3d_scene
    explicit_3d = "Crea un juego de Tetris 3D en Three.js con cámara orbital"
    assert design_craft.classify_web_domain(explicit_3d) == "3d_scene"
    assert web_parallel_paths.classify_web_domain(explicit_3d) == "3d_scene"
