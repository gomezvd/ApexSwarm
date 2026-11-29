"""Unit and Playwright rendering tests for ApexSwarm/inkling_lab/visual_judge.py."""

from __future__ import annotations

import asyncio
import base64
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from inkling_lab import visual_judge
from inkling_lab.visual_judge import (
    VisualRenderResult,
    compact_artifact_summary,
    render_artifact_preview,
    should_expand_web_lanes,
    visual_pairwise_judge,
)


def test_compact_artifact_summary_threejs_html():
    padding = "\n".join(f"// filler geometry row {i}: " + ("x" * 120) for i in range(420))
    html = f"""<!doctype html>
<html>
<head>
  <title>Solar Orrery 3D</title>
  <script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
</head>
<body>
  <div id="hud">
    <button id="playBtn">Play / Pause</button>
    <button aria-label="Reset Camera">Reset</button>
    <input id="speedSlider" type="range" min="0" max="5" value="1" />
    <select id="presetSelect"><option>Inner</option></select>
  </div>
  <canvas id="scene"></canvas>
  <script>
    class PlanetSystem {{
      constructor() {{ this.bodies = []; }}
    }}
    function initRenderer() {{
      const renderer = new THREE.WebGLRenderer({{ antialias: true }});
      return renderer;
    }}
    const animateFrame = (dt) => {{ return dt * 0.016; }};
    {padding}
    // END_TAIL_MARKER_SOLAR_ORRERY
  </script>
</body>
</html>"""

    summary = compact_artifact_summary(html, kind="web_app", max_chars=2200)
    assert len(summary) <= 2200
    assert "kind=web_app" in summary
    assert "Three.js" in summary
    assert "WebGL" in summary
    assert "btn:Play / Pause" in summary
    assert "input[range]:speedSlider" in summary
    assert "select:presetSelect" in summary
    assert "initRenderer" in summary
    assert "animateFrame" in summary
    assert "class PlanetSystem" in summary
    assert "END_TAIL_MARKER_SOLAR_ORRERY" in summary


def test_compact_artifact_summary_svg():
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 600">
  <defs>
    <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#0b1026"/>
      <stop offset="100%" stop-color="#1e3c72"/>
    </linearGradient>
  </defs>
  <rect x="0" y="0" width="800" height="600" fill="url(#sky)"/>
  <circle cx="400" cy="300" r="120" fill="#ff9f1c"/>
  <circle cx="200" cy="180" r="35" fill="#2ec4b6"/>
  <path d="M 50 500 Q 400 350 750 500 Z" fill="#1b263b"/>
  <text x="400" y="80" text-anchor="middle" fill="#ffffff">ORBITAL DIAGRAM</text>
</svg>"""

    summary = compact_artifact_summary(svg, kind="svg", max_chars=1200)
    assert len(summary) <= 1200
    assert "kind=svg" in summary
    assert "SVG" in summary
    assert "viewBox='0 0 800 600'" in summary
    assert "circle:2" in summary
    assert "rect:1" in summary
    assert "path:1" in summary
    assert "linearGradient:1" in summary
    assert "text:1" in summary


def test_should_expand_web_lanes_cascade_gate():
    rich_code = "<html><body>" + ("<div>tile</div>" * 500) + "</body></html>"
    assert len(rich_code) >= 6000
    short_code = "<html><body><h1>Tiny</h1></body></html>"

    clean_render = VisualRenderResult(
        ok=True,
        png_b64="abc",
        is_blank=False,
        color_std=32.5,
        console_errors=[],
        page_errors=[],
    )
    blank_render = VisualRenderResult(
        ok=True,
        png_b64="abc",
        is_blank=True,
        color_std=0.0,
        console_errors=[],
        page_errors=[],
    )
    err_render = VisualRenderResult(
        ok=True,
        png_b64="abc",
        is_blank=False,
        color_std=25.0,
        console_errors=["WebGL context lost"],
        page_errors=[],
    )

    healthy_pair = [
        {"valid": True, "code": rich_code, "render": clean_render},
        {"valid": True, "code": rich_code, "render": clean_render},
    ]

    # Deep + 2 healthy rich candidates -> skip wave 2 (False)
    assert should_expand_web_lanes(healthy_pair, level="deep") is False

    # Ultra always expands to full 4 lanes (True)
    assert should_expand_web_lanes(healthy_pair, level="ultra") is True

    # 1 blank candidate -> expand (True)
    assert (
        should_expand_web_lanes(
            [
                {"valid": True, "code": rich_code, "render": clean_render},
                {"valid": True, "code": rich_code, "render": blank_render},
            ],
            level="deep",
        )
        is True
    )

    # 1 console_error candidate -> expand (True)
    assert (
        should_expand_web_lanes(
            [
                {"valid": True, "code": rich_code, "render": clean_render},
                {"valid": True, "code": rich_code, "render": err_render},
            ],
            level="deep",
        )
        is True
    )

    # 1 page_error candidate (flat dict) -> expand (True)
    assert (
        should_expand_web_lanes(
            [
                {"valid": True, "is_blank": False, "page_errors": [], "console_errors": [], "code": rich_code},
                {"valid": True, "is_blank": False, "page_errors": ["ReferenceError"], "console_errors": [], "code": rich_code},
            ],
            level="deep",
        )
        is True
    )

    # 2 healthy candidates with flat dicts -> skip wave 2 (False)
    assert (
        should_expand_web_lanes(
            [
                {"valid": True, "is_blank": False, "page_errors": [], "console_errors": [], "code": rich_code},
                {"valid": True, "is_blank": False, "page_errors": [], "console_errors": [], "code": rich_code},
            ],
            level="deep",
        )
        is False
    )

    # Structurally thin (<6000 chars) -> expand (True)
    assert (
        should_expand_web_lanes(
            [
                {"valid": True, "code": rich_code, "render": clean_render},
                {"valid": True, "code": short_code, "render": clean_render},
            ],
            level="deep",
        )
        is True
    )

    # Fewer than 2 candidates -> expand (True)
    assert should_expand_web_lanes([healthy_pair[0]], level="deep") is True


def test_visual_pairwise_judge_deterministic_short_circuit():
    async def _run() -> None:
        calls: list[dict[str, Any]] = []

        async def _unexpected_backend(payload: dict[str, Any]) -> dict[str, Any]:
            calls.append(payload)
            raise AssertionError("Backend LLM must not be called on deterministic visual gate")

        clean = VisualRenderResult(
            ok=True,
            png_b64="Q0xFQU5fSU1B",
            mime="image/jpeg",
            is_blank=False,
            color_std=41.2,
            dom_summary="canvas=1 svg=0 controls=2 | text: Score 0",
        )
        blank = VisualRenderResult(
            ok=True,
            png_b64="QkxBTktfSU1B",
            mime="image/jpeg",
            is_blank=True,
            color_std=0.0,
            dom_summary="canvas=1 svg=0 controls=0 | text: (none)",
        )
        errored = VisualRenderResult(
            ok=True,
            png_b64="RVJSX0lNQQ==",
            mime="image/jpeg",
            is_blank=False,
            color_std=22.0,
            page_errors=["TypeError: Cannot read properties of null"],
            dom_summary="canvas=1 svg=0 controls=1 | text: Broken",
        )

        # Clean A vs Blank B -> A wins with 0 LLM tokens
        res1 = await visual_pairwise_judge(
            _unexpected_backend,
            "vision-model",
            "Build an interactive space shooter",
            {"code": "<html>A</html>", "render": clean, "kind": "web_app"},
            {"code": "<html>B</html>", "render": blank, "kind": "web_app"},
        )
        assert res1["winner"] == "A"
        assert res1["method"] == "deterministic_visual_gate"
        assert res1["usage"] == {}
        assert len(calls) == 0

        # Errored A vs Clean B -> B wins with 0 LLM tokens
        res2 = await visual_pairwise_judge(
            _unexpected_backend,
            "vision-model",
            "Build an interactive space shooter",
            {"code": "<html>A</html>", "render": errored, "kind": "web_app"},
            {"code": "<html>B</html>", "render": clean, "kind": "web_app"},
        )
        assert res2["winner"] == "B"
        assert res2["method"] == "deterministic_visual_gate"
        assert res2["usage"] == {}
        assert len(calls) == 0

        # Missing render -> fallback_needed
        res3 = await visual_pairwise_judge(
            _unexpected_backend,
            "vision-model",
            "Build an interactive space shooter",
            {"code": "<html>A</html>", "render": clean, "kind": "web_app"},
            {"code": "<html>B</html>", "render": None, "kind": "web_app"},
        )
        assert res3["winner"] is None
        assert res3["method"] == "fallback_needed"
        assert res3["usage"] == {}
        assert len(calls) == 0

    asyncio.run(_run())


def test_visual_pairwise_judge_symmetric_vision_and_tie():
    async def _run() -> None:
        img_a_b64 = base64.b64encode(b"FAKE_JPEG_CANDIDATE_ALPHA").decode("ascii")
        img_b_b64 = base64.b64encode(b"FAKE_JPEG_CANDIDATE_BETA").decode("ascii")
        url_a = f"data:image/jpeg;base64,{img_a_b64}"
        url_b = f"data:image/jpeg;base64,{img_b_b64}"

        render_a = VisualRenderResult(
            ok=True,
            png_b64=img_a_b64,
            mime="image/jpeg",
            is_blank=False,
            color_std=35.0,
            dom_summary="canvas=1 svg=0 controls=2 | text: Alpha",
        )
        render_b = VisualRenderResult(
            ok=True,
            png_b64=img_b_b64,
            mime="image/jpeg",
            is_blank=False,
            color_std=48.0,
            dom_summary="canvas=1 svg=0 controls=4 | text: Beta",
        )

        # Case 1: Backend genuinely prefers Candidate B regardless of presentation order.
        seen_payloads: list[dict[str, Any]] = []

        async def _prefer_beta_backend(payload: dict[str, Any]) -> dict[str, Any]:
            seen_payloads.append(payload)
            assert payload["model"] == "qwen-vl-test"
            assert payload["reasoning_effort"] == "minimal"
            assert payload["max_tokens"] == 160
            assert payload["temperature"] == 0.0

            user_parts = payload["messages"][1]["content"]
            image_urls = [p["image_url"]["url"] for p in user_parts if p.get("type") == "image_url"]
            assert len(image_urls) == 2
            # Return whichever slot holds url_b
            choice = "A" if image_urls[0] == url_b else "B"
            return {
                "choices": [{"message": {"content": f"{choice} - cleaner HUD and richer scene"}}],
                "usage": {"prompt_tokens": 1100, "completion_tokens": 14, "total_tokens": 1114},
            }

        res_win = await visual_pairwise_judge(
            _prefer_beta_backend,
            "qwen-vl-test",
            "Create a neon synthwave racing game",
            {"code": "<html><body>Alpha</body></html>", "render": render_a, "kind": "web_app"},
            {"code": "<html><body>Beta</body></html>", "render": render_b, "kind": "web_app"},
        )
        assert len(seen_payloads) == 2
        # Verify the two calls actually swapped image positions
        urls_call_0 = [
            p["image_url"]["url"]
            for p in seen_payloads[0]["messages"][1]["content"]
            if p.get("type") == "image_url"
        ]
        urls_call_1 = [
            p["image_url"]["url"]
            for p in seen_payloads[1]["messages"][1]["content"]
            if p.get("type") == "image_url"
        ]
        assert urls_call_0 == [url_a, url_b]
        assert urls_call_1 == [url_b, url_a]
        assert res_win["winner"] == "B"
        assert res_win["method"] == "vision_symmetric"
        assert len(res_win["votes"]) == 2
        assert res_win["usage"]["prompt_tokens"] == 2200
        assert res_win["usage"]["completion_tokens"] == 28
        assert res_win["usage"]["total_tokens"] == 2228

        # Case 2: Pure position bias (always votes slot "A") -> symmetric TIE!
        async def _position_biased_backend(payload: dict[str, Any]) -> dict[str, Any]:
            return {
                "choices": [{"message": {"content": "A"}}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 2, "total_tokens": 902},
            }

        res_tie = await visual_pairwise_judge(
            _position_biased_backend,
            "qwen-vl-test",
            "Create a neon synthwave racing game",
            {"code": "<html><body>Alpha</body></html>", "render": render_a, "kind": "web_app"},
            {"code": "<html><body>Beta</body></html>", "render": render_b, "kind": "web_app"},
        )
        assert res_tie["winner"] == "TIE"
        assert res_tie["method"] == "vision_symmetric"
        assert {v["mapped"] for v in res_tie["votes"]} == {"A", "B"}

    asyncio.run(_run())


def test_render_artifact_preview_real_playwright_canvas_svg_blank_and_errors():
    async def _run() -> None:
        # 1. Drawn HTML5 Canvas with bright shapes + HUD controls
        canvas_html = """<!doctype html>
<html>
<head>
  <style>
    body { margin: 0; background: #0f172a; color: #f8fafc; font-family: sans-serif; }
    #bar { position: fixed; top: 12px; left: 12px; z-index: 2; }
  </style>
</head>
<body>
  <div id="bar">
    <span>Canvas Demo HUD</span>
    <button id="start">Start</button>
    <input type="range" min="1" max="10" value="5" />
  </div>
  <canvas id="c" width="1024" height="640"></canvas>
  <script>
    const ctx = document.getElementById('c').getContext('2d');
    const grad = ctx.createLinearGradient(0, 0, 1024, 640);
    grad.addColorStop(0, '#0ea5e9');
    grad.addColorStop(0.5, '#f43f5e');
    grad.addColorStop(1, '#facc15');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 1024, 640);
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(512, 320, 140, 0, Math.PI * 2);
    ctx.fill();
  </script>
</body>
</html>"""
        res_canvas = await render_artifact_preview(canvas_html, kind="web_app", timeout_sec=8.0)
        assert res_canvas.ok is True, f"Canvas render failed: {res_canvas.error}"
        assert res_canvas.mime == "image/jpeg"
        assert len(base64.b64decode(res_canvas.png_b64)) > 2000
        assert res_canvas.is_blank is False
        assert res_canvas.color_std >= 4.5
        assert res_canvas.console_errors == []
        assert res_canvas.page_errors == []
        assert "canvas=1" in res_canvas.dom_summary
        assert "controls=2" in res_canvas.dom_summary
        assert "Canvas Demo HUD" in res_canvas.dom_summary
        assert res_canvas.render_ms > 0

        # 2. Raw SVG wrapped in dark shell
        raw_svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 300">
  <rect x="20" y="20" width="360" height="260" rx="24" fill="#1e293b" stroke="#38bdf8" stroke-width="6"/>
  <circle cx="140" cy="150" r="70" fill="#fb7185"/>
  <polygon points="260,70 340,220 190,220" fill="#34d399"/>
</svg>"""
        res_svg = await render_artifact_preview(raw_svg, kind="svg", timeout_sec=8.0)
        assert res_svg.ok is True, f"SVG render failed: {res_svg.error}"
        assert res_svg.is_blank is False
        assert res_svg.color_std >= 4.5
        assert "svg=1" in res_svg.dom_summary
        assert res_svg.console_errors == []
        assert res_svg.page_errors == []

        # 3. Pure black page -> is_blank=True
        black_html = "<!doctype html><html><body style='margin:0;background:#000000;'></body></html>"
        res_blank = await render_artifact_preview(black_html, kind="web_app", timeout_sec=8.0)
        assert res_blank.ok is True, f"Black page render failed: {res_blank.error}"
        assert res_blank.is_blank is True
        assert res_blank.color_std < 4.5

        # 4. Console error + uncaught pageerror detection
        err_html = """<!doctype html>
<html>
<body style="background:#111;color:#fff;font-family:sans-serif;padding:20px;">
  <h1>Error Probe</h1>
  <script>
    console.error("SHADER_COMPILE_FAILED");
    throw new Error("UNCAUGHT_GAME_LOOP_CRASH");
  </script>
</body>
</html>"""
        res_err = await render_artifact_preview(err_html, kind="web_app", timeout_sec=8.0)
        assert res_err.ok is True, f"Error probe render failed: {res_err.error}"
        assert any("SHADER_COMPILE_FAILED" in e for e in res_err.console_errors)
        assert any("UNCAUGHT_GAME_LOOP_CRASH" in e for e in res_err.page_errors)

    asyncio.run(_run())


def test_render_artifact_preview_playwright_unavailable(monkeypatch):
    monkeypatch.setattr(visual_judge, "_load_async_playwright", lambda: None)
    res = asyncio.run(render_artifact_preview("<html><body>hi</body></html>", kind="web_app"))
    assert res.ok is False
    assert res.error == "playwright_unavailable"


def test_blankness_fallback_without_pillow():
    # Non-image bytes force PIL.Image.open to fail and exercise the byte-size heuristic fallback.
    is_blank_small, std_small = visual_judge._analyze_image_blankness(b"x" * 1000)
    assert is_blank_small is True
    assert std_small > 0.0

    is_blank_large, std_large = visual_judge._analyze_image_blankness(b"x" * 6000)
    assert is_blank_large is False
    assert std_large > std_small


def test_visual_pairwise_judge_backend_exception_fallback():
    async def _run() -> None:
        render_ok = VisualRenderResult(
            ok=True,
            png_b64=base64.b64encode(b"IMG").decode("ascii"),
            mime="image/jpeg",
            is_blank=False,
            color_std=30.0,
            dom_summary="canvas=1 svg=0 controls=1 | text: OK",
        )

        async def _failing_backend(payload: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError("backend vision unavailable")

        res = await visual_pairwise_judge(
            _failing_backend,
            "qwen-vl-test",
            "Build an interactive dashboard",
            {"code": "<html>A</html>", "render": render_ok, "kind": "web_app"},
            {"code": "<html>B</html>", "render": render_ok, "kind": "web_app"},
        )
        assert res["winner"] is None
        assert res["method"] == "fallback_needed"
        assert len(res["votes"]) == 2
        assert all("error" in v for v in res["votes"])

    asyncio.run(_run())
