"""Automated tests for the unified Studio BrowserLab & Review Agent harness."""

from __future__ import annotations

import asyncio
import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inkling_lab import routing, studio_browser_lab, studio_review_agent, web_slot_swarm
from inkling_lab.web_svg_pipeline import validate_web_artifact


def test_routing_validate_tool_calls_exempts_partial_edits():
    """Partial/hunk edit tools must not be rejected by full-file AST/HTML validators."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_str": {"type": "string"},
                        "new_str": {"type": "string"},
                    },
                    "required": ["path", "old_str", "new_str"],
                },
            },
        }
    ]
    msg = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "arguments": json.dumps(
                        {
                            "path": "app.py",
                            "old_str": "    return x + 1",
                            "new_str": "    return x + 2",
                        }
                    ),
                },
            }
        ],
    }
    ok, errs, _ = routing.validate_tool_calls(msg["tool_calls"], tools)
    assert ok is True, f"Partial edit rejected unexpectedly: {errs}"


def test_artifact_workspace_read_grep_patch_and_syntax_gate():
    html = (
        "<!doctype html>\n<html><head><title>Demo</title></head>\n<body>\n"
        "<h1 id='ttl'>Old Title</h1>\n"
        "<script>\nfunction tick() { return 1; }\n</script>\n</body></html>\n"
    )
    ws = studio_review_agent.ArtifactWorkspace(html, kind="html")
    out = ws.outline()
    assert out["total_lines"] >= 7

    grep_res = ws.grep("Old Title")
    assert grep_res["match_count"] == 1

    # Valid surgical patch
    ok_res = ws.apply_patch([{"old_str": "<h1 id='ttl'>Old Title</h1>", "new_str": "<h1 id='ttl'>New Title</h1>"}])
    assert ok_res["ok"] is True
    assert "New Title" in ws.code
    assert ws.edits_applied == 1

    # Syntax-breaking JS patch must be rejected atomically without mutating ws.code
    bad_res = ws.apply_patch([{"old_str": "function tick() { return 1; }", "new_str": "function tick( { return 1; }"}])
    assert bad_res["ok"] is False
    assert "function tick() { return 1; }" in ws.code


def test_contact_sheet_places_labels_in_dedicated_header_strip():
    """Tile labels must sit above the screenshot so top-left HUD pixels are never obscured."""
    from PIL import Image

    im = Image.new("RGB", (640, 400), (20, 40, 80))
    # Draw a bright magenta HUD marker in the top-left corner (0..80, 0..40)
    for y in range(40):
        for x in range(80):
            im.putpixel((x, y), (255, 0, 200))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    raw = buf.getvalue()

    sheet_bytes = studio_browser_lab.stitch_contact_sheet([("Initial", raw), ("Active", raw)], tile_size=(320, 200))
    assert sheet_bytes
    with Image.open(io.BytesIO(sheet_bytes)) as sheet:
        # Height includes 24px dedicated header strip above the 200px tile
        assert sheet.size == (640, 224)
        # Pixel at (10, 24 + 8) is inside the top-left HUD of tile 1 and must remain bright magenta
        r, g, b = sheet.getpixel((10, 32))
        assert r > 200 and b > 150 and g < 60, f"Top-left HUD pixel was overwritten: {(r, g, b)}"


def test_compute_image_stats_handles_dark_minimalist_arcade_canvas():
    from PIL import Image, ImageDraw

    # Genuine solid blank frame
    blank_im = Image.new("RGB", (640, 400), (10, 14, 26))
    b_buf = io.BytesIO()
    blank_im.save(b_buf, format="PNG")
    is_blank, _ = studio_browser_lab.compute_image_stats(b_buf.getvalue())
    assert is_blank is True

    # Dark minimalist arcade canvas with crisp bright neon sprite (low global std, high contrast span)
    arc_im = Image.new("RGB", (640, 400), (10, 14, 26))
    draw = ImageDraw.Draw(arc_im)
    draw.ellipse([300, 180, 340, 220], fill=(56, 232, 255))
    draw.rectangle([12, 12, 110, 34], fill=(220, 240, 255))
    a_buf = io.BytesIO()
    arc_im.save(a_buf, format="PNG")
    is_blank_arc, cstd = studio_browser_lab.compute_image_stats(a_buf.getvalue())
    assert is_blank_arc is False, f"Minimalist dark arcade falsely flagged blank (cstd={cstd})"


def test_web_slot_swarm_apex_debug_hooks_live_chromium():
    if studio_browser_lab._load_async_playwright() is None:
        pytest.skip("Playwright not installed")

    async def _run():
        async with studio_browser_lab.StudioBrowserLab() as lab:
            for dom in ("game_2d", "3d_scene", "shader_sdf"):
                lab.profile = dom
                html = web_slot_swarm.build_executable_skeleton(dom, {}, f"Test {dom}")
                assert "window.__APEX_DEBUG__" in html
                ok_v, errs_v, _ = validate_web_artifact(html, "index.html")
                assert ok_v, f"validate_web_artifact failed for {dom}: {errs_v}"
                rel = await lab.reload(html, csp_mode="studio_strict")
                assert rel.ok, f"{dom} reload failed: {rel.to_compact_dict()}"
                gs = await lab.inspect("game_state")
                assert gs.get("has_apex_debug") is True
                assert (gs.get("state") or {}).get("domain") == dom
                metrics = await lab.inspect("eval_js", expr="window.__APEX_DEBUG__.getCanvasMetrics()")
                mval = metrics.get("value") or {}
                assert mval.get("width", 0) > 0 and mval.get("height", 0) > 0, f"{dom} bad canvas metrics: {metrics}"
                step = await lab.act([{"type": "step_frames", "frames": 12, "input_patch": {"keys": {"ArrowRight": True}}}])
                assert any("hook=True" in a for a in step.get("actions_executed", []))
                assert not step.get("new_page_errors")
                t0 = (step.get("state_before") or {}).get("tick")
                t1 = (step.get("state_after") or {}).get("tick")
                assert t0 is not None and t1 is not None and t1 > t0
                if dom == "game_2d":
                    # Player should move right cleanly when ArrowRight is injected via input_patch
                    x0 = ((step.get("state_before") or {}).get("player") or {}).get("x", 0)
                    x1 = ((step.get("state_after") or {}).get("player") or {}).get("x", 0)
                    assert x1 > x0 + 20, f"game_2d input_patch ArrowRight did not move player right: {x0} -> {x1}"

    asyncio.run(_run())


def test_review_session_multi_turn_repair_with_mock_llm():
    if studio_browser_lab._load_async_playwright() is None:
        pytest.skip("Playwright not installed")

    broken_html = """<!doctype html>
<html><head><meta charset="utf-8"/><title>Mini</title>
<style>html,body{margin:0;height:100%;background:#101828;overflow:hidden}canvas{display:block;width:100vw;height:100vh}</style>
</head><body>
<canvas id="c"></canvas>
<script>
const c = document.getElementById('c'); const ctx = c.getContext('2d');
c.width = 800; c.height = 500; let x = 80;
function loop(){
  x = (x + 4) % 760;
  brokenMissingHelper();
  ctx.fillStyle = '#101828'; ctx.fillRect(0,0,800,500);
  ctx.fillStyle = '#38bdf8'; ctx.fillRect(x, 200, 60, 60);
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
</script></body></html>"""

    turn_idx = {"n": 0}

    async def mock_fixer_chat(_payload: dict[str, Any]) -> dict[str, Any]:
        turn_idx["n"] += 1
        n = turn_idx["n"]
        if n == 1:
            tc = {"id": "tc1", "type": "function", "function": {"name": "artifact_grep", "arguments": json.dumps({"pattern": "brokenMissingHelper"})}}
        elif n == 2:
            tc = {
                "id": "tc2",
                "type": "function",
                "function": {
                    "name": "artifact_patch",
                    "arguments": json.dumps({"edits": [{"old_str": "  brokenMissingHelper();\n", "new_str": ""}]}),
                },
            }
        elif n == 3:
            tc = {"id": "tc3", "type": "function", "function": {"name": "browser_reload", "arguments": json.dumps({"viewport": "desktop"})}}
        else:
            tc = {"id": "tc4", "type": "function", "function": {"name": "qa_finish", "arguments": json.dumps({"status": "fixed", "summary": "Eliminada llamada indefinida brokenMissingHelper."})}}
        return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [tc]}}], "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130}}

    async def mock_vision_chat(_payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "choices": [{"message": {"role": "assistant", "content": json.dumps({"ok": True, "score": 9, "summary": "Render limpio y animado", "defects": []})}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
        }

    res = asyncio.run(
        studio_review_agent.run_review_session(
            fixer_chat=mock_fixer_chat,
            fixer_model="mock-fixer",
            vision_chat=mock_vision_chat,
            code=broken_html,
            prompt="Animated cyan box canvas demo",
            mode="auto_fix",
            profile="game_2d",
        )
    )
    assert res["ok"] is True, f"Review session failed: {res}"
    assert res["changed"] is True
    assert "brokenMissingHelper" not in res["code"]
    assert res["score"] == 9
