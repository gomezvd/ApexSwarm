"""Unit and real-Playwright integration tests for ApexSwarm/inkling_lab/web_playtester.py."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inkling_lab.web_playtester import (
    PlaytestReport,
    _is_classic_three_bundle_url,
    apply_surgical_blocks,
    interactive_playtest,
    run_harness_step,
)

ANIMATED_START_GAME_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Neon Paddle Playtest</title>
  <style>
    html, body {
      margin: 0; padding: 0; width: 100%; height: 100%;
      background: #090d16; overflow: hidden; font-family: system-ui, sans-serif;
    }
    canvas { display: block; width: 100vw; height: 100vh; }
    .hidden { display: none !important; }
    #startOverlay {
      position: fixed; inset: 0; display: flex; flex-direction: column;
      align-items: center; justify-content: center;
      background: rgba(9, 13, 22, 0.88); color: #f8fafc; z-index: 10;
    }
    #startBtn {
      padding: 14px 32px; font-size: 20px; font-weight: 700;
      background: #22d3ee; color: #090d16; border: none; border-radius: 10px; cursor: pointer;
    }
    #hudCorner {
      position: fixed; top: 12px; left: 14px; padding: 6px 12px;
      background: rgba(15, 23, 42, 0.75); color: #38bdf8; border-radius: 6px;
      pointer-events: none; font-size: 14px;
    }
  </style>
</head>
<body>
  <div id="hudCorner">SCORE: <span id="scoreVal">0</span></div>
  <div id="startOverlay" class="start-screen">
    <h1>NEON PULSE</h1>
    <button id="startBtn">Start Game</button>
    <button id="resetBtn" style="margin-top:8px;">Restart</button>
  </div>
  <canvas id="game" width="1024" height="640"></canvas>
  <script>
    const canvas = document.getElementById('game');
    const ctx = canvas.getContext('2d');
    let running = false;
    let tick = 0;
    let playerX = 220;
    let dragHits = 0;

    function renderIdle() {
      ctx.fillStyle = '#090d16';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = '#1e293b';
      ctx.fillRect(100, 120, 260, 140);
    }
    renderIdle();

    document.getElementById('startBtn').addEventListener('click', () => {
      document.getElementById('startOverlay').classList.add('hidden');
      running = true;
    });

    window.addEventListener('keydown', (e) => {
      if (e.code === 'ArrowRight' || e.code === 'KeyD') playerX += 65;
      if (e.code === 'Space') playerX += 40;
    });

    canvas.addEventListener('mousemove', (e) => {
      if (e.buttons > 0) dragHits += 1;
    });

    function loop() {
      if (running) {
        tick += 1;
        ctx.fillStyle = '#0b132b';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        for (let i = 0; i < 7; i++) {
          ctx.fillStyle = i % 2 === 0 ? '#ff2a85' : '#00f5d4';
          const x = (playerX + tick * 14 + i * 130) % (canvas.width - 90);
          const y = 90 + ((tick * 7 + i * 75) % (canvas.height - 180));
          ctx.fillRect(x, y, 88, 68);
        }
        ctx.fillStyle = '#fde047';
        ctx.fillRect(120 + dragHits * 12, 520, 240, 36);
        document.getElementById('scoreVal').textContent = String(tick + dragHits);
      }
      requestAnimationFrame(loop);
    }
    requestAnimationFrame(loop);
  </script>
</body>
</html>
"""

BROKEN_TETRIS_RAF_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <style>
    html, body { margin: 0; background: #0f172a; }
    canvas { display: block; width: 100vw; height: 100vh; }
  </style>
</head>
<body>
  <canvas id="board" width="1024" height="640"></canvas>
  <script>
    const canvas = document.getElementById('board');
    const ctx = canvas.getContext('2d');
    let activePiece = undefined;
    let frame = 0;

    function drawPiece(piece) {
      const rows = piece.matrix.length;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < piece.matrix[r].length; c++) {
          if (piece.matrix[r][c]) {
            ctx.fillStyle = '#38bdf8';
            ctx.fillRect(260 + c * 48, 120 + ((frame * 6 + r * 48) % 420), 44, 44);
          }
        }
      }
    }

    function gameLoop() {
      frame += 1;
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = '#f43f5e';
      ctx.fillRect(80, 80, 140, 420);
      drawPiece(activePiece);
      requestAnimationFrame(gameLoop);
    }
    requestAnimationFrame(gameLoop);
  </script>
</body>
</html>
"""


def test_three_url_classifier():
    assert _is_classic_three_bundle_url("https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js")
    assert _is_classic_three_bundle_url("https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.js?ver=1")
    assert not _is_classic_three_bundle_url("https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js")
    assert not _is_classic_three_bundle_url(
        "https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/controls/OrbitControls.js"
    )
    assert not _is_classic_three_bundle_url(
        "https://unpkg.com/three@0.160.0/addons/postprocessing/EffectComposer.js"
    )


def test_apply_surgical_blocks_exact_and_whitespace_tolerant():
    source = (
        "<!DOCTYPE html>\n"
        "<html>\n"
        "<body>\n"
        "  <script>\n"
        "    function stepGame() {\n"
        "        const speed = config.missingSpeed;\n"
        "\n"
        "        renderScene(speed);\n"
        "    }\n"
        "  </script>\n"
        "</body>\n"
        "</html>\n"
    )

    # 1. Exact match
    exact_patch = (
        "<<<<<<< SEARCH\n"
        "        const speed = config.missingSpeed;\n"
        "=======\n"
        "        const speed = 4.5;\n"
        ">>>>>>> REPLACE"
    )
    updated_exact, count_exact = apply_surgical_blocks(source, exact_patch)
    assert count_exact == 1
    assert "const speed = 4.5;" in updated_exact
    assert "missingSpeed" not in updated_exact

    # 2. Stripped-line whitespace-tolerant match (different indentation + omitted blank line)
    ws_patch = (
        "Diagnosis: replace stepGame body.\n"
        "<<<<<<< SEARCH\n"
        "  function stepGame() {\n"
        "    const speed = config.missingSpeed;\n"
        "    renderScene(speed);\n"
        "  }\n"
        "=======\n"
        "    function stepGame() {\n"
        "        const speed = 8.0;\n"
        "        renderScene(speed);\n"
        "    }\n"
        ">>>>>>> REPLACE\n"
    )
    updated_ws, count_ws = apply_surgical_blocks(source, ws_patch)
    assert count_ws == 1
    assert "const speed = 8.0;" in updated_ws
    assert "</html>" in updated_ws

    # 3. Complete valid <!DOCTYPE html>...</html> fallback ONLY when no blocks are present
    full_replacement = (
        "```html\n<!DOCTYPE html><html><head><style>body{background:#111;}</style></head>"
        "<body><script>const ok = 1;</script></body></html>\n```"
    )
    updated_full, count_full = apply_surgical_blocks(source, full_replacement)
    assert count_full == 1
    assert "const ok = 1;" in updated_full

    # Truncated HTML without closing </html> must be rejected
    truncated_html = "<!DOCTYPE html><html><body><script>const x = 1;"
    unchanged, count_trunc = apply_surgical_blocks(source, truncated_html)
    assert count_trunc == 0
    assert unchanged == source


def test_interactive_playtest_animated_canvas_with_start_button():
    report: PlaytestReport = asyncio.run(interactive_playtest(ANIMATED_START_GAME_HTML, timeout_sec=12.0))
    assert report.error == "", f"Unexpected playtest error: {report.error}"
    assert report.ok is True
    assert report.is_blank is False
    assert report.frame_delta > 0.5, f"Expected animation/start delta > 0.5, got {report.frame_delta}"
    assert report.color_std > 4.5
    assert report.hud_overlap_ratio == 0.0, f"Expected hidden start overlay -> 0 overlap, got {report.hud_overlap_ratio}"
    assert report.console_errors == []
    assert report.page_errors == []
    assert len(report.frame_t0_b64) > 200
    assert len(report.frame_t1_b64) > 200


def test_interactive_playtest_local_threejs_intercept():
    three_html = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <style>html, body { margin: 0; background: #0a0f1d; }</style>
  <script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
</head>
<body>
  <canvas id="c" width="1024" height="640"></canvas>
  <script>
    if (typeof THREE === 'undefined' || !THREE.Scene) {
      throw new Error('THREE bundle was not intercepted locally');
    }
    const v = new THREE.Vector3(1, 2, 3);
    const canvas = document.getElementById('c');
    const ctx = canvas.getContext('2d');
    let t = 0;
    function anim() {
      t += 1;
      ctx.fillStyle = '#0a0f1d';
      ctx.fillRect(0, 0, 1024, 640);
      ctx.fillStyle = '#38bdf8';
      ctx.fillRect(100 + (t * 10) % 600, 180, 220 * v.x, 180);
      requestAnimationFrame(anim);
    }
    requestAnimationFrame(anim);
  </script>
</body>
</html>"""
    report = asyncio.run(interactive_playtest(three_html, timeout_sec=12.0))
    assert report.ok is True, f"Three.js offline intercept failed: {report}"
    assert report.page_errors == []
    assert report.console_errors == []
    assert report.frame_delta > 0.0


def test_interactive_playtest_catches_raf_typeerror():
    report = asyncio.run(interactive_playtest(BROKEN_TETRIS_RAF_HTML, timeout_sec=10.0))
    assert report.ok is False
    assert len(report.page_errors) >= 1
    joined_errors = " | ".join(report.page_errors)
    assert "TypeError" in joined_errors or "matrix" in joined_errors


def test_interactive_playtest_detects_hud_overlap():
    stuck_overlay_html = """<!DOCTYPE html>
<html>
<head>
  <style>
    html, body { margin: 0; background: #111827; }
    canvas { display: block; width: 100vw; height: 100vh; }
    #stuckModal {
      position: fixed; inset: 10% 15%;
      background: rgba(15, 23, 42, 0.95); color: #fff; z-index: 20;
    }
  </style>
</head>
<body>
  <div id="stuckModal"><h2>PAUSED OVERLAY COVERING GAMEPLAY</h2></div>
  <canvas id="c" width="1024" height="640"></canvas>
  <script>
    const ctx = document.getElementById('c').getContext('2d');
    ctx.fillStyle = '#10b981';
    ctx.fillRect(40, 40, 940, 560);
  </script>
</body>
</html>"""
    report = asyncio.run(interactive_playtest(stuck_overlay_html, timeout_sec=10.0))
    assert report.hud_overlap_ratio > 0.5, f"Expected high HUD occlusion, got {report.hud_overlap_ratio}"


def test_harness_step_already_healthy_spends_zero_llm_calls():
    calls = 0

    async def fail_if_called(_payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        raise AssertionError("backend_chat must NOT be called when artifact is healthy in auto_fix mode")

    result = asyncio.run(
        run_harness_step(
            fail_if_called,
            "mock-model",
            ANIMATED_START_GAME_HTML,
            prompt="Neon arcade paddle game",
            mode="auto_fix",
        )
    )
    assert calls == 0
    assert result["ok"] is True
    assert result["changed"] is False
    assert result["action"] == "already_healthy"
    assert result["code"] == ANIMATED_START_GAME_HTML
    assert result["usage"]["total_tokens"] == 0
    assert result["playtest"]["ok"] is True
    assert result["playtest"]["frame_delta"] > 0.0


def test_harness_step_runtime_repair_fixes_broken_script():
    observed_prompts: list[str] = []

    async def mock_repair_chat(payload: dict[str, Any]) -> dict[str, Any]:
        user_msg = str(payload["messages"][-1]["content"])
        observed_prompts.append(user_msg)
        patch = (
            "Root cause: activePiece is undefined on startup before spawning a tetromino.\n"
            "<<<<<<< SEARCH\n"
            "    let activePiece = undefined;\n"
            "=======\n"
            "    let activePiece = { matrix: [[1, 1, 1], [0, 1, 0]] };\n"
            ">>>>>>> REPLACE"
        )
        return {
            "choices": [{"message": {"content": patch}}],
            "usage": {"prompt_tokens": 310, "completion_tokens": 65, "total_tokens": 375},
        }

    result = asyncio.run(
        run_harness_step(
            mock_repair_chat,
            "mock-model",
            BROKEN_TETRIS_RAF_HTML,
            prompt="Tetris falling blocks canvas",
            mode="auto_fix",
        )
    )
    assert len(observed_prompts) == 1
    assert "TypeError" in observed_prompts[0] or "matrix" in observed_prompts[0]
    assert result["ok"] is True
    assert result["changed"] is True
    assert result["action"] == "runtime_repair"
    assert "matrix: [[1, 1, 1]" in result["code"]
    assert result["playtest"]["page_errors"] == []
    assert result["playtest"]["frame_delta"] > 0.0
    assert result["usage"]["total_tokens"] == 375


def test_harness_step_visual_polish_monotonic_gate_rejects_broken_patch():
    async def mock_bad_polish_chat(_payload: dict[str, Any]) -> dict[str, Any]:
        bad_patch = (
            "1. Add bloom glow\n2. Refine score pill\n3. Boost contrast\n"
            "<<<<<<< SEARCH\n"
            "      if (running) {\n"
            "=======\n"
            "      if (running) {\n"
            "        nonExistentShaderPass.renderUndefined();\n"
            ">>>>>>> REPLACE"
        )
        return {
            "choices": [{"message": {"content": bad_patch}}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 90, "total_tokens": 590},
        }

    result = asyncio.run(
        run_harness_step(
            mock_bad_polish_chat,
            "mock-model",
            ANIMATED_START_GAME_HTML,
            prompt="Neon arcade paddle game",
            mode="polish",
        )
    )
    assert result["ok"] is True
    assert result["changed"] is False
    assert result["action"] == "kept_original"
    assert result["code"] == ANIMATED_START_GAME_HTML
    assert "nonExistentShaderPass" not in result["code"]
    assert result["playtest"]["ok"] is True


def test_harness_step_visual_polish_promotes_verified_improvement():
    call_idx = 0

    async def mock_good_polish_and_judge(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal call_idx
        call_idx += 1
        sys_txt = str(payload["messages"][0]["content"])
        if "judging two rendered web/SVG candidates" in sys_txt:
            user_blocks = payload["messages"][1]["content"]
            cand_a_header = str(user_blocks[0]["text"])
            # Vote for the polished candidate (which contains '#fbbf24' gold accent) regardless of A/B slot!
            choice = "A" if "#fbbf24" in cand_a_header else "B"
            return {
                "choices": [{"message": {"content": choice}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 4, "total_tokens": 124},
            }
        good_patch = (
            "1. Upgrade palette contrast with warm gold rim highlight\n"
            "2. Widen paddle bar\n"
            "3. Enhance visual clarity\n"
            "<<<<<<< SEARCH\n"
            "        ctx.fillStyle = '#fde047';\n"
            "=======\n"
            "        ctx.fillStyle = '#fbbf24';\n"
            ">>>>>>> REPLACE"
        )
        return {
            "choices": [{"message": {"content": good_patch}}],
            "usage": {"prompt_tokens": 480, "completion_tokens": 80, "total_tokens": 560},
        }

    result = asyncio.run(
        run_harness_step(
            mock_good_polish_and_judge,
            "mock-model",
            ANIMATED_START_GAME_HTML,
            prompt="Neon arcade paddle game",
            mode="auto_polish",
        )
    )
    assert result["ok"] is True
    assert result["changed"] is True
    assert result["action"] == "visual_polish"
    assert "#fbbf24" in result["code"]
    assert call_idx == 3  # 1 polish call + 2 symmetric Vision judge calls
def test_harness_step_handles_missing_usage_dict():
    async def mock_no_usage_chat(_payload: dict[str, Any]) -> dict[str, Any]:
        patch = (
            "<<<<<<< SEARCH\n"
            "    let activePiece = undefined;\n"
            "=======\n"
            "    let activePiece = { matrix: [[1, 1], [1, 1]] };\n"
            ">>>>>>> REPLACE"
        )
        return {"choices": [{"message": {"content": patch}}]}

    result = asyncio.run(
        run_harness_step(
            mock_no_usage_chat,
            "mock-model",
            BROKEN_TETRIS_RAF_HTML,
            prompt="Tetris",
            mode="auto_fix",
        )
    )
    assert result["ok"] is True
    assert result["changed"] is True
    assert result["action"] == "runtime_repair"
    assert result["usage"]["total_tokens"] == 0


def test_bench_web_paths_ab_dry_run_tournament(tmp_path: Path):
    scripts_dir = ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import bench_web_paths_ab

    out_dir = tmp_path / "web_paths_ab"
    args = bench_web_paths_ab.parse_args(
        [
            "--cases",
            "pagoda",
            "--paths",
            "baseline,path3",
            "--out",
            str(out_dir),
            "--dry-run",
            "--quiet",
        ]
    )
    summary = asyncio.run(bench_web_paths_ab.async_main(args))
    assert summary["cases"] == ["pagoda"]
    assert summary["paths"] == ["baseline", "path3"]
    assert (out_dir / "summary.json").is_file()
    for p in ("baseline", "path3"):
        assert (out_dir / "pagoda" / p / "index.html").is_file()
        assert (out_dir / "pagoda" / p / "frame_t1.jpg").is_file()
        assert summary["aggregate"][p]["valid_pct"] == 100.0
        assert summary["aggregate"][p]["total_tokens"] > 560
