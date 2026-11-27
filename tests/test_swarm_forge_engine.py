"""Unit tests for scripts/swarm_forge_engine.py (mocked SSE HTTP, no GPU required)."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import swarm_forge_engine as sfe  # noqa: E402


# ---------------------------------------------------------------------------
# Mock SSE Response Helper
# ---------------------------------------------------------------------------

class FakeSSEResponse:
    """Context-manager + line iterator emulating urllib.request.urlopen SSE stream."""

    def __init__(
        self,
        content: str,
        *,
        reasoning: str = "",
        predicted_per_second: float = 215.4,
        draft_n_accepted: int = 84,
        draft_n: int = 100,
        chunk_size: int = 48,
        delay_s: float = 0.0,
    ) -> None:
        lines: list[bytes] = []
        if reasoning:
            for i in range(0, len(reasoning), chunk_size):
                piece = reasoning[i : i + chunk_size]
                chunk = {"choices": [{"delta": {"reasoning_content": piece}}]}
                lines.append(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
        for i in range(0, len(content), chunk_size):
            piece = content[i : i + chunk_size]
            chunk = {"choices": [{"delta": {"content": piece}}]}
            lines.append(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
        final_chunk = {
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": max(12, len(content) // 4)},
            "timings": {
                "predicted_per_second": predicted_per_second,
                "draft_n_accepted": draft_n_accepted,
                "draft_n": draft_n,
            },
        }
        lines.append(f"data: {json.dumps(final_chunk)}\n\n".encode("utf-8"))
        lines.append(b"data: [DONE]\n\n")
        self._lines = lines
        self._delay_s = delay_s

    def __enter__(self) -> "FakeSSEResponse":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def __iter__(self):
        for line in self._lines:
            if self._delay_s > 0:
                time.sleep(self._delay_s)
            yield line


def parse_swarm_events(stdout_text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in stdout_text.splitlines():
        if line.startswith("SWARM_EVENT "):
            events.append(json.loads(line[len("SWARM_EVENT ") :]))
    return events


# ---------------------------------------------------------------------------
# 1. Engine Request Contract & Concurrency Rules
# ---------------------------------------------------------------------------

def test_engine_request_contracts() -> None:
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]

    # Splash Wave 1
    p1, b1 = sfe.build_chat_payload(
        engine="splash", model="inkling-2-mini-nvfp4", messages=msgs, wave=1, plan_thinking_budget=1536
    )
    assert p1["stream"] is True
    assert p1["stream_options"] == {"include_usage": True}
    assert p1["thinking_token_budget"] == 1536
    assert p1["reasoning_effort"] == "high"
    assert p1["chat_template_kwargs"] == {"enable_thinking": True}
    assert p1["temperature"] == 0.0
    assert b1 == 1536

    # Splash Wave 2 & 3
    for w in (2, 3):
        pw, bw = sfe.build_chat_payload(
            engine="splash", model="inkling-2-mini-nvfp4", messages=msgs, wave=w, temperature=0.0
        )
        assert pw["thinking_token_budget"] == 0
        assert pw["reasoning_effort"] == "low"
        assert pw["chat_template_kwargs"] == {"enable_thinking": True}
        assert pw["temperature"] == 0.0
        assert bw == 0

    # Strata Wave 1 & 2
    ps1, _ = sfe.build_chat_payload(
        engine="strata", model="inkling-2-mini-sq20", messages=msgs, wave=1, plan_thinking_budget=1024
    )
    assert ps1["reasoning_budget_tokens"] == 1024
    assert ps1["chat_template_kwargs"] == {"enable_thinking": True}

    ps2, _ = sfe.build_chat_payload(engine="strata", model="inkling-2-mini-sq20", messages=msgs, wave=2)
    assert ps2["reasoning_budget_tokens"] == 0
    assert ps2["reasoning_effort"] == "none"
    assert ps2["chat_template_kwargs"] == {"enable_thinking": True}

    # Kapitsa Wave 1 & 2
    pk1, _ = sfe.build_chat_payload(engine="kapitsa", model="clover-turbo", messages=msgs, wave=1)
    assert pk1["enable_thinking"] is True
    assert pk1["chat_template_kwargs"] == {"enable_thinking": True}

    pk2, _ = sfe.build_chat_payload(engine="kapitsa", model="clover-turbo", messages=msgs, wave=2)
    assert pk2["enable_thinking"] is False
    assert pk2["chat_template_kwargs"] == {"enable_thinking": False}
    assert pk2["temperature"] == 0.0


def test_strata_inkling_lane_cap() -> None:
    assert sfe.effective_max_lanes("strata", "Inkling-2-Mini-SQ20", 8) == 1
    assert sfe.effective_max_lanes("strata", "qwen3-coder", 8) == 8
    assert sfe.effective_max_lanes("splash", "Inkling-2-Mini-NVFP4", 8) == 8


# ---------------------------------------------------------------------------
# 2. Surgical Repair & Extraction Guardrails
# ---------------------------------------------------------------------------

def test_surgical_repair_and_non_corruption() -> None:
    original = "function add(a, b) {\n  return a - b;\n}\n"

    # Valid SEARCH/REPLACE
    patch = "<<<<<<< SEARCH\n  return a - b;\n=======\n  return a + b;\n>>>>>>> REPLACE"
    updated, strat = sfe.apply_surgical_repair(original, patch)
    assert strat == "search_replace"
    assert "return a + b;" in updated

    # Unmatched SEARCH/REPLACE with raw markers must NOT corrupt original
    bad_patch = "<<<<<<< SEARCH\n  NON_EXISTENT\n=======\n  return 0;\n>>>>>>> REPLACE"
    kept, strat2 = sfe.apply_surgical_repair(original, bad_patch)
    assert strat2 == "unchanged"
    assert kept == original
    assert "<<<<<<< SEARCH" not in kept

    # Full file fallback when clean code is returned
    full_fix = "```js\nfunction add(a, b) {\n  return a + b;\n}\n```"
    replaced, strat3 = sfe.apply_surgical_repair(original, full_fix)
    assert strat3 == "full_replace"
    assert "return a + b;" in replaced


# ---------------------------------------------------------------------------
# 3. Games Mode E2E (with Syntax Error -> Parallel Surgical Repair!)
# ---------------------------------------------------------------------------

def test_games_mode_parallel_build_and_repair(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    captured_wave2_systems: list[str] = []
    lock = threading.Lock()
    broken_once = {"engine": False}

    game_contract = {
        "title": "Neon Asteroids",
        "summary": "Fast neon space shooter",
        "canvas_width": 800,
        "canvas_height": 500,
        "palette": {"bg": "#080c18", "primary": "#38bdf8"},
        "state_schema": {"phase": "title", "score": 0, "lives": 3},
        "controls": {"move": "WASD", "fire": "Space"},
        "modules": [
            {"id": aid, "file": rel, "api": f"window.GAME.{aid}"}
            for aid, _, rel in sfe.GAME_AGENTS
        ],
    }

    def fake_urlopen(req: Any, timeout: float = 300.0) -> FakeSSEResponse:
        body = json.loads(req.data.decode("utf-8"))
        sys_prompt = body["messages"][0]["content"]
        user_prompt = body["messages"][1]["content"]

        if "GameContract JSON" in user_prompt:
            return FakeSSEResponse(
                json.dumps(game_contract),
                reasoning="Planning neon asteroids architecture...",
                draft_n_accepted=90,
                draft_n=100,
            )

        if "SURGICAL REPAIR" in user_prompt:
            repair_patch = (
                "<<<<<<< SEARCH\n"
                "  function step(dt { return dt; }\n"
                "=======\n"
                "  function step(dt) { return dt; }\n"
                ">>>>>>> REPLACE"
            )
            return FakeSSEResponse(repair_patch, draft_n_accepted=88, draft_n=100)

        if user_prompt == "ACK":
            return FakeSSEResponse("OK")

        with lock:
            captured_wave2_systems.append(sys_prompt)

        if "shell-hud" in user_prompt:
            return FakeSSEResponse(
                "body { margin: 0; background: #080c18; color: #fff; }\n"
                "/* === HUD_HTML === */\n"
                "<div id='hud'><span id='hud-score'>0</span></div><canvas id='game-canvas' width='800' height='500'></canvas>\n"
            )
        if "engine-physics" in user_prompt:
            if not broken_once["engine"]:
                broken_once["engine"] = True
                # Intentional JS syntax error to exercise Wave 3 repair
                return FakeSSEResponse(
                    "(function(){\n"
                    "  window.GAME = window.GAME || {};\n"
                    "  function step(dt { return dt; }\n"
                    "  window.GAME.engine = { step: step };\n"
                    "})();\n"
                )
        # Valid JS for all other modules
        mod_name = "module"
        for aid, _, _ in sfe.GAME_AGENTS:
            if aid in user_prompt:
                mod_name = aid.replace("-", "_")
                break
        js = (
            "(function(){\n"
            "  window.GAME = window.GAME || {};\n"
            f"  window.GAME.{mod_name} = {{ ready: true }};\n"
            "  window.__GAME_QA__ = function(){ return { ok: true }; };\n"
            "})();\n"
        )
        return FakeSSEResponse(js, delay_s=0.01, draft_n_accepted=80, draft_n=100)

    out_dir = tmp_path / "games_out"
    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        engine = sfe.SwarmForgeEngine(
            mode="games",
            objective="Build a neon asteroids arcade shooter",
            endpoint="http://127.0.0.1:8050",
            model="inkling-2-mini-nvfp4",
            engine="splash",
            max_lanes=8,
            out_dir=out_dir,
            tick_interval_s=0.05,
            enable_playwright=False,
        )
        report = engine.run()

    # Shared byte-identical prefix across all 6 Wave 2 workers
    assert len(captured_wave2_systems) == 6
    assert len(set(captured_wave2_systems)) == 1

    # Output files & standalone index.html
    index_html = out_dir / "project" / "index.html"
    assert index_html.is_file()
    html_text = index_html.read_text(encoding="utf-8")
    assert 'type="module"' not in html_text
    assert "window.GAME = window.GAME || {};" in html_text
    assert "function step(dt) { return dt; }" in html_text
    assert report["preview_path"] == str(index_html)
    assert report["status"] == "ok"
    assert report["dflash_accept_pct"] is not None
    assert 80.0 <= report["dflash_accept_pct"] <= 95.0

    # Verify report.json contract (per #103)
    report_disk = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    for key in (
        "run_id", "mode", "objective", "model", "engine", "status", "started_at",
        "elapsed_s", "total_tokens", "aggregate_tok_s", "peak_tok_s",
        "dflash_accept_pct", "checks_passed", "checks_total", "preview_path",
        "project_dir", "agents", "checks", "files", "sparkline",
    ):
        assert key in report_disk, f"Missing report.json key: {key}"
    assert len(report_disk["sparkline"]) >= 1

    # Verify NDJSON SWARM_EVENT stream
    events = parse_swarm_events(capsys.readouterr().out)
    types = {e["event"] for e in events}
    expected_types = {
        "run_started", "wave_started", "agent_started", "agent_delta",
        "agent_done", "telemetry_tick", "check_result", "repair_started",
        "preview_ready", "run_done",
    }
    assert expected_types.issubset(types), f"Missing event types: {expected_types - types}"
    # Verify repair happened for js/engine.js
    repair_ev = next(e for e in events if e["event"] == "repair_started")
    assert repair_ev["round"] == 1
    assert "js/engine.js" in repair_ev["files"]


# ---------------------------------------------------------------------------
# 4. Code Mode E2E (Python + __init__.py + live pytest + repair)
# ---------------------------------------------------------------------------

def test_code_mode_python_pytest_and_repair(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code_contract = {
        "project_name": "calc_kit",
        "summary": "Tiny arithmetic toolkit",
        "language": "python",
        "entry_file": "core/cli.py",
        "components": [
            {"id": "c1", "role": "Math Ops", "file": "core/math_ops.py", "purpose": "Basic math", "exports_contract": "add(a, b), mul(a, b)"},
            {"id": "c2", "role": "CLI", "file": "core/cli.py", "purpose": "CLI entry", "exports_contract": "main() -> int"},
            {"id": "c3", "role": "Tests", "file": "tests/test_app.py", "purpose": "pytest suite", "exports_contract": "test_add, test_mul"},
        ],
    }

    def fake_urlopen(req: Any, timeout: float = 300.0) -> FakeSSEResponse:
        body = json.loads(req.data.decode("utf-8"))
        user_prompt = body["messages"][1]["content"]

        if "CodeContract JSON" in user_prompt:
            return FakeSSEResponse(json.dumps(code_contract))

        if "SURGICAL REPAIR" in user_prompt:
            if "core/math_ops.py" in user_prompt:
                return FakeSSEResponse(
                    "<<<<<<< SEARCH\n"
                    "    return a - b\n"
                    "=======\n"
                    "    return a + b\n"
                    ">>>>>>> REPLACE"
                )
            return FakeSSEResponse("")

        if "core/math_ops.py" in user_prompt:
            # Deliberate logic bug caught by pytest
            return FakeSSEResponse(
                "```python\n"
                "def add(a: int, b: int) -> int:\n"
                "    return a - b\n\n"
                "def mul(a: int, b: int) -> int:\n"
                "    return a * b\n"
                "```\n"
            )
        if "core/cli.py" in user_prompt:
            return FakeSSEResponse(
                "from core.math_ops import add\n\n"
                "def main() -> int:\n"
                "    print(add(2, 3))\n"
                "    return 0\n"
            )
        if "tests/test_app.py" in user_prompt:
            return FakeSSEResponse(
                "from core.math_ops import add, mul\n\n"
                "def test_add() -> None:\n"
                "    assert add(2, 3) == 5\n\n"
                "def test_mul() -> None:\n"
                "    assert mul(3, 4) == 12\n"
            )
        return FakeSSEResponse("pass\n")

    out_dir = tmp_path / "code_out"
    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        engine = sfe.SwarmForgeEngine(
            mode="code",
            objective="Build a tiny Python arithmetic toolkit with tests",
            endpoint="http://127.0.0.1:8050/v1/chat/completions",
            model="inkling-2-mini-nvfp4",
            engine="splash",
            max_lanes=8,
            out_dir=out_dir,
            tick_interval_s=0.05,
        )
        report = engine.run()

    assert (out_dir / "project" / "core" / "__init__.py").is_file()
    assert report["preview_path"] == str(out_dir / "project" / "core" / "cli.py")
    assert report["status"] == "ok"
    assert report["checks_passed"] == report["checks_total"]
    assert report["checks_total"] >= 2

    events = parse_swarm_events(capsys.readouterr().out)
    assert any(e["event"] == "repair_started" for e in events)
    pytest_checks = [e for e in events if e["event"] == "check_result" and e["kind"] == "pytest"]
    assert len(pytest_checks) == 2
    assert pytest_checks[0]["passed"] is False
    assert pytest_checks[1]["passed"] is True


# ---------------------------------------------------------------------------
# 5. HTML Mode E2E (5 Parallel Specialists + Standalone Assembly)
# ---------------------------------------------------------------------------

def test_html_mode_parallel_build(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    design_contract = {
        "title": "Pulse Analytics",
        "summary": "Editorial telemetry landing page",
        "aesthetic": "Dark obsidian glass",
        "palette": {"--bg": "#090d16", "--primary": "#38bdf8"},
        "fonts": {"display": "system-ui"},
        "dom_ids": {"hero_cta": "cta-launch", "chart": "chart-main"},
        "sections": ["Hero", "Bento Grid"],
        "interactions": ["Tab filter"],
    }

    def fake_urlopen(req: Any, timeout: float = 300.0) -> FakeSSEResponse:
        body = json.loads(req.data.decode("utf-8"))
        user_prompt = body["messages"][1]["content"]

        if "DesignContract JSON" in user_prompt:
            return FakeSSEResponse(json.dumps(design_contract))
        if "design-tokens-css" in user_prompt:
            return FakeSSEResponse(":root { --bg: #090d16; --primary: #38bdf8; } body { background: var(--bg); }\n")
        if "hero-nav" in user_prompt:
            return FakeSSEResponse("<header><nav>Pulse</nav><button id='cta-launch'>Launch</button></header>\n")
        if "sections-showcase" in user_prompt:
            return FakeSSEResponse("<section><canvas id='chart-main' width='400' height='200'></canvas></section>\n")
        if "interactive-app" in user_prompt:
            return FakeSSEResponse("(function(){ const b = document.getElementById('cta-launch'); if (b) b.onclick = function(){}; })();\n")
        if "data-visuals" in user_prompt:
            return FakeSSEResponse("(function(){ const c = document.getElementById('chart-main'); if (c) c.dataset.ready = '1'; })();\n")
        return FakeSSEResponse("")

    out_dir = tmp_path / "html_out"
    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        engine = sfe.SwarmForgeEngine(
            mode="html",
            objective="Create a dark glassmorphism analytics landing page",
            endpoint="http://127.0.0.1:8050/v1",
            model="inkling-2-mini-nvfp4",
            engine="splash",
            max_lanes=8,
            out_dir=out_dir,
            tick_interval_s=0.05,
            enable_playwright=False,
        )
        report = engine.run()

    index_path = out_dir / "project" / "index.html"
    assert index_path.is_file()
    content = index_path.read_text(encoding="utf-8")
    assert "Pulse Analytics" in content
    assert "--primary: #38bdf8" in content
    assert "cta-launch" in content
    assert "chart-main" in content
    assert report["preview_path"] == str(index_path)
    assert report["status"] == "ok"

    # 1 creative-director + 5 Wave 2 specialists = 6 agents
    assert len(report["agents"]) == 6
    events = parse_swarm_events(capsys.readouterr().out)
    run_done = next(e for e in events if e["event"] == "run_done")
    assert run_done["status"] == "ok"
    assert run_done["checks_passed"] == run_done["checks_total"]


# ---------------------------------------------------------------------------
# 6. Real Headless Chromium Playtest Verifier (Broken Blank vs Playable)
# ---------------------------------------------------------------------------

def test_playwright_real_game_verifier_blank_vs_playable(tmp_path: Path) -> None:
    import swarm_game_verifier as sgv

    # 1) Broken blank game with stuck overlay -> MUST FAIL and attribute files
    blank_html = tmp_path / "blank.html"
    blank_html.write_text(
        "<!DOCTYPE html><html><body style='margin:0;overflow:hidden;background:#000'>"
        "<canvas id='game-canvas' width='800' height='500'></canvas>"
        "<div id='menu-overlay' class='overlay' style='position:fixed;inset:0;color:#fff'>"
        "<button id='btn-start'>Start Game</button></div>"
        "</body></html>",
        encoding="utf-8",
    )
    blank_res = sgv.verify_game_playwright(blank_html, tmp_path / "qa_blank")
    assert blank_res["playwright_available"] is True
    assert blank_res["passed"] is False
    assert blank_res["gates"]["canvas_non_blank"] is False
    assert blank_res["gates"]["playable_animated_responsive"] is False
    attributed = sgv.attribute_game_failures(
        blank_res, ["styles.css", "hud.html", "js/engine.js", "js/renderer.js", "js/boot.js"]
    )
    assert "js/boot.js" in attributed
    assert "js/renderer.js" in attributed

    # 2) Real playable Canvas2D game -> ALL 4 gates MUST PASS + 4 screenshots
    playable_html = tmp_path / "playable.html"
    playable_html.write_text(
        """<!DOCTYPE html>
<html>
<head>
<style>
  html, body { margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: #050816; }
  canvas { display: block; margin: auto; }
  #menu-overlay { position: fixed; inset: 0; display: flex; align-items: center; justify-content: center; background: rgba(5,8,22,0.85); color: #fff; }
  #menu-overlay.hidden { display: none; }
</style>
</head>
<body>
  <canvas id="game-canvas" width="960" height="600"></canvas>
  <div id="menu-overlay"><button id="btn-start">Start Game</button></div>
  <script>
  (function(){
    window.GAME = window.GAME || {};
    var canvas = document.getElementById('game-canvas');
    var ctx = canvas.getContext('2d');
    var overlay = document.getElementById('menu-overlay');
    var state = { phase: 'title', score: 0, lives: 3, t: 0, player: { x: 480, y: 300 }, keys: {} };
    function start(){ state.phase = 'playing'; overlay.classList.add('hidden'); }
    document.getElementById('btn-start').addEventListener('click', start);
    window.addEventListener('keydown', function(e){
      state.keys[e.code] = true;
      if (state.phase === 'title' && (e.code === 'Enter' || e.code === 'Space')) start();
    });
    window.addEventListener('keyup', function(e){ state.keys[e.code] = false; });
    window.render_game_to_text = function(){
      return JSON.stringify({ phase: state.phase, score: state.score, lives: state.lives, player: { x: Math.round(state.player.x), y: Math.round(state.player.y) }, enemies_count: 3 });
    };
    window.advance_frames = function(inp, frames){
      inp = inp || {};
      var n = frames || 1;
      for (var i = 0; i < n; i++) {
        state.t += 0.05;
        if (state.phase === 'playing') {
          if (inp.right || inp.ArrowRight) state.player.x += 5;
          if (inp.left || inp.ArrowLeft) state.player.x -= 5;
          state.score += 1;
        }
      }
      return window.render_game_to_text();
    };
    window.__GAME_QA__ = function(){ return JSON.parse(window.render_game_to_text()); };
    function loop(){
      state.t += 0.05;
      if (state.phase === 'playing') {
        if (state.keys['ArrowRight'] || state.keys['KeyD']) state.player.x += 5;
        if (state.keys['ArrowLeft'] || state.keys['KeyA']) state.player.x -= 5;
        if (state.keys['ArrowUp'] || state.keys['KeyW']) state.player.y -= 5;
        if (state.keys['ArrowDown'] || state.keys['KeyS']) state.player.y += 5;
        state.score += 1;
      }
      var grad = ctx.createLinearGradient(0, 0, 960, 600);
      grad.addColorStop(0, '#09112b');
      grad.addColorStop(1, '#1d0b36');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, 960, 600);
      // Animated enemy orb
      ctx.fillStyle = '#ff2d95';
      ctx.beginPath();
      ctx.arc(480 + Math.sin(state.t * 2) * 260, 140 + Math.cos(state.t * 3) * 60, 28, 0, Math.PI * 2);
      ctx.fill();
      // Player ship
      ctx.fillStyle = '#00f0ff';
      ctx.fillRect(state.player.x - 22, state.player.y - 22, 44, 44);
      requestAnimationFrame(loop);
    }
    requestAnimationFrame(loop);
  })();
  </script>
</body>
</html>""",
        encoding="utf-8",
    )
    ok_res = sgv.verify_game_playwright(playable_html, tmp_path / "qa_playable")
    assert ok_res["playwright_available"] is True
    assert ok_res["passed"] is True, f"Expected playable game to pass: {ok_res['failures']}"
    assert all(ok_res["gates"].values())
    assert ok_res["actor_travel"] > 5.0
    assert ok_res["live_motion_diff"] > 0.0008
    assert ok_res["animated"] is True
    assert ok_res["advance_present"] is True
    assert len(ok_res["bridge_trace"]) == 5
    assert len(ok_res["screenshots"]) == 4

    # 3) HTML verifier with distilled ARIA snapshot & interactive click smoke
    landing_html = tmp_path / "landing.html"
    landing_html.write_text(
        "<!DOCTYPE html><html><body><header><h1>SwarmForge Studio</h1></header>"
        "<main><p>Ultra-fast parallel multi-lane agentic development on local Apple Silicon GPUs.</p>"
        "<button id='btn-tab' onclick=\"document.getElementById('out').textContent='Active'\">Launch Demo</button>"
        "<div id='out'>Idle</div></main></body></html>",
        encoding="utf-8",
    )
    html_res = sgv.verify_html_playwright(landing_html, tmp_path / "qa_html")
    assert html_res["playwright_available"] is True
    assert html_res["passed"] is True, f"HTML verifier failed: {html_res['failures']}"
    assert "Launch Demo" in html_res["aria_snapshot"]
    assert "Launch Demo" in html_res["clicked_controls"]


# ---------------------------------------------------------------------------
# 7. SwarmForge v2 Coordinator + Tool-Calling Specialists + Custom Acceptance
# ---------------------------------------------------------------------------

def test_agentic_v2_coordinator_tools_board_and_custom_acceptance(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import swarm_acceptance_runner as sar
    import swarm_agentic_runtime as sar_rt

    # 1) Custom Coordinator-authored Playwright scenario runner (Pinball-like non-shooter!)
    pinball_html = tmp_path / "pinball.html"
    pinball_html.write_text(
        """<!DOCTYPE html><html><body style="margin:0;overflow:hidden;background:#050816">
        <canvas id="game-canvas" width="600" height="700"></canvas>
        <div id="menu-overlay"><button id="btn-start">PLAY</button></div>
        <script>
        window.GAME = { engine: { state: { phase: 'title', ball: { x: 300, y: 600, vy: 0 }, leftFlipperUp: false } } };
        document.getElementById('btn-start').onclick = function(){
            window.GAME.engine.state.phase = 'playing';
            document.getElementById('menu-overlay').style.display = 'none';
        };
        window.addEventListener('keydown', function(e){
            if (e.code === 'Space') window.GAME.engine.state.ball.vy = -420;
            if (e.code === 'KeyZ') window.GAME.engine.state.leftFlipperUp = true;
        });
        </script></body></html>""",
        encoding="utf-8",
    )
    sc_results = sar.run_custom_playwright_scenarios(
        pinball_html,
        [
            {
                "id": "launch_ball",
                "description": "Space launches pinball upward",
                "actions": [{"type": "click_start"}, {"type": "key_hold", "key": "Space", "ms": 120}],
                "assert_js": "state.phase === 'playing' && state.ball.vy < 0",
            },
            {
                "id": "left_flipper",
                "description": "KeyZ actuates left flipper",
                "actions": [{"type": "click_start"}, {"type": "key_hold", "key": "KeyZ", "ms": 120}],
                "assert_js": "state.leftFlipperUp === true",
            },
        ],
        mode="games",
    )
    assert len(sc_results) == 2
    assert all(r["passed"] for r in sc_results), f"Custom scenarios failed: {sc_results}"

    # 2) Full Coordinator + multi-turn tool_calls + SwarmBoard test (mocked SSE tool_calls)
    class FakeToolSSEResponse:
        def __init__(self, content: str = "", tool_calls: list[dict[str, Any]] | None = None) -> None:
            lines: list[bytes] = []
            if content:
                c = {"choices": [{"delta": {"content": content}}]}
                lines.append(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
            if tool_calls:
                c = {"choices": [{"delta": {"tool_calls": tool_calls}}]}
                lines.append(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
            fin = {"choices": [{"delta": {}, "finish_reason": "tool_calls" if tool_calls else "stop"}], "usage": {"completion_tokens": 20}}
            lines.append(f"data: {json.dumps(fin)}\n\n".encode("utf-8"))
            lines.append(b"data: [DONE]\n\n")
            self._lines = lines

        def __enter__(self) -> "FakeToolSSEResponse":
            return self

        def __exit__(self, *args: Any) -> None:
            pass

        def __iter__(self) -> Any:
            return iter(self._lines)

        def read(self) -> bytes:
            return b'{"choices":[{"message":{"content":"OK"}}]}'

    def fake_urlopen(req: Any, timeout: float = 300.0) -> FakeToolSSEResponse:
        body = json.loads(req.data.decode("utf-8"))
        msgs = body["messages"]
        last = msgs[-1]
        if last["role"] == "user" and last["content"] == "ACK":
            return FakeToolSSEResponse("OK")
        if last["role"] == "user" and "coordinator plan + acceptance_spec" in last["content"]:
            plan = {
                "contract": {
                    "project_name": "mini_kit",
                    "summary": "Tiny adder",
                    "language": "python",
                    "entry_file": "pkg/calc.py",
                    "components": [
                        {"id": "calc", "role": "Calc", "file": "pkg/calc.py", "purpose": "add", "exports_contract": "add(a, b)"},
                        {"id": "tests", "role": "Tests", "file": "tests/test_calc.py", "purpose": "test", "exports_contract": "test_add"},
                    ],
                },
                "acceptance_spec": {
                    "acceptance_tests": [{"id": "t1", "description": "add(2, 3) == 5"}]
                },
            }
            return FakeToolSSEResponse(content=json.dumps(plan))
        # Specialist tool-calling turns
        if last["role"] == "user":
            if "pkg/calc.py" in last["content"]:
                return FakeToolSSEResponse(
                    tool_calls=[
                        {"index": 0, "id": "c1", "function": {"name": "write_file", "arguments": json.dumps({"path": "pkg/calc.py", "content": "def add(a: int, b: int) -> int:\n    return a + b\n"})}},
                        {"index": 1, "id": "c2", "function": {"name": "post_board", "arguments": json.dumps({"message": "Exported add(a, b) in pkg/calc.py"})}},
                    ]
                )
            if "tests/test_calc.py" in last["content"]:
                return FakeToolSSEResponse(
                    tool_calls=[
                        {"index": 0, "id": "c3", "function": {"name": "write_file", "arguments": json.dumps({"path": "tests/test_calc.py", "content": "from pkg.calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"})}},
                    ]
                )
        if last["role"] == "tool":
            return FakeToolSSEResponse(
                tool_calls=[
                    {"index": 0, "id": "cf", "function": {"name": "finish", "arguments": json.dumps({"summary": "Implemented and verified"})}},
                ]
            )
        return FakeToolSSEResponse("Done")

    out_dir = tmp_path / "agentic_code"
    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        orch = sar_rt.SwarmAgenticOrchestrator(
            mode="code",
            objective="Build tiny adder with pytest",
            endpoint="http://127.0.0.1:8050",
            model="thinkingmachines/Inkling-2-Mini",
            engine="splash",
            max_lanes=4,
            out_dir=out_dir,
            tick_interval_s=0.05,
            enable_playwright=False,
        )
        rep = orch.run()

    assert rep["agentic_v2"] is True
    assert rep["status"] == "ok"
    assert (out_dir / "board.jsonl").is_file()
    assert (out_dir / "qa/acceptance_spec.json").is_file()
    assert len(rep["board_messages"]) >= 4
    events = parse_swarm_events(capsys.readouterr().out)
    ev_types = {e["event"] for e in events}
    assert {"board_message", "tool_call", "acceptance_spec", "run_done"}.issubset(ev_types)


def test_game_logic_validator_headless_node_sim(tmp_path: Path) -> None:
    """Verify WorkspaceToolBox.run_logic_sim executes real game physics/logic in headless Node.js."""
    import swarm_agentic_runtime as sar_rt

    proj = tmp_path / "project"
    (proj / "js").mkdir(parents=True)
    (proj / "js/audio.js").write_text("window.GAME = window.GAME || {}; window.GAME.audio = { init(){}, playSfx(){} };\n", encoding="utf-8")
    (proj / "js/entities.js").write_text(
        "window.GAME = window.GAME || {};\n"
        "window.GAME.entities = { update(st, dt, inp) { if (inp && inp.fire) { st.score += 100; st.ball.y -= 20; } } };\n",
        encoding="utf-8",
    )
    (proj / "js/engine.js").write_text(
        "window.GAME = window.GAME || {};\n"
        "window.GAME.engine = {\n"
        "  state: { phase: 'menu', score: 0, ball: { x: 240, y: 600 } },\n"
        "  start() { this.state.phase = 'playing'; },\n"
        "  step(dt, inp) { if (this.state.phase === 'playing') window.GAME.entities.update(this.state, dt, inp); }\n"
        "};\n",
        encoding="utf-8",
    )
    board = sar_rt.SwarmBoard(tmp_path / "board.jsonl")
    tb = sar_rt.WorkspaceToolBox(
        out_dir=tmp_path,
        project_dir=proj,
        mode="games",
        board=board,
        file_owners={},
        file_passed={},
    )
    out = tb.run_logic_sim(
        "GAME.engine.start();"
        "for (let i = 0; i < 5; i++) GAME.engine.step(1/60, { fire: true });"
        "if (GAME.engine.state.score !== 500) throw new Error('expected score 500');"
        "console.log(JSON.stringify({ ok: true, score: GAME.engine.state.score, y: GAME.engine.state.ball.y }));"
    )
    assert out.startswith("EXIT=0"), out
    assert '"score":500' in out and '"y":500' in out

    # Also verify broken logic throws cleanly and returns non-zero exit
    bad = tb.run_logic_sim("GAME.engine.start(); if (GAME.engine.state.score === 0) throw new Error('STUCK_AT_ZERO');")
    assert bad.startswith("EXIT=3") and "STUCK_AT_ZERO" in bad


def test_shared_memory_and_procedural_bank(tmp_path: Path) -> None:
    """Verify SwarmSharedMemory ground-truth indexing, instant mismatch alerts, versioning, and ProceduralMemoryBank."""
    import swarm_shared_memory as ssm

    mem = ssm.SwarmSharedMemory(tmp_path / "memory.json")
    # 1. Index engine exporting `start` and `step`
    w1 = mem.index_written_file(
        rel_path="js/engine.js",
        content=(
            "window.GAME = window.GAME || {};\n"
            "window.GAME.engine = { start() {}, step(dt) {}, loadLevel(i) {} };\n"
        ),
        author="engine-physics",
    )
    assert w1 == []

    # 2. Sibling boot calls missing `GAME.engine.resetAll()` -> instant CONTRACT MISMATCH warning!
    w2 = mem.index_written_file(
        rel_path="js/boot.js",
        content=(
            "window.GAME = window.GAME || {};\n"
            "window.GAME.boot = function() { GAME.engine.start(); GAME.engine.resetAll(); };\n"
        ),
        author="boot-controls",
    )
    assert any("resetAll" in w and "CONTRACT MISMATCH" in w for w in w2), w2

    # 3. DOM extraction & query
    mem.index_written_file(
        rel_path="hud.html",
        content="<div id='menu-overlay'><button id='btn-start'>PLAY</button></div><canvas id='game-canvas'></canvas>",
        author="shell-hud",
    )
    snap = mem.query("symbols", "engine")
    assert "loadLevel" in snap
    delta = mem.render_reopen_delta()
    assert "GAME.engine" in delta and "btn-start" in delta
    assert (tmp_path / "memory.json").is_file()

    # 4. Bug lifecycle & superseding
    mem.put("bugs", "b1", {"msg": "rope stretched"}, author="logic-validator", cycle=1, status="open")
    assert mem.telemetry_summary()["open_bugs"] == 1
    mem.clear_bugs_for_new_cycle(2)
    assert mem.telemetry_summary()["open_bugs"] == 0

    # 5. ProceduralMemoryBank retrieval & consolidation
    bank = ssm.ProceduralMemoryBank(tmp_path / "bank.json")
    rope_rules = bank.retrieve("games", "Build a Cut the Rope clone with 15 puzzle levels and candy physics", top_k=4)
    assert any(r["id"] == "proc-rope-verlet-puzzle" for r in rope_rules)
    slug_rules = bank.retrieve("games", "Build a 2D Metal Slug run and gun arcade with bosses and grenades", top_k=4)
    assert any(r["id"] == "proc-run-and-gun-metal-slug" for r in slug_rules)
    added = bank.consolidate_lesson(tags=["games", "rope"], rule="Always clamp Verlet dt to <= 1/60s", source_run="test-1")
    assert added is True
    assert bank.consolidate_lesson(tags=["games", "rope"], rule="Always clamp Verlet dt to <= 1/60s", source_run="test-2") is False


def test_threejs_3d_bundling_and_webgl_verifier(tmp_path: Path) -> None:
    """Verify 3D Three.js detection, offline three.min.js bundling, 3D procedural memory, and 3D (x,y,z) travel."""
    import swarm_game_verifier as sgv
    import swarm_shared_memory as ssm

    assert sfe.is_3d_game_request("Build a 3D Wipeout racer with Three.js") is True
    assert sfe.is_3d_game_request("Dungeon isométrico con sensación 3D en Canvas2D") is False
    assert sfe.is_3d_game_request("Build a 2D Metal Slug shooter") is False

    # Procedural bank retrieves 3D rules cleanly
    bank = ssm.ProceduralMemoryBank(tmp_path / "bank3d.json")
    racer_rules = bank.retrieve("games", "Build a 3D Three.js Wipeout anti-grav racer with drift and laps", top_k=5)
    ids = {r["id"] for r in racer_rules}
    assert "proc-threejs-webgl-core" in ids
    assert "proc-3d-racer-wipeout" in ids

    # Assemble a minimal 3D project & verify local three.min.js copy + preserveDrawingBuffer patch
    proj = tmp_path / "proj3d"
    (proj / "js").mkdir(parents=True)
    (proj / "styles.css").write_text("html,body{margin:0;overflow:hidden;background:#091020;}", encoding="utf-8")
    (proj / "js/renderer.js").write_text("window.GAME.renderer={init(c){new THREE.WebGLRenderer({canvas:c});},render(){}};", encoding="utf-8")
    idx = sfe.assemble_game_index_html(proj, {"title": "Test 3D", "renderer": "threejs"}, "", objective="3D Three.js racer")
    html_txt = idx.read_text(encoding="utf-8")
    assert '<script src="three.min.js"></script>' in html_txt
    assert "preserveDrawingBuffer = true" in html_txt
    assert (proj / "three.min.js").is_file()

    # 3D (x, y, z) travel computation along Z axis
    has_c, dist_z = sgv._compute_actor_travel([
        json.dumps({"player": {"x": 0, "y": 1, "z": 0}}),
        json.dumps({"player": {"x": 0, "y": 1, "z": -42.5}}),
    ])
    assert has_c is True and dist_z == 42.5
