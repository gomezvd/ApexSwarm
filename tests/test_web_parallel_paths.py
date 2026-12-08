"""Comprehensive unit tests for `ApexSwarm/inkling_lab/web_parallel_paths.py`."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import inkling_lab  # noqa: E402

_APEX_INKLING_DIR = str(ROOT / "inkling_lab")
if hasattr(inkling_lab, "__path__") and _APEX_INKLING_DIR not in inkling_lab.__path__:
    inkling_lab.__path__.insert(0, _APEX_INKLING_DIR)

from inkling_lab import visual_judge, web_parallel_paths  # noqa: E402
from inkling_lab.routing import validate_web_artifact  # noqa: E402
from inkling_lab.tool_opt import DESIGN_SCHOOL_MARKER  # noqa: E402
from inkling_lab.visual_judge import VisualRenderResult  # noqa: E402
from inkling_lab.web_parallel_paths import (  # noqa: E402
    DOMAIN_CONTRACTS,
    THREE_CLASSIC_CDN_URL,
    assemble_contract_html,
    classify_web_domain,
    default_playtest_and_fix,
    run_path1_visual_grounded,
    run_path2_contract_subagents,
    run_path3_hybrid_sweetspot,
)

TINY_PNG_DATA_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


@dataclass
class FakeRefAsset:
    data_url: str
    prompt: str = ""
    domain: str = ""
    ok: bool = True


def _chat_response(
    content: str,
    *,
    finish_reason: str = "stop",
    prompt_tokens: int = 120,
    completion_tokens: int = 240,
) -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _valid_standalone_html(title: str = "Valid App", marker: str = "CANDIDATE_A") -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>{title}</title>
  <style>
    body {{ margin: 0; background: #0b0f19; color: #f1f5f9; font-family: sans-serif; }}
    .hidden {{ display: none !important; }}
  </style>
</head>
<body>
  <div id="hud">{marker}</div>
  <div id="overlay" class="hidden">Paused</div>
  <canvas id="stage" width="800" height="600"></canvas>
  <script>
    const canvas = document.getElementById("stage");
    const ctx = canvas.getContext("2d");
    let t = 0;
    function tick(now) {{
      t += 0.016;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = "#38bdf8";
      ctx.fillRect(20 + Math.sin(t) * 10, 40, 60, 60);
      requestAnimationFrame(tick);
    }}
    requestAnimationFrame(tick);
  </script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# 1. Domain Classification & Checklists
# ---------------------------------------------------------------------------


class TestClassifyWebDomain:
    @pytest.mark.parametrize(
        ("prompt", "expected"),
        [
            ("Build an interactive Three.js 3D Japanese pagoda diorama with cherry blossoms", "3d_scene"),
            ("Spanish galleon on stormy ocean waves with volumetric lighting", "3d_scene"),
            ("Interactive solar system 3D orrery with OrbitControls", "3d_scene"),
            ("WebGL PBR material studio with custom GLSL fragment shader", "3d_scene"),
            ("Isometric 3D island diorama at sunset", "3d_scene"),
            ("3D space shooter game built with Three.js and bloom", "3d_scene"),
            ("Neon cyberpunk Tetris with ghost piece, hold queue, score, and levels", "game_2d"),
            ("Retro arcade space shooter with boss waves and procedural WebAudio", "game_2d"),
            ("2D platformer with wall jumping, collectibles, and 3 stages", "game_2d"),
            ("Classic Breakout brick breaker with multi-ball powerups", "game_2d"),
            ("Snake and Pong retro dual cabinet", "game_2d"),
            ("Catch falling stars with score, lives, and faster waves", "game_2d"),
            ("Tearable Verlet cloth physics simulator with wind and gravity sliders", "interactive_app"),
            ("Bouncing balls inside a spinning hexagon physics simulation", "interactive_app"),
            ("SaaS revenue analytics dashboard with interactive charts", "interactive_app"),
            ("Scientific graphing calculator and unit converter UI tool", "interactive_app"),
            ("", "interactive_app"),
        ],
    )
    def test_domain_classification(self, prompt: str, expected: str) -> None:
        assert classify_web_domain(prompt) == expected

    def test_domain_contracts_cover_critical_invariants(self) -> None:
        assert set(DOMAIN_CONTRACTS.keys()) == {"3d_scene", "game_2d", "interactive_app"}
        assert "ACESFilmicToneMapping" in DOMAIN_CONTRACTS["3d_scene"]
        assert "OrbitControls" in DOMAIN_CONTRACTS["3d_scene"] and "geometry.center()" in DOMAIN_CONTRACTS["3d_scene"]
        assert "grid[row]" in DOMAIN_CONTRACTS["game_2d"]
        assert "game-over" in DOMAIN_CONTRACTS["game_2d"]
        assert ".hidden" in DOMAIN_CONTRACTS["game_2d"]
        assert "tabular-nums" in DOMAIN_CONTRACTS["interactive_app"]
        assert "scrollWidth <= clientWidth" in DOMAIN_CONTRACTS["interactive_app"]


# ---------------------------------------------------------------------------
# 2. Path 1: Visual-Grounded Shared-KV Parallel Builders
# ---------------------------------------------------------------------------


class TestPath1VisualGrounded:
    def test_vision_image_injection_and_shared_kv_prefix(self, monkeypatch: pytest.MonkeyPatch) -> None:
        recorded_payloads: list[dict[str, Any]] = []
        in_flight = 0
        max_in_flight = 0

        class MockRefGenerator:
            def __init__(self) -> None:
                self.calls: list[dict[str, Any]] = []

            async def generate_concept_sheet(
                self, visual_subject: str, domain: str = "", palette_hint: str = ""
            ) -> FakeRefAsset:
                self.calls.append(
                    {"visual_subject": visual_subject, "domain": domain, "palette_hint": palette_hint}
                )
                return FakeRefAsset(data_url=TINY_PNG_DATA_URL, prompt=visual_subject, domain=domain)

        lane_idx_counter = 0

        async def mock_backend_chat(payload: dict[str, Any]) -> dict[str, Any]:
            nonlocal in_flight, max_in_flight, lane_idx_counter
            recorded_payloads.append(payload)
            sys_txt = str(payload["messages"][0]["content"])
            if "compact JSON object" in sys_txt or "3D technical art director" in sys_txt:
                bp_obj = {
                    "blueprint": "5-tiered crimson pagoda Group with curved eaves, lantern point lights, and pond.",
                    "visual_subject": "5-tiered Japanese pagoda surrounded by sakura trees on a mossy island",
                    "palette": "#0b1020, #e11d48, #fbbf24, #f8fafc",
                    "key_elements": ["curved eaves", "stone lanterns", "koi pond", "sakura petals"],
                }
                return _chat_response(json.dumps(bp_obj), prompt_tokens=80, completion_tokens=90)

            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            my_idx = lane_idx_counter
            lane_idx_counter += 1
            await asyncio.sleep(0.05)
            in_flight -= 1
            marker = "CANDIDATE_A" if my_idx == 0 else "CANDIDATE_B"
            return _chat_response(f"```html\n{_valid_standalone_html('Pagoda 3D', marker)}\n```")

        async def fake_render(code: str, kind: str = "web_app", timeout_sec: float = 6.0) -> VisualRenderResult:
            return VisualRenderResult(
                ok=True,
                png_b64="iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
                is_blank=False,
                color_std=28.5,
                dom_summary="canvas#stage",
            )

        async def fake_pairwise_judge(
            backend_chat_fn: Any,
            model: str,
            user_prompt: str,
            cand_a: dict[str, Any],
            cand_b: dict[str, Any],
        ) -> dict[str, Any]:
            return {
                "winner": "B",
                "method": "vision_symmetric",
                "votes": [],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
            }

        monkeypatch.setattr(visual_judge, "render_artifact_preview", fake_render)
        monkeypatch.setattr(visual_judge, "visual_pairwise_judge", fake_pairwise_judge)

        ref_gen = MockRefGenerator()
        progress_logs: list[str] = []

        res = asyncio.run(
            run_path1_visual_grounded(
                mock_backend_chat,
                "inkling-2-mini",
                "Build a Three.js 3D Japanese pagoda diorama with cherry blossoms",
                contract="Follow clean architecture.",
                ref_generator=ref_gen,
                level="ultra",
                on_progress=progress_logs.append,
            )
        )

        assert res["path"] == "path1_visual_grounded"
        assert res["domain"] == "3d_scene"
        assert "CANDIDATE_B" in res["html"]
        ok_html, errs_html, _ = validate_web_artifact(res["html"], "index.html")
        assert ok_html, errs_html

        # Confirm FLUX concept sheet called once with 3d_scene domain
        assert len(ref_gen.calls) == 1
        assert ref_gen.calls[0]["domain"] == "3d_scene"
        assert "pagoda" in ref_gen.calls[0]["visual_subject"].lower()
        assert len(res["reference_assets"]) == 1
        assert res["reference_assets"][0].data_url == TINY_PNG_DATA_URL

        # Confirm 1 blueprint call + 3 parallel ultra builder lanes = 4 recorded calls
        assert len(recorded_payloads) == 4
        assert max_in_flight == 3

        builder_payloads = recorded_payloads[1:]
        # Verify IDENTICAL Zero-Copy KV prefix across all 3 lanes (system + user text[0] + image_url[1])
        sys_prompts = {p["messages"][0]["content"] for p in builder_payloads}
        assert len(sys_prompts) == 1

        first_contents = [p["messages"][1]["content"] for p in builder_payloads]
        vision_lanes = [c for c in first_contents if isinstance(c, list)]
        text_lanes = [c for c in first_contents if isinstance(c, str)]
        assert len(vision_lanes) >= 1
        for content_parts in vision_lanes:
            assert len(content_parts) == 3
            assert content_parts[0]["type"] == "text"
            assert content_parts[1] == {"type": "image_url", "image_url": {"url": TINY_PNG_DATA_URL}}
            assert content_parts[2]["type"] == "text"
            assert content_parts[2]["text"].startswith(DESIGN_SCHOOL_MARKER)
        for tc in text_lanes:
            assert DESIGN_SCHOOL_MARKER in tc
        # Trailing design school directives must be distinct across all 3 lanes!
        directives = [
            c[2]["text"] if isinstance(c, list) else c[c.index(DESIGN_SCHOOL_MARKER):]
            for c in first_contents
        ]
        assert len(set(directives)) == 3
        assert res["stats"]["judge_method"] == "vision_symmetric"
        assert res["usage"]["total_tokens"] > 0
        assert len(progress_logs) >= 2

    def test_path1_non_json_blueprint_fallback_and_truncation_autocompletion(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("APEX_VISUAL_JUDGE", "0")
        truncated_prefix = """<!DOCTYPE html>
<html>
<head><style>.hidden { display: none !important; }</style></head>
<body>
<canvas id="c" width="400" height="300"></canvas>
<script>
const c = document.getElementById("c");
const ctx = c.getContext("2d");
ctx.fillRect(0, 0, 50, 50);"""

        calls = 0

        async def mock_chat(payload: dict[str, Any]) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            sys_txt = str(payload["messages"][0]["content"])
            if "compact JSON object" in sys_txt or "3D technical art director" in sys_txt:
                return _chat_response("Plain prose fallback plan without JSON braces.")
            if "completing a truncated" in sys_txt:
                return _chat_response("</script>\n</body>\n</html>")
            return _chat_response(truncated_prefix, finish_reason="length")

        res = asyncio.run(
            run_path1_visual_grounded(
                mock_chat,
                "inkling-2-mini",
                "Interactive cloth physics simulation",
                level="deep",
            )
        )
        assert res["domain"] == "interactive_app"
        assert res["stats"]["auto_completed"] is True
        ok, errs, _ = validate_web_artifact(res["html"], "index.html")
        assert ok, errs


# ---------------------------------------------------------------------------
# 3. Path 2: 4-Way Parallel Contract Subagents + Deterministic Assembler
# ---------------------------------------------------------------------------


class TestPath2ContractSubagents:
    def test_four_way_parallel_gather_and_valid_assembled_html(self) -> None:
        active = 0
        peak_parallel = 0

        async def track_parallel_sleep(sec: float = 0.06) -> None:
            nonlocal active, peak_parallel
            active += 1
            peak_parallel = max(peak_parallel, active)
            await asyncio.sleep(sec)
            active -= 1

        class MockSpriteGenerator:
            def __init__(self) -> None:
                self.called_roles: list[dict[str, str]] = []

            async def generate_sprite_pack(
                self, sprite_roles: list[dict[str, str]], palette_hint: str = ""
            ) -> dict[str, str]:
                await track_parallel_sleep(0.06)
                self.called_roles = list(sprite_roles)
                return {r["id"]: TINY_PNG_DATA_URL for r in sprite_roles}

        contract_spec = {
            "title": "Neon Tetris Pulse",
            "domain": "game_2d",
            "palette": {"bg": "#090d16", "surface": "#111827", "accent": "#22d3ee", "text": "#f8fafc"},
            "canvas_id": "tetris-canvas",
            "hud_ids": ["score-val", "level-val", "status-overlay", "start-btn"],
            "sprite_roles": [
                {"id": "block_cyan", "desc": "Glowing cyan tetromino tile"},
                {"id": "star_fx", "desc": "Line clear burst star"},
            ],
            "state_contract": "state = { mode: 'playing', rows: 20, cols: 10, grid: number[][], piece: {r, c}, score: 0, level: 1, events: [] }",
            "render_contract": "ApexRender.init(canvas, assets, state) -> {ctx}; ApexRender.draw(ctxObj, state, assets, dt)",
            "ui_contract": "HUD with #score-val, #level-val, #status-overlay, #start-btn + ApexUI + ApexAudio",
        }

        # Note: BOTH Agent 1 and Agent 2 declare top-level `const clamp = ...` to verify IIFE scope isolation!
        agent1_core_js = """```javascript
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const ROWS = 20;
const COLS = 10;

function makeGrid() {
  const g = [];
  for (let r = 0; r < ROWS; r++) g.push(new Array(COLS).fill(0));
  return g;
}

window.ApexCore = {
  createState(cfg) {
    return {
      mode: "playing",
      rows: ROWS,
      cols: COLS,
      grid: makeGrid(),
      piece: { r: 0, c: 4, dropTimer: 0 },
      score: 0,
      level: 1,
      events: [],
    };
  },
  step(state, input, dt) {
    if (state.mode !== "playing") return state;
    const safeDt = clamp(dt, 0.001, 0.05);
    state.piece.dropTimer += safeDt;
    if (input.justPressed.ArrowLeft || input.justPressed.left) {
      state.piece.c = clamp(state.piece.c - 1, 0, COLS - 1);
      state.events.push("move");
    }
    if (state.piece.dropTimer >= 0.25) {
      state.piece.dropTimer = 0;
      const nextR = state.piece.r + 1;
      if (nextR >= 0 && nextR < ROWS && state.grid[nextR] && state.grid[nextR][state.piece.c] === 0) {
        state.piece.r = nextR;
      } else {
        const r = state.piece.r;
        const c = state.piece.c;
        if (r >= 0 && r < ROWS && c >= 0 && c < COLS && state.grid[r]) {
          state.grid[r][c] = 1;
        }
        state.score += 10;
        state.events.push("lock");
        state.piece.r = 0;
      }
    }
    return state;
  },
  dispatch(state, action) {
    if (!action) return state;
    if (action.type === "START" || action.type === "RESUME") state.mode = "playing";
    if (action.type === "PAUSE") state.mode = "paused";
    return state;
  },
  getMetrics(state) {
    return { score: state.score, level: state.level, mode: state.mode };
  },
};
```"""

        agent2_render_js = """```javascript
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

window.ApexRender = {
  init(canvas, assets, state) {
    const ctx = canvas.getContext("2d");
    return { canvas, ctx, width: canvas.width || 800, height: canvas.height || 600 };
  },
  resize(ctxObj, w, h, dpr) {
    ctxObj.width = clamp(w, 320, 4096);
    ctxObj.height = clamp(h, 240, 4096);
  },
  draw(ctxObj, state, assets, dt) {
    const { ctx, width, height } = ctxObj;
    ctx.fillStyle = "#090d16";
    ctx.fillRect(0, 0, width, height);
    const cell = Math.floor(Math.min(width / 14, height / 22));
    for (let r = 0; r < state.rows; r++) {
      const row = state.grid[r];
      if (!row) continue;
      for (let c = 0; c < state.cols; c++) {
        if (row[c]) {
          const x = 40 + c * cell;
          const y = 20 + r * cell;
          if (assets && assets.block_cyan && assets.block_cyan.complete && assets.block_cyan.naturalWidth > 0) {
            ctx.drawImage(assets.block_cyan, x, y, cell - 1, cell - 1);
          } else {
            ctx.fillStyle = "#22d3ee";
            ctx.fillRect(x, y, cell - 1, cell - 1);
          }
        }
      }
    }
    ctx.fillStyle = "#f43f5e";
    ctx.fillRect(40 + state.piece.c * cell, 20 + state.piece.r * cell, cell - 1, cell - 1);
  },
};
```"""

        agent3_ui_blocks = """<style>
.hud-panel { display: flex; gap: 16px; padding: 8px 16px; background: #111827; }
.hidden { display: none !important; }
</style>
<div id="app">
  <div class="hud-panel">
    <span>Score: <strong id="score-val">0</strong></span>
    <span>Level: <strong id="level-val">1</strong></span>
  </div>
  <canvas id="tetris-canvas" width="480" height="640"></canvas>
  <div id="status-overlay" class="hidden">
    <button id="start-btn" type="button">Play</button>
  </div>
</div>
<script>
window.ApexAudio = {
  ctx: null,
  play(ev) {
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      if (!this.ctx) this.ctx = new AC();
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.frequency.value = ev === "lock" ? 330 : 520;
      gain.gain.value = 0.04;
      osc.connect(gain);
      gain.connect(this.ctx.destination);
      osc.start();
      osc.stop(this.ctx.currentTime + 0.04);
    } catch (_e) {}
  },
};
window.ApexUI = {
  bind(getState, dispatch, restart) {
    const btn = document.getElementById("start-btn");
    if (btn) btn.addEventListener("click", () => restart());
  },
  update(state, metrics) {
    const sc = document.getElementById("score-val");
    const lv = document.getElementById("level-val");
    const ov = document.getElementById("status-overlay");
    if (sc) sc.textContent = String(metrics.score || 0);
    if (lv) lv.textContent = String(metrics.level || 1);
    if (ov) ov.classList.toggle("hidden", state.mode === "playing");
  },
};
</script>"""

        async def mock_backend_chat(payload: dict[str, Any]) -> dict[str, Any]:
            sys_txt = str(payload["messages"][0]["content"])
            if "Lead Systems Architect" in sys_txt:
                return _chat_response(json.dumps(contract_spec))
            await track_parallel_sleep(0.06)
            if "Agent 1" in sys_txt:
                return _chat_response(agent1_core_js)
            if "Agent 2" in sys_txt:
                return _chat_response(agent2_render_js)
            if "Agent 3" in sys_txt:
                return _chat_response(agent3_ui_blocks)
            raise AssertionError(f"Unexpected call: {sys_txt[:120]}")

        sprite_gen = MockSpriteGenerator()
        t_start = time.perf_counter()
        res = asyncio.run(
            run_path2_contract_subagents(
                mock_backend_chat,
                "inkling-2-mini",
                "Build a neon Tetris game with score, levels, and WebAudio",
                ref_generator=sprite_gen,
            )
        )
        elapsed = time.perf_counter() - t_start

        # Verify all 4 tasks ran concurrently inside `asyncio.gather`!
        assert peak_parallel == 4
        assert elapsed < 0.65
        assert res["path"] == "path2_contract_subagents"
        assert res["domain"] == "game_2d"
        assert res["stats"]["valid"] is True
        assert res["stats"]["linker_repaired"] is False
        assert res["stats"]["n_assets"] == 2
        assert len(sprite_gen.called_roles) == 2
        assert "block_cyan" in res["html"]
        assert TINY_PNG_DATA_URL in res["html"]

        # Deterministic HTML + Node JS syntax + 40-frame VM smoke check must pass 100%!
        ok, errs, bonus = validate_web_artifact(res["html"], "index.html")
        assert ok is True, errs
        assert errs == []
        assert bonus == 1.0

    def test_assemble_contract_html_3d_scene_injects_classic_three_global(self) -> None:
        spec = {
            "title": "Orbital Pagoda",
            "domain": "3d_scene",
            "palette": {"bg": "#050814", "surface": "#0f172a", "accent": "#f59e0b", "text": "#f8fafc"},
            "canvas_id": "scene-3d",
            "hud_ids": ["preset-val", "status-overlay", "start-btn"],
        }
        core_js = """
        window.ApexCore = {
          createState: () => ({ mode: "playing", angle: 0, events: [] }),
          step: (s, _i, dt) => { s.angle += dt; return s; },
          dispatch: (s) => s,
          getMetrics: (s) => ({ angle: s.angle.toFixed(2) }),
        };
        """
        render_js = """
        window.ApexRender = {
          init(canvas) {
            const scene = new THREE.Scene();
            const camera = new THREE.PerspectiveCamera(50, 1.33, 0.1, 500);
            const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
            renderer.toneMapping = THREE.ACESFilmicToneMapping;
            return { scene, camera, renderer };
          },
          draw(ctxObj, state) {
            ctxObj.camera.position.x = Math.sin(state.angle) * 12;
            ctxObj.renderer.render(ctxObj.scene, ctxObj.camera);
          },
          resize(ctxObj, w, h) {
            ctxObj.camera.aspect = w / h;
            ctxObj.camera.updateProjectionMatrix();
            ctxObj.renderer.setSize(w, h);
          },
        };
        """
        html = assemble_contract_html(spec, core_js, render_js)
        assert THREE_CLASSIC_CDN_URL in html
        ok, errs, _ = validate_web_artifact(html, "index.html")
        assert ok is True, errs

    def test_path2_linker_repair_heals_runtime_seam_mismatch(self) -> None:
        contract_spec = {
            "title": "Hexagon Bounce",
            "domain": "interactive_app",
            "palette": {"bg": "#0b0f19", "surface": "#131b2e", "accent": "#38bdf8", "text": "#f1f5f9"},
            "canvas_id": "sim-canvas",
            "hud_ids": ["balls-val", "status-overlay", "start-btn"],
            "sprite_roles": [],
        }

        core_js = """
        window.ApexCore = {
          createState: () => ({ mode: "playing", balls: [{ x: 100, y: 100, r: 8 }], events: [] }),
          step: (s) => s,
          dispatch: (s) => s,
          getMetrics: (s) => ({ balls: s.balls.length }),
        };
        """
        # Deliberate seam bug: Renderer reads `state.particles.length` (undefined!) causing frame-1 TypeError in Node VM!
        buggy_render_js = """
        window.ApexRender = {
          init: (c) => c.getContext("2d"),
          draw: (ctx, state) => {
            const count = state.particles.length;
            ctx.fillRect(0, 0, count * 10, 10);
          },
          resize: () => {},
        };
        """
        ui_out = "<style>.hidden { display: none !important; }</style><div id='app'><canvas id='sim-canvas'></canvas></div><script>window.ApexUI = { bind(){}, update(){} };</script>"

        linker_patch = """<<<<<<< SEARCH
            const count = state.particles.length;
=======
            const count = (state.balls || []).length;
>>>>>>> REPLACE"""

        linker_calls: list[dict[str, Any]] = []

        async def mock_chat(payload: dict[str, Any]) -> dict[str, Any]:
            sys_txt = str(payload["messages"][0]["content"])
            if "Lead Systems Architect" in sys_txt:
                return _chat_response(json.dumps(contract_spec))
            if "Agent 1" in sys_txt:
                return _chat_response(core_js)
            if "Agent 2" in sys_txt:
                return _chat_response(buggy_render_js)
            if "Agent 3" in sys_txt:
                return _chat_response(ui_out)
            if "surgical HTML5/JavaScript runtime debugger" in sys_txt:
                linker_calls.append(payload)
                return _chat_response(linker_patch)
            raise AssertionError(f"Unexpected call: {sys_txt}")

        res = asyncio.run(
            run_path2_contract_subagents(
                mock_chat,
                "inkling-2-mini",
                "Spinning hexagon bouncing balls physics simulator",
            )
        )
        assert len(linker_calls) == 1
        assert linker_calls[0]["max_tokens"] == 4096
        assert linker_calls[0]["reasoning_effort"] == "low"
        assert res["stats"]["linker_repaired"] is True
        assert res["stats"]["valid"] is True
        ok, errs, _ = validate_web_artifact(res["html"], "index.html")
        assert ok is True, errs
        assert "(state.balls || []).length" in res["html"]


# ---------------------------------------------------------------------------
# 4. Path 3: Adaptive Hybrid Routing + Live Playwright Smoke-Fix Hook
# ---------------------------------------------------------------------------


class TestPath3HybridSweetspot:
    def test_routes_3d_to_path1_and_2d_or_sim_to_path2(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[tuple[str, str]] = []

        async def fake_path1(backend_chat: Any, backend_model: str, prompt: str, **kw: Any) -> dict[str, Any]:
            calls.append(("path1", prompt))
            return {
                "html": _valid_standalone_html("3D Scene", "FROM_PATH1"),
                "domain": "3d_scene",
                "path": "path1_visual_grounded",
                "reference_assets": [],
                "usage": {"prompt_tokens": 100, "completion_tokens": 200, "total_tokens": 300},
                "stats": {"n_lanes": 2},
            }

        async def fake_path2(backend_chat: Any, backend_model: str, prompt: str, **kw: Any) -> dict[str, Any]:
            calls.append(("path2", prompt))
            dom = classify_web_domain(prompt)
            return {
                "html": _valid_standalone_html("2D / Sim", "FROM_PATH2"),
                "domain": dom,
                "path": "path2_contract_subagents",
                "reference_assets": [],
                "usage": {"prompt_tokens": 150, "completion_tokens": 250, "total_tokens": 400},
                "stats": {"valid": True},
            }

        monkeypatch.setattr(web_parallel_paths, "run_path1_visual_grounded", fake_path1)
        monkeypatch.setattr(web_parallel_paths, "run_path2_contract_subagents", fake_path2)

        async def noop_chat(payload: dict[str, Any]) -> dict[str, Any]:
            return _chat_response("")

        r_3d = asyncio.run(
            run_path3_hybrid_sweetspot(noop_chat, "inkling-2-mini", "Three.js 3D galleon on ocean waves")
        )
        assert r_3d["path"] == "path3_hybrid_sweetspot"
        assert r_3d["delegated_path"] == "path1_visual_grounded"
        assert r_3d["domain"] == "3d_scene"
        assert "FROM_PATH1" in r_3d["html"]

        r_game = asyncio.run(
            run_path3_hybrid_sweetspot(noop_chat, "inkling-2-mini", "Retro Breakout arcade game with powerups")
        )
        assert r_game["delegated_path"] == "path2_contract_subagents"
        assert r_game["domain"] == "game_2d"
        assert "FROM_PATH2" in r_game["html"]

        r_sim = asyncio.run(
            run_path3_hybrid_sweetspot(noop_chat, "inkling-2-mini", "Tearable Verlet cloth simulator with wind slider")
        )
        assert r_sim["delegated_path"] == "path2_contract_subagents"
        assert r_sim["domain"] == "interactive_app"
        assert [c[0] for c in calls] == ["path1", "path2", "path2"]

    def test_path3_smoke_fix_hook_applies_surgical_search_replace(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        initial_html = _valid_standalone_html("Arcade Game", "BUGGY_GLOW_CALL")

        async def fake_path2(backend_chat: Any, backend_model: str, prompt: str, **kw: Any) -> dict[str, Any]:
            return {
                "html": initial_html,
                "domain": "game_2d",
                "path": "path2_contract_subagents",
                "reference_assets": [],
                "usage": {"prompt_tokens": 100, "completion_tokens": 200, "total_tokens": 300},
                "stats": {"valid": True},
            }

        monkeypatch.setattr(web_parallel_paths, "run_path2_contract_subagents", fake_path2)

        # Simulate a 2s Playwright check catching a console runtime error on interaction
        async def fake_smoke_probe(html_code: str) -> dict[str, Any]:
            assert "BUGGY_GLOW_CALL" in html_code
            return {
                "ok": False,
                "console_errors": ["TypeError: Cannot read properties of undefined (reading 'glow')"],
            }

        repair_calls = 0

        async def mock_repair_chat(payload: dict[str, Any]) -> dict[str, Any]:
            nonlocal repair_calls
            repair_calls += 1
            patch = """<<<<<<< SEARCH
  <div id="hud">BUGGY_GLOW_CALL</div>
=======
  <div id="hud">FIXED_GLOW_GUARD</div>
>>>>>>> REPLACE"""
            return _chat_response(patch, prompt_tokens=90, completion_tokens=40)

        res = asyncio.run(
            run_path3_hybrid_sweetspot(
                mock_repair_chat,
                "inkling-2-mini",
                "Arcade shooter game with neon HUD",
                playtest_and_fix_fn=fake_smoke_probe,
            )
        )

        assert repair_calls == 1
        assert res["stats"]["smoke_checked"] is True
        assert res["stats"]["smoke_fixed"] is True
        assert len(res["stats"]["smoke_errors"]) == 1
        assert "FIXED_GLOW_GUARD" in res["html"]
        assert "BUGGY_GLOW_CALL" not in res["html"]
        assert res["usage"]["swarm_total_tokens"] == 300 + 130
        ok, errs, _ = validate_web_artifact(res["html"], "index.html")
        assert ok is True, errs

    def test_default_playtest_and_fix_with_mocked_playwright_render(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        html_in = _valid_standalone_html("3D Demo", "RAW_UNFIXED")

        async def fake_render_with_err(
            code: str, kind: str = "web_app", timeout_sec: float = 2.5
        ) -> VisualRenderResult:
            return VisualRenderResult(
                ok=True,
                png_b64="AA==",
                console_errors=["THREE.WebGLRenderer: Context warning / null uniform"],
                page_errors=[],
            )

        monkeypatch.setattr(visual_judge, "render_artifact_preview", fake_render_with_err)

        async def mock_chat(payload: dict[str, Any]) -> dict[str, Any]:
            return _chat_response(
                "<<<<<<< SEARCH\n  <div id=\"hud\">RAW_UNFIXED</div>\n=======\n  <div id=\"hud\">SMOKE_REPAIRED</div>\n>>>>>>> REPLACE",
                prompt_tokens=60,
                completion_tokens=30,
            )

        out = asyncio.run(
            default_playtest_and_fix(html_in, "Three.js 3D demo", mock_chat, "inkling-2-mini")
        )
        assert out["repaired"] is True
        assert "SMOKE_REPAIRED" in out["html"]
        assert out["usage"]["total_tokens"] == 90
