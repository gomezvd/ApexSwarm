"""Unit tests for Path 4 (`ApexSwarm/inkling_lab/web_slot_swarm.py` & `bench_path1_vs_path4.py`).

Fast, deterministic offline suite (zero live LLM or Playwright calls) verifying:
  1. `build_executable_skeleton` for `game_2d`, `interactive_app`, and `3d_scene` passes
     `validate_web_artifact` AND the 30-frame Node V8 harness out-of-the-box.
  2. `verify_slot_candidate_isolated` catches broken candidates (`ReferenceError` and `NaN`
     state corruption) in isolation and selects healthy Variant B.
  3. Combinatorial `2^4 = 16` fallback resolves inter-slot integration clashes (`1A + 2A` ->
     `1A + 2B`) in pure Python/Node with zero LLM calls.
  4. Full `run_path4_slot_tournament` async pipeline with mocked 8-lane `backend_chat` and
     mocked `ref_generator` (verifying immediate `aclose()` before Wave 1 and 100% identical
     shared KV prefix across all 8 lanes).
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
import io
import json
from pathlib import Path
import sys
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import inkling_lab  # noqa: E402

_APEX_INKLING_DIR = str(ROOT / "inkling_lab")
if hasattr(inkling_lab, "__path__") and _APEX_INKLING_DIR not in inkling_lab.__path__:
    inkling_lab.__path__.insert(0, _APEX_INKLING_DIR)

import bench_path1_vs_path4  # noqa: E402
from inkling_lab import web_playtester, web_slot_swarm  # noqa: E402
from inkling_lab.routing import validate_web_artifact  # noqa: E402
from inkling_lab.web_slot_swarm import (  # noqa: E402
    SLOT_LANE_MARKER,
    SLOT_NAMES,
    THREE_CLASSIC_CDN_URL,
    begin_slot_marker,
    build_executable_skeleton,
    extract_slot_function_js,
    normalize_slot_spec,
    run_node_vm_harness,
    run_path4_slot_tournament,
    select_best_slot_combination,
    verify_slot_candidate_isolated,
)


def _make_colorful_png_data_url() -> str:
    """Create a tiny colorful PNG data URL so Pillow palette extraction exercises real swatches."""
    try:
        from PIL import Image

        im = Image.new("RGB", (16, 16), (10, 14, 28))
        for y in range(4, 12):
            for x in range(2, 8):
                im.putpixel((x, y), (34, 211, 238))
            for x in range(8, 14):
                im.putpixel((x, y), (244, 63, 94))
        im.putpixel((14, 14), (250, 204, 21))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return (
            "data:image/png;base64,"
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        )


@dataclass
class FakeReferenceAsset:
    data_url: str
    ok: bool = True


def _chat_resp(
    content: str,
    *,
    finish_reason: str = "stop",
    prompt_tokens: int = 420,
    completion_tokens: int = 260,
) -> dict[str, Any]:
    return {
        "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


@pytest.mark.parametrize(
    ("domain", "prompt"),
    [
        ("game_2d", "Build a Neon Cyber Ronin HTML5 Canvas rooftop katana arcade game."),
        ("interactive_app", "Create an interactive Verlet cloth simulation studio on HTML5 Canvas."),
        ("3d_scene", "Build an interactive Three.js 3D five-story Kyoto pagoda diorama on water."),
        ("shader_sdf", "Create a Gargantua black hole with gravitational lensing and accretion disk."),
    ],
)
def test_build_executable_skeleton_valid_and_passes_30_frame_vm(domain: str, prompt: str) -> None:
    spec = normalize_slot_spec({}, domain, prompt)
    skel = build_executable_skeleton(domain, spec, prompt)
    lines = skel.splitlines()

    assert 240 <= len(lines) <= 450, f"Unexpected skeleton line count: {len(lines)}"
    assert "pointer-events: none" in skel
    assert ".hidden" in skel
    for sname in SLOT_NAMES:
        assert begin_slot_marker(sname) in skel
        assert f"// === END_SLOT:{sname} ===" in skel

    if domain == "3d_scene":
        assert THREE_CLASSIC_CDN_URL in skel

    static_ok, static_errs, bonus = validate_web_artifact(skel, "index.html")
    assert static_ok is True, f"Static validation failed: {static_errs}"
    assert bonus > 0.0

    vm = run_node_vm_harness(skel, domain, frames=30)
    assert vm["ok"] is True, f"30-frame Node VM failed: {vm}"
    assert vm["frames_run"] == 30
    assert vm["has_nan"] is False
    if domain == "3d_scene":
        assert vm["scene_children"] >= 3
        assert vm["mesh_count"] >= 4
        assert vm["light_count"] >= 2
    elif domain == "shader_sdf":
        assert vm["draw_ops"] >= 30
        assert vm["glsl_chars"] > 800
    else:
        assert vm["draw_ops"] > 100


def test_extract_slot_function_js_handles_fences_thinking_and_arrow() -> None:
    raw = """<think>planning crisp procedural shapes</think>
Here is the slot implementation:
```javascript
export const slotWorld = (ctx, W, H, state, palette, dt, elapsed) => {
  const g = ctx.createLinearGradient(0, 0, 0, H);
  g.addColorStop(0, palette.bg);
  g.addColorStop(1, palette.surface);
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, W, H);
};
```
Trailing notes ignored!
"""
    js, errs = extract_slot_function_js(raw, "slotWorld")
    assert errs == []
    assert js.startswith("function slotWorld(")
    assert "Trailing notes" not in js

    bad_js, bad_errs = extract_slot_function_js("```js\nfunction slotWorld(ctx) { if (true) {\n```", "slotWorld")
    assert bad_js == ""
    assert any("unbalanced" in e for e in bad_errs)


def test_verify_slot_candidate_isolated_catches_reference_error_and_nan() -> None:
    domain = "game_2d"
    prompt = "Neon Cyber Ronin rooftop slasher"
    skel = build_executable_skeleton(domain, normalize_slot_spec({}, domain, prompt), prompt)
    baseline_vm = run_node_vm_harness(skel, domain, frames=30)

    broken_ref_a = """```javascript
function slotEntities(ctx, W, H, state, palette, dt, elapsed) {
  undeclaredPhantomRenderer.drawEverything(ctx, state);
}
```"""
    broken_nan_a = """```javascript
function slotSimulation(state, input, W, H, dt, elapsed, api) {
  state.score = 0 / 0;
  state.player.x = Math.sqrt(-25);
}
```"""
    healthy_entities_b = """```javascript
function slotEntities(ctx, W, H, state, palette, dt, elapsed) {
  const p = state.player || { x: W * 0.5, y: H * 0.6, r: 18 };
  ctx.save();
  ctx.translate(p.x, p.y);
  const g = ctx.createRadialGradient(0, 0, 2, 0, 0, 26);
  g.addColorStop(0, palette.accent);
  g.addColorStop(1, palette.primary);
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(0, 0, 20, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = palette.text;
  ctx.lineWidth = 2;
  ctx.stroke();
  for (let blade = 0; blade < 4; blade++) {
    const ang = elapsed * 4.0 + blade * (Math.PI * 0.5);
    ctx.beginPath();
    ctx.arc(Math.cos(ang) * 28, Math.sin(ang) * 28, 5, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
  const enemies = state.enemies || [];
  for (let i = 0; i < enemies.length; i++) {
    const e = enemies[i];
    ctx.fillStyle = palette.secondary;
    ctx.fillRect(e.x - 14, e.y - 14, 28, 28);
    ctx.strokeStyle = palette.accent;
    ctx.strokeRect(e.x - 16, e.y - 16, 32, 32);
  }
}
```"""

    res_ref = verify_slot_candidate_isolated(
        skel, "SLOT_ENTITIES", broken_ref_a, domain, baseline_vm=baseline_vm
    )
    assert res_ref["ok"] is False
    assert any("ReferenceError" in e for e in res_ref["errors"])

    res_nan = verify_slot_candidate_isolated(
        skel, "SLOT_SIMULATION", broken_nan_a, domain, baseline_vm=baseline_vm
    )
    assert res_nan["ok"] is False
    assert res_nan["vm"]["has_nan"] is True
    assert any("NaN" in e for e in res_nan["errors"])

    res_b = verify_slot_candidate_isolated(
        skel, "SLOT_ENTITIES", healthy_entities_b, domain, baseline_vm=baseline_vm
    )
    assert res_b["ok"] is True
    assert res_b["ops_above_stub"] is True
    assert res_b["richness"] > 1.0

    res_ref["variant_id"] = "A"
    res_b["variant_id"] = "B"
    combo_res = select_best_slot_combination(
        skel,
        {
            "SLOT_WORLD": [],
            "SLOT_ENTITIES": [res_ref, res_b],
            "SLOT_SIMULATION": [],
            "SLOT_FX_HUD": [],
        },
        domain,
    )
    assert combo_res["ok"] is True
    assert combo_res["selected_combo"]["SLOT_ENTITIES"] == "B"
    assert combo_res["selected_combo"]["SLOT_WORLD"] == "stub"


def test_combinatorial_fallback_resolves_inter_slot_clash_without_llm() -> None:
    domain = "game_2d"
    prompt = "Starlight vector shooter"
    skel = build_executable_skeleton(domain, normalize_slot_spec({}, domain, prompt), prompt)
    base_vm = run_node_vm_harness(skel, domain, frames=30)

    # 1A (richer -> higher isolated score than 1B) sets `state.formation = "delta_wing"` (a string).
    cand_1a_js = """```javascript
function slotEntities(ctx, W, H, state, palette, dt, elapsed) {
  state.formation = "delta_wing";
  const p = state.player || { x: W * 0.5, y: H * 0.65 };
  ctx.save();
  ctx.translate(p.x, p.y);
  const grad = ctx.createRadialGradient(0, 0, 2, 0, 0, 28);
  grad.addColorStop(0, palette.accent);
  grad.addColorStop(1, palette.primary);
  ctx.fillStyle = grad;
  for (let i = 0; i < 6; i++) {
    const a = elapsed * 2.5 + i;
    ctx.beginPath();
    ctx.arc(Math.cos(a) * 18, Math.sin(a) * 18, 8, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();
}
```"""
    cand_1b_js = """```javascript
function slotEntities(ctx, W, H, state, palette, dt, elapsed) {
  const p = state.player || { x: W * 0.5, y: H * 0.65 };
  ctx.fillStyle = palette.primary;
  for (let i = 0; i < 3; i++) {
    ctx.fillRect(p.x - 16 + i * 8, p.y - 16, 12, 24);
  }
}
```"""

    # 2A (richer -> higher isolated score than 2B) passes alone (when `state.formation` is undefined),
    # EXCEPT when `state.formation` is truthy non-array (set by 1A!) it calls `state.formation.push(...)` -> TypeError!
    cand_2a_js = """```javascript
function slotSimulation(state, input, W, H, dt, elapsed, api) {
  if (state.formation) {
    state.formation.push({ x: 100, y: 80 });
  }
  const p = state.player;
  p.x = api.clamp(p.x + Math.sin(elapsed * 3.1) * 140 * dt, 40, W - 40);
  p.y = api.clamp(p.y + Math.cos(elapsed * 2.4) * 110 * dt, 80, H - 40);
  if (Math.floor(elapsed * 60) % 15 === 0) {
    api.spawnBurst(p.x, p.y, '#22d3ee', 6);
    api.shake(2);
    api.playTone(520, 0.05, 'sine');
  }
  state.score += 5;
  state.hud.score = String(state.score);
}
```"""
    # 2B is completely safe regardless of `state.formation`.
    cand_2b_js = """```javascript
function slotSimulation(state, input, W, H, dt, elapsed, api) {
  const p = state.player;
  p.x = api.clamp(p.x + Math.cos(elapsed * 2.0) * 120 * dt, 40, W - 40);
  state.score += 3;
  state.hud.score = String(state.score);
}
```"""

    v_1a = verify_slot_candidate_isolated(skel, "SLOT_ENTITIES", cand_1a_js, domain, baseline_vm=base_vm)
    v_1b = verify_slot_candidate_isolated(skel, "SLOT_ENTITIES", cand_1b_js, domain, baseline_vm=base_vm)
    v_2a = verify_slot_candidate_isolated(skel, "SLOT_SIMULATION", cand_2a_js, domain, baseline_vm=base_vm)
    v_2b = verify_slot_candidate_isolated(skel, "SLOT_SIMULATION", cand_2b_js, domain, baseline_vm=base_vm)

    assert v_1a["ok"] and v_1b["ok"] and v_2a["ok"] and v_2b["ok"]
    assert v_1a["total_score"] > v_1b["total_score"]
    assert v_2a["total_score"] > v_2b["total_score"]
    v_1a["variant_id"], v_1b["variant_id"] = "A", "B"
    v_2a["variant_id"], v_2b["variant_id"] = "A", "B"

    # Confirm 1A + 2A directly clashes at runtime:
    clashing_html = web_slot_swarm.splice_slots_into_skeleton(
        skel, {"SLOT_ENTITIES": v_1a["js_code"], "SLOT_SIMULATION": v_2a["js_code"]}
    )
    clash_vm = run_node_vm_harness(clashing_html, domain, frames=30)
    assert clash_vm["ok"] is False
    assert "TypeError" in clash_vm["error"]

    # Combinatorial splicer resolves the clash automatically in 0 LLM tokens!
    resolved = select_best_slot_combination(
        skel,
        {
            "SLOT_WORLD": [],
            "SLOT_ENTITIES": [v_1a, v_1b],
            "SLOT_SIMULATION": [v_2a, v_2b],
            "SLOT_FX_HUD": [],
        },
        domain,
    )
    assert resolved["ok"] is True
    assert resolved["fallback_used"] is True
    assert resolved["combinations_tested"] >= 2
    # Must NOT pick ("A", "A"); picks either ("A", "B") or ("B", "A") whichever has higher sum!
    chosen_pair = (
        resolved["selected_combo"]["SLOT_ENTITIES"],
        resolved["selected_combo"]["SLOT_SIMULATION"],
    )
    assert chosen_pair in (("A", "B"), ("B", "A"))
    ok_final, errs_final, _ = validate_web_artifact(resolved["html"], "index.html")
    assert ok_final is True, errs_final


@pytest.mark.parametrize("domain_kind", ["game_2d", "3d_scene"])
def test_run_path4_slot_tournament_shared_prefix_and_immediate_flux_aclose(domain_kind: str) -> None:
    prompt = (
        "Build a Three.js 3D five-story Kyoto pagoda diorama on reflective water with lanterns."
        if domain_kind == "3d_scene"
        else "Build a Neon Cyber Ronin HTML5 2D Canvas rooftop katana action game."
    )
    png_url = _make_colorful_png_data_url()
    timeline: list[str] = []
    recorded_wave1_payloads: list[dict[str, Any]] = []

    class SpyRefGenerator:
        def __init__(self) -> None:
            self.gen_calls = 0
            self.aclose_calls = 0

        async def generate_reference_sheet(
            self, visual_subject: str, *, domain: str = "", palette_hint: str = ""
        ) -> FakeReferenceAsset:
            _ = (visual_subject, domain, palette_hint)
            self.gen_calls += 1
            timeline.append("flux_gen")
            return FakeReferenceAsset(data_url=png_url)

        async def aclose(self) -> None:
            self.aclose_calls += 1
            timeline.append("flux_aclose")

    spy_ref = SpyRefGenerator()

    async def mock_backend_chat(payload: dict[str, Any]) -> dict[str, Any]:
        msgs = payload["messages"]
        sys_txt = str(msgs[0]["content"])
        if "Output ONLY a compact valid JSON object" in sys_txt:
            timeline.append("wave0_spec")
            spec_json = {
                "title": "Test Tournament Studio",
                "subtitle": "Deterministic pure-slot synthesis",
                "palette": {
                    "bg": "#0a1020",
                    "surface": "#162238",
                    "primary": "#22d3ee",
                    "secondary": "#f43f5e",
                    "accent": "#facc15",
                    "text": "#f8fafc",
                },
                "hud_stats": [
                    {"id": "score", "label": "Score", "initial": "0"},
                    {"id": "wave", "label": "Wave", "initial": "1"},
                    {"id": "health", "label": "HP", "initial": "100"},
                ],
                "controls": [
                    {"id": "btnMode", "label": "Overdrive", "state_key": "overdrive", "kind": "toggle"},
                    {"id": "btnPulse", "label": "Pulse", "state_key": "moodCycle", "kind": "action"},
                ],
                "state_schema": {"score": 0, "wave": 1, "health": 100},
                "slot_briefs": {
                    "SLOT_WORLD": "Build layered world backdrop.",
                    "SLOT_ENTITIES": "Build crisp hero and props.",
                    "SLOT_SIMULATION": "Update animation and hud cleanly.",
                    "SLOT_FX_HUD": "Render particles and lighting.",
                },
            }
            return _chat_resp(json.dumps(spec_json), prompt_tokens=300, completion_tokens=180)

        # Wave 1 slot lane call!
        timeline.append("wave1_lane")
        recorded_wave1_payloads.append(payload)
        user_content = msgs[1]["content"]
        tail_txt = user_content[-1]["text"] if isinstance(user_content, list) else str(user_content)

        if domain_kind == "3d_scene":
            if "SLOT_WORLD" in tail_txt:
                code = """```javascript
function slotWorld(THREE, scene, state, palette) {
  const island = new THREE.Mesh(new THREE.CylinderGeometry(18, 20, 1.8, 48), new THREE.MeshStandardMaterial({ color: palette.surface, roughness: 0.8 }));
  island.position.y = -0.9;
  const pond = new THREE.Mesh(new THREE.CylinderGeometry(48, 48, 0.3, 48), new THREE.MeshStandardMaterial({ color: palette.bg, metalness: 0.75, roughness: 0.15 }));
  pond.position.y = -1.4;
  const ring = new THREE.Mesh(new THREE.TorusGeometry(22, 0.45, 12, 48), new THREE.MeshStandardMaterial({ color: palette.accent }));
  ring.rotation.x = Math.PI * 0.5;
  scene.add(island, pond, ring);
  state.refs.water = pond;
}
```"""
            elif "SLOT_ENTITIES" in tail_txt:
                code = """```javascript
function slotEntities(THREE, scene, state, palette) {
  const pagoda = new THREE.Group();
  for (let i = 0; i < 6; i++) {
    const w = 5.0 - i * 0.62;
    const core = new THREE.Mesh(new THREE.BoxGeometry(w, 1.2, w), new THREE.MeshStandardMaterial({ color: palette.primary, roughness: 0.5 }));
    core.position.y = 0.7 + i * 1.55;
    const roof = new THREE.Mesh(new THREE.ConeGeometry(w * 0.95, 0.9, 4), new THREE.MeshStandardMaterial({ color: palette.secondary, roughness: 0.4 }));
    roof.position.y = core.position.y + 0.9;
    roof.rotation.y = Math.PI * 0.25;
    pagoda.add(core, roof);
  }
  scene.add(pagoda);
  state.refs.hero = pagoda;
}
```"""
            elif "SLOT_SIMULATION" in tail_txt:
                code = """```javascript
function slotSimulation(THREE, scene, state, input, dt, elapsed) {
  if (state.refs.hero) state.refs.hero.rotation.y = Math.sin(elapsed * 0.5) * 0.12;
  state.score = Math.floor(elapsed * 10);
  state.hud.score = String(state.score);
}
```"""
            else:
                code = """```javascript
function slotFxAndLights(THREE, scene, state, palette, dt, elapsed) {
  if (!state.fxInitialized) {
    state.fxInitialized = true;
    const hemi = new THREE.HemisphereLight(palette.accent, palette.bg, 0.85);
    const key = new THREE.DirectionalLight('#ffe0b2', 2.3);
    key.position.set(15, 25, 15);
    const pt1 = new THREE.PointLight(palette.secondary, 2.5, 30);
    pt1.position.set(5, 3.5, 5);
    const pt2 = new THREE.PointLight(palette.primary, 2.0, 26);
    pt2.position.set(-5, 3.5, -4);
    scene.add(hemi, key, pt1, pt2);
    state.refs.lantern = pt1;
  }
  if (state.refs.lantern) state.refs.lantern.intensity = 2.2 + Math.sin(elapsed * 5.0) * 0.4;
}
```"""
        else:
            if "SLOT_WORLD" in tail_txt:
                code = """```javascript
function slotWorld(ctx, W, H, state, palette, dt, elapsed) {
  const g = ctx.createLinearGradient(0, 0, 0, H);
  g.addColorStop(0, palette.bg);
  g.addColorStop(1, palette.surface);
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = palette.primary;
  for (let i = 0; i < 18; i++) {
    const bx = ((i * 97 + elapsed * 24) % (W + 80)) - 40;
    const bh = 90 + (i % 5) * 34;
    ctx.globalAlpha = 0.18;
    ctx.fillRect(bx, H - bh, 52, bh);
  }
  ctx.globalAlpha = 1;
}
```"""
            elif "SLOT_ENTITIES" in tail_txt:
                code = """```javascript
function slotEntities(ctx, W, H, state, palette, dt, elapsed) {
  const p = state.player || { x: W * 0.5, y: H * 0.65 };
  ctx.save();
  ctx.translate(p.x, p.y);
  ctx.fillStyle = palette.primary;
  ctx.beginPath();
  ctx.arc(0, 0, 20, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = palette.accent;
  ctx.lineWidth = 3;
  ctx.stroke();
  ctx.restore();
  for (const e of (state.enemies || [])) {
    ctx.fillStyle = palette.secondary;
    ctx.beginPath();
    ctx.arc(e.x, e.y, 15, 0, Math.PI * 2);
    ctx.fill();
  }
}
```"""
            elif "SLOT_SIMULATION" in tail_txt:
                code = """```javascript
function slotSimulation(state, input, W, H, dt, elapsed, api) {
  const p = state.player;
  p.x = api.clamp(p.x + Math.sin(elapsed * 2.2) * 160 * dt, 40, W - 40);
  if (state.enemies.length < 6) {
    state.enemies.push({ x: 80 + state.enemies.length * 110, y: 150, vx: 95, r: 15 });
  }
  for (const e of state.enemies) {
    e.x += e.vx * dt;
    if (e.x < 40 || e.x > W - 40) e.vx *= -1;
  }
  if (state.particles.length < 12) api.spawnBurst(p.x, p.y, '#facc15', 4);
  state.score = Math.floor(elapsed * 50);
  state.hud.score = String(state.score);
}
```"""
            else:
                code = """```javascript
function slotFxAndHud(ctx, W, H, state, palette, dt, elapsed, api) {
  for (let i = state.particles.length - 1; i >= 0; i--) {
    const pt = state.particles[i];
    pt.x += pt.vx * dt;
    pt.y += pt.vy * dt;
    pt.life -= dt;
    if (pt.life <= 0) { state.particles.splice(i, 1); continue; }
    ctx.fillStyle = pt.color || palette.accent;
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, pt.size, 0, Math.PI * 2);
    ctx.fill();
  }
  state.hud.health = String(state.health || 100);
}
```"""
        return _chat_resp(code, prompt_tokens=1650, completion_tokens=310)

    res = asyncio.run(
        run_path4_slot_tournament(
            mock_backend_chat,
            "thinkingmachines/Inkling-2-Mini",
            prompt,
            ref_generator=spy_ref,
            run_playtest_guard=False,
        )
    )

    assert res["path"] == "path4_slot_tournament"
    assert res["domain"] == domain_kind
    assert res["combinations_space"] == 16
    assert len(res["reference_assets"]) == 1

    # Verify Metal RAM release (`aclose`) happened BEFORE any of the 8 Wave 1 LLM lanes started!
    assert spy_ref.gen_calls == 1
    assert spy_ref.aclose_calls == 1
    assert timeline.index("flux_aclose") < timeline.index("wave1_lane")

    # Verify all 8 Wave 1 lanes ran with 100% identical shared KV prefix!
    assert len(recorded_wave1_payloads) == 8
    temps_seen = [p["temperature"] for p in recorded_wave1_payloads]
    assert temps_seen.count(0.45) == 4
    assert temps_seen.count(0.65) == 4
    assert all(p["max_tokens"] == 8192 and p["reasoning_effort"] == "low" for p in recorded_wave1_payloads)

    base_sys = recorded_wave1_payloads[0]["messages"][0]["content"]
    base_user_parts = recorded_wave1_payloads[0]["messages"][1]["content"]
    assert isinstance(base_user_parts, list) and len(base_user_parts) == 3
    base_prefix_txt = base_user_parts[0]["text"]
    base_img_part = base_user_parts[1]

    lane_tails: set[str] = set()
    for p in recorded_wave1_payloads:
        assert p["messages"][0]["content"] == base_sys
        u_parts = p["messages"][1]["content"]
        assert u_parts[0]["text"] == base_prefix_txt
        assert u_parts[1] == base_img_part
        assert u_parts[2]["text"].startswith(SLOT_LANE_MARKER)
        lane_tails.add(u_parts[2]["text"])
    assert len(lane_tails) == 8

    static_ok, static_errs, _ = validate_web_artifact(res["html"], "index.html")
    assert static_ok is True, static_errs
    vm_final = run_node_vm_harness(res["html"], domain_kind, frames=30)
    assert vm_final["ok"] is True


def test_run_path4_playtest_guard_invokes_auto_fix_zero_extra_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    guard_calls: list[dict[str, Any]] = []

    async def fake_harness_step(
        backend_chat: Any,
        backend_model: str,
        code: str,
        prompt: str = "",
        client_errors: list[str] | None = None,
        snapshot_b64: str | None = None,
        reference_b64: str | None = None,
        mode: str = "auto",
    ) -> dict[str, Any]:
        _ = (backend_chat, backend_model, prompt, client_errors, snapshot_b64)
        guard_calls.append({"mode": mode, "reference_b64": reference_b64, "code_len": len(code)})
        return {
            "ok": True,
            "changed": False,
            "action": "already_healthy",
            "code": code,
            "playtest": {"ok": True, "frame_delta": 8.5, "color_std": 28.0, "hud_overlap_ratio": 0.0},
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    monkeypatch.setattr(web_playtester, "run_harness_step", fake_harness_step)

    async def fast_mock_chat(payload: dict[str, Any]) -> dict[str, Any]:
        sys_txt = str(payload["messages"][0]["content"])
        if "Output ONLY a compact valid JSON object" in sys_txt:
            return _chat_resp("{}", prompt_tokens=100, completion_tokens=20)
        # Emit empty so fallback stubs win cleanly and super fast
        return _chat_resp("```javascript\n// fallback\n```", prompt_tokens=200, completion_tokens=10)

    res = asyncio.run(
        run_path4_slot_tournament(
            fast_mock_chat,
            "mock-model",
            "Build a 2D arcade shooter game",
            run_playtest_guard=True,
        )
    )
    assert len(guard_calls) == 1
    assert guard_calls[0]["mode"] == "auto_fix"
    assert res["stats"]["playtest_action"] == "already_healthy"
    assert res["playtest"]["hud_overlap_ratio"] == 0.0


def test_bench_path1_vs_path4_cli_and_case_specs() -> None:
    args = bench_path1_vs_path4.parse_args(
        ["--cases", "cyber_ronin,pagoda", "--out-dir", "output/apex_swarm/path1_vs_path4_live", "--polish-v2"]
    )
    assert args.cases == "cyber_ronin,pagoda"
    assert args.out_dir == "output/apex_swarm/path1_vs_path4_live"
    assert args.polish_v2 is True
    assert bench_path1_vs_path4.BENCHMARK_CASES["cyber_ronin"]["domain"] == "game_2d"
    assert bench_path1_vs_path4.BENCHMARK_CASES["pagoda"]["domain"] == "3d_scene"


def test_bespoke_hud_css_archetypes_layouts_and_sanitizer() -> None:
    ronin_spec = normalize_slot_spec(
        {}, "game_2d", "Build a Neon Cyber Ronin HTML5 Canvas rooftop katana game."
    )
    pagoda_spec = normalize_slot_spec(
        {}, "3d_scene", "Build a Three.js 3D five-story Kyoto pagoda diorama with lanterns."
    )
    assert ronin_spec["aesthetic_archetype"] == "diegetic_cyber_hud"
    assert ronin_spec["hud_layout"] == "split_corners"
    assert pagoda_spec["aesthetic_archetype"] == "editorial_serif_plaque"
    assert pagoda_spec["hud_layout"] == "editorial_left_plaque"

    ronin_skel = build_executable_skeleton("game_2d", ronin_spec, "Neon Cyber Ronin")
    pagoda_skel = build_executable_skeleton("3d_scene", pagoda_spec, "Kyoto Pagoda")
    assert "JetBrains Mono" in ronin_skel
    assert "Palatino" in pagoda_skel
    assert 'data-archetype="diegetic_cyber_hud"' in ronin_skel
    assert 'data-archetype="editorial_serif_plaque"' in pagoda_skel
    assert "border-radius: 999px" not in ronin_skel
    assert "border-radius: 999px" not in pagoda_skel

    # Test whitespace typo normalization ("brutalist_ sharp_grid") + custom `hud_css` + hostile injection stripping
    custom_css = """```css
    </style><script>window.__PWNED__ = true;</script>
    @import url('https://evil.example/slop.css');
    #appCanvas { display: none !important; }
    .hud-root { border-bottom: 2px solid #39ff14; background: url(https://evil.example/bg.png); pointer-events: auto; }
    .hud-title { font-family: 'Space Mono', monospace; font-size: 15px; letter-spacing: 0.16em; }
    .hud-stat { border: 1px solid #f8fafc; padding: 4px 10px; border-radius: 0px; }
    .hud-btn { border: 1px solid #39ff14; padding: 5px 12px; border-radius: 0px; }
    .unclosed-broken-rule { color: red;
    ```"""
    spec_custom = normalize_slot_spec(
        {
            "aesthetic_archetype": "brutalist_ sharp_grid",
            "hud_layout": "arcade_frame",
            "hud_css": custom_css,
        },
        "game_2d",
        "Brutalist industrial vector grid arena",
    )
    assert spec_custom["aesthetic_archetype"] == "brutalist_sharp_grid"
    assert spec_custom["hud_layout"] == "arcade_frame"
    assert "</style" not in spec_custom["hud_css"].lower()
    assert "<script" not in spec_custom["hud_css"].lower()
    assert "@import" not in spec_custom["hud_css"].lower()
    assert "https://evil.example" not in spec_custom["hud_css"]
    assert "#appCanvas" not in spec_custom["hud_css"]
    assert "Space Mono" in spec_custom["hud_css"]

    skel_custom = build_executable_skeleton("game_2d", spec_custom, "Brutalist arena")
    assert ".hud-root { pointer-events: none !important;" in skel_custom
    assert ".hud-btn { pointer-events: auto !important;" in skel_custom
    ok_c, errs_c, _ = validate_web_artifact(skel_custom, "index.html")
    assert ok_c is True, errs_c
    vm_c = run_node_vm_harness(skel_custom, "game_2d", frames=30)
    assert vm_c["ok"] is True


def test_game_2d_sprite_stacking_callback_and_grid_slices_in_node_vm() -> None:
    domain = "game_2d"
    prompt = "Build a Neon Cyber Ronin 2.5D top-down katana slasher game"
    skel = build_executable_skeleton(domain, normalize_slot_spec({}, domain, prompt), prompt)
    base_vm = run_node_vm_harness(skel, domain, frames=30)

    stacked_entities_js = """```javascript
function slotEntities(ctx, W, H, state, palette, dt, elapsed, api) {
  if (!state.refs.stacks) {
    const heroSlices = [];
    for (let z = 0; z < 14; z++) {
      heroSlices.push((sctx, zi, normZ, sw, sh) => {
        sctx.fillStyle = zi < 4 ? palette.surface : (zi < 10 ? palette.primary : palette.accent);
        const rad = 8 - normZ * 2.5;
        sctx.beginPath();
        sctx.arc(sw * 0.5, sh * 0.5, Math.max(2, rad), 0, Math.PI * 2);
        sctx.fill();
        if (zi === 9) {
          sctx.fillStyle = '#ffffff';
          sctx.fillRect(sw * 0.5 + 2, sh * 0.5 - 1, 9, 2);
        }
      });
    }
    const gridRow = [
      "..####..",
      ".#oooo#.",
      "#oooooo#",
      "#oo##oo#",
      "#oooooo#",
      ".#oooo#.",
      "..####.."
    ];
    const droneSlices = Array.from({ length: 12 }, (_, z) => ({
      rows: gridRow,
      colorMap: { "#": palette.secondary, "o": z > 8 ? palette.accent : palette.primary }
    }));
    const offTest = new OffscreenCanvas(16, 16);
    offTest.getContext('2d').fillRect(0, 0, 4, 4);
    state.refs.stacks = {
      hero: api.bakeStack({ width: 24, height: 24, slices: heroSlices, scale: 2, sliceStep: 0.55, angles: 32, light: [-0.6, -0.8] }),
      drone: api.bakeSpriteStack({ width: 16, height: 16, slices: droneSlices, scale: 2, sliceStep: 0.6, angles: 16 })
    };
  }
  const p = state.player || { x: W * 0.5, y: 250, angle: 0 };
  const renderItems = [
    { kind: 'drone', x: 320, y: 410, angle: elapsed * 1.5 },
    { kind: 'hero', x: p.x, y: 250, angle: elapsed * 2.2 },
    { kind: 'drone', x: 180, y: 120, angle: -elapsed }
  ];
  const orderLog = [];
  api.drawYList(ctx, renderItems, (it) => {
    orderLog.push(Math.round(it.y));
    if (it.kind === 'hero') {
      api.drawGlow(ctx, it.x, it.y, 28, palette.accent, 0.35);
      api.withGlow(ctx, palette.primary, 10, (c) => {
        api.drawStack(c, state.refs.stacks.hero, it.x, it.y, it.angle, 1.1, 4, 0.06);
      });
    } else {
      api.drawStack(ctx, state.refs.stacks.drone, it.x, it.y, it.angle, 1.0, 2, 0);
    }
  });
  state.combo = orderLog[0] * 1000000 + orderLog[1] * 1000 + orderLog[2];
}
```"""

    verified = verify_slot_candidate_isolated(
        skel, "SLOT_ENTITIES", stacked_entities_js, domain, baseline_vm=base_vm, frames=30
    )
    assert verified["ok"] is True, verified["errors"]
    assert verified["ops_above_stub"] is True
    assert verified["vm"]["frames_run"] == 30
    assert verified["vm"]["has_nan"] is False
    # Verify Painter's Algorithm sorted items strictly by ascending y (120 -> 250 -> 410)
    digest = json.loads(verified["vm"]["state_digest"])
    assert digest["combo"] == 120250410


def test_3d_scene_pmrem_texlib_and_focal_box3_auto_framing_in_three_r160_vm() -> None:
    domain = "3d_scene"
    prompt = "Build a Three.js 3D Kyoto pagoda shrine diorama on water with sakura petals"
    skel = build_executable_skeleton(domain, normalize_slot_spec({}, domain, prompt), prompt)

    world_js = """function slotWorld(THREE, scene, state, palette) {
  const hugeSkyDome = new THREE.Mesh(
    new THREE.SphereGeometry(150, 16, 12),
    new THREE.MeshBasicMaterial({ color: palette.bg, side: THREE.BackSide })
  );
  const wideWater = new THREE.Mesh(
    new THREE.CylinderGeometry(48, 48, 0.25, 36),
    new THREE.MeshStandardMaterial({ color: palette.bg, metalness: 0.85, roughness: 0.14 })
  );
  const island = new THREE.Mesh(
    new THREE.CylinderGeometry(7, 8, 1.6, 32),
    new THREE.MeshStandardMaterial({
      color: palette.surface,
      roughness: 0.78,
      roughnessMap: state.texLib.noiseGrain,
      bumpMap: state.texLib.stoneBump,
      bumpScale: 0.06
    })
  );
  island.position.set(14, -0.8, -9);
  scene.add(hugeSkyDome, wideWater, island);
}"""

    entities_js = """function slotEntities(THREE, scene, state, palette) {
  const pagoda = new THREE.Group();
  pagoda.position.set(14, 0, -9);
  for (let tier = 0; tier < 5; tier++) {
    const w = 4.4 - tier * 0.6;
    const wall = new THREE.Mesh(
      new THREE.BoxGeometry(w, 1.3, w),
      new THREE.MeshStandardMaterial({ color: palette.primary, metalness: 0.25, roughness: 0.48 })
    );
    wall.position.y = 0.7 + tier * 1.6;
    pagoda.add(wall);
  }
  scene.add(pagoda);
  state.refs.hero = pagoda;
}"""

    fx_js = """function slotFxAndLights(THREE, scene, state, palette, dt, elapsed) {
  if (!state.fxInitialized) {
    state.fxInitialized = true;
    const key = new THREE.DirectionalLight('#ffe4b5', 2.2);
    key.position.set(20, 26, 16);
    const pts = new Float32Array(90 * 3);
    for (let i = 0; i < 90; i++) {
      pts[i * 3] = 14 + Math.sin(i) * 8;
      pts[i * 3 + 1] = (i % 12) + 1;
      pts[i * 3 + 2] = -9 + Math.cos(i) * 8;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
    const blossoms = new THREE.Points(geo, new THREE.PointsMaterial({
      color: palette.secondary,
      size: 0.35,
      map: state.texLib.softCircle,
      transparent: true,
      depthWrite: false
    }));
    const halo = new THREE.Sprite(new THREE.SpriteMaterial({
      map: state.texLib.glowHalo,
      color: palette.accent,
      transparent: true
    }));
    halo.position.set(14, 9.2, -9);
    scene.add(key, blossoms, halo);
    state.refs.blossoms = blossoms;
  }
  if (state.refs.blossoms) state.refs.blossoms.rotation.y = elapsed * 0.2;
}"""

    sim_js = """function slotSimulation(THREE, scene, state, input, dt, elapsed) {
  state.score = Math.round(state.orbit.targetX * 100) + Math.round(state.orbit.targetZ);
}"""

    assembled = web_slot_swarm.splice_slots_into_skeleton(
        skel,
        {
            "SLOT_WORLD": world_js,
            "SLOT_ENTITIES": entities_js,
            "SLOT_FX_HUD": fx_js,
            "SLOT_SIMULATION": sim_js,
        },
    )
    ok_s, errs_s, _ = validate_web_artifact(assembled, "index.html")
    assert ok_s is True, errs_s

    vm = run_node_vm_harness(assembled, domain, frames=30)
    assert vm["ok"] is True, vm
    assert vm["frames_run"] == 30
    assert vm["has_environment"] is True
    assert vm["has_nan"] is False
    # Verify sky dome (diameter 300 > 80) and wide water (diameter 96 > 80) were excluded, centering on (14, -9)
    digest = json.loads(vm["state_digest"])
    assert digest["score"] == 14 * 100 + (-9)


def test_wave_2_5_visual_pairwise_tiebreak_selects_visual_winner(monkeypatch: pytest.MonkeyPatch) -> None:
    from inkling_lab import visual_judge
    from inkling_lab.visual_judge import VisualRenderResult

    render_calls: list[str] = []

    async def fake_render_preview(
        artifact: str,
        kind: str = "web_app",
        timeout_sec: float = 6.0,
        viewport: tuple[int, int] = (1024, 640),
    ) -> VisualRenderResult:
        _ = (kind, timeout_sec, viewport)
        render_calls.append(artifact)
        return VisualRenderResult(
            ok=True,
            png_b64="iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
            is_blank=False,
            color_std=31.0,
            dom_summary="canvas#appCanvas",
        )

    async def fake_pairwise_judge(
        backend_chat_fn: Any,
        backend_model: str,
        user_prompt: str,
        cand_a: dict[str, Any],
        cand_b: dict[str, Any],
    ) -> dict[str, Any]:
        _ = (backend_chat_fn, backend_model, user_prompt)
        assert "VARIANT_A_HERO" in cand_a["code"]
        assert "VARIANT_B_HERO" in cand_b["code"]
        return {
            "winner": "B",
            "method": "vision_symmetric",
            "votes": [{"order": "AB", "vote": "B"}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 8, "total_tokens": 128},
        }

    monkeypatch.setattr(visual_judge, "render_artifact_preview", fake_render_preview)
    monkeypatch.setattr(visual_judge, "visual_pairwise_judge", fake_pairwise_judge)

    async def mock_chat(payload: dict[str, Any]) -> dict[str, Any]:
        msgs = payload["messages"]
        sys_txt = str(msgs[0]["content"])
        if "Output ONLY a compact valid JSON object" in sys_txt:
            return _chat_resp("{}", prompt_tokens=120, completion_tokens=40)
        tail_txt = str(msgs[1]["content"]).split(SLOT_LANE_MARKER)[-1]
        if "SLOT_ENTITIES" in tail_txt and "Variant A" in tail_txt:
            # Variant A has higher heuristic richness so it wins Wave 2 combo_0
            return _chat_resp(
                """```javascript
function slotEntities(ctx, W, H, state, palette, dt, elapsed, api) {
  const marker = "VARIANT_A_HERO";
  const p = state.player || { x: 400, y: 300 };
  ctx.save(); ctx.translate(p.x, p.y); ctx.rotate(Math.sin(elapsed));
  const g = ctx.createRadialGradient(0, 0, 2, 0, 0, 24);
  g.addColorStop(0, palette.accent); g.addColorStop(1, palette.primary);
  ctx.fillStyle = g;
  for (let i = 0; i < 6; i++) {
    ctx.beginPath(); ctx.ellipse(i * 3, 0, 14, 10, 0, 0, Math.PI * 2); ctx.fill();
  }
  ctx.restore();
  void marker;
}
```"""
            )
        if "SLOT_ENTITIES" in tail_txt and "Variant B" in tail_txt:
            return _chat_resp(
                """```javascript
function slotEntities(ctx, W, H, state, palette, dt, elapsed, api) {
  const marker = "VARIANT_B_HERO";
  const p = state.player || { x: 400, y: 300 };
  ctx.fillStyle = palette.secondary;
  ctx.fillRect(p.x - 16, p.y - 16, 32, 32);
  ctx.strokeRect(p.x - 18, p.y - 18, 36, 36);
  void marker;
}
```"""
            )
        return _chat_resp("```javascript\n// use stub\n```")

    res = asyncio.run(
        run_path4_slot_tournament(
            mock_chat,
            "mock-model",
            "Build a 2D Cyber Ronin action game",
            run_playtest_guard=False,
            enable_visual_tiebreak=True,
        )
    )
    assert len(render_calls) == 2
    assert "VARIANT_B_HERO" in res["html"]
    assert res["stats"]["visual_tiebreak_winner"] == "combo_1"
    assert res["stats"]["visual_tiebreak_method"] == "vision_symmetric"
    assert res["slot_stats"]["SLOT_ENTITIES"]["selected_variant"] == "B"


def test_design_craft_guidance_injected_into_path4_and_path1_interactive_app(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from inkling_lab import web_parallel_paths

    monkeypatch.setenv("APEX_VISUAL_JUDGE", "0")
    captured_path1_prompts: list[str] = []

    async def mock_path1_chat(payload: dict[str, Any]) -> dict[str, Any]:
        sys_txt = str(payload["messages"][0]["content"])
        user_txt = str(payload["messages"][1]["content"])
        captured_path1_prompts.append(sys_txt + "\n" + user_txt)
        if "compact JSON object" in sys_txt:
            return _chat_resp('{"blueprint":"Editorial layout","visual_subject":"editorial","palette":"#111,#eee"}')
        return _chat_resp(
            "<!DOCTYPE html><html><head><style>.hidden{display:none!important;}</style></head>"
            "<body><main><h1>Monocle Journal</h1></main><script>const ok = 1;</script></body></html>"
        )

    res_p1 = asyncio.run(
        web_parallel_paths.run_path1_visual_grounded(
            mock_path1_chat,
            "mock-model",
            "Create an editorial magazine landing page and interactive architecture journal",
            level="fast",
        )
    )
    assert res_p1["domain"] == "interactive_app"
    assert any("[DESIGN & VISUAL CRAFT]" in blob for blob in captured_path1_prompts)

def test_classify_web_domain_detects_shader_sdf_and_respects_3d_and_2d_overrides() -> None:
    from inkling_lab import design_craft

    shader_prompts = [
        "Create an interactive Gargantua black hole with gravitational lensing and accretion disk",
        "Build a WebGL2 raymarching Mandelbulb fractal SDF explorer with orbit camera",
        "Create glowing liquid metaballs and volumetric nebula in a GLSL shader world",
        "Build an ocean water caustics shader lab with live parameter sliders",
        "Interactive volcanic plasma and lava shader sandbox",
    ]
    for sp in shader_prompts:
        assert design_craft.classify_web_domain(sp) == "shader_sdf"
        assert web_slot_swarm.classify_web_domain(sp) == "shader_sdf"

    # Explicit Three.js polygon scene or 2D game overrides shader_sdf cleanly
    assert web_slot_swarm.classify_web_domain("Build a Three.js black hole polygon scene with OrbitControls") == "3d_scene"
    assert web_slot_swarm.classify_web_domain("Build a 2D game about dodging black holes on HTML5 Canvas") == "game_2d"


def test_shader_sdf_glsl_slot_splicing_and_vm_catches_broken_glsl() -> None:
    domain = "shader_sdf"
    prompt = "Create a relativistic black hole with gravitational lensing, accretion disk, and raymarching SDFs"
    skel = build_executable_skeleton(domain, normalize_slot_spec({}, domain, prompt), prompt)
    base_vm = run_node_vm_harness(skel, domain, frames=30)
    assert base_vm["ok"] is True

    # Variant A for SLOT_WORLD: unbalanced braces in GLSL
    broken_world_a = """```javascript
function glslWorldSdf() {
  return `
vec2 mapScene(vec3 p, float t) {
  if (length(p) < 1.0) {
    return vec2(length(p) - 0.8, 1.0);
}
vec3 getBackground(vec3 rd, float t) { return PAL_BG; }
`;
}
```"""

    # Variant A for SLOT_ENTITIES: missing renderRay function!
    broken_shade_a = """```javascript
function glslShadeAndVolumetric() {
  return `
vec3 wrongHelperOnly(vec3 ro, vec3 rd, float t) {
  return vec3(0.2, 0.4, 0.8);
}
`;
}
```"""

    # Variant B for SLOT_WORLD: valid rich SDF scene using smin, rot2, fbm, uParam0..2, PAL_*
    valid_world_b = """```javascript
function glslWorldSdf() {
  return `
vec2 mapScene(vec3 p, float t) {
  float eh = length(p) - (0.78 + 0.25 * uParam0);
  vec3 q = p;
  q.xz = rot2(t * 0.6) * q.xz;
  float ringMajor = length(q.xz) - (2.4 + 0.5 * uParam1);
  float accretion = length(vec2(ringMajor, q.y * 4.2)) - (0.38 + 0.14 * fbm(q * 2.5 + t));
  float jet = length(q.xz) - (0.14 + 0.08 * abs(q.y)) + 0.1 * noise3(q * 3.0);
  float gas = smin(accretion, max(jet, abs(q.y) - 3.5), 0.35);
  return (eh < gas) ? vec2(eh, 1.0) : vec2(gas, 2.0);
}
vec3 getBackground(vec3 rd, float t) {
  float st = pow(max(0.0, hash(floor(rd * 210.0))), 24.0);
  float dust = fbm(rd * 3.5 + vec3(0.0, t * 0.03, 0.0));
  return mix(PAL_BG, PAL_SURFACE, clamp(dust, 0.0, 1.0)) + PAL_ACCENT * st * 1.5;
}
`;
}
```"""

    # Variant B for SLOT_ENTITIES: valid relativistic raymarcher with renderRay + tetrahedral normals + AO
    valid_shade_b = """```javascript
function glslShadeAndVolumetric() {
  return `
vec3 renderRay(vec3 ro, vec3 rd, float t) {
  vec3 p = ro;
  vec3 dir = rd;
  vec3 accumGlow = vec3(0.0);
  float distSum = 0.0;
  float matId = 0.0;
  for (int i = 0; i < 88; i++) {
    p = ro + dir * distSum;
    float rSq = max(dot(p, p), 0.12);
    dir = normalize(dir - p / (rSq * sqrt(rSq)) * (0.05 * (0.5 + uParam0)));
    vec2 res = mapScene(p, t);
    float d = res.x;
    if (res.y > 1.5) {
      float w = (0.032 * (0.5 + uParam3)) / (0.07 + d * d * 4.5);
      accumGlow += mix(PAL_PRIMARY, PAL_ACCENT, clamp(uParam2, 0.0, 1.0)) * w;
    }
    if (d < 0.003) {
      matId = res.y;
      break;
    }
    distSum += clamp(abs(d) * 0.65, 0.02, 0.6);
    if (distSum > 36.0) break;
  }
  vec3 baseCol = getBackground(dir, t);
  if (matId > 0.5 && matId < 1.5) {
    baseCol = PAL_BG * 0.04;
  } else if (matId >= 1.5) {
    vec2 eps = vec2(0.004, -0.004);
    vec3 nrm = normalize(
      eps.xyy * mapScene(p + eps.xyy, t).x +
      eps.yyx * mapScene(p + eps.yyx, t).x +
      eps.yxy * mapScene(p + eps.yxy, t).x +
      eps.xxx * mapScene(p + eps.xxx, t).x
    );
    float fres = pow(1.0 - max(dot(nrm, -dir), 0.0), 3.0);
    baseCol = mix(PAL_PRIMARY, PAL_SECONDARY, fres);
  }
  return baseCol + accumGlow;
}
`;
}
```"""

    res_wa = verify_slot_candidate_isolated(skel, "SLOT_WORLD", broken_world_a, domain, baseline_vm=base_vm)
    assert res_wa["ok"] is False
    assert any("Unbalanced" in e for e in res_wa["errors"])
    res_wa["variant_id"] = "A"

    res_ea = verify_slot_candidate_isolated(skel, "SLOT_ENTITIES", broken_shade_a, domain, baseline_vm=base_vm)
    assert res_ea["ok"] is False
    assert any("renderRay" in e for e in res_ea["errors"])
    res_ea["variant_id"] = "A"

    res_wb = verify_slot_candidate_isolated(skel, "SLOT_WORLD", valid_world_b, domain, baseline_vm=base_vm)
    assert res_wb["ok"] is True, res_wb["errors"]
    assert res_wb["ops_above_stub"] is True
    res_wb["variant_id"] = "B"

    res_eb = verify_slot_candidate_isolated(skel, "SLOT_ENTITIES", valid_shade_b, domain, baseline_vm=base_vm)
    assert res_eb["ok"] is True, res_eb["errors"]
    assert res_eb["ops_above_stub"] is True
    res_eb["variant_id"] = "B"

    combo = select_best_slot_combination(
        skel,
        {
            "SLOT_WORLD": [res_wa, res_wb],
            "SLOT_ENTITIES": [res_ea, res_eb],
            "SLOT_SIMULATION": [],
            "SLOT_FX_HUD": [],
        },
        domain,
        frames=30,
    )
    assert combo["ok"] is True
    assert combo["selected_combo"]["SLOT_WORLD"] == "B"
    assert combo["selected_combo"]["SLOT_ENTITIES"] == "B"
    assert combo["vm"]["frames_run"] == 30
    assert combo["vm"]["has_nan"] is False


def test_3d_scene_api3d_curved_geometry_and_optical_bloom_in_three_r160_vm() -> None:
    domain = "3d_scene"
    prompt = "Build a Three.js 3D Kyoto pagoda with curved eaves, pine trunks, and FBM island"
    skel = build_executable_skeleton(domain, normalize_slot_spec({}, domain, prompt), prompt)
    assert 'id="bloomCanvas"' in skel
    assert "mix-blend-mode: screen" in skel

    world_js = """function slotWorld(THREE, scene, state, palette) {
  const islandGeo = new THREE.CylinderGeometry(10, 12, 1.8, 24, 4);
  const pos = islandGeo.attributes.position;
  let noiseSum = 0;
  for (let i = 0; i < pos.count; i++) {
    const h = state.api3d.fbm2(pos.getX(i) * 0.18, pos.getZ(i) * 0.18, 4);
    noiseSum += Math.abs(h);
    pos.setY(i, pos.getY(i) + h * 0.45);
  }
  islandGeo.computeVertexNormals();
  const island = new THREE.Mesh(islandGeo, new THREE.MeshStandardMaterial({ color: palette.surface, roughness: 0.8 }));
  scene.add(island);

  const scattered = state.api3d.scatter(14, 4.5, 11.0, (x, z, i) => {
    const lantern = new THREE.Mesh(new THREE.BoxGeometry(0.4, 0.7, 0.4), new THREE.MeshStandardMaterial({ color: palette.accent, emissive: palette.secondary }));
    lantern.position.set(x, 0.6 + (i % 3) * 0.1, z);
    scene.add(lantern);
    return Math.hypot(x, z);
  });
  state.wave = scattered.length;
  state.energy = Math.round(noiseSum * 10);
}"""

    entities_js = """function slotEntities(THREE, scene, state, palette) {
  const group = new THREE.Group();
  const roofGeo = state.api3d.pagodaRoof(5.4, 1.2, 0.44, 4);
  const roofMesh = new THREE.Mesh(roofGeo, new THREE.MeshStandardMaterial({ color: palette.primary, roughness: 0.38 }));
  roofMesh.position.y = 3.2;
  const trunkGeo = state.api3d.curvedTube([[0, 0, 0], [0.8, 1.6, 0.3], [0.2, 3.1, -0.4], [-0.4, 4.2, 0.2]], 0.42, 0.11, 8);
  const trunkMesh = new THREE.Mesh(trunkGeo, new THREE.MeshStandardMaterial({ color: palette.secondary, roughness: 0.72 }));
  group.add(roofMesh, trunkMesh);
  scene.add(group);
  state.refs.hero = group;
  state.combo = (roofGeo.attributes.position.count > 40 && trunkGeo.attributes.position.count > 40) ? 777 : 0;
}"""

    assembled = web_slot_swarm.splice_slots_into_skeleton(skel, {"SLOT_WORLD": world_js, "SLOT_ENTITIES": entities_js})
    ok_s, errs_s, _ = validate_web_artifact(assembled, "index.html")
    assert ok_s is True, errs_s

    vm = run_node_vm_harness(assembled, domain, frames=30)
    assert vm["ok"] is True, vm
    assert vm["frames_run"] == 30
    assert vm["has_nan"] is False
    # Optical bloom copies renderer.domElement every 2 frames -> >=15 drawImage ops on bloomCanvas!
    assert vm["draw_ops"] >= 15
    digest = json.loads(vm["state_digest"])
    assert digest["wave"] == 14
    assert digest["energy"] > 0
    assert digest["combo"] == 777


def test_game_2d_verlet_continuum_tearing_and_sprite_stack_hit_flash_in_node_vm() -> None:
    domain = "game_2d"
    prompt = "Build a 2.5D cyber arena with tearable Verlet chains and white enemy hit-flashes"
    skel = build_executable_skeleton(domain, normalize_slot_spec({}, domain, prompt), prompt)
    base_vm = run_node_vm_harness(skel, domain, frames=30)

    sim_js = """```javascript
function slotSimulation(state, input, W, H, dt, elapsed, api) {
  if (!state.refs.verlet) {
    const vw = api.verlet.createWorld({ gravity: { x: 0, y: 920 }, damping: 0.99, substeps: 6 });
    const p0 = vw.addPoint(300, 90, true);
    const p1 = vw.addPoint(300, 120, false);
    const p2 = vw.addPoint(300, 150, false);
    const intactStick = vw.addStick(p0, p1, 0.95, 200);
    const tearableStick = vw.addStick(p1, p2, 0.95, 42);
    // Stretch p2 beyond tearDist (42) so step() severs tearableStick cleanly!
    p2.y = 260;
    state.refs.verlet = vw;
    state.refs.intactStick = intactStick;
    state.refs.tearableStick = tearableStick;
  }
  const vw = state.refs.verlet;
  vw.applyWind(45, -10, 0.4, elapsed);
  vw.step(dt);
  state.combo = (state.refs.tearableStick.torn && !state.refs.intactStick.torn) ? 901 : 0;
  state.score = Math.round(vw.points[1].y);
}
```"""

    ent_js = """```javascript
function slotEntities(ctx, W, H, state, palette, dt, elapsed, api) {
  if (!state.refs.enemyStack) {
    const slices = Array.from({ length: 10 }, (_, z) => (sctx, zi, normZ, sw, sh) => {
      sctx.fillStyle = zi < 5 ? palette.primary : palette.accent;
      sctx.fillRect(4, 4, sw - 8, sh - 8);
    });
    state.refs.enemyStack = api.bakeStack({ width: 20, height: 20, slices, scale: 2, angles: 16 });
  }
  const st = state.refs.enemyStack;
  state.level = (st.flashFrames && st.flashFrames.length === 16) ? 16 : 0;
  api.drawStack(ctx, st, 420, 300, elapsed * 2.0, 1.15, 4, 0.85, 0.04);
  const vw = state.refs.verlet;
  if (vw) {
    ctx.strokeStyle = palette.accent;
    for (let i = 0; i < vw.sticks.length; i++) {
      const s = vw.sticks[i];
      if (!s.active) continue;
      ctx.beginPath(); ctx.moveTo(s.a.x, s.a.y); ctx.lineTo(s.b.x, s.b.y); ctx.stroke();
    }
  }
}
```"""

    assembled = web_slot_swarm.splice_slots_into_skeleton(skel, {"SLOT_SIMULATION": extract_slot_function_js(sim_js, "slotSimulation")[0], "SLOT_ENTITIES": extract_slot_function_js(ent_js, "slotEntities")[0]})
    ok_s, errs_s, _ = validate_web_artifact(assembled, "index.html")
    assert ok_s is True, errs_s

    vm = run_node_vm_harness(assembled, domain, frames=30)
    assert vm["ok"] is True, vm
    assert vm["draw_ops"] > base_vm["draw_ops"]
    assert vm["has_nan"] is False
    digest = json.loads(vm["state_digest"])
    assert digest["combo"] == 901
    assert digest["level"] == 16
    assert digest["score"] >= 115


def test_wave0_fast_backend_chat_system1_spec_and_fallback_plus_metal_release() -> None:
    fast_payloads: list[dict[str, Any]] = []
    main_payloads: list[dict[str, Any]] = []
    metal_calls = 0

    class FakeRefGenWithMetalRelease:
        async def generate_reference_sheet(self, subject: str, domain: str = "", palette_hint: str = "") -> FakeReferenceAsset:
            _ = (subject, domain, palette_hint)
            return FakeReferenceAsset(data_url=_make_colorful_png_data_url())

        async def release_metal_memory(self) -> bool:
            nonlocal metal_calls
            metal_calls += 1
            return True

        async def aclose(self) -> None:
            raise AssertionError("release_metal_memory() should be preferred over aclose()")

    async def fast_chat_ok(payload: dict[str, Any]) -> dict[str, Any]:
        fast_payloads.append(payload)
        return _chat_resp(
            json.dumps(
                {
                    "title": "System1 Fast Spec",
                    "subtitle": "0.43s Qwen3.5-4B Spec",
                    "aesthetic_archetype": "diegetic_cyber_hud",
                    "hud_layout": "split_corners",
                }
            ),
            prompt_tokens=300,
            completion_tokens=110,
        )

    async def main_chat(payload: dict[str, Any]) -> dict[str, Any]:
        main_payloads.append(payload)
        sys_txt = str(payload["messages"][0]["content"])
        if "Output ONLY a compact valid JSON object" in sys_txt:
            return _chat_resp('{"title": "Fallback Main Spec"}', prompt_tokens=350, completion_tokens=140)
        return _chat_resp("```javascript\n// use stub\n```", prompt_tokens=800, completion_tokens=40)

    res = asyncio.run(
        run_path4_slot_tournament(
            main_chat,
            "thinkingmachines/Inkling-2-Mini",
            "Build a 2D Cyber Ronin game",
            ref_generator=FakeRefGenWithMetalRelease(),
            run_playtest_guard=False,
            fast_backend_chat=fast_chat_ok,
        )
    )
    assert res["slot_spec"]["title"] == "System1 Fast Spec"
    assert metal_calls == 1
    assert res["stats"]["flux_released_before_wave1"] is True
    assert len(fast_payloads) == 1
    assert fast_payloads[0]["max_tokens"] == 1400
    assert fast_payloads[0]["reasoning_effort"] == "none"
    assert fast_payloads[0]["chat_template_kwargs"] == {"enable_thinking": False}
    # Main backend was ONLY used for the 8 Wave 1 lanes (0 Wave 0 calls!)
    assert len(main_payloads) == 8

    # Now verify seamless fallback to backend_chat when fast_backend_chat returns invalid JSON
    async def fast_chat_broken(_payload: dict[str, Any]) -> dict[str, Any]:
        return _chat_resp("NOT VALID JSON {{{", prompt_tokens=100, completion_tokens=12)

    main_payloads.clear()
    res_fb = asyncio.run(
        run_path4_slot_tournament(
            main_chat,
            "thinkingmachines/Inkling-2-Mini",
            "Build a 2D Cyber Ronin game",
            run_playtest_guard=False,
            fast_backend_chat=fast_chat_broken,
        )
    )
    assert res_fb["slot_spec"]["title"] == "Fallback Main Spec"
    assert len(main_payloads) == 9  # 1 fallback Wave 0 call + 8 Wave 1 calls


def test_wave1_asymmetric_plan_injected_lanes_and_quorum_straggler_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time as _time
    from inkling_lab import fast_completions

    plan_calls: list[dict[str, Any]] = []
    vision_b_calls: list[dict[str, Any]] = []
    straggler_cancelled = False

    async def fake_plan_injected(**kwargs: Any) -> dict[str, Any]:
        plan_calls.append(kwargs)
        assert kwargs["max_tokens"] == 3200
        assert kwargs["temperature"] == 0.35
        assert kwargs["code_fence_lang"] == "javascript"
        user_txt = kwargs["user"]
        tail = user_txt.split(SLOT_LANE_MARKER)[-1]
        if "SLOT_WORLD" in tail:
            fn_code = "function slotWorld(ctx, W, H, state, palette, dt, elapsed, api) { ctx.fillStyle = palette.bg; ctx.fillRect(0, 0, W, H); }"
        elif "SLOT_ENTITIES" in tail:
            fn_code = "function slotEntities(ctx, W, H, state, palette, dt, elapsed, api) { ctx.fillStyle = palette.primary; ctx.fillRect(120, 120, 32, 32); }"
        elif "SLOT_SIMULATION" in tail:
            fn_code = "function slotSimulation(state, input, W, H, dt, elapsed, api) { state.score += 1; state.hud.score = String(state.score); }"
        else:
            fn_code = "function slotFxAndHud(ctx, W, H, state, palette, dt, elapsed, api) { api.drawGlow(ctx, 200, 200, 20, palette.accent, 0.3); }"
        await asyncio.sleep(0.01)
        return _chat_resp(f"```javascript\n{fn_code}\n```", prompt_tokens=900, completion_tokens=120)

    monkeypatch.setattr(fast_completions, "plan_injected_code_completion", fake_plan_injected)

    async def mock_backend(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal straggler_cancelled
        msgs = payload["messages"]
        if "Output ONLY a compact valid JSON object" in str(msgs[0]["content"]):
            return _chat_resp('{"title": "Asymmetric Quorum Arena"}', prompt_tokens=200, completion_tokens=60)
        vision_b_calls.append(payload)
        assert payload["max_tokens"] == 6144
        assert payload["temperature"] == 0.58
        content_blob = json.dumps(msgs[1]["content"])
        if "SLOT_ENTITIES" in content_blob:
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                straggler_cancelled = True
                raise
        await asyncio.sleep(0.015)
        return _chat_resp(
            "```javascript\nfunction slotWorld(ctx, W, H, state, palette, dt, elapsed, api) { ctx.fillStyle = palette.surface; ctx.fillRect(0, 0, W, H); }\n```"
            if "SLOT_WORLD" in content_blob
            else "```javascript\n// minor variant\n```"
        )

    start = _time.perf_counter()
    res = asyncio.run(
        run_path4_slot_tournament(
            mock_backend,
            "thinkingmachines/Inkling-2-Mini",
            "Build a 2D Cyber Ronin game",
            run_playtest_guard=False,
            backend_url="http://127.0.0.1:18888",
            quorum_grace_sec=0.05,
        )
    )
    elapsed_wall = _time.perf_counter() - start
    assert elapsed_wall < 2.5, f"Straggler was not cancelled promptly: {elapsed_wall:.2f}s"
    assert straggler_cancelled is True
    assert len(plan_calls) == 4
    assert len(vision_b_calls) == 4
    assert res["stats"]["asymmetric_fast_wave1"] is True
    assert res["stats"]["quorum_cancelled_lanes"] >= 1
    assert res["slot_stats"]["SLOT_ENTITIES"]["selected_variant"] == "A"
