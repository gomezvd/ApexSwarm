"""Unit & integration tests for `inkling_lab.visual_taste_refiner` and v5.7 design_craft guardrails."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from inkling_lab import design_craft, visual_taste_refiner as vtr  # noqa: E402


DEAD_CANVAS_HTML = """<!DOCTYPE html>
<html lang="es"><head><meta charset="UTF-8"><style>
body { margin:0; display:flex; width:100vw; height:100vh; background:#0b0e14; color:#dde; font-family:sans-serif; }
aside { width:240px; padding:16px; background:#141824; font-size:8px; }
main { flex:1; }
canvas { width:100%; height:100%; display:block; background:#07080b; }
</style></head><body>
<aside><h3>OPTICA</h3><input type="date" id="d"><button>Mode</button></aside>
<main><canvas id="deadCv" width="800" height="600"></canvas></main>
<script>
const c = document.getElementById("deadCv").getContext("2d");
c.fillStyle = "#07080b"; c.fillRect(0, 0, 800, 600);
</script></body></html>
"""

HEALTHY_GALLERY_HTML = """<!DOCTYPE html>
<html lang="es"><head><meta charset="UTF-8"><style>
:root { --paper:#f3efe6; --ink:#141311; --accent:#d6361c; }
* { box-sizing:border-box; margin:0; padding:0; }
body { width:100vw; height:100vh; overflow:hidden; display:grid; grid-template-columns:280px 1fr; background:var(--paper); color:var(--ink); font-family:"Helvetica Neue",sans-serif; }
aside { padding:24px; border-right:1px solid rgba(20,19,17,0.2); display:flex; flex-direction:column; gap:14px; }
h1 { font-size:28px; line-height:1.1; }
p { font-size:13px; line-height:1.5; color:#444038; }
button { padding:10px 14px; font-size:12px; background:var(--ink); color:var(--paper); border:none; cursor:pointer; }
main { position:relative; min-height:0; overflow:hidden; }
canvas { width:100%; height:100%; display:block; }
</style></head><body>
<aside><h1>Estudio</h1><p>Composición suiza interactiva con retícula editorial.</p><button id="btn">Pulso</button></aside>
<main><canvas id="cv"></canvas></main>
<script>
const cv = document.getElementById("cv"), ctx = cv.getContext("2d");
let phase = 0;
function draw() {
  cv.width = cv.clientWidth || 1000; cv.height = cv.clientHeight || 800;
  ctx.fillStyle = "#f3efe6"; ctx.fillRect(0, 0, cv.width, cv.height);
  ctx.fillStyle = "#d6361c"; ctx.beginPath(); ctx.arc(cv.width*0.35, cv.height*0.42, 120, 0, Math.PI*2); ctx.fill();
  ctx.fillStyle = "#141311"; ctx.font = "800 130px Helvetica, Arial, sans-serif";
  ctx.fillText("AXIOM", cv.width*0.25 + Math.sin(phase)*20, cv.height*0.58);
  phase += 0.08;
  requestAnimationFrame(draw);
}
document.getElementById("btn").addEventListener("click", () => { phase += 1.5; });
draw();
</script></body></html>
"""


def test_design_craft_directions_for_rams_and_gallery():
    d_rams = design_craft.select_design_direction(
        "Crea un sintetizador estilo Dieter Rams / Teenage Engineering con Web Audio API"
    )
    assert d_rams.key == "industrial_braun"
    d_swiss = design_craft.select_design_direction(
        "Pieza de museo editorial con retícula suiza y tipografía cinética"
    )
    assert d_swiss.key == "gallery_archival"
    guidance = design_craft.build_web_craft_guidance(
        "Crea un sintetizador estilo Dieter Rams", "interactive_app"
    )
    assert "font-size >= 11px" in guidance
    assert "Frame-0" in guidance


def test_audit_catches_dead_canvas_and_empty_date():
    audit = asyncio.run(
        vtr.audit_rendered_html(
            DEAD_CANVAS_HTML,
            "Crea un sintetizador estilo Dieter Rams",
        )
    )
    assert audit.ok
    assert audit.canvas_is_dead is True
    assert audit.empty_date_inputs == 1
    assert any("DEAD/EMPTY PRIMARY CANVAS" in d for d in audit.hard_defects)
    assert any("AESTHETIC BETRAYAL" in d for d in audit.hard_defects)
    assert audit.is_ship_ready is False


def test_monotonic_ratchet_accepts_elevation_and_rejects_regression():
    # 1. Start from dead canvas, mock fixer returns healthy gallery -> MUST accept!
    async def good_fixer(_payload):
        return {
            "choices": [{"message": {"content": f"```html\n{HEALTHY_GALLERY_HTML}\n```"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 200, "total_tokens": 300},
        }

    res = asyncio.run(
        vtr.refine_html_taste_ratchet(
            DEAD_CANVAS_HTML,
            "Pieza editorial suiza de tipografía cinética",
            chat_fn=good_fixer,
            model_name="mock-model",
            max_rounds=1,
            target_craft=88.0,
        )
    )
    assert res["changed"] is True
    assert res["accepted_rounds"] == 1
    assert res["final_craft"] > res["initial_craft"] + 25.0
    assert res["final_audit"].canvas_is_dead is False

    # 2. Start from healthy gallery, mock fixer returns dead canvas -> MUST reject!
    async def bad_fixer(_payload):
        return {
            "choices": [{"message": {"content": f"```html\n{DEAD_CANVAS_HTML}\n```"}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 50, "total_tokens": 100},
        }

    res2 = asyncio.run(
        vtr.refine_html_taste_ratchet(
            HEALTHY_GALLERY_HTML,
            "Pieza editorial suiza de tipografía cinética",
            chat_fn=bad_fixer,
            model_name="mock-model",
            max_rounds=1,
            target_craft=99.0,
        )
    )
    assert res2["changed"] is False
    assert res2["accepted_rounds"] == 0
    assert res2["html"] == HEALTHY_GALLERY_HTML


def test_v572_multimodal_studio_elevation_attaches_screenshot() -> None:
    """When attach_screenshot=True and studio_elevation_mode=True, user content includes image_url."""
    audit = vtr.VisualTasteAudit(
        ok=True,
        craft_index_100=91.0,
        vgr_pass_count=8,
        art_direction_score=74.0,
        upgrade_directives=["Add volumetric additive spectral caustics", "Enlarge headline with clamp()"],
        screenshot_jpeg_b64="ZmFrZWpwZWc=",
    )
    assert not audit.is_ship_ready  # art_direction_score 74 < 87 blocks premature exit!
    msgs = vtr.build_refinement_prompt(
        "Crea un laboratorio óptico de cáusticas en español.",
        "<!doctype html><html><body><canvas></canvas></body></html>",
        audit,
        round_idx=1,
        studio_elevation_mode=True,
        attach_screenshot=True,
    )
    assert len(msgs) == 2
    assert "STUDIO ART-DIRECTION ELEVATION" in msgs[0]["content"]
    assert isinstance(msgs[1]["content"], list)
    assert msgs[1]["content"][1]["type"] == "image_url"
    assert "data:image/jpeg;base64,ZmFrZWpwZWc=" in msgs[1]["content"][1]["image_url"]["url"]


def test_v572_monotonic_visual_tournament_lock_rejects_regression(monkeypatch) -> None:
    """Even if cand has slightly higher Layer-1 craft, visual tournament lock rejects visual downgrade."""
    import asyncio

    html_a = "<!doctype html><html><head><style>body{margin:0}</style></head><body>" + ("A" * 1500) + "</body></html>"
    html_b = "<!doctype html><html><head><style>body{margin:0}</style></head><body>" + ("B" * 1500) + "</body></html>"

    audit_a = vtr.VisualTasteAudit(
        ok=True,
        craft_index_100=89.0,
        ao_score=8.5,
        js_error_count=0,
        canvas_is_dead=False,
        vgr_pass_count=8,
        art_direction_score=78.0,
        screenshot_jpeg_b64="aW1nQQ==",
    )
    audit_b = vtr.VisualTasteAudit(
        ok=True,
        craft_index_100=91.5,  # Higher Layer-1 craft, but visually worse!
        ao_score=8.8,
        js_error_count=0,
        canvas_is_dead=False,
        vgr_pass_count=8,
        art_direction_score=76.0,
        screenshot_jpeg_b64="aW1nQg==",
    )
    calls = {"audit": 0}

    async def fake_audit(html: str, prompt: str):
        calls["audit"] += 1
        return audit_a if calls["audit"] == 1 else audit_b

    async def fake_vgr(vision_chat, model_name, prompt, audit):
        return audit, {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}

    async def fake_chat(payload):
        return {"choices": [{"message": {"content": f"```html\n{html_b}\n```"}}], "usage": {"total_tokens": 50}}

    async def fake_vision(payload):
        # Side-by-side comparison confirms Candidate A (previous) looks visually better than B (new)!
        return {
            "choices": [{"message": {"content": '{"winner":"A","score_a":84,"score_b":52,"reason":"A has far richer optical glow"}'}}],
            "usage": {"total_tokens": 30},
        }

    monkeypatch.setattr(vtr, "audit_rendered_html", fake_audit)
    monkeypatch.setattr(vtr, "run_vgr_vision_gate", fake_vgr)

    res = asyncio.run(
        vtr.refine_html_taste_ratchet(
            html_a,
            "Laboratorio óptico",
            chat_fn=fake_chat,
            model_name="test-vlm",
            vision_chat=fake_vision,
            max_rounds=1,
        )
    )
    assert res["accepted_rounds"] == 0
    assert res["html"] == html_a  # Visual downgrade rejected!
