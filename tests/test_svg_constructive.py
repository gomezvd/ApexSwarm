"""Unit and sandbox integration tests for ApexSwarm/inkling_lab/svg_constructive.py."""

from __future__ import annotations

import asyncio
import base64
import math
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inkling_lab import routing, svg_constructive, visual_judge
from inkling_lab.svg_constructive import (
    SVG_KIT_PRELUDE_PY,
    SvgCanvas,
    belt_or_chain_path,
    catmull_rom_svg_path,
    execute_constructive_svg,
    lerp_pt,
    polar,
    run_constructive_svg_tournament,
    score_svg_candidate,
    solve_ik_2bone,
)
from scripts import apex_sandbox

BICYCLE_RIDER_SCRIPT = """
c = SvgCanvas(1000, 700, bg=c_bg if 'c_bg' in globals() else None)
sky = c.linear_grad("skyGrad", [(0.0, "#0f172a"), (0.65, "#1e293b"), (1.0, "#334155")])
sun = c.radial_grad("sunGlow", [(0.0, "#fbbf24", 0.9), (1.0, "#fbbf24", 0.0)])
sh = c.shadow_filter("bikeShadow", dx=0, dy=10, blur=14, opacity=0.32)
c.bg = sky

# Atmospheric backdrop & ground
c.circle((780, 160), 110, fill=sun)
c.smooth_shape([(0, 560), (260, 510), (580, 535), (1000, 500), (1000, 700), (0, 700)], closed=True, fill="#1e293b")
c.rect(0, 578, 1000, 122, fill="#0b1220")
c.ellipse((500, 585), 270, 16, fill="#020617", opacity=0.55)

# Exact bicycle anchor coordinates
rear_hub = (340.0, 485.0)
front_hub = (670.0, 485.0)
bb = (475.0, 492.0)
seat_top = (430.0, 345.0)
head_top = (625.0, 335.0)
bars = (605.0, 305.0)

with c.group(filter=sh):
    # Wheels & drivetrain chain
    c.spoked_wheel(rear_hub, r_tire=92, r_rim=78, r_hub=12, n_spokes=16, angle_deg=11)
    c.spoked_wheel(front_hub, r_tire=92, r_rim=78, r_hub=12, n_spokes=16, angle_deg=29)
    c.path(belt_or_chain_path(bb, 24, rear_hub, 11), fill="none", stroke="#94a3b8", stroke_width=3.2)
    c.circle(bb, 24, fill="#334155", stroke="#e2e8f0", stroke_width=2.5)

    # Diamond frame tubes
    for p_a, p_b in [
        (rear_hub, bb),
        (rear_hub, seat_top),
        (bb, seat_top),
        (bb, head_top),
        (seat_top, head_top),
        (head_top, front_hub),
    ]:
        c.line(p_a, p_b, stroke="#f97316", stroke_width=8)
    c.line(head_top, bars, stroke="#cbd5e1", stroke_width=6)
    c.limb((408, 345), (452, 345), 14, 10, fill="#0f172a")

    # Pedals + 2-bone Inverse Kinematics rider skeleton
    pedal_f = polar(bb, 42, 35)
    pedal_b = polar(bb, 42, 215)
    c.line(bb, pedal_f, stroke="#cbd5e1", stroke_width=5)
    c.line(bb, pedal_b, stroke="#94a3b8", stroke_width=5)

    hip = (432.0, 325.0)
    shoulder = (505.0, 228.0)
    knee_b = solve_ik_2bone(hip, pedal_b, 86, 86, clockwise=False)
    knee_f = solve_ik_2bone(hip, pedal_f, 86, 86, clockwise=False)
    elbow = solve_ik_2bone(shoulder, bars, 68, 66, clockwise=True)

    c.limb(hip, knee_b, 22, 15, fill="#475569")
    c.limb(knee_b, pedal_b, 15, 10, fill="#64748b")
    c.limb(hip, shoulder, 34, 28, fill="#38bdf8")
    c.limb(hip, knee_f, 24, 16, fill="#e2e8f0")
    c.limb(knee_f, pedal_f, 16, 11, fill="#f8fafc")
    c.limb(shoulder, elbow, 18, 13, fill="#38bdf8")
    c.limb(elbow, bars, 13, 9, fill="#bae6fd")
    c.circle((528, 188), 24, fill="#fde68a", stroke="#0f172a", stroke_width=2)
    c.smooth_shape([(548, 182), (612, 188), (595, 206), (546, 198)], closed=True, fill="#fb923c")

c.text("KINEMATIC PELICAN CYCLIST", 500, 655, font_size=18, fill="#e2e8f0", font_weight="700", text_anchor="middle")
print(c.to_svg())
"""


def test_solve_ik_2bone_exact_and_clamping_zero_nan() -> None:
    root = (100.0, 300.0)
    target = (210.0, 300.0)
    l1, l2 = 75.0, 65.0

    j_cw = solve_ik_2bone(root, target, l1, l2, clockwise=True)
    j_ccw = solve_ik_2bone(root, target, l1, l2, clockwise=False)
    j_alias = solve_ik_2bone(root, target, l1, l2, bend_dir="ccw")

    assert math.isclose(math.hypot(j_cw[0] - root[0], j_cw[1] - root[1]), l1, rel_tol=1e-4)
    assert math.isclose(math.hypot(target[0] - j_cw[0], target[1] - j_cw[1]), l2, rel_tol=1e-4)
    assert j_cw[1] > root[1]
    assert j_ccw[1] < root[1]
    assert math.isclose(j_ccw[1], j_alias[1], rel_tol=1e-6)

    # Unreachable far target, folded near target, coincident points, zero lengths, and NaN inputs:
    extreme_cases = [
        ((0.0, 0.0), (5000.0, 0.0), 80.0, 70.0),
        ((250.0, 250.0), (251.0, 250.0), 120.0, 40.0),
        ((300.0, 300.0), (300.0, 300.0), 60.0, 60.0),
        ((10.0, 20.0), (50.0, 80.0), 0.0, -5.0),
        ((float("nan"), 100.0), (200.0, float("inf")), 50.0, 50.0),
    ]
    for r_pt, t_pt, b1, b2 in extreme_cases:
        jx, jy = solve_ik_2bone(r_pt, t_pt, b1, b2)
        assert math.isfinite(jx) and math.isfinite(jy), f"Non-finite joint {(jx, jy)} for {(r_pt, t_pt)}"

    # Straight-line proportional clamping on unreachable target:
    jf = solve_ik_2bone((0.0, 0.0), (300.0, 0.0), 50.0, 50.0)
    assert math.isclose(jf[0], 150.0, abs_tol=1e-4)
    assert math.isclose(jf[1], 0.0, abs_tol=1e-4)


def test_catmull_rom_and_belt_or_chain_geometry() -> None:
    assert polar((100, 200), 50, 0) == (150.0, 200.0)
    assert lerp_pt((0, 10), (100, 30), 0.25) == (25.0, 15.0)

    pts = [(100, 200), (180, 120), (290, 150), (320, 260)]
    open_d = catmull_rom_svg_path(pts, closed=False, tension=0.5)
    closed_d = catmull_rom_svg_path(pts, closed=True, tension=0.5)
    assert open_d.startswith("M 100 200 C ")
    assert not open_d.endswith("Z")
    assert closed_d.startswith("M 100 200 C ")
    assert closed_d.endswith("Z")
    assert "nan" not in closed_d.lower()

    chain_d = belt_or_chain_path((200, 300), 32, (420, 300), 14)
    assert chain_d.startswith("M ")
    assert " A " in chain_d and chain_d.endswith("Z")
    assert "nan" not in chain_d.lower()

    # Concentric degenerate fallback produces valid circular path without NaN
    degen_d = belt_or_chain_path((300, 300), 25, (300, 300), 10)
    assert degen_d.endswith("Z") and "nan" not in degen_d.lower()


def test_svg_canvas_primitives_defs_and_validate_gate() -> None:
    c = SvgCanvas(width=1000, height=700, bg="url(#bgGrad)")
    bg_g = c.linear_grad("bgGrad", [(0.0, "#0f172a"), (1.0, "#1e293b")])
    orb_g = c.radial_grad("orbGrad", ["#fde047", "#f97316"], cx=0.4, cy=0.4, r=0.6)
    sh = c.shadow_filter("drop", dx=2, dy=8, blur=10, opacity=0.3)
    gl = c.glow_filter("glow", blur=5, color="#38bdf8")
    clip_r = c.clip_rect("frameClip", 40, 40, 920, 620, rx=16)
    clip_c = c.clip_circle("badgeClip", (840, 140), 48)

    assert bg_g == "url(#bgGrad)"
    assert sh == "url(#drop)"
    assert gl == "url(#glow)"

    with c.group(clip_path=clip_r, filter=sh):
        c.rect(80, 480, 840, 140, fill="#1e293b", rx=12)
        c.circle((260, 220), 65, fill=orb_g, filter=gl)
        c.ellipse(500, 520, 260, 24, fill="#020617", opacity=0.4)
        c.polyline([(120, 470), (300, 390), (520, 430), (840, 360)], stroke="#38bdf8", stroke_width=3)
        c.polygon([(680, 480), (760, 320), (840, 480)], fill="#334155")
        c.smooth_shape([(180, 360), (260, 300), (350, 340), (290, 410)], closed=True, fill="#f97316")
        knee = c.solve_ik_2bone((460, 340), (520, 470), 80, 80, clockwise=True)
        c.limb((460, 340), knee, 20, 14, fill="#e2e8f0")
        c.limb(knee, (520, 470), 14, 10, fill="#cbd5e1")
        c.spoked_wheel((420, 480), r_tire=72, r_rim=60, r_hub=10, n_spokes=12)
        c.circle((840, 140), 44, fill="#22d3ee", clip_path=clip_c)
        c.text(" Precision <Vector> & IK ", 500, 95, font_size=24, fill="#f8fafc", text_anchor="middle")

    svg = c.to_svg()
    ok, errs, bonus = routing.validate_svg_artifact(svg)
    assert ok is True, f"validate_svg_artifact failed: {errs}"
    assert errs == []
    assert math.isclose(bonus, 1.0)
    assert "&lt;Vector&gt; &amp; IK" in svg

    metrics = score_svg_candidate(svg)
    assert metrics["ok"] is True
    assert metrics["has_nan_or_inf"] is False
    assert metrics["gradients_count"] == 2
    assert metrics["filters_count"] == 2
    assert metrics["groups_count"] >= 2
    assert metrics["paths_and_shapes_count"] >= 18
    assert metrics["viewbox_coverage_ok"] is True
    assert metrics["score"] >= 7.5


def test_score_svg_candidate_rejects_nan_and_off_canvas() -> None:
    nan_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 700">'
        '<rect x="0" y="0" width="1000" height="700" fill="#111"/>'
        '<circle cx="NaN" cy="300" r="50" fill="#f00"/>'
        '<circle cx="200" cy="300" r="40" fill="#0f0"/>'
        '<circle cx="400" cy="300" r="40" fill="#00f"/>'
        '<circle cx="600" cy="300" r="40" fill="#ff0"/>'
        "</svg>"
    )
    m_nan = score_svg_candidate(nan_svg)
    assert m_nan["ok"] is False
    assert m_nan["has_nan_or_inf"] is True

    off_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 700">'
        '<circle cx="5000" cy="5000" r="40" fill="#f00"/>'
        '<circle cx="5200" cy="5100" r="40" fill="#0f0"/>'
        '<circle cx="5400" cy="5200" r="40" fill="#00f"/>'
        '<circle cx="5600" cy="5300" r="40" fill="#ff0"/>'
        '<circle cx="5800" cy="5400" r="40" fill="#0ff"/>'
        "</svg>"
    )
    m_off = score_svg_candidate(off_svg)
    assert m_off["ok"] is False
    assert any("outside" in e for e in m_off["errors"])


def test_real_bicycle_ik_script_in_apex_sandbox_under_200ms() -> None:
    # Warm OS dyld / sandbox-exec cache once before strict latency measurement.
    apex_sandbox.execute("print('warm')", timeout=2)

    t0 = time.perf_counter()
    proc = apex_sandbox.execute(SVG_KIT_PRELUDE_PY + "\n" + BICYCLE_RIDER_SCRIPT, timeout=4)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert proc.returncode == 0, f"sandbox stderr: {proc.stderr}"
    assert elapsed_ms < 200.0, f"Expected <200ms sandbox synthesis, took {elapsed_ms:.1f}ms"

    ok, errs, _ = routing.validate_svg_artifact(proc.stdout)
    assert ok is True, f"validate_svg_artifact errors: {errs}"
    sc = score_svg_candidate(proc.stdout)
    assert sc["ok"] is True
    assert sc["score"] >= 8.0

    # Also verify execute_constructive_svg handles future imports + missing print(c.to_svg()).
    no_print_script = (
        "from __future__ import annotations\n"
        + BICYCLE_RIDER_SCRIPT.replace("print(c.to_svg())", "_unused = 'auto_emit'")
    )
    res_auto = execute_constructive_svg(f"```python\n{no_print_script}\n```")
    assert res_auto["ok"] is True
    assert routing.validate_svg_artifact(res_auto["svg"])[0] is True


def test_tournament_rejects_broken_py_and_beats_flat_xml(monkeypatch: Any) -> None:
    # Avoid launching headless Chromium during deterministic rejection & flat-XML comparison test.
    async def _no_playwright(*args: Any, **kwargs: Any) -> visual_judge.VisualRenderResult:
        return visual_judge.VisualRenderResult(ok=False, error="playwright_unavailable")

    monkeypatch.setattr(visual_judge, "render_artifact_preview", _no_playwright)

    flat_1rect_xml = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 700" width="1000" height="700">'
        '<rect x="0" y="0" width="1000" height="700" fill="#334155"/>'
        "</svg>"
    )
    sparse_flat_xml = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 700" width="1000" height="700">'
        '<rect x="0" y="0" width="1000" height="700" fill="#222"/>'
        '<rect x="420" y="300" width="160" height="100" fill="#444"/>'
        '<rect x="440" y="320" width="20" height="20" fill="#555"/>'
        '<rect x="480" y="320" width="20" height="20" fill="#555"/>'
        '<rect x="520" y="320" width="20" height="20" fill="#555"/>'
        "</svg>"
    )

    lane_call = 0

    async def _mock_backend_chat(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal lane_call
        idx = lane_call
        lane_call += 1
        user_txt = str(payload["messages"][-1]["content"])
        if "Calligraphic" in user_txt:
            content = flat_1rect_xml
        elif "Layered Editorial Vector" in user_txt:
            content = sparse_flat_xml
        elif idx == 0:
            # Broken Python candidate (ZeroDivisionError) -> must be rejected!
            content = "```python\nc = SvgCanvas(1000, 700)\nx = 1 / 0\nprint(c.to_svg())\n```"
        else:
            content = f"```python\n{BICYCLE_RIDER_SCRIPT}\n```"
        return {
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 200, "total_tokens": 320},
        }

    async def _mock_fast_chat(payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "choices": [
                {
                    "message": {
                        "content": "Anchors: hubs (340,485) & (670,485), bb (475,492). Palette: #0f172a, #f97316, #38bdf8."
                    }
                }
            ],
            "usage": {"prompt_tokens": 60, "completion_tokens": 40, "total_tokens": 100},
        }

    progress_msgs: list[str] = []
    out = asyncio.run(
        run_constructive_svg_tournament(
            backend_chat=_mock_backend_chat,
            backend_model="inkling-2-mini",
            prompt="A pelican riding a spoked road bicycle at sunset",
            lanes=4,
            fast_backend_chat=_mock_fast_chat,
            on_progress=progress_msgs.append,
        )
    )

    assert out["method"] == "constructive_py"
    assert routing.validate_svg_artifact(out["svg"])[0] is True
    assert "KINEMATIC PELICAN CYCLIST" in out["svg"]
    assert out["stats"]["surgical_fix_attempted"] is False
    assert out["stats"]["valid_constructive"] == 1
    assert out["usage"]["total_tokens"] == 100 + 4 * 320
    assert len(progress_msgs) >= 2


def test_tournament_vision_judge_tiebreak_selects_visual_winner(monkeypatch: Any) -> None:
    script_a = BICYCLE_RIDER_SCRIPT
    script_b = BICYCLE_RIDER_SCRIPT.replace("KINEMATIC PELICAN CYCLIST", "CHAMPION WATCHWORK BICYCLE").replace(
        "#f97316", "#10b981"
    )
    fake_b64 = base64.b64encode(b"fake_jpeg_bytes_high_contrast").decode("ascii")

    async def _mock_render(artifact: str, kind: str = "svg", **kwargs: Any) -> visual_judge.VisualRenderResult:
        assert kind == "svg"
        if "LOW_CONTRAST_CAND" in artifact:
            return visual_judge.VisualRenderResult(
                ok=True,
                png_b64=fake_b64,
                is_blank=False,
                color_std=3.2,
                dom_summary="canvas=0 svg=1 controls=0 | text: low",
            )
        return visual_judge.VisualRenderResult(
            ok=True,
            png_b64=fake_b64,
            is_blank=False,
            color_std=36.4,
            dom_summary="canvas=0 svg=1 controls=0 | text: rich",
        )

    monkeypatch.setattr(visual_judge, "render_artifact_preview", _mock_render)

    gen_idx = 0
    vision_calls = 0

    async def _mock_backend_chat(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal gen_idx, vision_calls
        user_content = payload["messages"][-1]["content"]
        # Multimodal Vision pairwise judge call
        if isinstance(user_content, list):
            vision_calls += 1
            joined_txt = "\n".join(
                p.get("text", "") for p in user_content if isinstance(p, dict) and p.get("type") == "text"
            )
            # Determine which slot ("A" or "B") holds CHAMPION WATCHWORK BICYCLE and vote for it!
            split_b = joined_txt.split("=== Candidate B ===", 1)
            in_a = "CHAMPION WATCHWORK BICYCLE" in split_b[0]
            vote = "A" if in_a else "B"
            return {
                "choices": [{"message": {"content": vote}}],
                "usage": {"prompt_tokens": 300, "completion_tokens": 5, "total_tokens": 305},
            }

        cur = gen_idx
        gen_idx += 1
        if cur == 0:
            code = f"```python\n{script_a}\n```"
        elif cur == 1:
            code = f"```python\n{script_b}\n```"
        else:
            low_c = BICYCLE_RIDER_SCRIPT.replace("KINEMATIC PELICAN CYCLIST", "LOW_CONTRAST_CAND")
            code = f"```python\n{low_c}\n```"
        return {
            "choices": [{"message": {"content": code}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 180, "total_tokens": 280},
        }

    out = asyncio.run(
        run_constructive_svg_tournament(
            backend_chat=_mock_backend_chat,
            backend_model="inkling-2-mini",
            prompt="Precision mechanical watchwork bicycle",
            lanes=3,
        )
    )

    assert vision_calls == 2, f"Expected symmetric 2-call Vision tie-break, got {vision_calls}"
    assert out["method"] == "constructive_py"
    assert "CHAMPION WATCHWORK BICYCLE" in out["svg"]
    assert out["stats"]["judge_method"] == "vision_symmetric"


def test_tournament_surgical_fix_recovers_when_all_py_lanes_fail(monkeypatch: Any) -> None:
    async def _no_playwright(*args: Any, **kwargs: Any) -> visual_judge.VisualRenderResult:
        return visual_judge.VisualRenderResult(ok=False, error="playwright_unavailable")

    monkeypatch.setattr(visual_judge, "render_artifact_preview", _no_playwright)

    async def _mock_backend_chat(payload: dict[str, Any]) -> dict[str, Any]:
        sys_txt = str(payload["messages"][0]["content"])
        if "Fix the Python runtime error" in sys_txt:
            return {
                "choices": [{"message": {"content": f"```python\n{BICYCLE_RIDER_SCRIPT}\n```"}}],
                "usage": {"prompt_tokens": 90, "completion_tokens": 150, "total_tokens": 240},
            }
        # Initial constructive lane has a minor NameError
        broken = BICYCLE_RIDER_SCRIPT.replace("rear_hub = (340.0, 485.0)", "rear_hub = typo_undefined_hub")
        return {
            "choices": [{"message": {"content": f"```python\n{broken}\n```"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 150, "total_tokens": 250},
        }

    out = asyncio.run(
        run_constructive_svg_tournament(
            backend_chat=_mock_backend_chat,
            backend_model="inkling-2-mini",
            prompt="Pelican cyclist",
            lanes=1,
        )
    )

    assert out["stats"]["surgical_fix_attempted"] is True
    assert out["stats"]["surgical_fix_succeeded"] is True
    assert out["method"] == "constructive_py"
    assert routing.validate_svg_artifact(out["svg"])[0] is True


def test_tournament_uses_fast_completions_when_backend_url_set(monkeypatch: Any) -> None:
    from inkling_lab import fast_completions

    async def _no_playwright(*args: Any, **kwargs: Any) -> visual_judge.VisualRenderResult:
        return visual_judge.VisualRenderResult(ok=False, error="playwright_unavailable")

    monkeypatch.setattr(visual_judge, "render_artifact_preview", _no_playwright)

    seen_fences: list[str] = []

    async def _mock_fast_completion(**kwargs: Any) -> dict[str, Any]:
        fence = str(kwargs.get("code_fence_lang") or "")
        seen_fences.append(fence)
        if fence == "python":
            body = f"```python\n{BICYCLE_RIDER_SCRIPT}\n```"
        else:
            body = (
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 700" width="1000" height="700">'
                '<rect x="0" y="0" width="1000" height="700" fill="#111"/>'
                '<circle cx="500" cy="350" r="120" fill="#38bdf8"/>'
                '<circle cx="300" cy="350" r="60" fill="#f97316"/>'
                '<circle cx="700" cy="350" r="60" fill="#fde047"/>'
                '<rect x="200" y="500" width="600" height="20" fill="#475569"/>'
                "</svg>"
            )
        return {
            "choices": [{"message": {"content": body}}],
            "usage": {"prompt_tokens": 80, "completion_tokens": 140, "total_tokens": 220},
        }

    monkeypatch.setattr(fast_completions, "plan_injected_code_completion", _mock_fast_completion)

    async def _unexpected_chat(payload: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError("backend_chat should not be called when fast_completions succeeds")

    out = asyncio.run(
        run_constructive_svg_tournament(
            backend_chat=_unexpected_chat,
            backend_model="inkling-2-mini",
            backend_url="http://127.0.0.1:18938",
            prompt="Pelican riding a bicycle",
            lanes=3,
        )
    )

    assert seen_fences.count("python") == 2
    assert seen_fences.count("svg") == 1
    assert out["method"] == "constructive_py"
    assert out["usage"]["total_tokens"] == 3 * 220


def test_constructive_svg_live_chromium_render_non_blank() -> None:
    ex = execute_constructive_svg(BICYCLE_RIDER_SCRIPT)
    assert ex["ok"] is True

    render = asyncio.run(visual_judge.render_artifact_preview(ex["svg"], kind="svg", timeout_sec=8.0))
    if not render.ok and render.error == "playwright_unavailable":
        return
    assert render.ok is True, f"render failed: {render.error}"
    assert render.is_blank is False
    assert render.color_std >= 8.0
    assert render.page_errors == []



def test_vectorize_png_to_svg_pure_paths() -> None:
    import io
    from PIL import Image, ImageDraw
    from inkling_lab.svg_constructive import score_svg_candidate, vectorize_png_to_svg

    im = Image.new("RGB", (320, 224), (180, 222, 248))
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 140, 320, 224], fill=(42, 148, 186))
    dr.polygon([(110, 130), (165, 65), (225, 130)], fill=(248, 250, 252))
    dr.ellipse([85, 145, 145, 205], outline=(24, 34, 48), width=6)
    dr.ellipse([185, 145, 245, 205], outline=(24, 34, 48), width=6)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    svg_out = vectorize_png_to_svg(buf.getvalue(), viewbox_w=1000, viewbox_h=700, n_colors=12)
    assert "<svg" in svg_out and "</svg>" in svg_out
    assert "<image" not in svg_out.lower()
    assert 'fill-rule="evenodd"' in svg_out
    sc = score_svg_candidate(svg_out)
    assert sc["ok"] is True
    assert sc["score"] >= 5.0
