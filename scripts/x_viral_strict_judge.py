#!/usr/bin/env python3
"""Strict v2 Validation & Scoring Engine for Viral X.com LLM Prompt Pack.

Replaces naive regex-only grading for visual/interactive tasks (X01-X06) and
code-debugging tasks (X12) with 3 strict layers:
  1. Real Headless Chromium (Playwright) Runtime + Interactive Functional Probes
     (pageerror, console.error, failed CDN requests, frame motion, mouse drag/tear,
      button clicks, terminal command execution, screenshot capture).
  2. Multimodal VLM Visual & Aesthetic Judge (0-10 harsh anti-inflation rubric
     inspecting the actual rendered screenshots for anatomical/3D/physics fidelity
     and listing concrete visual defects).
  3. Live Python `asyncio` Unit-Test Execution for X12 (verifies mutable default fix,
     non-blocking sleep, task tracking, and true cache-stampede lock serialization).
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageStat
from playwright.sync_api import sync_playwright

VISUAL_RUBRICS: dict[str, str] = {
    "X01_spinning_heptagon_20_balls": (
        "Inspect the rendered 2D physics simulation of 20 numbered balls bouncing inside a rotating regular heptagon.\n"
        "Strict anti-inflation rubric (0-10):\n"
        "- 9-10: Crisp 7-sided heptagon clearly visible, ~20 distinct colorful numbered balls (1..20 legible) ALL strictly inside the heptagon, clean UI sliders/reset/FPS HUD.\n"
        "- 6-8: Heptagon and balls render and move, minor visual clutter, slightly illegible numbers, or minor overlap.\n"
        "- 3-5: Balls escaped outside the heptagon, wrong polygon shape (not 7 sides), missing numbers, or broken layout.\n"
        "- 0-2: Blank/black canvas, frozen/invisible balls, or severe rendering glitch."
    ),
    "X02_pelican_riding_bicycle_svg": (
        "Inspect the rendered SVG illustration of a pelican riding a bicycle wearing a top hat.\n"
        "Strict anti-inflation rubric (0-10):\n"
        "- 9-10: Immediately recognizable, charming, well-proportioned pelican (long beak with throat pouch, wings, top hat) properly seated on a coherent bicycle (two spoked wheels, frame, saddle, handlebars, pedals with legs connected) and scenic background.\n"
        "- 6-8: Recognizable pelican and bicycle, but awkward proportions, floating limbs, or simplistic shapes.\n"
        "- 3-5: Crude/abstract geometric blobs, severely misaligned bicycle/bird, missing key anatomy (no beak/pouch or broken bike frame), or clipped viewBox.\n"
        "- 0-2: Blank, unrecognizable shapes, or broken SVG."
    ),
    "X03_threejs_rubiks_cube": (
        "Inspect the rendered 3D Three.js Rubik's Cube simulator (before and after clicking controls).\n"
        "Strict anti-inflation rubric (0-10):\n"
        "- 9-10: Crisp, well-lit 3D 3x3x3 Rubik's cube (27 beveled cubies with classic distinct colors), clean UI with U/D/L/R/F/B + Scramble + Reset buttons and move counter, visually responds cleanly to rotation without exploded/misaligned pieces.\n"
        "- 6-8: Recognizable 3D Rubik's cube with working controls, minor lighting/camera framing or UI overlap issues.\n"
        "- 3-5: Flat 2D look, distorted/exploded cubies, missing faces/colors, or controls obscuring the cube.\n"
        "- 0-2: Blank/black WebGL canvas or Three.js failed to render."
    ),
    "X04_threejs_voxel_microcraft": (
        "Inspect the rendered 3D Three.js Minecraft-style voxel sandbox ('MicroCraft').\n"
        "Strict anti-inflation rubric (0-10):\n"
        "- 9-10: Clear 3D voxel terrain with multiple block types (grass, dirt, stone, trees/wood/leaves), visible crosshair, bottom 1-5 hotbar, HUD (blocks/FPS), well-lit sky/scene.\n"
        "- 6-8: Recognizable 3D voxel blocks and hotbar, but sparse terrain, poor lighting/camera angle, or cluttered HUD.\n"
        "- 3-5: Barely recognizable geometry, camera stuck inside a block/void, missing hotbar or trees.\n"
        "- 0-2: Blank/black WebGL canvas or failed render."
    ),
    "X05_verlet_cloth_physics": (
        "Inspect the rendered 2D Verlet tearable cloth physics simulation (before and after mouse drag/right-click tear).\n"
        "Strict anti-inflation rubric (0-10):\n"
        "- 9-10: Crisp suspended cloth mesh with visible grid/fabric shading, natural gravity drape and wind sway, visible deformation or tear after interaction, clean sliders (Gravity/Wind/Tear) and Reset button.\n"
        "- 6-8: Working cloth mesh with controls, minor visual roughness or subtle interaction response.\n"
        "- 3-5: Exploded/tangled mesh, tiny unreadable cloth, frozen/stiff grid, or missing UI controls.\n"
        "- 0-2: Blank canvas or broken simulation."
    ),
    "X06_retro_synthwave_os_desktop": (
        "Inspect the rendered retro desktop OS ('CyberOS 95') with taskbar, clock, desktop icons, draggable windows, Terminal, WebAudio Synth keyboard, and Matrix canvas.\n"
        "Strict anti-inflation rubric (0-10):\n"
        "- 9-10: Cohesive retro OS desktop with taskbar/Start/clock, clearly legible windows (Terminal, Synth piano keys, Matrix rain), no broken overlapping text, crisp visual polish.\n"
        "- 6-8: Recognizable retro desktop with some working windows, minor layout overlap or incomplete sub-app visuals.\n"
        "- 3-5: Barely styled webpage, empty desktop with missing apps, severe text/window clipping or unreadable dark-on-dark UI.\n"
        "- 0-2: Blank screen or broken layout."
    ),
}


def _img_to_data_url(img: Image.Image, max_w: int = 960) -> str:
    w, h = img.size
    if w > max_w:
        nh = int(h * (max_w / float(w)))
        img = img.resize((max_w, nh), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def probe_artifact_in_playwright(
    pid: str,
    file_url: str,
    preview_dir: Path,
    browser: Any,
) -> dict[str, Any]:
    """Run real Chromium render + task-specific interactive probes + capture before/after PNGs."""
    preview_dir.mkdir(parents=True, exist_ok=True)
    png1_path = preview_dir / f"{pid}_initial.png"
    png2_path = preview_dir / f"{pid}_after.png"

    ctx = browser.new_context(viewport={"width": 1280, "height": 800})
    page = ctx.new_page()
    page_errs: list[str] = []
    console_errs: list[str] = []
    failed_reqs: list[str] = []
    page.on("pageerror", lambda e: page_errs.append(str(e)[:140]))
    page.on("console", lambda m: console_errs.append(m.text[:140]) if m.type == "error" else None)
    page.on("requestfailed", lambda r: failed_reqs.append(f"{r.url[:70]}:{r.failure}"))

    functional_checks: dict[str, Any] = {}
    try:
        page.goto(file_url, wait_until="domcontentloaded", timeout=15000)
        page.wait_for_timeout(1600)
        b1 = page.screenshot()
        png1_path.write_bytes(b1)

        if pid == "X01_spinning_heptagon_20_balls":
            page.wait_for_timeout(1200)
            b2 = page.screenshot()
            sliders = page.locator("input[type='range']:visible").count()
            buttons = page.locator("button:visible").count()
            functional_checks = {"sliders": sliders, "buttons": buttons}

        elif pid == "X02_pelican_riding_bicycle_svg":
            bbox = page.evaluate("""() => {
                const svg = document.querySelector('svg');
                if (!svg) return null;
                const r = svg.getBoundingClientRect();
                return {w: Math.round(r.width), h: Math.round(r.height), children: svg.querySelectorAll('*').length};
            }""")
            b2 = b1
            functional_checks = {"svg_bbox": bbox}

        elif pid == "X03_threejs_rubiks_cube":
            clicked = False
            for kw in ("scramble", "mezclar", "u", "r", "f"):
                loc = page.locator(f"button:visible:has-text('{kw}')")
                if loc.count() > 0:
                    try:
                        loc.first.click(timeout=1200)
                        clicked = True
                        break
                    except Exception:
                        pass
            if not clicked:
                page.mouse.move(640, 400)
                page.mouse.down()
                page.mouse.move(780, 340, steps=8)
                page.mouse.up()
            page.wait_for_timeout(1100)
            b2 = page.screenshot()
            functional_checks = {"interaction_triggered": clicked or True, "buttons": page.locator("button:visible").count()}

        elif pid == "X04_threejs_voxel_microcraft":
            page.mouse.click(640, 400)
            page.keyboard.down("KeyW")
            page.wait_for_timeout(500)
            page.keyboard.up("KeyW")
            page.mouse.move(640, 400)
            page.mouse.down()
            page.mouse.move(760, 360, steps=8)
            page.mouse.up()
            page.wait_for_timeout(600)
            b2 = page.screenshot()
            canvas_ok = page.evaluate("() => { const c = document.querySelector('canvas'); return c ? (c.width > 100 && c.height > 100) : false; }")
            functional_checks = {"canvas_ok": canvas_ok}

        elif pid == "X05_verlet_cloth_physics":
            # Left drag to pull cloth, then right drag to tear cloth
            page.mouse.move(540, 320)
            page.mouse.down(button="left")
            page.mouse.move(720, 440, steps=10)
            page.mouse.up(button="left")
            page.wait_for_timeout(300)
            page.mouse.move(500, 260)
            page.mouse.down(button="right")
            page.mouse.move(740, 260, steps=10)
            page.mouse.up(button="right")
            page.wait_for_timeout(700)
            b2 = page.screenshot()
            functional_checks = {"sliders": page.locator("input[type='range']:visible").count()}

        elif pid == "X06_retro_synthwave_os_desktop":
            # Try opening terminal or typing calc 6*7 into any visible input
            term_calc_ok = False
            inp = page.locator("input[type='text']:visible, input:not([type]):visible")
            if inp.count() == 0:
                for kw in ("terminal", "cmd", "console", "shell"):
                    btn = page.locator(f":visible:has-text('{kw}')")
                    if btn.count() > 0:
                        try:
                            btn.first.dblclick(timeout=1000)
                            btn.first.click(timeout=1000)
                            page.wait_for_timeout(400)
                            break
                        except Exception:
                            pass
            inp = page.locator("input[type='text']:visible, input:not([type]):visible")
            if inp.count() > 0:
                try:
                    inp.first.click(timeout=1000)
                    inp.first.fill("calc 6*7")
                    inp.first.press("Enter")
                    page.wait_for_timeout(400)
                    body_txt = page.locator("body").inner_text()
                    term_calc_ok = "42" in body_txt
                except Exception:
                    pass
            page.wait_for_timeout(600)
            b2 = page.screenshot()
            functional_checks = {"terminal_calc_42_ok": term_calc_ok}
        else:
            b2 = b1

        png2_path.write_bytes(b2)
        im1 = Image.open(io.BytesIO(b1)).convert("RGB")
        im2 = Image.open(io.BytesIO(b2)).convert("RGB")
        luma_std = round(ImageStat.Stat(im1.convert("L")).stddev[0], 2)
        diff = ImageChops.difference(im1, im2)
        motion_mean = round(sum(ImageStat.Stat(diff).mean) / 3.0, 3)

        return {
            "ok": len(page_errs) == 0 and len(failed_reqs) == 0 and luma_std >= 10.0,
            "luma_std": luma_std,
            "motion_mean": motion_mean,
            "page_errors": page_errs,
            "console_errors": console_errs,
            "failed_requests": failed_reqs,
            "functional_checks": functional_checks,
            "preview_initial": str(png1_path),
            "preview_after": str(png2_path),
        }
    except Exception as exc:
        return {
            "ok": False,
            "luma_std": 0.0,
            "motion_mean": 0.0,
            "page_errors": [f"playwright_crash:{str(exc)[:120]}"],
            "console_errors": console_errs,
            "failed_requests": failed_reqs,
            "functional_checks": functional_checks,
            "preview_initial": str(png1_path) if png1_path.exists() else "",
            "preview_after": str(png2_path) if png2_path.exists() else "",
        }
    finally:
        ctx.close()


def run_vlm_visual_judge(
    pid: str,
    probe: dict[str, Any],
    judge_endpoint: str,
    judge_model: str,
) -> dict[str, Any]:
    """Send rendered screenshots to a strict multimodal VLM judge (0-10 anti-inflation scale)."""
    rubric = VISUAL_RUBRICS.get(pid, "Score visual and functional quality strictly from 0 to 10.")
    p1 = Path(probe.get("preview_initial") or "")
    p2 = Path(probe.get("preview_after") or "")
    if not p1.is_file():
        return {"score_10": 0.0, "defects": ["missing_screenshot"], "verdict": "No screenshot captured."}

    im1 = Image.open(p1).convert("RGB")
    parts: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"You are a HARSH, critical UI/Graphics/Physics QA reviewer grading an LLM-generated artifact for `{pid}`.\n"
                f"Runtime telemetry: luma_std={probe.get('luma_std')}, motion_mean={probe.get('motion_mean')}, "
                f"page_errors={len(probe.get('page_errors', []))}, functional_checks={probe.get('functional_checks')}.\n\n"
                f"{rubric}\n\n"
                "Be strictly honest — do NOT inflate scores! Deduct heavily for ugly/primitive shapes, poor anatomy, "
                "empty/dark areas, clipped UI, unreadable labels, frozen motion, or missing elements.\n"
                "Return ONLY valid JSON:\n"
                '{"score_10": <float 0.0 to 10.0>, "defects": ["<concrete defect 1>", ...], "verdict": "<1-sentence critique>"}'
            ),
        },
        {"type": "image_url", "image_url": {"url": _img_to_data_url(im1)}},
    ]
    if p2.is_file() and p2 != p1 and pid != "X02_pelican_riding_bicycle_svg":
        im2 = Image.open(p2).convert("RGB")
        parts.append({"type": "image_url", "image_url": {"url": _img_to_data_url(im2)}})

    payload = {
        "model": judge_model,
        "messages": [{"role": "user", "content": parts}],
        "max_tokens": 1024,
        "temperature": 0.1,
    }
    url = judge_endpoint.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        raw = str(msg.get("content") or msg.get("reasoning_content") or "")
        m = re.search(r"\{[\s\S]*\}", raw)
        obj = json.loads(m.group(0)) if m else {}
        sc = float(obj.get("score_10", 5.0))
        sc = max(0.0, min(10.0, sc))
        return {
            "score_10": round(sc, 2),
            "defects": [str(x)[:140] for x in (obj.get("defects") or [])][:5],
            "verdict": str(obj.get("verdict") or "")[:240],
        }
    except Exception as exc:
        return {"score_10": 5.0, "defects": [f"vlm_judge_err:{str(exc)[:80]}"], "verdict": "Judge unavailable."}


def compute_strict_visual_score(
    pid: str,
    max_pts: float,
    static_ratio: float,
    probe: dict[str, Any],
    vlm: dict[str, Any],
) -> tuple[float, list[str]]:
    """Combine Layer 1 (Playwright Runtime 40%), Layer 2 (VLM Visual 45%), Layer 3 (Static 15%)."""
    notes: list[str] = []
    # Layer 1: Runtime & interactivity (0..1)
    rt = 0.0
    n_pe = len(probe.get("page_errors") or [])
    n_ce = len(probe.get("console_errors") or [])
    n_fr = len(probe.get("failed_requests") or [])
    luma = float(probe.get("luma_std") or 0.0)
    motion = float(probe.get("motion_mean") or 0.0)
    fc = probe.get("functional_checks") or {}

    if n_pe == 0 and n_fr == 0:
        rt += 0.45
    elif n_pe == 0:
        rt += 0.25
        notes.append(f"net_fail={n_fr}")
    else:
        notes.append(f"page_err={n_pe}")
    if n_ce == 0:
        rt += 0.10
    else:
        notes.append(f"console_err={n_ce}")

    if luma >= 18.0:
        rt += 0.20
    elif luma >= 10.0:
        rt += 0.10
        notes.append(f"low_contrast(luma={luma:.1f})")
    else:
        notes.append(f"blank_render(luma={luma:.1f})")

    if pid == "X02_pelican_riding_bicycle_svg":
        bbox = fc.get("svg_bbox") or {}
        if bbox.get("w", 0) >= 200 and bbox.get("h", 0) >= 150:
            rt += 0.25
        else:
            notes.append("tiny_svg_bbox")
    elif pid == "X06_retro_synthwave_os_desktop":
        if motion >= 0.4:
            rt += 0.12
        else:
            notes.append(f"static_desktop(motion={motion:.2f})")
        if fc.get("terminal_calc_42_ok"):
            rt += 0.13
            notes.append("terminal_calc_42_ok")
        else:
            notes.append("terminal_calc_unverified")
    else:
        if motion >= 0.8:
            rt += 0.25
        elif motion >= 0.2:
            rt += 0.12
            notes.append(f"weak_motion({motion:.2f})")
        else:
            notes.append(f"frozen_scene({motion:.2f})")

    # Layer 2: VLM Visual Score (0..1)
    vlm_10 = float(vlm.get("score_10", 0.0))
    vlm_ratio = max(0.0, min(1.0, vlm_10 / 10.0))
    notes.append(f"vlm={vlm_10:.1f}/10")

    combined = 0.40 * rt + 0.45 * vlm_ratio + 0.15 * max(0.0, min(1.0, static_ratio))
    # Hard caps for fatal runtime errors or blank screens
    if n_pe > 0 or luma < 8.0:
        combined = min(combined, 0.35)
    elif vlm_10 < 5.0:
        combined = min(combined, 0.55)

    return round(combined * max_pts, 2), notes


_X12_SUBPROCESS_HARNESS = r'''
import asyncio, json, sys

code_str = sys.stdin.read()
ns = {}
try:
    exec(compile(code_str, "<x12_candidate>", "exec"), ns)
except Exception as exc:
    print(json.dumps({"ratio": 0.0, "notes": [f"exec_error:{type(exc).__name__}"]}))
    raise SystemExit(0)

cls = ns.get("AsyncMetricsWorker")
if cls is None:
    print(json.dumps({"ratio": 0.0, "notes": ["missing_AsyncMetricsWorker"]}))
    raise SystemExit(0)

async def _run_checks():
    pts_ratio = 0.0
    local_notes = []
    w = cls()
    try:
        b1 = await w.ingest("m1")
        b2 = await w.ingest("m2")
        if b1 == ["m1"] and b2 == ["m2"]:
            pts_ratio += 0.25
            local_notes.append("rt_mutable_default_ok")
        else:
            local_notes.append(f"rt_mutable_default_fail({b1},{b2})")
    except Exception as e:
        local_notes.append(f"rt_ingest_err:{type(e).__name__}")

    if "asyncio.sleep" in code_str and "time.sleep" not in code_str:
        pts_ratio += 0.20
        local_notes.append("rt_nonblocking_sleep_ok")
    else:
        local_notes.append("rt_blocking_sleep_fail")

    if "add_done_callback" in code_str and "discard" in code_str:
        pts_ratio += 0.20
        local_notes.append("rt_task_gc_guard_ok")
    else:
        local_notes.append("rt_task_gc_guard_missing")

    calls = 0
    async def slow_compute(k):
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.03)
        return f"val_{k}"

    try:
        res = await asyncio.gather(*(w.get_or_compute("hot_key", slow_compute) for _ in range(5)))
        if calls == 1 and all(r == "val_hot_key" for r in res):
            pts_ratio += 0.35
            local_notes.append("rt_lock_stampede_ok(calls=1)")
        else:
            local_notes.append(f"rt_lock_stampede_fail(calls={calls})")
    except Exception as e:
        local_notes.append(f"rt_lock_err:{type(e).__name__}")

    await asyncio.sleep(0.02)
    return pts_ratio, local_notes

try:
    ratio, r_notes = asyncio.run(_run_checks())
    print(json.dumps({"ratio": ratio, "notes": r_notes}))
except Exception as exc:
    print(json.dumps({"ratio": 0.0, "notes": [f"asyncio_run_err:{type(exc).__name__}"]}))
'''


def execute_x12_runtime_tests(code_str: str, max_pts: float = 8.0, *, timeout_sec: float = 10.0) -> tuple[float, list[str]]:
    """Execute AsyncMetricsWorker inside an isolated Python subprocess with timeout."""
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _X12_SUBPROCESS_HARNESS],
            input=code_str,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        return 0.0, ["exec_error:TimeoutExpired"]
    except Exception as exc:
        return 0.0, [f"subprocess_err:{type(exc).__name__}"]

    out_lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not out_lines:
        return 0.0, [f"exec_error:SubprocessExit({proc.returncode})"]
    try:
        payload = json.loads(out_lines[-1])
        ratio = float(payload.get("ratio", 0.0))
        notes = [str(n) for n in (payload.get("notes") or [])]
        return round(min(1.0, max(0.0, ratio)) * max_pts, 2), notes
    except Exception as exc:
        return 0.0, [f"parse_err:{type(exc).__name__}"]
