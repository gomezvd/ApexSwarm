"""Automated tests for Track 2: Foveated Visual QA Pyramid (foveated_qa.py) & opt-in Studio integration."""

from __future__ import annotations

import asyncio
import io
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from inkling_lab import foveated_qa, studio_browser_lab, studio_review_agent


def _to_png(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _make_clean_3d_scene() -> Image.Image:
    im = Image.new("RGB", (1280, 800))
    draw = ImageDraw.Draw(im)
    for y in range(800):
        t = y / 800.0
        col = (
            (int(120 + 60 * (1 - t)), int(170 + 40 * (1 - t)), int(225 - 40 * t))
            if y < 520
            else (int(30 + 20 * t), int(85 + 30 * t), int(125 + 20 * t))
        )
        draw.line([(0, y), (1280, y)], fill=col)
    draw.rectangle([420, 220, 860, 560], fill=(175, 130, 85), outline=(120, 85, 50), width=4)
    draw.polygon([(420, 220), (640, 120), (860, 220)], fill=(195, 70, 55))
    return im


def _make_clean_web_dashboard() -> Image.Image:
    im = Image.new("RGB", (1280, 800), (245, 247, 250))
    draw = ImageDraw.Draw(im)
    draw.rectangle([0, 0, 1280, 64], fill=(24, 32, 48))
    draw.text((32, 24), "ApexSwarm Telemetry Dashboard", fill=(245, 248, 255))
    for i in range(3):
        x = 40 + i * 400
        draw.rectangle([x, 100, x + 360, 340], fill=(255, 255, 255), outline=(210, 218, 228), width=2)
        draw.text((x + 24, 124), f"Metric Card {i + 1}", fill=(25, 35, 55))
        draw.text((x + 24, 170), "99.8% Uptime", fill=(20, 120, 80))
    return im


def test_env_flag_defaults_on_and_toggles_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APEX_FOVEATED_QA", raising=False)
    assert foveated_qa.is_foveated_qa_enabled() is True
    monkeypatch.setenv("APEX_FOVEATED_QA", "0")
    assert foveated_qa.is_foveated_qa_enabled() is False
    monkeypatch.setenv("APEX_FOVEATED_QA", "1")
    assert foveated_qa.is_foveated_qa_enabled() is True


def test_coarse_sheet_preserves_top_left_hud_and_token_savings() -> None:
    im = _make_clean_3d_scene()
    # Bright magenta HUD marker in top-left corner
    for y in range(48):
        for x in range(96):
            im.putpixel((x, y), (255, 0, 200))
    raw = _to_png(im)
    frames = [("ISO", raw), ("FRONT", raw), ("SIDE", raw), ("BACK", raw)]
    res = foveated_qa.build_foveated_qa_pyramid(frames, profile="3d_scene")

    assert res.coarse_size == (768, 528)
    assert res.stats["pixel_savings_pct"] >= 80.0
    assert res.stats["token_savings_pct_p28"] >= 80.0
    assert res.stats["token_savings_pct_p32"] >= 80.0
    assert res.stats["b64_savings_pct"] > 0.0
    assert res.stats["elapsed_ms"] < 150.0

    with Image.open(io.BytesIO(res.coarse_sheet_bytes)) as sheet:
        assert sheet.size == (768, 528)
        # Pixel at (6, 24 + 6) lies in Tile 1's top-left HUD below the 24px header strip
        r, g, b = sheet.getpixel((6, 30))
        assert r > 180 and b > 140 and g < 70, f"Top-left HUD overwritten: {(r, g, b)}"


def test_deterministic_3d_defect_recall_and_clean_zero_fp() -> None:
    clean = _make_clean_3d_scene()
    # 1. Clean lit 3D scene -> 0 crops (0 false positives)
    res_clean = foveated_qa.build_foveated_qa_pyramid([("ISO", _to_png(clean))], profile="3d_scene")
    assert len(res_clean.crops) == 0

    # 2. Clean dark-space 3D scene (planets on black sky) -> 0 crops (must not false-fire backface_hole!)
    space = Image.new("RGB", (1280, 800), (5, 7, 14))
    ds = ImageDraw.Draw(space)
    ds.ellipse([540, 300, 740, 500], fill=(240, 180, 70))
    ds.ellipse([260, 360, 340, 440], fill=(90, 145, 220))
    ds.ellipse([900, 340, 990, 430], fill=(190, 110, 80))
    res_space = foveated_qa.build_foveated_qa_pyramid([("ISO", _to_png(space))], profile="3d_scene")
    assert len(res_space.crops) == 0, f"Dark-space scene triggered false positive: {res_space.crops}"

    # 3. Backface-culled pitch-black hole inside lit hull -> localized accurately
    hole = clean.copy()
    ImageDraw.Draw(hole).rectangle([540, 320, 680, 460], fill=(8, 10, 14))
    res_hole = foveated_qa.build_foveated_qa_pyramid([("BOW", _to_png(hole))], profile="3d_scene")
    assert len(res_hole.crops) == 1
    assert res_hole.crops[0].defect_type == "backface_hole"
    bx0, by0, bx1, by1 = res_hole.crops[0].bbox_norm
    assert 0.35 <= bx0 <= 0.48 and 0.46 <= bx1 <= 0.60
    assert 0.35 <= by0 <= 0.46 and 0.50 <= by1 <= 0.65

    # 4. Frustum-clipped spire at top border -> localized accurately
    clipped = clean.copy()
    ImageDraw.Draw(clipped).polygon([(580, 0), (640, 0), (680, 240), (540, 240)], fill=(210, 65, 50))
    res_clip = foveated_qa.build_foveated_qa_pyramid([("FRONT", _to_png(clipped))], profile="3d_scene")
    assert len(res_clip.crops) == 1
    assert res_clip.crops[0].defect_type == "frustum_clip"
    assert res_clip.crops[0].bbox_norm[1] == 0.0

    # 5. Multi-view diverse Top-K: when both backface_hole AND frustum_clip exist, emit BOTH classes!
    res_both = foveated_qa.build_foveated_qa_pyramid(
        [("ISO", _to_png(clean)), ("FRONT", _to_png(clipped)), ("BOW", _to_png(hole)), ("BACK", _to_png(clean))],
        profile="3d_scene",
    )
    assert len(res_both.crops) == 2
    emitted_types = {c.defect_type for c in res_both.crops}
    assert emitted_types == {"backface_hole", "frustum_clip"}
    assert res_both.stats["token_savings_pct_p28"] >= 80.0
    assert res_both.stats["elapsed_ms"] < 150.0


def test_deterministic_web_ui_pixel_and_metadata_detectors() -> None:
    clean_web = _make_clean_web_dashboard()
    res_clean = foveated_qa.build_foveated_qa_pyramid([("Desktop", _to_png(clean_web))], profile="web_app")
    assert len(res_clean.crops) == 0, f"Clean web dashboard triggered FP: {res_clean.crops}"

    # Pure-pixel low-contrast text band
    lowc = clean_web.copy()
    dl = ImageDraw.Draw(lowc)
    for row in range(6):
        dl.text((64, 410 + row * 14), "CRITICAL WARNING: Unreadable low contrast telemetry 0123456789", fill=(220, 224, 230))
    res_lowc = foveated_qa.build_foveated_qa_pyramid([("Desktop", _to_png(lowc))], profile="web_app")
    assert any(c.defect_type == "ui_low_contrast" for c in res_lowc.crops)

    # Pure-pixel overlapping/colliding text strokes
    ovlp = clean_web.copy()
    do = ImageDraw.Draw(ovlp)
    for off in range(0, 16, 3):
        for row in range(6):
            do.text((460 + off, 420 + row * 6), "SAVE CHANGES CANCEL RESET OVERLAP COLLISION 88888", fill=(15, 20, 35))
            do.text((464 + off, 422 + row * 6), "DELETE CONFIRM EXPORT CONFLICT 99999", fill=(220, 30, 40))
    res_ovlp = foveated_qa.build_foveated_qa_pyramid([("Desktop", _to_png(ovlp))], profile="web_app")
    assert any(c.defect_type == "ui_overlap" for c in res_ovlp.crops)

    # Multimodal VLM content builder includes text + coarse sheet + foveal crops
    vlm_parts = res_ovlp.to_vlm_content("Inspect dashboard")
    assert vlm_parts[0]["type"] == "text"
    assert "Foveated Visual QA" in vlm_parts[0]["text"]
    assert len(vlm_parts) == 2 + len(res_ovlp.crops)


def test_real_tb_galleon_archival_4angle_savings_and_recall() -> None:
    closeups = Path("/Users/gomezvd/next-lm_v1.0/output/v54_full_certification/galleon_multiview_qa/closeups")
    if not closeups.is_dir():
        pytest.skip("Archival galleon 4-angle PNGs not present on this host")
    frames = [
        ("ISO / HERO", (closeups / "hero_day.png").read_bytes()),
        ("FRONT / BOW", (closeups / "closeup_bow.png").read_bytes()),
        ("SIDE", (closeups / "closeup_side.png").read_bytes()),
        ("BACK / STERN", (closeups / "closeup_stern.png").read_bytes()),
    ]
    res = foveated_qa.build_foveated_qa_pyramid(frames, profile="3d_scene")
    assert res.stats["pixel_savings_pct"] >= 75.0
    assert res.stats["b64_savings_pct"] >= 85.0
    assert res.stats["token_savings_pct_p28"] >= 75.0
    assert res.stats["elapsed_ms"] < 150.0
    types = {c.defect_type for c in res.crops}
    assert "backface_hole" in types and "frustum_clip" in types


def test_opt_in_studio_browser_lab_and_vision_critic_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    if studio_browser_lab._load_async_playwright() is None:
        pytest.skip("Playwright not installed")

    broken_ui = """<!doctype html><html><head><meta charset="utf-8"><style>
    body{margin:0;font-family:sans-serif;background:#f4f6f9;color:#111827}
    .b1{position:absolute;left:120px;top:140px;padding:12px 24px;background:#2563eb;color:#fff;border:0}
    .b2{position:absolute;left:140px;top:148px;padding:12px 24px;background:#dc2626;color:#fff;border:0}
    </style></head><body>
    <button class="b1">Save</button>
    <button class="b2">Delete</button>
    </body></html>"""

    async def _run() -> None:
        async with studio_browser_lab.StudioBrowserLab() as lab:
            # Explicit opt-out OFF: legacy schema preserved without foveated keys
            monkeypatch.setenv("APEX_FOVEATED_QA", "0")
            sm_off = await lab.run_smoke_matrix(broken_ui, profile="web_app")
            assert "foveated_qa" not in sm_off
            assert "foveated_crops_b64" not in sm_off

            # Opt-in ON via APEX_FOVEATED_QA=1: emits foveated metadata + high-res overlap crop
            monkeypatch.setenv("APEX_FOVEATED_QA", "1")
            sm_on = await lab.run_smoke_matrix(broken_ui, profile="web_app")
            assert isinstance(sm_on.get("foveated_qa"), dict)
            crops_b64 = sm_on.get("foveated_crops_b64") or []
            assert len(crops_b64) >= 1
            assert any(c.get("defect_type") == "ui_overlap" for c in crops_b64)
            assert sm_on["foveated_qa"]["stats"]["token_savings_pct_p28"] >= 50.0

            # Verify call_vision_critic forwards Coarse Sheet + Level-1 Foveal Crops cleanly
            captured_payloads: list[dict[str, Any]] = []

            async def mock_vision_chat(pl: dict[str, Any]) -> dict[str, Any]:
                captured_payloads.append(pl)
                return {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({
                                "ok": False,
                                "score": 5,
                                "summary": "Botones solapados detectados en zoom foveal.",
                                "defects": [{"severity": "P2_VISUAL", "category": "ui_overlap", "description": "Save y Delete se solapan"}],
                            }),
                        }
                    }],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 35, "total_tokens": 155},
                }

            vc = await studio_review_agent.call_vision_critic(
                mock_vision_chat,
                str(sm_on["contact_sheet_b64"]),
                prompt="Settings dashboard",
                profile="web_app",
                foveated_crops=crops_b64,
                foveated_meta=sm_on["foveated_qa"],
            )
            assert vc["available"] is True and vc["score"] == 5
            assert len(captured_payloads) == 1
            user_content = captured_payloads[0]["messages"][1]["content"]
            img_parts = [p for p in user_content if p.get("type") == "image_url"]
            assert len(img_parts) == 1 + len(crops_b64)
            assert "Foveated Visual QA Pyramid" in user_content[0]["text"]

    asyncio.run(_run())
