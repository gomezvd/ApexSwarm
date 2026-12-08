#!/usr/bin/env python3
"""6-Genre Hydrogen Challenge Benchmark & Visual Showcase Runner (`bench_hydrogen_challenge.py`).

Evaluates `ApexSwarm` end-to-end across 6 diverse Hydrogen-tier visual, interactive,
parametric SVG, continuum physics, raymarched WebGL2, and editorial challenges:

  1. `pagoda_3d_pbr` (`3d_scene`)         -> `web_slot_swarm.run_path4_slot_tournament`
  2. `cyber_ronin_25d` (`game_2d`)        -> `web_slot_swarm.run_path4_slot_tournament`
  3. `black_hole_sdf` (`shader_sdf`)      -> `web_slot_swarm.run_path4_slot_tournament`
  4. `verlet_cloth_tunnel` (`game_2d`)    -> `web_slot_swarm.run_path4_slot_tournament`
  5. `pelican_bicycle_svg` (`svg`)        -> `svg_constructive.run_constructive_svg_tournament`
  6. `editorial_silicon_atlas` (`interactive_app`) -> `web_parallel_paths.run_path1_visual_grounded`

Captures high-resolution `1280x800` `preview_t0.jpg` + `preview_t1.jpg` via Playwright
`interactive_playtest` (and `visual_judge.render_artifact_preview` for `svg`), writes
`artifact.html` / `artifact.svg` + `summary.json` + `leaderboard.md`, and prints a
crisp Markdown leaderboard table. Supports `--dry-run` for zero-network offline verification.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from collections.abc import Awaitable, Callable, Mapping, Sequence
import inspect
import io
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET

_SCRIPTS_DIR = Path(__file__).resolve().parent
_APEX_ROOT = _SCRIPTS_DIR.parent
if str(_APEX_ROOT) not in sys.path:
    sys.path.insert(0, str(_APEX_ROOT))
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import inkling_lab  # noqa: E402

_APEX_INKLING_DIR = str(_APEX_ROOT / "inkling_lab")
if hasattr(inkling_lab, "__path__") and _APEX_INKLING_DIR not in inkling_lab.__path__:
    inkling_lab.__path__.insert(0, _APEX_INKLING_DIR)

from inkling_lab import visual_judge, web_parallel_paths, web_slot_swarm  # noqa: E402
from inkling_lab.apex_server import ApexSwarmProxy  # noqa: E402
from inkling_lab.routing import validate_web_artifact  # noqa: E402
from inkling_lab.visual_ref_gen import VisualRefGenerator  # noqa: E402
from inkling_lab.web_parallel_paths import _extract_asset_data_url  # noqa: E402
from inkling_lab.web_playtester import interactive_playtest, playtest_to_compact_dict  # noqa: E402

PREVIEW_VIEWPORT: tuple[int, int] = (1280, 800)
_HTTP_503_BACKOFF_SEC: tuple[float, ...] = (2.0, 4.0, 6.0, 8.0)

DEFAULT_WEB_CONTRACT = (
    "You are a principal graphics, WebGL2/Three.js, simulation, and editorial UI engineer. "
    "Deliver smooth 60fps rendering, unmistakable visual craft, zero runtime/console errors, "
    "and clean non-overlapping interactive controls."
)

DEFAULT_SVG_CONTRACT = (
    'You are a master editorial illustrator and parametric vector geometry engineer. '
    'Deliver a rich, clean, well-formed standalone <svg viewBox="0 0 1000 700"> illustration.'
)

HYDROGEN_CHALLENGES: dict[str, dict[str, str]] = {
    "pagoda_3d_pbr": {
        "title": "3D Five-Tier Japanese Pagoda Sanctuary (Three.js PBR)",
        "domain": "3d_scene",
        "genre_label": "3d_scene (Three.js)",
        "pipeline": "path4_slot_tournament",
        "kind": "web_app",
        "prompt": (
            "Build an interactive 3D Japanese five-tier pagoda sanctuary on a misty rocky island pond "
            "in Three.js, featuring curved upturned multi-tier tiled eaves (`api3d.pagodaRoof`), warm timber pillars, "
            "glowing warm shoji windows, golden sorin spire, curved red Torii gate, stepping stones, "
            "gnarled cherry blossom trees (`api3d.curvedTube`), drifting soft blossom petals, and "
            "interactive Mood (Dusk / Moonlight / Dawn), Lanterns, and Auto-Orbit controls."
        ),
    },
    "cyber_ronin_25d": {
        "title": "Cyber Ronin: Rain Protocol (2.5D Sprite-Stacking)",
        "domain": "game_2d",
        "genre_label": "game_2d (2.5D Stack)",
        "pipeline": "path4_slot_tournament",
        "kind": "web_app",
        "prompt": (
            "Build an interactive 2.5D cyberpunk rooftop katana & plasma arena game "
            "('CYBER RONIN: RAIN PROTOCOL') using volumetric multi-slice 2.5D sprite-stacking "
            "(`api.bakeStack` / `api.drawYList`) for the armored ronin hero, enemy cyber-assassins, "
            "heavy drone, and extruded rooftop monoliths, with rain ripples, dash-slash shockwaves, "
            "hit-flash, active wave combat on frame 1, and WASD/Arrow + Space/Click controls."
        ),
    },
    "black_hole_sdf": {
        "title": "Gargantua: Relativistic Optics Lab (WebGL2 Raymarching)",
        "domain": "shader_sdf",
        "genre_label": "shader_sdf (WebGL2)",
        "pipeline": "path4_slot_tournament",
        "kind": "web_app",
        "prompt": (
            "Build an interactive real-time WebGL2 raymarched relativistic Black Hole & Accretion Disk "
            "observatory ('GARGANTUA: RELATIVISTIC OPTICS LAB') with gravitational light-bending "
            "geodesics, Doppler-shifted glowing turbulent accretion plasma, photon ring, Einstein "
            "starfield lensing, smooth mouse-drag/scroll orbital camera, and live sliders/presets "
            "for Spin (Kerr), Accretion Density, and Relativistic Beaming."
        ),
    },
    "verlet_cloth_tunnel": {
        "title": "Aero-Fabric: Verlet Stress Lab (Continuum Physics)",
        "domain": "game_2d",
        "genre_label": "game_2d (Verlet)",
        "pipeline": "path4_slot_tournament",
        "kind": "web_app",
        "prompt": (
            "Build an interactive sub-stepped 2D Verlet continuum cloth & suspension-net wind-tunnel "
            "laboratory ('AERO-FABRIC: VERLET STRESS LAB') using `api.verlet` with a 36x22 pinned "
            "fabric mesh, mechanical strain/tension heatmap coloring, turbulent gust vortexes, "
            "mouse drag-to-pull and right-click/Shift-drag to slice/tear fibers, plus live Wind Speed, "
            "Gravity, Tear Threshold, and Reset Fabric controls."
        ),
    },
    "pelican_bicycle_svg": {
        "title": "Coastal Pelican on Vintage Red Cruiser (Constructive SVG)",
        "domain": "svg",
        "genre_label": "svg (Constructive)",
        "pipeline": "constructive_svg_tournament",
        "kind": "svg",
        "prompt": (
            'Create a detailed, charming editorial vector SVG illustration (`viewBox="0 0 1000 700"`) '
            "of a coastal pelican happily riding a vintage bicycle along a sunlit seaside "
            "boardwalk, with accurate spoked wheels, diamond frame, chain, the pelican's "
            "webbed feet pedaling on the cranks, wings steering the handlebars, a jaunty cap, ocean "
            "waves, and distant lighthouse."
        ),
    },
    "editorial_silicon_atlas": {
        "title": "Cuaderno de Arquitectura Nº 08 (Editorial Monocle + Swiss Data)",
        "domain": "interactive_app",
        "genre_label": "interactive_app",
        "pipeline": "path1_visual_grounded",
        "kind": "web_app",
        "prompt": (
            "Create an interactive print-magazine-grade technical dossier in Spanish titled "
            "'CUADERNO DE ARQUITECTURA Nº 08: GEOMETRÍA DEL CÓMPUTO EN SILICIO UNIFICADO', with "
            "classic serif masthead, drop-cap lead essay, marginalia/footnotes, an interactive "
            "filterable SVG roofline/latency chart + tabular-nums hardware comparison table "
            "(M4 Max, M5 Max, RTX 5090, GB200), pull-quote, and editorial colophon."
        ),
    },
}


def _load_svg_constructive() -> Any:
    """Lazily import `inkling_lab.svg_constructive`."""
    from inkling_lab import svg_constructive

    return svg_constructive


def _filter_supported_kwargs(fn: Callable[..., Any], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Forward optional kwargs (`backend_url`, `fast_backend_chat`, etc.) when accepted by `fn`."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(kwargs)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def _extract_html_document(raw_text: str) -> str:
    cleaned = visual_judge._strip_code_fences(raw_text or "")
    m_fenced = re.search(r"```(?:html)?\s*\n(<!doctype\s+html[\s\S]*?</html>)\s*```", raw_text or "", flags=re.I)
    if m_fenced:
        return m_fenced.group(1).strip()
    m_doc = re.search(r"(<!doctype\s+html\b[\s\S]*?</html\s*>)", cleaned, flags=re.I)
    if m_doc:
        return m_doc.group(1).strip()
    m_html = re.search(r"(<html\b[\s\S]*?</html\s*>)", cleaned, flags=re.I)
    if m_html:
        return m_html.group(1).strip()
    return cleaned.strip()


def _extract_svg_document(raw_text: str) -> str:
    cleaned = visual_judge._strip_code_fences(raw_text or "")
    m_svg = re.search(r"(<svg\b[\s\S]*?</svg\s*>)", cleaned, flags=re.I)
    if m_svg:
        return m_svg.group(1).strip()
    return cleaned.strip()


def validate_svg_markup(svg_code: str) -> tuple[bool, list[str]]:
    """Verify standalone SVG well-formedness and root `<svg>` element."""
    if not svg_code or not svg_code.strip():
        return False, ["empty_svg"]
    try:
        root = ET.fromstring(svg_code.strip())
    except ET.ParseError as exc:
        return False, [f"svg_xml_parse_error: {exc}"]
    tag = root.tag.split("}")[-1].lower()
    if tag != "svg":
        return False, [f"unexpected_root_tag:{tag}"]
    return True, []


def _save_reference_jpg(ref_assets: Sequence[Any], target_path: Path) -> str:
    """Persist the first reference asset to `ref.jpg` when available."""
    if not ref_assets:
        return ""
    asset0 = ref_assets[0]
    data_url = _extract_asset_data_url(asset0)
    raw_bytes = getattr(asset0, "png_bytes", None)
    if not isinstance(raw_bytes, (bytes, bytearray)) and data_url.startswith("data:image/") and ";base64," in data_url:
        try:
            raw_bytes = base64.b64decode(data_url.split(";base64,", 1)[1].strip())
        except Exception:
            raw_bytes = b""
    if not raw_bytes:
        return ""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(bytes(raw_bytes))) as im:
            im.convert("RGB").save(target_path, format="JPEG", quality=88)
        return str(target_path)
    except Exception:
        target_path.write_bytes(bytes(raw_bytes))
        return str(target_path)


def _make_resilient_backend_chats(
    proxy: ApexSwarmProxy,
) -> tuple[Callable[[dict[str, Any]], Awaitable[dict[str, Any]]], Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]]:
    """Build primary + fast backend chat callables with HTTP 503 backoff and graceful fast-lane fallback."""

    async def primary_chat(payload: dict[str, Any]) -> dict[str, Any]:
        for retry_idx in range(len(_HTTP_503_BACKOFF_SEC) + 1):
            try:
                return await proxy._backend_chat(payload, use_fast=False)
            except Exception as exc:
                msg = str(exc)
                if ("503" in msg or "engine_recovering" in msg.lower()) and retry_idx < len(_HTTP_503_BACKOFF_SEC):
                    await asyncio.sleep(_HTTP_503_BACKOFF_SEC[retry_idx])
                    continue
                raise
        raise RuntimeError("Unreachable HTTP 503 retry exit")

    async def fast_chat(payload: dict[str, Any]) -> dict[str, Any]:
        fast_payload = dict(payload)
        fast_payload["enable_thinking"] = False
        fast_payload.setdefault("chat_template_kwargs", {"enable_thinking": False})
        fast_payload["reasoning_effort"] = "none"
        fast_payload.pop("thinking_token_budget", None)
        if proxy.fast_backend_url:
            try:
                return await proxy._backend_chat(fast_payload, use_fast=True)
            except Exception:
                pass
        return await primary_chat(payload)

    return primary_chat, fast_chat


def _build_dry_run_artifact(case_id: str, case_spec: Mapping[str, str]) -> str:
    """Synthesize a valid, deterministic offline HTML5 or SVG showcase stub for `--dry-run`."""
    title = case_spec["title"]
    if case_spec["kind"] == "svg":
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 700" width="1000" height="700">\n'
            "  <defs>\n"
            '    <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">\n'
            '      <stop offset="0%" stop-color="#f7b267"/>\n'
            '      <stop offset="100%" stop-color="#f4845f"/>\n'
            "    </linearGradient>\n"
            "  </defs>\n"
            '  <rect width="1000" height="700" fill="url(#sky)"/>\n'
            '  <rect y="500" width="1000" height="200" fill="#1d4e89"/>\n'
            '  <rect y="590" width="1000" height="110" fill="#8d6e63"/>\n'
            '  <rect x="860" y="340" width="32" height="160" fill="#f8f9fa"/>\n'
            '  <circle cx="340" cy="560" r="68" fill="none" stroke="#e63946" stroke-width="8"/>\n'
            '  <circle cx="560" cy="560" r="68" fill="none" stroke="#e63946" stroke-width="8"/>\n'
            '  <polygon points="340,560 440,465 545,465 450,560" fill="none" stroke="#d62828" stroke-width="9"/>\n'
            '  <ellipse cx="445" cy="405" rx="52" ry="64" fill="#7f5539"/>\n'
            '  <polygon points="485,350 580,372 490,398" fill="#ffb703"/>\n'
            f"  <!-- dry-run constructive SVG stub: {case_id} ({title}) -->\n"
            "</svg>\n"
        )
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8" />\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1" />\n'
        f"  <title>{title}</title>\n"
        "  <style>\n"
        "    html, body { margin: 0; padding: 0; background: #0d1321; color: #f0ebd8; font-family: Georgia, serif; }\n"
        "    header { padding: 12px 20px; display: flex; gap: 14px; align-items: center; background: rgba(13,19,33,0.82); }\n"
        "    canvas { display: block; width: 100vw; height: calc(100vh - 52px); }\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        f'  <header><strong>{title}</strong><button id="modeBtn" type="button">Preset</button></header>\n'
        '  <canvas id="stage" width="1280" height="748"></canvas>\n'
        "  <script>\n"
        "    const c = document.getElementById('stage');\n"
        "    const ctx = c.getContext('2d');\n"
        "    let t = 0;\n"
        "    function frame() {\n"
        "      t += 0.03;\n"
        "      ctx.fillStyle = '#0d1321';\n"
        "      ctx.fillRect(0, 0, c.width, c.height);\n"
        "      ctx.fillStyle = '#e05a47';\n"
        "      ctx.beginPath();\n"
        "      ctx.arc(640 + Math.cos(t) * 140, 374 + Math.sin(t) * 80, 90, 0, Math.PI * 2);\n"
        "      ctx.fill();\n"
        "      requestAnimationFrame(frame);\n"
        "    }\n"
        "    requestAnimationFrame(frame);\n"
        "  </script>\n"
        "</body>\n"
        "</html>\n"
    )


def _write_dry_run_jpegs(t0_path: Path, t1_path: Path, seed_idx: int) -> tuple[float, float]:
    """Write deterministic `1280x800` RGB JPEGs for `--dry-run` without launching Chromium."""
    w, h = PREVIEW_VIEWPORT
    try:
        from PIL import Image, ImageDraw

        for step_i, out_path in enumerate((t0_path, t1_path)):
            bg = ((18 + seed_idx * 17) % 120, (28 + seed_idx * 23) % 120, (48 + seed_idx * 31) % 140)
            im = Image.new("RGB", (w, h), bg)
            draw = ImageDraw.Draw(im)
            shift = step_i * 48
            draw.rectangle((90 + shift, 110, 620 + shift, 540), fill=(228, 108, 72))
            draw.ellipse((540 - shift, 210, 1080 - shift, 690), fill=(244, 196, 98))
            draw.rectangle((60, 32, 1220, 78), fill=(24, 34, 52))
            im.save(out_path, format="JPEG", quality=85)
    except Exception:
        stub_jpeg = base64.b64decode(
            "/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////////////////////////////////////////////////////////wgALCAABAAEBAREA/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPxA="
        )
        t0_path.write_bytes(stub_jpeg)
        t1_path.write_bytes(stub_jpeg)
    frame_delta = 0.0 if seed_idx == 4 else round(4.2 + 0.35 * seed_idx, 3)
    color_std = round(38.5 + 1.8 * seed_idx, 2)
    return frame_delta, color_std


async def run_single_hydrogen_case(
    *,
    case_id: str,
    case_spec: Mapping[str, str],
    case_index: int,
    out_dir: Path,
    backend_url: str,
    backend_model: str,
    backend_chat: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]] | None,
    fast_backend_chat: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]] | None,
    enable_flux: bool,
    level: str,
    playtest_timeout: float,
    dry_run: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute one Hydrogen Challenge case, capture `1280x800` previews, and return metrics."""
    case_dir = out_dir / case_id
    case_dir.mkdir(parents=True, exist_ok=True)

    domain = case_spec["domain"]
    pipeline = case_spec["pipeline"]
    kind = case_spec["kind"]
    prompt = case_spec["prompt"]
    is_svg = domain == "svg" or kind == "svg"
    artifact_filename = "artifact.svg" if is_svg else "artifact.html"
    artifact_path = case_dir / artifact_filename
    preview_t0_path = case_dir / "preview_t0.jpg"
    preview_t1_path = case_dir / "preview_t1.jpg"

    if dry_run:
        t0 = time.perf_counter()
        artifact_code = _build_dry_run_artifact(case_id, case_spec)
        artifact_path.write_text(artifact_code, encoding="utf-8")
        if is_svg:
            static_ok, static_errs = validate_svg_markup(artifact_code)
        else:
            static_ok, static_errs, _ = validate_web_artifact(artifact_code, artifact_filename)
        frame_delta, color_std = _write_dry_run_jpegs(preview_t0_path, preview_t1_path, case_index)
        wall_sec = round(time.perf_counter() - t0, 3)
        return {
            "case": case_id,
            "title": case_spec["title"],
            "domain": domain,
            "genre": case_spec.get("genre_label", domain),
            "pipeline": pipeline,
            "valid": bool(static_ok),
            "console_errors": list(static_errs),
            "console_error_count": len(static_errs),
            "frame_delta": frame_delta,
            "color_std": color_std,
            "hud_overlap_ratio": 0.0,
            "lines": len(artifact_code.splitlines()),
            "wall_sec": wall_sec,
            "total_tokens": 0,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "artifact_path": str(artifact_path),
            "preview_t0_path": str(preview_t0_path),
            "preview_t1_path": str(preview_t1_path),
            "ref_jpg_path": "",
            "generation_error": "",
            "meta": {"dry_run": True, "viewport": list(PREVIEW_VIEWPORT)},
        }

    assert backend_chat is not None
    ref_gen = VisualRefGenerator() if enable_flux else None

    async def _on_progress(msg: str) -> None:
        if verbose and msg.strip():
            print(f"    [{case_id}] {msg.strip()}", flush=True)

    t0 = time.perf_counter()
    artifact_code = ""
    usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    ref_assets: list[Any] = []
    extra_meta: dict[str, Any] = {"viewport": list(PREVIEW_VIEWPORT)}
    gen_error = ""

    try:
        opt_kwargs = {
            "backend_url": backend_url,
            "fast_backend_chat": fast_backend_chat,
            "domain_override": domain,
        }
        if domain in ("3d_scene", "game_2d", "shader_sdf"):
            fn_p4 = web_slot_swarm.run_path4_slot_tournament
            supported = _filter_supported_kwargs(fn_p4, opt_kwargs)
            res = await fn_p4(
                backend_chat,
                backend_model,
                prompt,
                contract=DEFAULT_WEB_CONTRACT,
                ref_generator=ref_gen,
                level=level,
                on_progress=_on_progress,
                **supported,
            )
            artifact_code = _extract_html_document(str(res.get("html") or ""))
            ref_assets = list(res.get("reference_assets") or [])
            extra_meta["resolved_domain"] = res.get("domain")
            extra_meta["stats"] = res.get("stats") or {}
            extra_meta["timings"] = res.get("timings") or {}
        elif domain == "svg":
            svg_mod = _load_svg_constructive()
            fn_svg = svg_mod.run_constructive_svg_tournament
            supported = _filter_supported_kwargs(
                fn_svg,
                {
                    "backend_url": backend_url,
                    "fast_backend_chat": fast_backend_chat,
                    "ref_generator": ref_gen,
                },
            )
            res = await fn_svg(
                backend_chat=backend_chat,
                backend_model=backend_model,
                prompt=prompt,
                contract=DEFAULT_SVG_CONTRACT,
                level=level,
                on_progress=_on_progress,
                **supported,
            )
            artifact_code = _extract_svg_document(str(res.get("svg") or ""))
            extra_meta["method"] = res.get("method")
            extra_meta["stats"] = res.get("stats") or {}
        elif domain == "interactive_app":
            fn_p1 = web_parallel_paths.run_path1_visual_grounded
            supported = _filter_supported_kwargs(
                fn_p1,
                {
                    "backend_url": backend_url,
                    "fast_backend_chat": fast_backend_chat,
                },
            )
            res = await fn_p1(
                backend_chat,
                backend_model,
                prompt,
                contract=DEFAULT_WEB_CONTRACT,
                ref_generator=ref_gen,
                level=level,
                on_progress=_on_progress,
                **supported,
            )
            artifact_code = _extract_html_document(str(res.get("html") or ""))
            ref_assets = list(res.get("reference_assets") or [])
            extra_meta["resolved_domain"] = res.get("domain")
            extra_meta["stats"] = res.get("stats") or {}
        else:
            raise ValueError(f"Unsupported domain {domain!r} for case {case_id!r}")

        u = res.get("usage") or {}
        usage = {
            "prompt_tokens": int(u.get("prompt_tokens", 0)),
            "completion_tokens": int(u.get("completion_tokens", 0)),
            "total_tokens": int(u.get("total_tokens", 0)),
            "swarm_total_tokens": int(u.get("swarm_total_tokens") or u.get("total_tokens") or 0),
        }
    except Exception as exc:
        gen_error = f"{type(exc).__name__}: {exc}"
    finally:
        if ref_gen is not None:
            try:
                await ref_gen.aclose()
            except Exception:
                pass

    wall_sec = round(time.perf_counter() - t0, 3)

    fallback_stub = f"<!-- generation failed: {gen_error} -->\n"
    artifact_path.write_text(artifact_code or fallback_stub, encoding="utf-8")
    ref_jpg_path = _save_reference_jpg(ref_assets, case_dir / "ref.jpg") if ref_assets else ""

    if is_svg:
        static_ok, static_errs = validate_svg_markup(artifact_code)
        vj_res = await visual_judge.render_artifact_preview(
            artifact_code,
            kind="svg",
            timeout_sec=playtest_timeout,
            viewport=PREVIEW_VIEWPORT,
        )
        saved_t0 = ""
        saved_t1 = ""
        if vj_res.png_b64:
            img_bytes = base64.b64decode(vj_res.png_b64)
            preview_t0_path.write_bytes(img_bytes)
            preview_t1_path.write_bytes(img_bytes)
            saved_t0 = str(preview_t0_path)
            saved_t1 = str(preview_t1_path)
        all_errors = list(static_errs) + list(vj_res.console_errors) + list(vj_res.page_errors)
        render_ok = bool(vj_res.ok and not vj_res.is_blank)
        fully_valid = bool(static_ok and render_ok and not gen_error)
        frame_delta = 0.0
        color_std = float(vj_res.color_std)
        hud_overlap_ratio = 0.0
        extra_meta["render"] = {
            "ok": bool(vj_res.ok),
            "is_blank": bool(vj_res.is_blank),
            "render_ms": float(vj_res.render_ms),
            "dom_summary": vj_res.dom_summary,
            "error": vj_res.error,
        }
    else:
        static_ok, static_errs, _ = validate_web_artifact(artifact_code, artifact_filename)
        pt_report = await interactive_playtest(
            artifact_code,
            kind="web_app",
            timeout_sec=playtest_timeout,
            viewport=PREVIEW_VIEWPORT,
        )
        saved_t0 = ""
        saved_t1 = ""
        if pt_report.frame_t0_b64:
            preview_t0_path.write_bytes(base64.b64decode(pt_report.frame_t0_b64))
            saved_t0 = str(preview_t0_path)
        t1_b64 = pt_report.frame_t1_b64 or pt_report.frame_t0_b64
        if t1_b64:
            preview_t1_path.write_bytes(base64.b64decode(t1_b64))
            saved_t1 = str(preview_t1_path)
        all_errors = list(pt_report.console_errors) + list(pt_report.page_errors)
        fully_valid = bool(static_ok and pt_report.ok and not gen_error)
        frame_delta = float(pt_report.frame_delta)
        color_std = float(pt_report.color_std)
        hud_overlap_ratio = float(pt_report.hud_overlap_ratio)
        extra_meta["static_errors"] = static_errs
        extra_meta["playtest"] = playtest_to_compact_dict(pt_report)

    total_tokens = int(usage.get("swarm_total_tokens") or usage.get("total_tokens") or 0)
    line_count = len(artifact_code.splitlines()) if artifact_code else 0

    return {
        "case": case_id,
        "title": case_spec["title"],
        "domain": domain,
        "genre": case_spec.get("genre_label", domain),
        "pipeline": pipeline,
        "valid": fully_valid,
        "console_errors": all_errors,
        "console_error_count": len(all_errors),
        "frame_delta": round(frame_delta, 3),
        "color_std": round(color_std, 2),
        "hud_overlap_ratio": round(hud_overlap_ratio, 4),
        "lines": line_count,
        "wall_sec": wall_sec,
        "total_tokens": total_tokens,
        "usage": usage,
        "artifact_path": str(artifact_path),
        "preview_t0_path": saved_t0,
        "preview_t1_path": saved_t1,
        "ref_jpg_path": ref_jpg_path,
        "generation_error": gen_error,
        "meta": extra_meta,
    }


def compute_aggregate_metrics(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute suite-wide aggregate validity, error count, visual richness, latency, and token metrics."""
    n = len(results)
    if n == 0:
        return {
            "cases": 0,
            "valid_count": 0,
            "valid_pct": 0.0,
            "console_errors_total": 0,
            "mean_frame_delta": 0.0,
            "mean_color_std": 0.0,
            "mean_hud_overlap_ratio": 0.0,
            "mean_lines": 0,
            "mean_wall_sec": 0.0,
            "total_wall_sec": 0.0,
            "total_tokens": 0,
        }
    valid_cnt = sum(1 for r in results if r.get("valid"))
    return {
        "cases": n,
        "valid_count": valid_cnt,
        "valid_pct": round(100.0 * valid_cnt / n, 2),
        "console_errors_total": sum(int(r.get("console_error_count", 0)) for r in results),
        "mean_frame_delta": round(sum(float(r.get("frame_delta", 0.0)) for r in results) / n, 3),
        "mean_color_std": round(sum(float(r.get("color_std", 0.0)) for r in results) / n, 2),
        "mean_hud_overlap_ratio": round(sum(float(r.get("hud_overlap_ratio", 0.0)) for r in results) / n, 4),
        "mean_lines": int(round(sum(int(r.get("lines", 0)) for r in results) / n)),
        "mean_wall_sec": round(sum(float(r.get("wall_sec", 0.0)) for r in results) / n, 3),
        "total_wall_sec": round(sum(float(r.get("wall_sec", 0.0)) for r in results), 3),
        "total_tokens": sum(int(r.get("total_tokens", 0)) for r in results),
    }


def format_markdown_leaderboard(results: Sequence[Mapping[str, Any]]) -> str:
    """Format a crisp GitHub-flavored Markdown leaderboard table for Hydrogen Challenge runs."""
    agg = compute_aggregate_metrics(results)
    lines = [
        "### Hydrogen Challenge v6 — Visual & Interactive Leaderboard",
        "",
        "| Case | Genre | Pipeline | Valid | Console Errs | Frame Δ | Color Std | HUD Occ | Lines | Wall (s) | Tokens |",
        "| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        valid_badge = "PASS" if r.get("valid") else "FAIL"
        lines.append(
            f"| `{r['case']}` | `{r.get('genre', r['domain'])}` | `{r['pipeline']}` | **{valid_badge}** | "
            f"{int(r['console_error_count'])} | {float(r['frame_delta']):.2f} | "
            f"{float(r['color_std']):.1f} | {float(r['hud_overlap_ratio']):.3f} | "
            f"{int(r['lines'])} | {float(r['wall_sec']):.2f} | {int(r['total_tokens'])} |"
        )
    if results:
        lines.append(
            f"| **Aggregate ({agg['valid_count']}/{agg['cases']})** | — | — | "
            f"**{agg['valid_pct']:.1f}%** | **{agg['console_errors_total']}** | "
            f"**{agg['mean_frame_delta']:.2f}** | **{agg['mean_color_std']:.1f}** | "
            f"**{agg['mean_hud_overlap_ratio']:.3f}** | **{agg['mean_lines']}** | "
            f"**{agg['total_wall_sec']:.2f}** | **{agg['total_tokens']}** |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 6-Genre Hydrogen Challenge visual/interactive/SVG/physics/editorial benchmark."
    )
    parser.add_argument(
        "--cases",
        default="all",
        help="Comma-separated case IDs or 'all' (default: all).",
    )
    parser.add_argument(
        "--backend-url",
        default=os.environ.get("APEX_BACKEND_URL", "http://127.0.0.1:18888"),
        help="Primary LLM backend URL (default: http://127.0.0.1:18888).",
    )
    parser.add_argument(
        "--backend-model",
        default=os.environ.get("APEX_BACKEND_MODEL", "thinkingmachines/Inkling-2-Mini"),
        help="Primary LLM model ID (default: thinkingmachines/Inkling-2-Mini).",
    )
    parser.add_argument(
        "--fast-backend-url",
        default=os.environ.get("APEX_FAST_BACKEND_URL", "http://127.0.0.1:18938"),
        help="Fast sub-backend URL (default: http://127.0.0.1:18938).",
    )
    parser.add_argument(
        "--fast-backend-model",
        default=os.environ.get("APEX_FAST_BACKEND_MODEL", "mlx-community/Qwen3.5-4B-MLX-4bit"),
        help="Fast sub-backend model ID (default: mlx-community/Qwen3.5-4B-MLX-4bit).",
    )
    parser.add_argument(
        "--out-dir",
        "--out",
        dest="out_dir",
        default=str(Path(__file__).resolve().parents[1] / "output" / "apex_swarm" / "hydrogen_challenge_v6"),
        help="Output directory for artifacts, 1280x800 previews, and summary.json.",
    )
    parser.add_argument(
        "--level",
        default="deep",
        choices=("balanced", "deep", "ultra"),
        help="Swarm compute level (default: deep).",
    )
    parser.add_argument(
        "--playtest-timeout",
        type=float,
        default=14.0,
        help="Timeout in seconds per Playwright interactive playtest / SVG preview render.",
    )
    parser.add_argument(
        "--no-flux",
        action="store_true",
        help="Disable VisualRefGenerator FLUX concept reference generation.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run offline deterministic mock pipeline (zero LLM/network calls).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-wave progress output.",
    )
    return parser.parse_args(argv)


def resolve_selected_cases(raw_cases: str) -> list[str]:
    tokens = [c.strip() for c in str(raw_cases).split(",") if c.strip()]
    if not tokens or "all" in [t.lower() for t in tokens]:
        return list(HYDROGEN_CHALLENGES.keys())
    unknown = [c for c in tokens if c not in HYDROGEN_CHALLENGES]
    if unknown:
        raise ValueError(f"Unknown --cases {unknown}; valid: {list(HYDROGEN_CHALLENGES.keys())}")
    return tokens


async def async_main(args: argparse.Namespace) -> dict[str, Any]:
    selected_cases = resolve_selected_cases(args.cases)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    proxy: ApexSwarmProxy | None = None
    primary_chat: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]] | None = None
    fast_chat: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]] | None = None

    if not args.dry_run:
        proxy = ApexSwarmProxy(
            backend_url=args.backend_url,
            backend_model=args.backend_model,
            backend_engine="hybrid",
            fast_backend_url=args.fast_backend_url or None,
            fast_backend_model=args.fast_backend_model or None,
        )
        primary_chat, fast_chat = _make_resilient_backend_chats(proxy)

    results: list[dict[str, Any]] = []
    t_suite0 = time.perf_counter()

    try:
        for idx, case_id in enumerate(selected_cases):
            spec = HYDROGEN_CHALLENGES[case_id]
            if not args.quiet:
                mode_tag = "DRY-RUN" if args.dry_run else args.level.upper()
                print(
                    f"[bench_hydrogen_challenge · {mode_tag}] ({idx + 1}/{len(selected_cases)}) "
                    f"case={case_id} · domain={spec['domain']} · pipeline={spec['pipeline']}...",
                    flush=True,
                )
            row = await run_single_hydrogen_case(
                case_id=case_id,
                case_spec=spec,
                case_index=idx,
                out_dir=out_dir,
                backend_url=args.backend_url,
                backend_model=args.backend_model,
                backend_chat=primary_chat,
                fast_backend_chat=fast_chat,
                enable_flux=not bool(args.no_flux),
                level=args.level,
                playtest_timeout=float(args.playtest_timeout),
                dry_run=bool(args.dry_run),
                verbose=not bool(args.quiet),
            )
            results.append(row)
            if not args.quiet:
                badge = "PASS" if row["valid"] else "FAIL"
                print(
                    f"  -> {badge} | wall={row['wall_sec']:.2f}s | errs={row['console_error_count']} "
                    f"| frame_delta={row['frame_delta']:.2f} | color_std={row['color_std']:.1f} "
                    f"| hud_occ={row['hud_overlap_ratio']:.3f} | lines={row['lines']} | tokens={row['total_tokens']}",
                    flush=True,
                )
    finally:
        if proxy is not None:
            await proxy.close()

    suite_wall_sec = round(time.perf_counter() - t_suite0, 3)
    leaderboard_md = format_markdown_leaderboard(results)
    print("\n" + leaderboard_md, flush=True)

    (out_dir / "leaderboard.md").write_text(leaderboard_md, encoding="utf-8")

    summary_payload: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dry_run": bool(args.dry_run),
        "backend_url": args.backend_url,
        "backend_model": args.backend_model,
        "fast_backend_url": args.fast_backend_url,
        "fast_backend_model": args.fast_backend_model,
        "level": args.level,
        "flux_enabled": (not bool(args.no_flux)) and (not bool(args.dry_run)),
        "viewport": list(PREVIEW_VIEWPORT),
        "cases": selected_cases,
        "suite_wall_sec": suite_wall_sec,
        "aggregate": compute_aggregate_metrics(results),
        "results": results,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if not args.quiet:
        print(f"[bench_hydrogen_challenge] Saved summary to {summary_path}", flush=True)
    return summary_payload


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    asyncio.run(async_main(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
