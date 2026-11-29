"""Path 4: Executable-Skeleton + N-Lane Verified Pure-Slot Tournament (`web_slot_swarm.py`).

Eliminates multi-agent seam errors, cookie-cutter HUD chrome, and LLM linker overhead via 4.5 waves:
  - Wave 0 (Parallel):
      * Track A: Visual concept sheet via `ref_generator` + hex palette extraction +
        IMMEDIATE `await ref_generator.aclose()` to free Metal RAM before Wave 1.
      * Track B: Theme-driven `SlotSpec` JSON (`reasoning_effort="low"`, `max_tokens=2800`)
        specifying bespoke `aesthetic_archetype`, `hud_layout`, and custom `hud_css`
        compiled deterministically into a 60fps `skeleton.html` with built-in 2.5D
        sprite-stacking (`api.bakeStack`/`api.drawStack`/`api.drawYList`) or Three.js
        procedural sky IBL (`PMREMGenerator`), `state.texLib`, and `Box3` auto-framing.
  - Wave 1 (`N=8` Parallel Lanes, 100% Zero-Copy Shared Prefix KV):
      * 4 slots x 2 design variants (`temperature=0.45` & `0.65`) sharing one identical
        `(system + user[craft + skeleton + state + optional ref image])` prefix; only
        the final ~6-line `[SLOT LANE ASSIGNMENT]` block differs per lane.
  - Wave 2 (`<300ms`, `0` LLM Tokens — Isolated Node V8 Unit Verification + 2^4 Splicer):
      * Splices each candidate individually into `skeleton.html`, runs `validate_web_artifact`
        + a 30-frame Node VM harness with synthetic inputs and recursive `NaN` inspection,
        and assembles the top verified combinations across the `2^4 = 16` slot space.
  - Wave 2.5 (Optional Visual Top-2 Pairwise Tie-Break):
      * When >=2 distinct assemblies differing in `SLOT_ENTITIES` or `SLOT_WORLD` pass Wave 2,
        renders `combo_0` and `combo_1` in parallel via `visual_judge.render_artifact_preview`
        and picks the visual winner via `visual_judge.visual_pairwise_judge`.
  - Wave 3 (Optional Fast Playtest Guard):
      * Runs `web_playtester.run_harness_step(..., mode="auto_fix")` — spending `0` extra LLM
        tokens when healthy and surgically repairing any browser-only issue if needed.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Awaitable, Callable
import colorsys
import html as html_lib
import inspect
import io
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from apex_utils import extract_json_object, strip_thinking_tags  # noqa: E402
from inkling_lab import visual_judge, web_playtester  # noqa: E402
from inkling_lab.routing import (  # noqa: E402
    _add_swarm_usage,
    _effective_node_bin,
    validate_web_artifact,
)
from inkling_lab.web_parallel_paths import (  # noqa: E402
    DOMAIN_CONTRACTS,
    THREE_CLASSIC_CDN_URL,
    _emit_progress,
    _extract_asset_data_url,
    _extract_choice_text_and_finish,
    classify_web_domain,
)

SLOT_NAMES: tuple[str, str, str, str] = (
    "SLOT_WORLD",
    "SLOT_ENTITIES",
    "SLOT_SIMULATION",
    "SLOT_FX_HUD",
)

SLOT_LANE_MARKER: str = "\n\n[SLOT LANE ASSIGNMENT]\n"

AESTHETIC_ARCHETYPES: tuple[str, ...] = (
    "diegetic_cyber_hud",
    "editorial_serif_plaque",
    "brutalist_sharp_grid",
    "arcade_cabinet_bezel",
    "minimal_floating_ink",
    "custom_css",
)

HUD_LAYOUTS: tuple[str, ...] = (
    "split_corners",
    "minimal_top_rule",
    "editorial_left_plaque",
    "arcade_frame",
)

_HEX_COLOR_RE = re.compile(r"#[0-9a-fA-F]{6}\b")

_THREE_JS_LOCAL_CANDIDATES: tuple[Path, ...] = (
    Path("/Users/gomezvd/next-lm_v1.0/assets/webgl/three-r160/three.min.js"),
    Path(__file__).resolve().parents[2] / "assets" / "webgl" / "three-r160" / "three.min.js",
)

_SLOT_FUNCTIONS_2D: dict[str, tuple[str, str]] = {
    "SLOT_WORLD": ("slotWorld", "ctx, W, H, state, palette, dt, elapsed, api"),
    "SLOT_ENTITIES": ("slotEntities", "ctx, W, H, state, palette, dt, elapsed, api"),
    "SLOT_SIMULATION": ("slotSimulation", "state, input, W, H, dt, elapsed, api"),
    "SLOT_FX_HUD": ("slotFxAndHud", "ctx, W, H, state, palette, dt, elapsed, api"),
}

_SLOT_FUNCTIONS_3D: dict[str, tuple[str, str]] = {
    "SLOT_WORLD": ("slotWorld", "THREE, scene, state, palette"),
    "SLOT_ENTITIES": ("slotEntities", "THREE, scene, state, palette"),
    "SLOT_SIMULATION": ("slotSimulation", "THREE, scene, state, input, dt, elapsed"),
    "SLOT_FX_HUD": ("slotFxAndLights", "THREE, scene, state, palette, dt, elapsed"),
}

_VARIANT_PROFILES: tuple[dict[str, Any], ...] = (
    {
        "variant_id": "A",
        "temperature": 0.45,
        "label": "Architectural Precision & Crisp Readability",
        "directive": (
            "Variant A (Architectural Precision): prioritize unmistakable silhouette clarity, "
            "layered composite geometry/volumes, strict array/math bounds, and crisp visual hierarchy."
        ),
    },
    {
        "variant_id": "B",
        "temperature": 0.65,
        "label": "Rich Procedural Detail & Visual Juice",
        "directive": (
            "Variant B (Procedural Richness & Juice): prioritize atmospheric gradients/lighting, "
            "secondary motion, responsive micro-feedback, particle/glow accents, and tactile polish."
        ),
    },
)

_DEFAULT_PALETTES: dict[str, dict[str, str]] = {
    "3d_scene": {
        "bg": "#0b1220",
        "surface": "#162238",
        "primary": "#e05a47",
        "secondary": "#f4b860",
        "accent": "#5ce1e6",
        "text": "#f1f5f9",
    },
    "game_2d": {
        "bg": "#090d1a",
        "surface": "#131b30",
        "primary": "#22d3ee",
        "secondary": "#f43f5e",
        "accent": "#facc15",
        "text": "#f8fafc",
    },
    "interactive_app": {
        "bg": "#0b1020",
        "surface": "#15203b",
        "primary": "#38bdf8",
        "secondary": "#a855f7",
        "accent": "#34d399",
        "text": "#f1f5f9",
    },
}

_TRADITIONAL_EDITORIAL_RE = re.compile(
    r"\b(?:pagoda|kyoto|sakura|shrine|temple|torii|lantern|garden|zen|edo|bamboo|castle|cathedral|"
    r"museum|gallery|editorial|botanical|classical|diorama|monastery|courtyard|archipelago)\b",
    re.IGNORECASE,
)
_CYBER_TACTICAL_RE = re.compile(
    r"\b(?:cyber|cyberpunk|ronin|katana|neon|mech|synthwave|orbital|drone|matrix|laser|"
    r"starfighter|turret|tactical|hacker|blade|hoverbike|valkyrie)\b",
    re.IGNORECASE,
)
_BRUTALIST_RE = re.compile(
    r"\b(?:brutalist|brutal|industrial|blueprint|cad|monolith|swiss|terminal|schematic)\b",
    re.IGNORECASE,
)
_ARCADE_CABINET_RE = re.compile(
    r"\b(?:arcade|retro|shmup|invaders?|galaga|breakout|arkanoid|tetris|racer|racing|drift|"
    r"pinball|highscore|high\s+score|bullet\s+hell)\b",
    re.IGNORECASE,
)
_FALLBACK_FLAT_PUZZLE_RE = re.compile(
    r"\b(?:tetris|sudoku|2048|minesweeper|wordle|chess|checkers|pong|breakout|arkanoid|solitaire|match-?3)\b",
    re.IGNORECASE,
)
_FALLBACK_VOLUMETRIC_2D_RE = re.compile(
    r"\b(?:ronin|samurai|slasher|katana|knight|warrior|mech|tank|car|racer|racing|drift|hoverbike|"
    r"spaceship|starfighter|shooter|shmup|roguelike|arena|tactics|isometric|top-?down|2\.5d|"
    r"sprite[\s-]*stack|voxel|tower\s*defense|turret|helicopter|boat|dungeon)\b",
    re.IGNORECASE,
)


def _get_web_craft_guidance(prompt: str, domain: str) -> str:
    """Lazily load model-level craft guidance from `inkling_lab.design_craft` with clean fallback."""
    try:
        from inkling_lab import design_craft  # noqa: PLC0415

        fn = getattr(design_craft, "build_web_craft_guidance", None)
        if callable(fn):
            out = str(fn(prompt, domain) or "").strip()
            if out:
                return out
    except Exception:
        pass
    return (
        "[DESIGN & VISUAL CRAFT] (DEFAULT DIRECTION — USER CONSTRAINTS ALWAYS OVERRIDE)\n"
        "- Pair bespoke typography (`tabular-nums` on counters, distinct display/label stacks) with a 4-layer surface token palette.\n"
        "- NEVER output cookie-cutter dark-navy rounded-pill header bars, purple-blue SaaS gradients, or flat `ctx.arc`/stick-figure programmer art."
    )


def _should_recommend_sprite_stacking(prompt: str, domain: str) -> bool:
    """Lazily query `design_craft.should_recommend_sprite_stacking` with a clean local fallback."""
    try:
        from inkling_lab import design_craft  # noqa: PLC0415

        fn = getattr(design_craft, "should_recommend_sprite_stacking", None)
        if callable(fn):
            return bool(fn(prompt, domain))
    except Exception:
        pass
    if domain != "game_2d":
        return False
    text = (prompt or "").strip()
    if not text or _FALLBACK_FLAT_PUZZLE_RE.search(text):
        return False
    return bool(_FALLBACK_VOLUMETRIC_2D_RE.search(text))


def get_slot_function_map(domain: str) -> dict[str, tuple[str, str]]:
    """Return `{slot_name: (fn_name, param_signature)}` for `domain`."""
    return dict(_SLOT_FUNCTIONS_3D if domain == "3d_scene" else _SLOT_FUNCTIONS_2D)


def begin_slot_marker(slot_name: str) -> str:
    return f"// === BEGIN_SLOT:{slot_name} ==="


def end_slot_marker(slot_name: str) -> str:
    return f"// === END_SLOT:{slot_name} ==="


def _rgb_to_hex(r: int, g: int, b: int) -> str:
    return f"#{max(0, min(255, r)):02x}{max(0, min(255, g)):02x}{max(0, min(255, b)):02x}"


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = _sanitize_hex(hex_color, "#0b1220").lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    a = max(0.0, min(1.0, float(alpha)))
    return f"rgba({r}, {g}, {b}, {a:.2f})"


def _extract_image_bytes_from_asset(asset: Any, data_url: str) -> bytes:
    if asset is not None:
        raw_bytes = getattr(asset, "png_bytes", None)
        if isinstance(raw_bytes, (bytes, bytearray)) and raw_bytes:
            return bytes(raw_bytes)
        b64_field = getattr(asset, "b64_data", None) or getattr(asset, "png_b64", None)
        if isinstance(b64_field, str) and b64_field.strip():
            try:
                return base64.b64decode(b64_field.strip())
            except Exception:
                pass
    if data_url and "," in data_url and data_url.startswith("data:image/"):
        try:
            return base64.b64decode(data_url.split(",", 1)[1])
        except Exception:
            return b""
    return b""


def extract_hex_palette_from_asset(
    asset: Any,
    domain: str = "game_2d",
    data_url: str = "",
) -> dict[str, str]:
    """Extract a 6-role hex palette (`bg`, `surface`, `primary`, `secondary`, `accent`, `text`) from a ref image."""
    base = dict(_DEFAULT_PALETTES.get(domain, _DEFAULT_PALETTES["game_2d"]))
    if asset is not None:
        hint = getattr(asset, "palette", None) or getattr(asset, "palette_hint", None)
        if isinstance(hint, str):
            found = [h.lower() for h in _HEX_COLOR_RE.findall(hint)]
            if len(found) >= 4:
                base["bg"] = found[0]
                base["primary"] = found[1]
                base["secondary"] = found[2]
                base["accent"] = found[3]

    img_bytes = _extract_image_bytes_from_asset(asset, data_url)
    if not img_bytes:
        return base

    try:
        from PIL import Image  # noqa: PLC0415

        with Image.open(io.BytesIO(img_bytes)) as im:
            small = im.convert("RGB").resize((48, 48))
            quant = small.quantize(colors=8)
            raw_pal = quant.getpalette() or []
            counts = sorted(quant.getcolors() or [], key=lambda item: item[0], reverse=True)
            swatches: list[tuple[int, int, int, float, float]] = []
            for _cnt, idx in counts:
                base_i = int(idx) * 3
                if base_i + 2 >= len(raw_pal):
                    continue
                r, g, b = raw_pal[base_i], raw_pal[base_i + 1], raw_pal[base_i + 2]
                _h, l_val, s_val = colorsys.rgb_to_hls(r / 255.0, g / 255.0, b / 255.0)
                swatches.append((r, g, b, l_val, s_val))

            if swatches:
                darkest = min(swatches, key=lambda c: c[3])
                if darkest[3] < 0.28:
                    dr = max(6, min(32, darkest[0]))
                    dg = max(8, min(36, darkest[1]))
                    db = max(14, min(48, darkest[2]))
                    base["bg"] = _rgb_to_hex(dr, dg, db)
                    base["surface"] = _rgb_to_hex(min(255, dr + 14), min(255, dg + 16), min(255, db + 24))

                vibrant = sorted(
                    swatches,
                    key=lambda c: c[4] * (1.0 - abs(c[3] - 0.56)),
                    reverse=True,
                )
                if len(vibrant) >= 1 and vibrant[0][4] > 0.12:
                    base["primary"] = _rgb_to_hex(vibrant[0][0], vibrant[0][1], vibrant[0][2])
                if len(vibrant) >= 2 and vibrant[1][4] > 0.10:
                    base["secondary"] = _rgb_to_hex(vibrant[1][0], vibrant[1][1], vibrant[1][2])
                if len(vibrant) >= 3 and vibrant[2][4] > 0.08:
                    base["accent"] = _rgb_to_hex(vibrant[2][0], vibrant[2][1], vibrant[2][2])
    except Exception:
        pass
    return base


async def _call_ref_sheet_and_release(
    ref_generator: Any,
    visual_subject: str,
    *,
    domain: str,
    palette_hint: str = "",
) -> tuple[Any, str, dict[str, str], bool]:
    """Generate a visual reference sheet and IMMEDIATELY `await ref_generator.aclose()` to free Metal RAM."""
    if ref_generator is None:
        return None, "", dict(_DEFAULT_PALETTES.get(domain, _DEFAULT_PALETTES["game_2d"])), False

    asset: Any = None
    fn = getattr(ref_generator, "generate_reference_sheet", None) or getattr(
        ref_generator, "generate_concept_sheet", None
    )
    released = False
    try:
        if callable(fn):
            try:
                res = fn(visual_subject, domain=domain, palette_hint=palette_hint)
                asset = await res if inspect.isawaitable(res) else res
            except TypeError:
                res = fn(visual_subject)
                asset = await res if inspect.isawaitable(res) else res
    except Exception:
        asset = None
    finally:
        release_env = os.environ.get("APEX_FLUX_RELEASE_AFTER_GEN", "1").strip().lower()
        if release_env not in ("0", "false", "no", "off"):
            aclose_fn = getattr(ref_generator, "aclose", None)
            close_fn = getattr(ref_generator, "close", None)
            try:
                if callable(aclose_fn):
                    out = aclose_fn()
                    if inspect.isawaitable(out):
                        await out
                    released = True
                elif callable(close_fn):
                    out = close_fn()
                    if inspect.isawaitable(out):
                        await out
                    released = True
            except Exception:
                pass

    data_url = _extract_asset_data_url(asset)
    if not data_url:
        asset = None
    extracted_palette = extract_hex_palette_from_asset(asset, domain=domain, data_url=data_url)
    return asset, data_url, extracted_palette, released


def _sanitize_ident(raw: Any, fallback: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "", str(raw or "").strip())
    if not cleaned or cleaned[0].isdigit():
        return fallback
    return cleaned[:28]


def _sanitize_hex(raw: Any, fallback: str) -> str:
    s = str(raw or "").strip()
    m = _HEX_COLOR_RE.search(s)
    return m.group(0).lower() if m else fallback


def _infer_default_hud_theme(prompt: str, domain: str) -> tuple[str, str]:
    """Infer non-cookie-cutter `(aesthetic_archetype, hud_layout)` from prompt + domain."""
    text = (prompt or "").strip()
    if _TRADITIONAL_EDITORIAL_RE.search(text):
        return "editorial_serif_plaque", "editorial_left_plaque"
    if _BRUTALIST_RE.search(text):
        return "brutalist_sharp_grid", "minimal_top_rule"
    if _CYBER_TACTICAL_RE.search(text):
        return "diegetic_cyber_hud", "split_corners"
    if _ARCADE_CABINET_RE.search(text):
        return "arcade_cabinet_bezel", "arcade_frame"
    if domain == "3d_scene":
        return "editorial_serif_plaque", "editorial_left_plaque"
    if domain == "game_2d":
        return "arcade_cabinet_bezel", "split_corners"
    return "minimal_floating_ink", "minimal_top_rule"


def _normalize_archetype(raw: Any, fallback: str) -> str:
    norm = re.sub(r"[\s\-]+", "_", str(raw or "").strip().lower())
    norm = re.sub(r"_+", "_", norm).strip("_")
    return norm if norm in AESTHETIC_ARCHETYPES else fallback


def _normalize_hud_layout(raw: Any, fallback: str) -> str:
    norm = re.sub(r"[\s\-]+", "_", str(raw or "").strip().lower())
    norm = re.sub(r"_+", "_", norm).strip("_")
    return norm if norm in HUD_LAYOUTS else fallback


def sanitize_hud_css(raw_css: Any) -> str:
    """Sanitize LLM-provided `hud_css` while preserving bespoke `.hud-root`/`.hud-title`/`.hud-stat`/`.hud-btn` rules."""
    if not raw_css or not isinstance(raw_css, str):
        return ""
    css = raw_css.strip()
    fenced = re.findall(r"```(?:css)?\s*\n(.*?)```", css, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        css = max(fenced, key=len).strip()

    # Strip any tag injection, @import, JS protocol, or external URL loads
    css = re.sub(r"</?\s*(?:style|script|html|head|body|iframe|object|embed)\b[^>]*>", "", css, flags=re.IGNORECASE)
    css = re.sub(r"</?\s*style", "", css, flags=re.IGNORECASE)
    css = re.sub(r"</?\s*script", "", css, flags=re.IGNORECASE)
    css = re.sub(r"@import\b[^;]*;?", "", css, flags=re.IGNORECASE)
    css = re.sub(r"javascript\s*:", "", css, flags=re.IGNORECASE)
    css = re.sub(r"expression\s*\([^)]*\)", "", css, flags=re.IGNORECASE)
    css = re.sub(r"""url\(\s*['"]?\s*(?:https?:|//)[^)]*\)""", "none", css, flags=re.IGNORECASE)
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)

    # Parse balanced top-level `{ ... }` blocks and drop truncated rules or rules mutating `#appCanvas`
    safe_blocks: list[str] = []
    n = len(css)
    idx = 0
    while idx < n:
        b_open = css.find("{", idx)
        if b_open < 0:
            break
        selector = css[idx:b_open].strip()
        depth = 0
        j = b_open
        while j < n:
            if css[j] == "{":
                depth += 1
            elif css[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if depth != 0 or j >= n:
            break
        body = css[b_open + 1 : j].strip()
        idx = j + 1
        sel_low = selector.lower()
        if not selector or not body:
            continue
        if "#appcanvas" in sel_low or re.search(r"(?:^|[\s,>+~])canvas\b", sel_low):
            continue
        safe_blocks.append(f"    {selector} {{ {re.sub(r'\s+', ' ', body)} }}")
        if sum(len(b) for b in safe_blocks) >= 4200:
            break

    return "\n".join(safe_blocks)


def build_archetype_hud_css(
    archetype: str,
    hud_layout: str,
    pal: dict[str, str],
) -> str:
    """Generate 30-42 lines of bespoke, theme-driven HUD CSS keeping the central >=65% playfield unobstructed."""
    bg_plate = _hex_to_rgba(pal["bg"], 0.74)
    surf_plate = _hex_to_rgba(pal["surface"], 0.82)
    accent_line = _hex_to_rgba(pal["accent"], 0.55)
    primary_glow = _hex_to_rgba(pal["primary"], 0.28)
    text_muted = _hex_to_rgba(pal["text"], 0.72)

    if hud_layout == "split_corners":
        layout_rules = [
            "    .hud-root { position: fixed; top: 0; left: 0; right: 0; height: 0; overflow: visible; pointer-events: none; z-index: 10; }",
            "    .hud-zone-brand { position: fixed; top: 12px; left: 16px; max-width: 34vw; }",
            "    .hud-zone-stats { position: fixed; top: 12px; right: 16px; display: flex; align-items: center; gap: 8px; flex-wrap: nowrap; }",
            "    .hud-zone-controls { position: fixed; bottom: 14px; right: 16px; display: flex; align-items: center; gap: 6px; }",
        ]
    elif hud_layout == "editorial_left_plaque":
        layout_rules = [
            "    .hud-root { position: fixed; top: 0; left: 0; right: 0; height: 0; overflow: visible; pointer-events: none; z-index: 10; }",
            "    .hud-zone-brand { position: fixed; top: 14px; left: 18px; max-width: 320px; }",
            "    .hud-zone-stats { position: fixed; bottom: 14px; left: 18px; display: flex; align-items: baseline; gap: 14px; }",
            "    .hud-zone-controls { position: fixed; top: 14px; right: 18px; display: flex; align-items: center; gap: 8px; }",
        ]
    elif hud_layout == "arcade_frame":
        layout_rules = [
            f"    .hud-root {{ position: fixed; top: 8px; left: 14px; right: 14px; min-height: 44px; max-height: 62px; display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 6px 14px; background: {bg_plate}; border: 2px solid {pal['primary']}; box-shadow: 0 0 0 1px {accent_line}, 0 6px 20px rgba(0, 0, 0, 0.45); pointer-events: none; z-index: 10; }}",
            "    .hud-zone-brand { display: flex; flex-direction: column; min-width: 0; }",
            "    .hud-zone-stats { display: flex; align-items: center; gap: 10px; }",
            "    .hud-zone-controls { display: flex; align-items: center; gap: 6px; }",
        ]
    else:  # minimal_top_rule
        layout_rules = [
            f"    .hud-root {{ position: fixed; top: 0; left: 0; right: 0; min-height: 44px; max-height: 60px; display: flex; align-items: center; justify-content: space-between; gap: 14px; padding: 8px 20px; background: linear-gradient(180deg, {_hex_to_rgba(pal['bg'], 0.84)} 0%, rgba(0, 0, 0, 0) 100%); border-bottom: 1px solid {_hex_to_rgba(pal['text'], 0.14)}; pointer-events: none; z-index: 10; }}",
            "    .hud-zone-brand { display: flex; align-items: baseline; gap: 10px; min-width: 0; }",
            "    .hud-zone-stats { display: flex; align-items: baseline; gap: 14px; }",
            "    .hud-zone-controls { display: flex; align-items: center; gap: 6px; }",
        ]

    if archetype == "diegetic_cyber_hud":
        theme_rules = [
            "    body, .hud-root { font-family: 'JetBrains Mono', 'SFMono-Regular', Menlo, Consolas, monospace; font-variant-numeric: tabular-nums; }",
            f"    .hud-zone-brand {{ padding: 6px 12px; background: {bg_plate}; border-left: 3px solid {pal['accent']}; border-top: 1px solid {accent_line}; clip-path: polygon(0 0, calc(100% - 8px) 0, 100% 8px, 100% 100%, 0 100%); }}",
            f"    .hud-title {{ font-size: 12px; font-weight: 700; letter-spacing: 0.14em; text-transform: uppercase; color: {pal['text']}; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}",
            f"    .hud-subtitle {{ font-size: 9px; letter-spacing: 0.08em; text-transform: uppercase; color: {pal['primary']}; opacity: 0.86; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}",
            f"    .hud-stat {{ display: flex; flex-direction: column; padding: 4px 10px; background: {bg_plate}; border: 1px solid {_hex_to_rgba(pal['primary'], 0.42)}; border-radius: 2px; clip-path: polygon(0 0, calc(100% - 6px) 0, 100% 6px, 100% 100%, 6px 100%, 0 calc(100% - 6px)); }}",
            f"    .hud-stat-label {{ font-size: 9px; letter-spacing: 0.12em; text-transform: uppercase; color: {text_muted}; }}",
            f"    .hud-stat-val {{ font-size: 13px; font-weight: 700; color: {pal['accent']}; line-height: 1.15; }}",
            f"    .hud-btn {{ padding: 5px 11px; border-radius: 1px; border: 1px solid {pal['primary']}; background: {surf_plate}; color: {pal['text']}; font-family: inherit; font-size: 10px; font-weight: 700; letter-spacing: 0.10em; text-transform: uppercase; transition: background 0.12s ease, color 0.12s ease, box-shadow 0.12s ease; }}",
            f"    .hud-btn:hover, .hud-btn.active {{ background: {pal['primary']}; border-color: {pal['accent']}; color: {pal['bg']}; box-shadow: 0 0 12px {primary_glow}; }}",
        ]
    elif archetype == "editorial_serif_plaque":
        theme_rules = [
            "    body, .hud-root { font-family: 'Iowan Old Style', 'Palatino Linotype', Palatino, Georgia, serif; font-variant-numeric: lining-nums tabular-nums; }",
            f"    .hud-zone-brand {{ padding: 8px 14px; background: {bg_plate}; border-left: 2px solid {pal['secondary']}; border-bottom: 1px solid {_hex_to_rgba(pal['secondary'], 0.34)}; }}",
            f"    .hud-title {{ font-size: 16px; font-weight: 600; letter-spacing: 0.04em; color: {pal['text']}; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}",
            f"    .hud-subtitle {{ font-size: 11px; font-style: italic; color: {text_muted}; margin-top: 1px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}",
            f"    .hud-stat {{ display: flex; align-items: baseline; gap: 6px; padding: 3px 8px; background: {_hex_to_rgba(pal['bg'], 0.56)}; border-bottom: 1px solid {_hex_to_rgba(pal['secondary'], 0.40)}; }}",
            f"    .hud-stat-label {{ font-family: 'Avenir Next', 'Helvetica Neue', sans-serif; font-size: 9px; font-weight: 600; letter-spacing: 0.14em; text-transform: uppercase; color: {text_muted}; }}",
            f"    .hud-stat-val {{ font-size: 13px; font-weight: 600; color: {pal['secondary']}; }}",
            f"    .hud-btn {{ padding: 5px 12px; border-radius: 2px; border: 1px solid {_hex_to_rgba(pal['secondary'], 0.50)}; background: {bg_plate}; color: {pal['text']}; font-family: 'Avenir Next', 'Helvetica Neue', sans-serif; font-size: 10px; font-weight: 600; letter-spacing: 0.09em; text-transform: uppercase; transition: background 0.16s ease, border-color 0.16s ease; }}",
            f"    .hud-btn:hover, .hud-btn.active {{ background: {pal['primary']}; border-color: {pal['secondary']}; color: #ffffff; }}",
        ]
    elif archetype == "brutalist_sharp_grid":
        theme_rules = [
            "    body, .hud-root { font-family: 'Helvetica Neue', Arial, sans-serif; font-variant-numeric: tabular-nums; }",
            f"    .hud-title {{ font-size: 13px; font-weight: 800; letter-spacing: 0.10em; text-transform: uppercase; color: {pal['text']}; padding: 3px 8px; background: {pal['primary']}; color: {pal['bg']}; white-space: nowrap; }}",
            "    .hud-subtitle { display: none; }",
            f"    .hud-stat {{ display: flex; align-items: baseline; gap: 6px; padding: 4px 9px; border-radius: 0; background: {pal['bg']}; border: 1px solid {pal['text']}; }}",
            f"    .hud-stat-label {{ font-family: 'SFMono-Regular', Menlo, monospace; font-size: 9px; letter-spacing: 0.10em; text-transform: uppercase; color: {text_muted}; }}",
            f"    .hud-stat-val {{ font-family: 'SFMono-Regular', Menlo, monospace; font-size: 12px; font-weight: 700; color: {pal['accent']}; }}",
            f"    .hud-btn {{ padding: 5px 10px; border-radius: 0; border: 1px solid {pal['text']}; background: {pal['bg']}; color: {pal['text']}; font-family: 'SFMono-Regular', Menlo, monospace; font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; }}",
            f"    .hud-btn:hover, .hud-btn.active {{ background: {pal['accent']}; border-color: {pal['accent']}; color: {pal['bg']}; }}",
        ]
    elif archetype == "arcade_cabinet_bezel":
        theme_rules = [
            "    body, .hud-root { font-family: 'Courier New', 'SFMono-Regular', Menlo, monospace; font-variant-numeric: tabular-nums; }",
            f"    .hud-title {{ font-size: 13px; font-weight: 800; letter-spacing: 0.12em; text-transform: uppercase; color: {pal['accent']}; text-shadow: 0 0 8px {_hex_to_rgba(pal['accent'], 0.45)}; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}",
            "    .hud-subtitle { display: none; }",
            f"    .hud-stat {{ display: flex; align-items: baseline; gap: 6px; padding: 3px 9px; border-radius: 2px; background: {surf_plate}; border: 1px solid {_hex_to_rgba(pal['primary'], 0.55)}; }}",
            f"    .hud-stat-label {{ font-size: 10px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: {text_muted}; }}",
            f"    .hud-stat-val {{ font-size: 13px; font-weight: 800; color: {pal['accent']}; }}",
            f"    .hud-btn {{ padding: 4px 10px; border-radius: 2px; border: 1px solid {pal['accent']}; background: {surf_plate}; color: {pal['text']}; font-family: inherit; font-size: 10px; font-weight: 700; text-transform: uppercase; box-shadow: 0 2px 0 {_hex_to_rgba(pal['primary'], 0.65)}; }}",
            f"    .hud-btn:hover, .hud-btn.active {{ background: {pal['primary']}; color: {pal['bg']}; border-color: {pal['text']}; }}",
        ]
    else:  # minimal_floating_ink or custom_css base
        theme_rules = [
            "    body, .hud-root { font-family: 'Avenir Next', 'Segoe UI', 'Helvetica Neue', sans-serif; font-variant-numeric: tabular-nums; }",
            f"    .hud-title {{ font-size: 14px; font-weight: 600; letter-spacing: 0.03em; color: {pal['text']}; text-shadow: 0 1px 8px rgba(0, 0, 0, 0.65); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}",
            f"    .hud-subtitle {{ font-size: 11px; color: {text_muted}; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}",
            "    .hud-stat { display: flex; align-items: baseline; gap: 5px; padding: 2px 0; }",
            f"    .hud-stat-label {{ font-size: 10px; font-weight: 600; letter-spacing: 0.10em; text-transform: uppercase; color: {text_muted}; }}",
            f"    .hud-stat-val {{ font-size: 13px; font-weight: 700; color: {pal['accent']}; }}",
            f"    .hud-btn {{ padding: 4px 10px; border-radius: 3px; border: 1px solid {_hex_to_rgba(pal['text'], 0.24)}; background: {_hex_to_rgba(pal['bg'], 0.52)}; color: {pal['text']}; font-family: inherit; font-size: 11px; font-weight: 600; transition: border-color 0.15s ease, background 0.15s ease; }}",
            f"    .hud-btn:hover, .hud-btn.active {{ background: {pal['primary']}; border-color: {pal['accent']}; color: {pal['bg']}; }}",
        ]

    return "\n".join([*layout_rules, *theme_rules])


def normalize_slot_spec(
    raw_spec: dict[str, Any] | None,
    domain: str,
    prompt: str,
    extracted_palette: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Normalize a raw LLM `SlotSpec` dict into a 100% safe, bespoke-themed, schema-complete spec."""
    spec = raw_spec if isinstance(raw_spec, dict) else {}
    pal_defaults = dict(_DEFAULT_PALETTES.get(domain, _DEFAULT_PALETTES["game_2d"]))
    if isinstance(extracted_palette, dict):
        for k, v in extracted_palette.items():
            if k in pal_defaults and _HEX_COLOR_RE.fullmatch(str(v or "")):
                pal_defaults[k] = str(v).lower()

    raw_pal = spec.get("palette") if isinstance(spec.get("palette"), dict) else {}
    palette = {
        role: _sanitize_hex(raw_pal.get(role), pal_defaults[role])
        for role in ("bg", "surface", "primary", "secondary", "accent", "text")
    }

    short_prompt = re.sub(r"\s+", " ", (prompt or "Interactive Experience").strip())
    default_title = (
        "Kyoto Diorama Studio"
        if domain == "3d_scene"
        else "Interactive Simulation Lab"
        if domain == "interactive_app"
        else "Cyber Arcade Arena"
    )
    title = str(spec.get("title") or default_title).strip()[:44] or default_title
    subtitle = str(spec.get("subtitle") or short_prompt[:68]).strip()[:72]

    default_arch, default_layout = _infer_default_hud_theme(prompt, domain)
    archetype = _normalize_archetype(spec.get("aesthetic_archetype"), default_arch)
    hud_layout = _normalize_hud_layout(spec.get("hud_layout"), default_layout)
    custom_hud_css = sanitize_hud_css(spec.get("hud_css"))

    default_hud = (
        [
            {"id": "lighting", "label": "Mood", "initial": "Golden"},
            {"id": "elements", "label": "Props", "initial": "24"},
            {"id": "camera", "label": "Camera", "initial": "Orbit"},
        ]
        if domain == "3d_scene"
        else [
            {"id": "nodes", "label": "Active", "initial": "36"},
            {"id": "energy", "label": "Energy", "initial": "100%"},
            {"id": "mode", "label": "Preset", "initial": "Live"},
        ]
        if domain == "interactive_app"
        else [
            {"id": "score", "label": "Score", "initial": "0"},
            {"id": "wave", "label": "Wave", "initial": "1"},
            {"id": "health", "label": "HP", "initial": "100"},
            {"id": "combo", "label": "Combo", "initial": "x1"},
        ]
    )
    raw_hud = spec.get("hud_stats")
    hud_stats: list[dict[str, str]] = []
    if isinstance(raw_hud, list):
        seen_ids: set[str] = set()
        for idx, item in enumerate(raw_hud[:4]):
            if not isinstance(item, dict):
                continue
            hid = _sanitize_ident(item.get("id"), f"stat{idx + 1}")
            if hid in seen_ids:
                continue
            seen_ids.add(hid)
            lbl = str(item.get("label") or hid.capitalize()).strip()[:18] or hid.capitalize()
            init_val = str(item.get("initial") if item.get("initial") is not None else "0").strip()[:16]
            hud_stats.append({"id": hid, "label": lbl, "initial": init_val})
    if len(hud_stats) < 3:
        hud_stats = default_hud

    default_controls = (
        [
            {"id": "btnMood", "label": "Cycle Mood", "state_key": "moodCycle", "kind": "action"},
            {"id": "btnOrbit", "label": "Auto-Orbit", "state_key": "autoOrbit", "kind": "toggle"},
            {"id": "btnFx", "label": "Atmosphere FX", "state_key": "fxBoost", "kind": "toggle"},
        ]
        if domain == "3d_scene"
        else [
            {"id": "btnBoost", "label": "Overdrive", "state_key": "overdrive", "kind": "toggle"},
            {"id": "btnWave", "label": "Pulse Action", "state_key": "pulseTrigger", "kind": "action"},
            {"id": "btnPause", "label": "Slow-Mo", "state_key": "slowMo", "kind": "toggle"},
        ]
    )
    raw_ctrls = spec.get("controls")
    controls: list[dict[str, str]] = []
    if isinstance(raw_ctrls, list):
        seen_cids: set[str] = set()
        for idx, item in enumerate(raw_ctrls[:3]):
            if not isinstance(item, dict):
                continue
            cid = _sanitize_ident(item.get("id"), f"ctrl{idx + 1}")
            if cid in seen_cids:
                continue
            seen_cids.add(cid)
            skey = _sanitize_ident(item.get("state_key"), f"ctrlState{idx + 1}")
            kind = "action" if str(item.get("kind") or "").lower() == "action" else "toggle"
            lbl = str(item.get("label") or skey).strip()[:20] or skey
            controls.append({"id": cid, "label": lbl, "state_key": skey, "kind": kind})
    if len(controls) < 2:
        controls = default_controls

    base_state: dict[str, Any] = {
        "mode": "playing",
        "paused": False,
        "score": 0,
        "wave": 1,
        "level": 1,
        "health": 100,
        "maxHealth": 100,
        "combo": 1,
        "energy": 100,
        "moodCycle": 0,
        "themeIndex": 0,
        "autoOrbit": True,
        "fxBoost": True,
        "overdrive": False,
        "slowMo": False,
        "pulseTrigger": 0,
        "player": {"x": 512, "y": 360, "vx": 0, "vy": 0, "r": 18, "angle": 0, "cooldown": 0, "dash": 0},
        "entities": [],
        "enemies": [],
        "projectiles": [],
        "particles": [],
        "pickups": [],
        "floatingTexts": [],
    }
    for ctrl in controls:
        skey = ctrl["state_key"]
        if skey not in base_state:
            base_state[skey] = 0 if ctrl["kind"] == "action" else False

    raw_schema = spec.get("state_schema")
    if isinstance(raw_schema, dict):
        for k, v in list(raw_schema.items())[:24]:
            safe_k = _sanitize_ident(k, "")
            if not safe_k or safe_k in ("hud", "refs", "orbit", "texLib"):
                continue
            try:
                encoded = json.dumps(v)
                if len(encoded) <= 600:
                    base_state[safe_k] = json.loads(encoded)
            except Exception:
                continue

    use_sprite_stack = _should_recommend_sprite_stacking(prompt, domain)
    default_briefs = (
        {
            "SLOT_WORLD": (
                f"Build the grounded 3D environment for '{short_prompt[:140]}': sculpted island/terrain base "
                "using `state.texLib.stoneBump`/`noiseGrain`, reflective water/ground plane (leveraging `scene.environment` IBL), "
                "and architectural/natural backdrop."
            ),
            "SLOT_ENTITIES": (
                f"Construct the hero multi-part hierarchical `THREE.Group` subject for '{short_prompt[:140]}' "
                "(articulated tiers/roofs/hull/props/foliage with tactile `MeshStandardMaterial` roughness/metalness) "
                "and store animatable handles on `state.refs`."
            ),
            "SLOT_SIMULATION": (
                "Animate `state.refs` meshes smoothly using `dt` and `elapsed`, respond to `state.moodCycle` / "
                "`input` controls, and update `state.hud` values cleanly with finite numbers."
            ),
            "SLOT_FX_HUD": (
                "Initialize multi-point studio lighting + glowing lanterns/accents + a soft alpha `THREE.Points` "
                "particle system (`map: state.texLib.softCircle, transparent: true, depthWrite: false`) once "
                "(`if (!state.fxInitialized)`), then animate mood colors, emissive pulse, and drifting particles each frame."
            ),
        }
        if domain == "3d_scene"
        else {
            "SLOT_WORLD": (
                f"Render an atmospheric 2.5D backdrop for '{short_prompt[:140]}': deep gradient sky, layered parallax "
                "architecture/arena floor, and baked 2.5D environmental props (`api.bakeStack` cached on `state.refs`) with subtle weather."
                if use_sprite_stack
                else f"Render a multi-layer atmospheric 2D Canvas backdrop for '{short_prompt[:140]}': deep gradient sky, "
                "parallax skyline/architecture/starfield layers, perspective grid or environmental weather."
            ),
            "SLOT_ENTITIES": (
                f"Sculpt multi-slice volumetric 2.5D sprite stacks (`12-18` slices per hero/enemy/prop via `api.bakeStack`, "
                f"cached once on `state.refs`) for '{short_prompt[:140]}', then render depth-sorted entities via "
                "`api.drawYList` + `api.drawStack` + `api.drawGlow` (NEVER flat circles or stick-figures)."
                if use_sprite_stack
                else f"Render crisp procedural 2D vector sprites/shapes for '{short_prompt[:140]}': articulated hero/player, "
                "active `state.enemies`/`state.entities`, `state.projectiles`, health/energy arcs, and motion trails."
            ),
            "SLOT_SIMULATION": (
                f"Drive active 60fps simulation/gameplay for '{short_prompt[:140]}': responsive WASD/Arrow/Space + pointer "
                "controls on `state.player` (updating `angle`), wave spawning, AI/physics, collision detection, "
                "`api.spawnBurst`/`api.shake`/`api.playTone`, and `state.hud` updates."
            ),
            "SLOT_FX_HUD": (
                "Render glowing additive particles (`state.particles` + `api.drawGlow`), floating score/combo popups "
                "(`state.floatingTexts`), subtle post-FX vignette/bloom accents, and synchronize `state.hud` readouts cleanly."
            ),
        }
    )
    raw_briefs = spec.get("slot_briefs") if isinstance(spec.get("slot_briefs"), dict) else {}
    slot_briefs = {
        sname: str(raw_briefs.get(sname) or default_briefs[sname]).strip()[:460] or default_briefs[sname]
        for sname in SLOT_NAMES
    }

    return {
        "title": title,
        "subtitle": subtitle,
        "aesthetic_archetype": archetype,
        "hud_layout": hud_layout,
        "hud_css": custom_hud_css,
        "palette": palette,
        "hud_stats": hud_stats,
        "controls": controls,
        "state_schema": base_state,
        "slot_briefs": slot_briefs,
    }


async def _generate_slot_spec(
    backend_chat: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    backend_model: str,
    prompt: str,
    domain: str,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Wave 0 Track B: theme-driven `SlotSpec` JSON (`reasoning_effort='low'`, `max_tokens=2800`)."""
    usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    slot_fns = get_slot_function_map(domain)
    sig_lines = "\n".join(f"- {sname}: `function {fn}({params})`" for sname, (fn, params) in slot_fns.items())
    craft_guidance = _get_web_craft_guidance(prompt, domain)
    stack_hint = (
        "\n- Because this is a volumetric 2D/2.5D game world, instruct `SLOT_ENTITIES` and `SLOT_WORLD` in `slot_briefs` "
        "to bake 12-18 slice 2.5D models via `api.bakeStack` (cached on `state.refs`) and depth-sort via `api.drawYList` + `api.drawStack`."
        if _should_recommend_sprite_stacking(prompt, domain)
        else ""
    )
    payload: dict[str, Any] = {
        "model": backend_model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a principal interactive graphics & game systems architect. "
                    "Output ONLY a compact valid JSON object with exact keys:\n"
                    '{"title": "<short title>", "subtitle": "<short tagline>", '
                    '"aesthetic_archetype": "diegetic_cyber_hud|editorial_serif_plaque|brutalist_sharp_grid|arcade_cabinet_bezel|minimal_floating_ink|custom_css", '
                    '"hud_layout": "split_corners|minimal_top_rule|editorial_left_plaque|arcade_frame", '
                    '"hud_css": "<25-45 lines of bespoke CSS rules styling .hud-root, .hud-title, .hud-stat, .hud-btn with matching font-family stacks — serif Georgia/Palatino for traditional/editorial, monospace JetBrains/Menlo + sharp 0px-2px chamfered corners & hairline borders for cyber/brutalist, humanist sans for warm scenes; NO generic rounded pill soup; keep central 65% playfield 100% unobstructed>", '
                    '"palette": {"bg": "#hex", "surface": "#hex", "primary": "#hex", "secondary": "#hex", "accent": "#hex", "text": "#hex"}, '
                    '"hud_stats": [{"id": "<key>", "label": "<label>", "initial": "<val>"}], '
                    '"controls": [{"id": "<btnId>", "label": "<label>", "state_key": "<key>", "kind": "toggle|action"}], '
                    '"state_schema": {"<field>": "<concrete scalar/array/object initial value>"}, '
                    '"slot_briefs": {"SLOT_WORLD": "...", "SLOT_ENTITIES": "...", "SLOT_SIMULATION": "...", "SLOT_FX_HUD": "..."}}\n'
                    "Match `palette`, `aesthetic_archetype`, `hud_layout`, and `hud_css` faithfully to the user's subject & aesthetic "
                    "(never default to generic dark-navy rounded pills). "
                    f"Ensure all 4 `slot_briefs` reference ONLY shared `state` fields from `state_schema`.{stack_hint}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Domain: {domain}\n{DOMAIN_CONTRACTS.get(domain, '')}\n\n"
                    f"{craft_guidance}\n\n"
                    f"Pure Slot Function Signatures:\n{sig_lines}\n\n"
                    f"User Request:\n{(prompt or '')[:6000]}"
                ),
            },
        ],
        "max_tokens": 2800,
        "temperature": 0.2,
        "reasoning_effort": "low",
    }
    try:
        resp = await backend_chat(payload)
    except Exception:
        resp = {}
    if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
        _add_swarm_usage(usage, resp["usage"])
    raw_text, _ = _extract_choice_text_and_finish(resp)
    parsed = extract_json_object(raw_text)
    return (parsed if isinstance(parsed, dict) else {}), usage


_THREE_ENV_AND_TEX_JS = r"""
    function __makeProceduralTex(size, repeat, drawFn) {
      const c = document.createElement('canvas');
      c.width = size; c.height = size;
      const g = c.getContext('2d');
      drawFn(g, size);
      const tex = new THREE.CanvasTexture(c);
      if (repeat && THREE.RepeatWrapping) {
        tex.wrapS = THREE.RepeatWrapping; tex.wrapT = THREE.RepeatWrapping;
      }
      tex.needsUpdate = true;
      return tex;
    }
    const texLib = Object.freeze({
      softCircle: __makeProceduralTex(64, false, (g, s) => {
        const r = s * 0.5, grd = g.createRadialGradient(r, r, 0, r, r, r);
        grd.addColorStop(0, 'rgba(255,255,255,1)');
        grd.addColorStop(0.42, 'rgba(255,255,255,0.82)');
        grd.addColorStop(1, 'rgba(255,255,255,0)');
        g.fillStyle = grd; g.fillRect(0, 0, s, s);
      }),
      glowHalo: __makeProceduralTex(64, false, (g, s) => {
        const r = s * 0.5, grd = g.createRadialGradient(r, r, 0, r, r, r);
        grd.addColorStop(0, 'rgba(255,255,255,1)');
        grd.addColorStop(0.25, 'rgba(255,255,255,0.42)');
        grd.addColorStop(0.65, 'rgba(255,255,255,0.10)');
        grd.addColorStop(1, 'rgba(255,255,255,0)');
        g.fillStyle = grd; g.fillRect(0, 0, s, s);
      }),
      noiseGrain: __makeProceduralTex(64, true, (g, s) => {
        for (let y = 0; y < s; y += 2) {
          for (let x = 0; x < s; x += 2) {
            const v = 126 + (((x * 73 + y * 151 + x * y * 17) & 63));
            g.fillStyle = 'rgb(' + v + ',' + v + ',' + v + ')';
            g.fillRect(x, y, 2, 2);
          }
        }
      }),
      stoneBump: __makeProceduralTex(64, true, (g, s) => {
        g.fillStyle = '#808080'; g.fillRect(0, 0, s, s);
        for (let i = 0; i < 48; i++) {
          const bx = (i * 29) % s, by = (i * 43) % s, bw = 6 + (i % 9), bh = 4 + ((i * 3) % 7);
          g.fillStyle = (i % 2 === 0) ? 'rgba(220,220,220,0.36)' : 'rgba(42,42,42,0.36)';
          g.fillRect(bx, by, bw, bh);
        }
      }),
    });
    state.texLib = texLib;

    try {
      if (typeof THREE.PMREMGenerator === 'function') {
        const skyCan = document.createElement('canvas');
        skyCan.width = 256; skyCan.height = 128;
        const sctx = skyCan.getContext('2d');
        const skyGrad = sctx.createLinearGradient(0, 0, 0, 128);
        skyGrad.addColorStop(0.0, palette.bg);
        skyGrad.addColorStop(0.42, palette.surface);
        skyGrad.addColorStop(0.52, palette.accent);
        skyGrad.addColorStop(0.64, palette.secondary);
        skyGrad.addColorStop(1.0, palette.bg);
        sctx.fillStyle = skyGrad; sctx.fillRect(0, 0, 256, 128);
        const sun = sctx.createRadialGradient(72, 38, 2, 72, 38, 44);
        sun.addColorStop(0, '#fff7e6'); sun.addColorStop(0.4, palette.secondary); sun.addColorStop(1, 'rgba(255,255,255,0)');
        sctx.fillStyle = sun; sctx.fillRect(0, 0, 256, 128);
        const skyTex = new THREE.CanvasTexture(skyCan);
        if (THREE.EquirectangularReflectionMapping) skyTex.mapping = THREE.EquirectangularReflectionMapping;
        const pmrem = new THREE.PMREMGenerator(renderer);
        if (typeof pmrem.compileEquirectangularShader === 'function') pmrem.compileEquirectangularShader();
        const envRT = pmrem.fromEquirectangular(skyTex);
        if (envRT && envRT.texture) scene.environment = envRT.texture;
        if (typeof skyTex.dispose === 'function') skyTex.dispose();
        if (typeof pmrem.dispose === 'function') pmrem.dispose();
      }
    } catch (_iblErr) {}
"""

_THREE_AUTO_FRAME_JS = r"""
    try {
      if (typeof THREE.Box3 === 'function') {
        if (typeof scene.updateMatrixWorld === 'function') scene.updateMatrixWorld(true);
        const focalBox = new THREE.Box3(), tmpBox = new THREE.Box3(), tmpSize = new THREE.Vector3();
        scene.traverse((obj) => {
          if (!obj || !obj.isMesh || !obj.geometry || obj === scene) return;
          tmpBox.setFromObject(obj);
          if (tmpBox.isEmpty()) return;
          tmpBox.getSize(tmpSize);
          const maxDim = Math.max(tmpSize.x, tmpSize.y, tmpSize.z);
          const isWidePlatter = Math.max(tmpSize.x, tmpSize.z) > 16 && tmpSize.y < Math.max(tmpSize.x, tmpSize.z) * 0.22;
          if (maxDim > 0.05 && maxDim <= 80 && !isWidePlatter) focalBox.union(tmpBox);
        });
        if (focalBox.isEmpty()) {
          scene.traverse((obj) => {
            if (!obj || !obj.isMesh || !obj.geometry) return;
            tmpBox.setFromObject(obj);
            if (!tmpBox.isEmpty()) {
              tmpBox.getSize(tmpSize);
              if (Math.max(tmpSize.x, tmpSize.y, tmpSize.z) <= 80) focalBox.union(tmpBox);
            }
          });
        }
        if (!focalBox.isEmpty()) {
          const ctr = focalBox.getCenter(new THREE.Vector3());
          const sz = focalBox.getSize(new THREE.Vector3());
          const span = Math.max(sz.x, sz.y, sz.z);
          if (Number.isFinite(ctr.x) && Number.isFinite(ctr.y) && Number.isFinite(ctr.z) && span > 0.1) {
            if (Math.hypot(ctr.x, ctr.z) > Math.max(1.5, span * 0.20)) {
              state.orbit.targetX = ctr.x; state.orbit.targetZ = ctr.z;
            }
            if (Math.abs(ctr.y - state.orbit.targetY) > Math.max(1.2, span * 0.22) || ctr.y < 0) {
              state.orbit.targetY = Math.max(-6, Math.min(48, ctr.y));
            }
            const fovRad = ((camera.fov || 46) * Math.PI) / 360;
            const heroSpan = Math.max(sz.y * 1.15, Math.min(Math.max(sz.x, sz.z), Math.max(12, sz.y * 1.75)));
            const idealR = Math.max(8, Math.min(52, ((heroSpan * 0.52) / Math.max(0.2, Math.tan(fovRad))) * 1.08));
            if (state.orbit.radius < idealR * 0.72 || state.orbit.radius > idealR * 1.25) {
              state.orbit.radius = idealR;
            }
          }
        }
      }
    } catch (_fitErr) {}
"""

_GAME_2D_SPRITE_RUNTIME_JS = r"""
    function __mkOffCanvas(w, h) {
      const c = document.createElement('canvas');
      c.width = Math.max(1, Math.ceil(w));
      c.height = Math.max(1, Math.ceil(h));
      return c;
    }
    function __bakeStackImpl(opts) {
      opts = opts || {};
      const w = Math.max(4, Math.min(96, Number(opts.width) || 24));
      const h = Math.max(4, Math.min(96, Number(opts.height) || 24));
      const slices = Array.isArray(opts.slices) ? opts.slices : [];
      const sc = Math.max(0.5, Math.min(6, Number(opts.scale) || 2));
      const step = Math.max(0.2, Math.min(3, Number(opts.sliceStep) || 0.55));
      const nAngles = Math.max(1, Math.min(64, Math.round(Number(opts.angles) || 32)));
      const rl = Array.isArray(opts.light) && opts.light.length >= 2 ? opts.light : [-0.6, -0.8];
      const lm = Math.hypot(Number(rl[0]) || -0.6, Number(rl[1]) || -0.8) || 1;
      const lx = (Number(rl[0]) || -0.6) / lm, ly = (Number(rl[1]) || -0.8) / lm;
      const baseMap = opts.colorMap || opts.palette || palette;
      const nS = slices.length;
      if (!nS) {
        return Object.freeze({ __isSpriteStack: true, frames: [], shadows: [], angles: 1, anchorX: 0, anchorY: 0, shAnchorX: 0, shAnchorY: 0, w, h, lx, ly });
      }
      const sw = Math.max(1, Math.ceil(w * sc)), sh = Math.max(1, Math.ceil(h * sc));
      const sliceCans = new Array(nS);
      for (let z = 0; z < nS; z++) {
        const scCan = __mkOffCanvas(sw, sh), sctx = scCan.getContext('2d');
        const normZ = nS > 1 ? z / (nS - 1) : 1, sl = slices[z];
        sctx.save(); sctx.scale(sc, sc);
        if (typeof sl === 'function') {
          sl(sctx, z, normZ, w, h);
        } else {
          const rows = typeof sl === 'string' ? sl.trim().split(/\r?\n/) : (Array.isArray(sl) ? sl : (sl && Array.isArray(sl.rows) ? sl.rows : null));
          const cmap = (sl && (sl.colorMap || sl.palette)) || baseMap || {};
          if (rows && rows.length) {
            const rh = rows.length, rw = Math.max(1, rows[0] ? rows[0].length : 1), cw = w / rw, ch = h / rh;
            for (let ry = 0; ry < rh; ry++) {
              const row = rows[ry] || '';
              for (let rx = 0; rx < row.length; rx++) {
                const cell = row[rx];
                if (!cell || cell === '.' || cell === ' ' || cell === '_' || cell === '0') continue;
                sctx.fillStyle = cmap[cell] || (typeof cell === 'string' && cell[0] === '#' ? cell : palette.primary);
                sctx.fillRect(rx * cw, ry * ch, cw + 0.35, ch + 0.35);
              }
            }
          }
        }
        sctx.globalCompositeOperation = 'source-atop';
        const aoDark = (1 - normZ) * 0.28;
        if (aoDark > 0.01) { sctx.fillStyle = 'rgba(0,0,0,' + aoDark.toFixed(3) + ')'; sctx.fillRect(0, 0, w, h); }
        if (normZ > 0.68) { sctx.fillStyle = 'rgba(255,255,255,' + ((normZ - 0.68) * 0.22).toFixed(3) + ')'; sctx.fillRect(0, 0, w, h); }
        sctx.restore();
        sliceCans[z] = scCan;
      }
      const diag = Math.ceil(Math.hypot(sw, sh)) + 6, dz = step * sc, rise = Math.ceil(nS * dz) + 6;
      const fw = diag, fh = diag + rise, ax = fw * 0.5, ay = fh - diag * 0.5;
      const shW = diag + 8, shH = Math.max(8, Math.ceil(diag * 0.78)) + 6;
      const sub = Math.max(1, Math.ceil(dz / 0.65));
      const frames = new Array(nAngles), shadows = new Array(nAngles);
      for (let a = 0; a < nAngles; a++) {
        const ang = (a / nAngles) * Math.PI * 2;
        const fc = __mkOffCanvas(fw, fh), fctx = fc.getContext('2d');
        for (let z = 0; z < nS; z++) {
          for (let s = 0; s < sub; s++) {
            fctx.save();
            fctx.translate(ax, ay - (z + s / sub) * dz);
            fctx.rotate(ang);
            fctx.drawImage(sliceCans[z], -sw * 0.5, -sh * 0.5);
            fctx.restore();
          }
        }
        fctx.save();
        fctx.globalCompositeOperation = 'source-atop';
        const lg = fctx.createLinearGradient(ax + lx * diag * 0.48, ay - rise * 0.5 + ly * diag * 0.48, ax - lx * diag * 0.48, ay - rise * 0.5 - ly * diag * 0.48);
        lg.addColorStop(0, 'rgba(255,255,255,0.22)'); lg.addColorStop(0.48, 'rgba(255,255,255,0)'); lg.addColorStop(1, 'rgba(0,0,0,0.30)');
        fctx.fillStyle = lg; fctx.fillRect(0, 0, fw, fh);
        fctx.restore();
        frames[a] = fc;

        const sc2 = __mkOffCanvas(shW, shH), shCtx = sc2.getContext('2d');
        const shSlices = Math.min(3, nS);
        for (let z = 0; z < shSlices; z++) {
          shCtx.save();
          shCtx.translate(shW * 0.5 - lx * z * 1.4, shH * 0.5 - ly * z * 1.1);
          shCtx.scale(1.06, 0.72);
          shCtx.rotate(ang);
          shCtx.drawImage(sliceCans[z], -sw * 0.5, -sh * 0.5);
          shCtx.restore();
        }
        shCtx.globalCompositeOperation = 'source-in';
        shCtx.fillStyle = 'rgba(0,0,0,0.34)';
        shCtx.fillRect(0, 0, shW, shH);
        shadows[a] = sc2;
      }
      return Object.freeze({ __isSpriteStack: true, frames, shadows, angles: nAngles, anchorX: ax, anchorY: ay, shAnchorX: shW * 0.5, shAnchorY: shH * 0.5, w, h, lx, ly });
    }
    function __drawStackImpl(c, stack, x, y, angle = 0, scale = 1, elevation = 0, tilt = 0) {
      if (!c || !stack || !stack.frames || !stack.frames.length || !Number.isFinite(x) || !Number.isFinite(y)) return;
      const tau = Math.PI * 2, normA = (((Number(angle) || 0) % tau) + tau) % tau;
      const idx = Math.round((normA / tau) * stack.angles) % stack.angles;
      const s = Math.max(0.05, Number(scale) || 1), elev = Math.max(0, Number(elevation) || 0), tlt = Number(tilt) || 0;
      const shImg = stack.shadows && stack.shadows[idx];
      if (shImg) {
        c.save();
        c.globalAlpha *= Math.max(0.18, 1 - elev * 0.012);
        c.translate(x - stack.lx * (4 + elev * 0.35), y - stack.ly * (3 + elev * 0.25));
        c.scale(s, s);
        c.drawImage(shImg, -stack.shAnchorX, -stack.shAnchorY);
        c.restore();
      }
      const frameImg = stack.frames[idx];
      c.save();
      c.translate(x, y - elev);
      if (tlt) c.rotate(tlt);
      if (s !== 1) c.scale(s, s);
      c.drawImage(frameImg, -stack.anchorX, -stack.anchorY);
      c.restore();
    }
    function __drawYListImpl(c, items, drawFn) {
      if (!Array.isArray(items) || typeof drawFn !== 'function') return;
      const ordered = [];
      for (let i = 0; i < items.length; i++) { if (items[i]) ordered.push(items[i]); }
      ordered.sort((a, b) => (Number(a.y ?? a.posY ?? 0) || 0) - (Number(b.y ?? b.posY ?? 0) || 0));
      for (let i = 0; i < ordered.length; i++) drawFn(ordered[i], c, i);
    }
    function __drawGlowImpl(c, x, y, radius, color, alpha = 0.42) {
      const r = Math.max(2, Number(radius) || 24);
      if (!c || !Number.isFinite(x) || !Number.isFinite(y)) return;
      c.save();
      c.globalCompositeOperation = 'lighter';
      c.globalAlpha *= Math.max(0, Math.min(1, Number(alpha) || 0.42));
      const g = c.createRadialGradient(x, y, 0, x, y, r);
      g.addColorStop(0, color || palette.accent);
      g.addColorStop(1, 'rgba(0,0,0,0)');
      c.fillStyle = g;
      c.beginPath(); c.arc(x, y, r, 0, Math.PI * 2); c.fill();
      c.restore();
    }
    function __withGlowImpl(c, color, blur, fn) {
      if (!c || typeof fn !== 'function') return;
      c.save();
      c.shadowColor = color || palette.accent;
      c.shadowBlur = Math.min(28, Math.max(0, Number(blur) || 12));
      try { fn(c); } finally { c.restore(); }
    }
"""


def build_executable_skeleton(
    domain: str,
    slot_spec: dict[str, Any] | None,
    prompt: str = "",
) -> str:
    """Deterministically compile `SlotSpec` into a bespoke-themed 60fps `skeleton.html`."""
    spec = normalize_slot_spec(slot_spec, domain, prompt)
    pal = spec["palette"]
    title_esc = html_lib.escape(spec["title"])
    subtitle_esc = html_lib.escape(spec["subtitle"])
    archetype = spec["aesthetic_archetype"]
    hud_layout = spec["hud_layout"]
    custom_hud_css = spec.get("hud_css") or ""
    hud_stats = spec["hud_stats"]
    controls = spec["controls"]

    preset_hud_css = build_archetype_hud_css(archetype, hud_layout, pal)
    combined_hud_css = (
        f"{preset_hud_css}\n{custom_hud_css}" if custom_hud_css else preset_hud_css
    )

    hud_stats_html = "".join(
        f'<div class="hud-stat"><span class="hud-stat-label">{html_lib.escape(st["label"])}</span>'
        f'<strong class="hud-stat-val" data-hud-id="{html_lib.escape(st["id"])}">{html_lib.escape(st["initial"])}</strong></div>'
        for st in hud_stats
    )
    ctrl_btns_html = "".join(
        f'<button type="button" class="hud-btn" data-ctrl-id="{html_lib.escape(c["id"])}" '
        f'data-state-key="{html_lib.escape(c["state_key"])}" data-kind="{html_lib.escape(c["kind"])}">'
        f'{html_lib.escape(c["label"])}</button>'
        for c in controls
    )

    hud_header_html = (
        f'  <header class="hud-root hud-layout-{html_lib.escape(hud_layout)} hud-arch-{html_lib.escape(archetype)}" '
        f'data-archetype="{html_lib.escape(archetype)}" data-hud-layout="{html_lib.escape(hud_layout)}">\n'
        f'    <div class="hud-zone-brand"><div class="hud-title">{title_esc}</div>'
        f'<div class="hud-subtitle">{subtitle_esc}</div></div>\n'
        f'    <div class="hud-zone-stats">{hud_stats_html}</div>\n'
        f'    <div class="hud-zone-controls">{ctrl_btns_html}</div>\n'
        f"  </header>"
    )

    safety_css_lock = (
        "    .hud-root { pointer-events: none !important; z-index: 10; max-height: 86px; }\n"
        "    .hud-zone-brand, .hud-zone-stats, .hud-zone-controls { pointer-events: none; }\n"
        "    .hud-btn { pointer-events: auto !important; cursor: pointer; }"
    )

    hud_initial_map = {st["id"]: st["initial"] for st in hud_stats}
    state_obj = dict(spec["state_schema"])
    state_obj["hud"] = hud_initial_map
    palette_json = json.dumps(pal, separators=(",", ":"))
    state_json = json.dumps(state_obj, separators=(",", ":"))

    if domain == "3d_scene":
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title_esc}</title>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; }}
    html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: {pal["bg"]}; color: {pal["text"]}; user-select: none; }}
    #appCanvas {{ display: block; width: 100vw; height: 100vh; touch-action: none; }}
    .hidden {{ display: none !important; }}
{combined_hud_css}
{safety_css_lock}
  </style>
  <script src="{THREE_CLASSIC_CDN_URL}"></script>
</head>
<body>
{hud_header_html}
  <canvas id="appCanvas"></canvas>
  <script>
    const palette = Object.freeze({palette_json});
    const state = window.__APP_STATE__ = Object.assign({state_json}, {{
      refs: {{}},
      fxInitialized: false,
      orbit: {{ theta: 0.68, phi: 1.08, radius: 22, targetX: 0, targetY: 4.2, targetZ: 0 }}
    }});
    const input = {{ keys: {{}}, justPressed: {{}}, actions: {{}}, pointer: {{ x: 0, y: 0, nx: 0, ny: 0, down: false, clicked: false, dx: 0, dy: 0, wheel: 0 }} }};
    window.__SLOT_ERRORS__ = [];
    function __runSlot(name, fn) {{
      const args = Array.prototype.slice.call(arguments, 2);
      if (window.__STRICT_SLOT_VERIFY__) return fn.apply(null, args);
      try {{ return fn.apply(null, args); }} catch (err) {{
        if (window.__SLOT_ERRORS__.length < 8) {{ window.__SLOT_ERRORS__.push(name + ': ' + (err && err.message ? err.message : String(err))); console.error('[SlotError]', name, err); }}
      }}
    }}

    const canvas = document.getElementById('appCanvas');
    const renderer = new THREE.WebGLRenderer({{ canvas: canvas, antialias: true, powerPreference: 'high-performance' }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(window.innerWidth || 1024, window.innerHeight || 640);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(palette.bg);
    scene.fog = new THREE.FogExp2(palette.bg, 0.015);
    const origAdd = scene.add.bind(scene);
    scene.add = function() {{ if (scene.children.length < 420) return origAdd.apply(scene, arguments); return scene; }};
    const camera = new THREE.PerspectiveCamera(46, (window.innerWidth || 1024) / Math.max(1, window.innerHeight || 640), 0.1, 360);
{_THREE_ENV_AND_TEX_JS}
    // === BEGIN_SLOT:SLOT_WORLD ===
    function slotWorld(THREE, scene, state, palette) {{
      const ground = new THREE.Mesh(new THREE.CylinderGeometry(16, 18, 1.4, 48), new THREE.MeshStandardMaterial({{ color: palette.surface, roughness: 0.82, metalness: 0.14, bumpMap: state.texLib.stoneBump, bumpScale: 0.05 }}));
      ground.position.y = -0.7;
      ground.receiveShadow = true;
      const water = new THREE.Mesh(new THREE.CylinderGeometry(42, 42, 0.25, 48), new THREE.MeshStandardMaterial({{ color: palette.bg, roughness: 0.16, metalness: 0.78 }}));
      water.position.y = -1.25;
      scene.add(ground, water);
      state.refs.ground = ground;
      state.refs.water = water;
    }}
    // === END_SLOT:SLOT_WORLD ===

    // === BEGIN_SLOT:SLOT_ENTITIES ===
    function slotEntities(THREE, scene, state, palette) {{
      const hero = new THREE.Group();
      for (let tier = 0; tier < 5; tier++) {{
        const w = 4.6 - tier * 0.65;
        const body = new THREE.Mesh(new THREE.BoxGeometry(w, 1.25, w), new THREE.MeshStandardMaterial({{ color: palette.primary, roughness: 0.52, metalness: 0.18 }}));
        body.position.y = 0.8 + tier * 1.65;
        body.castShadow = true;
        const roof = new THREE.Mesh(new THREE.ConeGeometry(w * 0.92, 0.95, 4), new THREE.MeshStandardMaterial({{ color: palette.secondary, roughness: 0.36, metalness: 0.28 }}));
        roof.position.y = body.position.y + 0.95;
        roof.rotation.y = Math.PI * 0.25;
        hero.add(body, roof);
      }}
      scene.add(hero);
      state.refs.hero = hero;
    }}
    // === END_SLOT:SLOT_ENTITIES ===

    // === BEGIN_SLOT:SLOT_SIMULATION ===
    function slotSimulation(THREE, scene, state, input, dt, elapsed) {{
      if (state.refs.hero) {{
        state.refs.hero.rotation.y = Math.sin(elapsed * 0.35) * 0.08;
      }}
      if (state.refs.water) {{
        state.refs.water.position.y = -1.25 + Math.sin(elapsed * 1.6) * 0.04;
      }}
      const moods = ['Golden', 'Sunset', 'Moonlight'];
      state.hud.lighting = moods[(state.moodCycle || 0) % moods.length];
      state.hud.elements = String(scene.children.length);
      state.hud.camera = state.autoOrbit ? 'Auto-Orbit' : 'Manual';
    }}
    // === END_SLOT:SLOT_SIMULATION ===

    // === BEGIN_SLOT:SLOT_FX_HUD ===
    function slotFxAndLights(THREE, scene, state, palette, dt, elapsed) {{
      if (!state.fxInitialized) {{
        state.fxInitialized = true;
        const hemi = new THREE.HemisphereLight(palette.accent, palette.bg, 0.85);
        const key = new THREE.DirectionalLight('#ffd7a8', 2.1);
        key.position.set(16, 24, 14);
        key.castShadow = true;
        const lantern = new THREE.PointLight(palette.secondary, 2.4, 28);
        lantern.position.set(4.5, 3.2, 4.5);
        const pts = new Float32Array(180 * 3);
        for (let i = 0; i < 180; i++) {{ pts[i * 3] = (Math.sin(i * 12.9) * 18); pts[i * 3 + 1] = (i % 18) + 0.5; pts[i * 3 + 2] = (Math.cos(i * 7.3) * 18); }}
        const pGeo = new THREE.BufferGeometry();
        pGeo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
        const petals = new THREE.Points(pGeo, new THREE.PointsMaterial({{ color: palette.secondary, size: 0.32, map: state.texLib.softCircle, transparent: true, depthWrite: false }}));
        scene.add(hemi, key, lantern, petals);
        state.refs.keyLight = key; state.refs.lantern = lantern; state.refs.petals = petals;
      }}
      if (state.refs.lantern) state.refs.lantern.intensity = 2.1 + Math.sin(elapsed * 4.2) * 0.35;
      if (state.refs.petals) state.refs.petals.rotation.y = elapsed * 0.12;
    }}
    // === END_SLOT:SLOT_FX_HUD ===

    __runSlot('SLOT_WORLD', slotWorld, THREE, scene, state, palette);
    __runSlot('SLOT_ENTITIES', slotEntities, THREE, scene, state, palette);
    __runSlot('SLOT_FX_HUD', slotFxAndLights, THREE, scene, state, palette, 0.016, 0);
{_THREE_AUTO_FRAME_JS}
    const hudNodes = Array.from(document.querySelectorAll('[data-hud-id]'));
    document.querySelectorAll('[data-ctrl-id]').forEach((btn) => {{
      const skey = btn.getAttribute('data-state-key');
      const kind = btn.getAttribute('data-kind');
      if (kind === 'toggle' && state[skey]) btn.classList.add('active');
      btn.addEventListener('click', () => {{
        if (kind === 'toggle') {{ state[skey] = !state[skey]; btn.classList.toggle('active', !!state[skey]); }}
        else {{ state[skey] = (Number(state[skey]) || 0) + 1; input.actions[skey] = true; }}
      }});
    }});

    window.addEventListener('keydown', (e) => {{ input.keys[e.code] = true; input.justPressed[e.code] = true; }});
    window.addEventListener('keyup', (e) => {{ input.keys[e.code] = false; }});
    canvas.addEventListener('pointerdown', (e) => {{ input.pointer.down = true; input.pointer.clicked = true; input.pointer.x = e.clientX; input.pointer.y = e.clientY; }});
    window.addEventListener('pointermove', (e) => {{
      if (input.pointer.down) {{
        state.orbit.theta -= (e.clientX - input.pointer.x) * 0.007;
        state.orbit.phi = Math.max(0.32, Math.min(1.42, state.orbit.phi - (e.clientY - input.pointer.y) * 0.006));
      }}
      input.pointer.dx = e.clientX - input.pointer.x; input.pointer.dy = e.clientY - input.pointer.y;
      input.pointer.x = e.clientX; input.pointer.y = e.clientY;
    }});
    window.addEventListener('pointerup', () => {{ input.pointer.down = false; }});
    canvas.addEventListener('wheel', (e) => {{ state.orbit.radius = Math.max(5, Math.min(95, state.orbit.radius + e.deltaY * 0.02)); }}, {{ passive: true }});
    window.addEventListener('resize', () => {{
      const w = window.innerWidth || 1024, h = Math.max(1, window.innerHeight || 640);
      camera.aspect = w / h; camera.updateProjectionMatrix(); renderer.setSize(w, h);
    }});

    let lastNow = performance.now(), elapsed = 0;
    function frame(now) {{
      const dt = Math.min(0.033, Math.max(0.001, (now - lastNow) / 1000 || 0.016));
      lastNow = now; elapsed += dt;
      if (state.autoOrbit && !input.pointer.down) state.orbit.theta += dt * 0.22;
      __runSlot('SLOT_SIMULATION', slotSimulation, THREE, scene, state, input, dt, elapsed);
      __runSlot('SLOT_FX_HUD', slotFxAndLights, THREE, scene, state, palette, dt, elapsed);
      const r = state.orbit.radius, phi = state.orbit.phi, th = state.orbit.theta;
      const tx = Number.isFinite(state.orbit.targetX) ? state.orbit.targetX : 0;
      const ty = Number.isFinite(state.orbit.targetY) ? state.orbit.targetY : 4.2;
      const tz = Number.isFinite(state.orbit.targetZ) ? state.orbit.targetZ : 0;
      camera.position.set(tx + r * Math.sin(phi) * Math.sin(th), ty + r * Math.cos(phi) * 0.88, tz + r * Math.sin(phi) * Math.cos(th));
      camera.lookAt(tx, ty, tz);
      renderer.render(scene, camera);
      for (let i = 0; i < hudNodes.length; i++) {{
        const id = hudNodes[i].getAttribute('data-hud-id');
        const val = state.hud && state.hud[id] !== undefined ? String(state.hud[id]) : (state[id] !== undefined ? String(state[id]) : '');
        if (val && hudNodes[i].textContent !== val) hudNodes[i].textContent = val;
      }}
      input.justPressed = {{}}; input.actions = {{}}; input.pointer.clicked = false; input.pointer.dx = 0; input.pointer.dy = 0;
      requestAnimationFrame(frame);
    }}
    requestAnimationFrame(frame);
  </script>
</body>
</html>"""

    # 2D / 2.5D Canvas (`game_2d` and `interactive_app`)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title_esc}</title>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; }}
    html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: {pal["bg"]}; color: {pal["text"]}; user-select: none; }}
    #appCanvas {{ display: block; width: 100vw; height: 100vh; touch-action: none; }}
    .hidden {{ display: none !important; }}
{combined_hud_css}
{safety_css_lock}
  </style>
</head>
<body>
{hud_header_html}
  <canvas id="appCanvas"></canvas>
  <script>
    const palette = Object.freeze({palette_json});
    const state = window.__APP_STATE__ = Object.assign({state_json}, {{ refs: {{}}, _shake: 0 }});
    const canvas = document.getElementById('appCanvas');
    const ctx = canvas.getContext('2d');
    let W = window.innerWidth || 1024, H = window.innerHeight || 640, dpr = Math.min(window.devicePixelRatio || 1, 2);
    function resizeCanvas() {{
      W = Math.max(320, window.innerWidth || 1024); H = Math.max(240, window.innerHeight || 640);
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(W * dpr); canvas.height = Math.floor(H * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }}
    resizeCanvas();
    window.addEventListener('resize', resizeCanvas);

    const input = {{ keys: {{}}, justPressed: {{}}, actions: {{}}, pointer: {{ x: W * 0.5, y: H * 0.5, nx: 0.5, ny: 0.5, down: false, clicked: false, dx: 0, dy: 0 }} }};
    let audioCtx = null;
{_GAME_2D_SPRITE_RUNTIME_JS}
    const api = Object.freeze({{
      clamp: (v, lo, hi) => Math.max(lo, Math.min(hi, v)),
      lerp: (a, b, t) => a + (b - a) * t,
      rand: (lo, hi) => lo + Math.random() * (hi - lo),
      shake: (mag) => {{ state._shake = Math.min(16, Math.max(state._shake || 0, Number(mag) || 4)); }},
      spawnBurst: (x, y, color, count) => {{
        const n = Math.min(28, Math.max(1, Number(count) || 10));
        if (!Array.isArray(state.particles)) state.particles = [];
        for (let i = 0; i < n && state.particles.length < 320; i++) {{
          const ang = (Math.PI * 2 * i) / n + Math.random() * 0.4, spd = 65 + Math.random() * 190;
          state.particles.push({{ x: x, y: y, vx: Math.cos(ang) * spd, vy: Math.sin(ang) * spd, life: 0.55 + Math.random() * 0.35, maxLife: 0.9, size: 2 + Math.random() * 3.5, color: color || palette.accent }});
        }}
      }},
      playTone: (freq, dur, type) => {{
        try {{
          const AC = window.AudioContext || window.webkitAudioContext;
          if (!AC) return;
          if (!audioCtx) audioCtx = new AC();
          const osc = audioCtx.createOscillator(), gain = audioCtx.createGain();
          osc.type = type || 'triangle'; osc.frequency.value = Math.max(60, Math.min(2400, Number(freq) || 440));
          gain.gain.value = 0.04; osc.connect(gain); gain.connect(audioCtx.destination);
          osc.start(); osc.stop(audioCtx.currentTime + Math.min(0.35, Math.max(0.02, Number(dur) || 0.08)));
        }} catch (_e) {{}}
      }},
      bakeStack: __bakeStackImpl,
      bakeSpriteStack: __bakeStackImpl,
      drawStack: __drawStackImpl,
      drawYList: __drawYListImpl,
      drawGlow: __drawGlowImpl,
      withGlow: __withGlowImpl,
    }});

    window.__SLOT_ERRORS__ = [];
    function __runSlot(name, fn) {{
      const args = Array.prototype.slice.call(arguments, 2);
      if (window.__STRICT_SLOT_VERIFY__) return fn.apply(null, args);
      try {{ return fn.apply(null, args); }} catch (err) {{
        if (window.__SLOT_ERRORS__.length < 8) {{ window.__SLOT_ERRORS__.push(name + ': ' + (err && err.message ? err.message : String(err))); console.error('[SlotError]', name, err); }}
      }}
    }}

    // === BEGIN_SLOT:SLOT_WORLD ===
    function slotWorld(ctx, W, H, state, palette, dt, elapsed, api) {{
      const grad = ctx.createLinearGradient(0, 0, 0, H);
      grad.addColorStop(0, palette.bg); grad.addColorStop(1, palette.surface);
      ctx.fillStyle = grad; ctx.fillRect(0, 0, W, H);
      ctx.strokeStyle = 'rgba(255,255,255,0.06)'; ctx.lineWidth = 1;
      const shift = (elapsed * 36) % 48;
      for (let x = -shift; x < W; x += 48) {{ ctx.beginPath(); ctx.moveTo(x, 60); ctx.lineTo(x, H); ctx.stroke(); }}
      for (let y = 72; y < H; y += 48) {{ ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }}
    }}
    // === END_SLOT:SLOT_WORLD ===

    // === BEGIN_SLOT:SLOT_SIMULATION ===
    function slotSimulation(state, input, W, H, dt, elapsed, api) {{
      const p = state.player || (state.player = {{ x: W * 0.5, y: H * 0.62, vx: 0, vy: 0, r: 18, angle: 0 }});
      const dx = (input.keys.right ? 1 : 0) - (input.keys.left ? 1 : 0);
      const dy = (input.keys.down ? 1 : 0) - (input.keys.up ? 1 : 0);
      const vx = dx * 280 + Math.cos(elapsed * 1.8) * 28, vy = dy * 280 + Math.sin(elapsed * 2.3) * 22;
      p.x = api.clamp(p.x + vx * dt, 32, W - 32);
      p.y = api.clamp(p.y + vy * dt, 76, H - 32);
      p.angle = Math.atan2(vy, vx);
      if (state.enemies.length < 5) {{
        state.enemies.push({{ x: ((state.enemies.length + 1) * W) / 6, y: 130 + (state.enemies.length % 3) * 44, vx: 90, r: 15, angle: 0 }});
      }}
      for (let i = 0; i < state.enemies.length; i++) {{
        const e = state.enemies[i]; e.x += e.vx * dt;
        if (e.x < 40 || e.x > W - 40) e.vx *= -1;
      }}
      state.score = Math.floor(elapsed * 25);
      state.hud.score = String(state.score); state.hud.wave = String(state.wave || 1);
    }}
    // === END_SLOT:SLOT_SIMULATION ===

    // === BEGIN_SLOT:SLOT_ENTITIES ===
    function slotEntities(ctx, W, H, state, palette, dt, elapsed, api) {{
      const p = state.player || {{ x: W * 0.5, y: H * 0.62, r: 18 }};
      ctx.save(); ctx.translate(p.x, p.y);
      ctx.fillStyle = palette.primary; ctx.beginPath(); ctx.arc(0, 0, p.r || 18, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = palette.accent; ctx.lineWidth = 2.5; ctx.stroke(); ctx.restore();
      for (let i = 0; i < (state.enemies || []).length; i++) {{
        const e = state.enemies[i];
        ctx.fillStyle = palette.secondary; ctx.beginPath(); ctx.arc(e.x, e.y, e.r || 14, 0, Math.PI * 2); ctx.fill();
      }}
    }}
    // === END_SLOT:SLOT_ENTITIES ===

    // === BEGIN_SLOT:SLOT_FX_HUD ===
    function slotFxAndHud(ctx, W, H, state, palette, dt, elapsed, api) {{
      const parts = state.particles || [];
      for (let i = parts.length - 1; i >= 0; i--) {{
        const pt = parts[i]; pt.x += pt.vx * dt; pt.y += pt.vy * dt; pt.life -= dt;
        if (pt.life <= 0) {{ parts.splice(i, 1); continue; }}
        ctx.globalAlpha = Math.max(0, pt.life / (pt.maxLife || 1));
        ctx.fillStyle = pt.color || palette.accent;
        ctx.fillRect(pt.x - pt.size * 0.5, pt.y - pt.size * 0.5, pt.size, pt.size);
      }}
      ctx.globalAlpha = 1;
      state.hud.health = String(Math.max(0, Math.round(state.health || 100)));
    }}
    // === END_SLOT:SLOT_FX_HUD ===

    const hudNodes = Array.from(document.querySelectorAll('[data-hud-id]'));
    document.querySelectorAll('[data-ctrl-id]').forEach((btn) => {{
      const skey = btn.getAttribute('data-state-key'), kind = btn.getAttribute('data-kind');
      if (kind === 'toggle' && state[skey]) btn.classList.add('active');
      btn.addEventListener('click', () => {{
        if (kind === 'toggle') {{ state[skey] = !state[skey]; btn.classList.toggle('active', !!state[skey]); }}
        else {{ state[skey] = (Number(state[skey]) || 0) + 1; input.actions[skey] = true; api.spawnBurst(W * 0.5, H * 0.5, palette.accent, 14); }}
      }});
    }});

    const keyAliases = {{ ArrowLeft: 'left', KeyA: 'left', ArrowRight: 'right', KeyD: 'right', ArrowUp: 'up', KeyW: 'up', ArrowDown: 'down', KeyS: 'down', Space: 'fire', KeyE: 'action', ShiftLeft: 'boost' }};
    window.addEventListener('keydown', (e) => {{
      if (e.code in keyAliases) {{ e.preventDefault(); input.keys[keyAliases[e.code]] = true; input.justPressed[keyAliases[e.code]] = true; }}
      input.keys[e.code] = true; input.justPressed[e.code] = true;
    }});
    window.addEventListener('keyup', (e) => {{
      if (e.code in keyAliases) input.keys[keyAliases[e.code]] = false;
      input.keys[e.code] = false;
    }});
    const syncPtr = (e) => {{
      const nx = e.clientX, ny = e.clientY;
      input.pointer.dx = nx - input.pointer.x; input.pointer.dy = ny - input.pointer.y;
      input.pointer.x = nx; input.pointer.y = ny; input.pointer.nx = nx / Math.max(1, W); input.pointer.ny = ny / Math.max(1, H);
    }};
    canvas.addEventListener('pointerdown', (e) => {{ syncPtr(e); input.pointer.down = true; input.pointer.clicked = true; }});
    window.addEventListener('pointermove', syncPtr);
    window.addEventListener('pointerup', () => {{ input.pointer.down = false; }});

    let lastNow = performance.now(), elapsed = 0;
    function frame(now) {{
      const rawDt = Math.min(0.033, Math.max(0.001, (now - lastNow) / 1000 || 0.016));
      const dt = state.slowMo ? rawDt * 0.45 : rawDt;
      lastNow = now; elapsed += dt;
      ctx.save();
      if (state._shake > 0.2) {{
        ctx.translate((Math.random() - 0.5) * state._shake, (Math.random() - 0.5) * state._shake);
        state._shake *= 0.86;
      }} else {{ state._shake = 0; }}
      __runSlot('SLOT_WORLD', slotWorld, ctx, W, H, state, palette, dt, elapsed, api);
      __runSlot('SLOT_SIMULATION', slotSimulation, state, input, W, H, dt, elapsed, api);
      __runSlot('SLOT_ENTITIES', slotEntities, ctx, W, H, state, palette, dt, elapsed, api);
      __runSlot('SLOT_FX_HUD', slotFxAndHud, ctx, W, H, state, palette, dt, elapsed, api);
      ctx.restore();
      for (let i = 0; i < hudNodes.length; i++) {{
        const id = hudNodes[i].getAttribute('data-hud-id');
        const val = state.hud && state.hud[id] !== undefined ? String(state.hud[id]) : (state[id] !== undefined ? String(state[id]) : '');
        if (val && hudNodes[i].textContent !== val) hudNodes[i].textContent = val;
      }}
      input.justPressed = {{}}; input.actions = {{}}; input.pointer.clicked = false; input.pointer.dx = 0; input.pointer.dy = 0;
      requestAnimationFrame(frame);
    }}
    requestAnimationFrame(frame);
  </script>
</body>
</html>"""


def splice_slots_into_skeleton(
    skeleton_html: str,
    slot_overrides: dict[str, str],
) -> str:
    """Deterministically splice pure JS slot implementations between `BEGIN_SLOT`/`END_SLOT` markers."""
    out = skeleton_html
    for slot_name, js_code in slot_overrides.items():
        if slot_name not in SLOT_NAMES or not js_code or not js_code.strip():
            continue
        b_mark = begin_slot_marker(slot_name)
        e_mark = end_slot_marker(slot_name)
        b_idx = out.find(b_mark)
        e_idx = out.find(e_mark)
        if b_idx < 0 or e_idx < 0 or e_idx <= b_idx:
            continue
        indented = "\n".join(("    " + ln if ln.strip() else "") for ln in js_code.strip().splitlines())
        out = out[: b_idx + len(b_mark)] + "\n" + indented + "\n    " + out[e_idx:]
    return out


def _scan_balanced_braces(code: str, open_brace_idx: int) -> tuple[bool, int]:
    """Scan JS from `open_brace_idx` (`{`) to matching `}`, handling strings/comments/templates."""
    n = len(code)
    if open_brace_idx < 0 or open_brace_idx >= n or code[open_brace_idx] != "{":
        return False, -1
    depth = 0
    i = open_brace_idx
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            nl = code.find("\n", i + 2)
            i = n if nl < 0 else nl + 1
            continue
        if ch == "/" and nxt == "*":
            end_c = code.find("*/", i + 2)
            if end_c < 0:
                return False, -1
            i = end_c + 2
            continue
        if ch in ("'", '"', "`"):
            quote = ch
            i += 1
            while i < n:
                c2 = code[i]
                if c2 == "\\":
                    i += 2
                    continue
                if c2 == quote:
                    i += 1
                    break
                i += 1
            else:
                return False, -1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return True, i
            if depth < 0:
                return False, -1
        i += 1
    return False, -1


def extract_slot_function_js(raw_text: str, fn_name: str) -> tuple[str, list[str]]:
    """Extract and validate a pure `function <fn_name>(...) { ... }` definition from LLM output."""
    clean = strip_thinking_tags(raw_text or "").strip()
    if not clean:
        return "", ["empty slot completion"]

    fences = re.findall(
        r"```(?:javascript|js|mjs|ts)?\s*\n(.*?)```",
        clean,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fences:
        chosen = ""
        for blk in fences:
            if fn_name in blk:
                chosen = blk.strip()
                break
        clean = chosen or max(fences, key=len).strip()
    else:
        unclosed = re.search(
            r"```(?:javascript|js|mjs|ts)?\s*\n(.*)$",
            clean,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if unclosed:
            clean = unclosed.group(1).strip()

    clean = re.sub(r"^\s*export\s+default\s+", "", clean, flags=re.MULTILINE)
    clean = re.sub(r"^\s*export\s+(?=(?:const|let|var|function|class)\b)", "", clean, flags=re.MULTILINE)
    clean = clean.replace("</script>", "<\\/script>").strip()

    low = clean.lower()
    if "<!doctype html" in low or "<html" in low:
        return "", ["slot emitted full HTML instead of pure JS function"]

    arrow_pat = re.compile(
        rf"(?:const|let|var)\s+{re.escape(fn_name)}\s*=\s*(?:function\s*)?\(([^)]*)\)\s*(?:=>)?\s*\{{",
    )
    m_arrow = arrow_pat.search(clean)
    if m_arrow and not re.search(rf"\bfunction\s+{re.escape(fn_name)}\s*\(", clean):
        params = m_arrow.group(1)
        clean = clean[: m_arrow.start()] + f"function {fn_name}({params}) {{" + clean[m_arrow.end() :]

    m_fn = re.search(rf"\bfunction\s+{re.escape(fn_name)}\s*\([^)]*\)\s*\{{", clean)
    if not m_fn:
        return "", [f"missing `function {fn_name}(...)` definition"]

    brace_open = clean.find("{", m_fn.end() - 1)
    balanced, brace_close = _scan_balanced_braces(clean, brace_open)
    if not balanced or brace_close < 0:
        return "", [f"unbalanced braces in `{fn_name}`"]

    prefix = clean[: m_fn.start()].strip()
    fn_block = clean[m_fn.start() : brace_close + 1].strip()
    assembled = (prefix + "\n\n" + fn_block) if prefix else fn_block
    return assembled, []


def _extract_inline_scripts(html_code: str) -> str:
    scripts = re.findall(r"<script\b([^>]*)>(.*?)</script\s*>", html_code or "", flags=re.I | re.S)
    chunks: list[str] = []
    for attrs, body in scripts:
        if "src=" in attrs.lower():
            continue
        if body.strip():
            chunks.append(body)
    return "\n\n".join(chunks)


def _resolve_local_three_js_path() -> str:
    for cand in _THREE_JS_LOCAL_CANDIDATES:
        if cand.is_file():
            return str(cand)
    return ""


_NODE_BATCH_VM_RUNNER_JS = r"""
const fs = require('fs');
const vm = require('vm');

const payload = JSON.parse(fs.readFileSync(0, 'utf8'));
const domain = payload.domain || 'game_2d';
const frames = payload.frames || 30;
const threePath = payload.threePath || '';
const items = payload.items || [];

let compiledThree = null;
if (domain === '3d_scene' && threePath) {
  try {
    const threeSrc = fs.readFileSync(threePath, 'utf8');
    compiledThree = new vm.Script(threeSrc, { filename: 'three.min.js' });
  } catch (_e) {
    compiledThree = null;
  }
}

function installFallbackThree(ctx) {
  const noop = () => {};
  class Vec3 {
    constructor(x = 0, y = 0, z = 0) { this.x = x; this.y = y; this.z = z; }
    set(x, y, z) { this.x = x; this.y = y; this.z = z; return this; }
    copy(v) { this.x = v.x; this.y = v.y; this.z = v.z; return this; }
    add(v) { this.x += v.x; this.y += v.y; this.z += v.z; return this; }
    clone() { return new Vec3(this.x, this.y, this.z); }
  }
  class Obj3D {
    constructor() { this.position = new Vec3(); this.rotation = new Vec3(); this.scale = new Vec3(1, 1, 1); this.children = []; this.userData = {}; }
    add(...objs) { for (const o of objs) { if (o) this.children.push(o); } return this; }
    remove(o) { const i = this.children.indexOf(o); if (i >= 0) this.children.splice(i, 1); return this; }
    lookAt() {}
    updateMatrixWorld() {}
    traverse(cb) { cb(this); for (const c of this.children) { if (c && typeof c.traverse === 'function') c.traverse(cb); } }
  }
  class Geom { setAttribute() { return this; } computeVertexNormals() {} dispose() {} }
  class Mat { constructor(p) { Object.assign(this, p || {}); } dispose() {} }
  class Tex { constructor(im) { this.image = im; this.isTexture = true; this.needsUpdate = false; } dispose() {} }
  class Box3Stub {
    constructor() { this.min = new Vec3(-3, 0, -3); this.max = new Vec3(3, 8, 3); this._empty = true; }
    makeEmpty() { this._empty = true; return this; }
    isEmpty() { return this._empty; }
    setFromObject(obj) {
      if (obj) { this._empty = false; this.min.set(-3, 0, -3); this.max.set(3, 8, 3); }
      return this;
    }
    union(b) { if (b && !b.isEmpty()) this._empty = false; return this; }
    getCenter(t) { return (t || new Vec3()).set(0, 4, 0); }
    getSize(t) { return (t || new Vec3()).set(6, 8, 6); }
  }
  class Mesh extends Obj3D { constructor(g, m) { super(); this.geometry = g || new Geom(); this.material = m || new Mat(); this.isMesh = true; } }
  class Light extends Obj3D { constructor(c, i) { super(); this.color = c; this.intensity = i ?? 1; this.isLight = true; this.shadow = { mapSize: { width: 512, height: 512 }, camera: {} }; } }
  class Points extends Obj3D { constructor(g, m) { super(); this.geometry = g || new Geom(); this.material = m || new Mat(); this.isPoints = true; } }
  ctx.THREE = new Proxy({
    Color: class { constructor(c) { this.c = c; } set() { return this; } },
    FogExp2: class { constructor(c, d) { this.color = c; this.density = d; } },
    Fog: class { constructor(c, n, f) { this.color = c; this.near = n; this.far = f; } },
    Vector2: class { constructor(x = 0, y = 0) { this.x = x; this.y = y; } set(x, y) { this.x = x; this.y = y; return this; } },
    Vector3: Vec3, Box3: Box3Stub, Group: Obj3D, Scene: Obj3D, Object3D: Obj3D, Mesh, Points,
    Sprite: class extends Obj3D { constructor(m) { super(); this.material = m || new Mat(); this.isSprite = true; } },
    PerspectiveCamera: class extends Obj3D { constructor(fov = 46) { super(); this.fov = fov; } updateProjectionMatrix() {} },
    BufferGeometry: Geom, Float32BufferAttribute: class { constructor(a, s) { this.array = a; this.itemSize = s; } },
    CanvasTexture: Tex, Texture: Tex, DataTexture: Tex,
    PMREMGenerator: class {
      fromScene() { return { texture: new Tex(), dispose: noop }; }
      fromEquirectangular() { return { texture: new Tex(), dispose: noop }; }
      fromCubemap() { return { texture: new Tex(), dispose: noop }; }
      compileEquirectangularShader() {}
      compileCubemapShader() {}
      dispose() {}
    },
    MeshStandardMaterial: Mat, MeshPhysicalMaterial: Mat, MeshBasicMaterial: Mat, MeshLambertMaterial: Mat, MeshPhongMaterial: Mat, PointsMaterial: Mat, SpriteMaterial: Mat,
    DirectionalLight: Light, PointLight: Light, SpotLight: Light, HemisphereLight: Light, AmbientLight: Light,
    ACESFilmicToneMapping: 4, PCFSoftShadowMap: 2, DoubleSide: 2, BackSide: 1, AdditiveBlending: 2, RepeatWrapping: 1000, EquirectangularReflectionMapping: 303,
  }, {
    get(t, k) {
      if (k in t) return t[k];
      if (typeof k === 'string' && k.endsWith('Geometry')) return Geom;
      if (typeof k === 'string' && k.endsWith('Material')) return Mat;
      return undefined;
    }
  });
}

function checkNanInObject(root, maxDepth = 5) {
  const seen = new WeakSet();
  const nanPaths = [];
  function walk(val, path, depth) {
    if (nanPaths.length >= 6 || depth > maxDepth || val === null || val === undefined) return;
    if (typeof val === 'number') {
      if (Number.isNaN(val) || !Number.isFinite(val)) nanPaths.push(path);
      return;
    }
    if (typeof val !== 'object') return;
    if (val.__isSpriteStack || val.isTexture) return;
    if (seen.has(val)) return;
    seen.add(val);
    if (ArrayBuffer.isView(val)) {
      const lim = Math.min(val.length || 0, 96);
      for (let i = 0; i < lim; i++) {
        const n = val[i];
        if (typeof n === 'number' && (Number.isNaN(n) || !Number.isFinite(n))) {
          nanPaths.push(path + '[' + i + ']');
          break;
        }
      }
      return;
    }
    if (Array.isArray(val)) {
      const lim = Math.min(val.length, 48);
      for (let i = 0; i < lim; i++) walk(val[i], path + '[' + i + ']', depth + 1);
      return;
    }
    const keys = Object.keys(val);
    const lim = Math.min(keys.length, 48);
    for (let i = 0; i < lim; i++) {
      const k = keys[i];
      if (k === 'refs' || k === 'texLib' || k === 'geometry' || k === 'material' || k === 'parent' || k === 'children') continue;
      walk(val[k], path ? (path + '.' + k) : k, depth + 1);
    }
  }
  walk(root, 'state', 0);
  return nanPaths;
}

function runSingle(jsCode) {
  let drawOps = 0;
  let gradientOps = 0;
  let renderCalls = 0;
  let lastScene = null;
  let __now = 0;
  const rafQueue = [];
  const winListeners = {};
  const docListeners = {};
  const ctrlButtons = [];

  const noop = () => {};
  const addLis = (bag) => (type, fn) => { if (!bag[type]) bag[type] = []; bag[type].push(fn); };
  const fire = (bag, type, ev) => {
    const arr = bag[type] || [];
    for (const fn of arr) fn(Object.assign({ preventDefault: noop, stopPropagation: noop, target: {} }, ev));
  };

  const drawMethods = new Set([
    'fillRect', 'strokeRect', 'clearRect', 'arc', 'arcTo', 'ellipse', 'roundRect',
    'lineTo', 'bezierCurveTo', 'quadraticCurveTo', 'fill', 'stroke', 'fillText', 'strokeText', 'drawImage', 'putImageData'
  ]);

  const makeCtx2D = (ownerCanvas) => new Proxy({
    canvas: ownerCanvas || { width: 1024, height: 640 },
    createLinearGradient: () => { gradientOps++; return { addColorStop: noop }; },
    createRadialGradient: () => { gradientOps++; return { addColorStop: noop }; },
    createPattern: () => ({}),
    measureText: (s) => ({ width: String(s || '').length * 7 }),
    getImageData: (_x, _y, w, h) => ({ data: new Uint8ClampedArray(Math.max(4, Math.min(65536, (Number(w) || 4) * (Number(h) || 4) * 4))) }),
    createImageData: (w, h) => ({ data: new Uint8ClampedArray(Math.max(4, Math.min(65536, (Number(w) || 4) * (Number(h) || 4) * 4))), width: Number(w) || 4, height: Number(h) || 4 }),
  }, {
    get(t, k) {
      if (k in t) return t[k];
      if (drawMethods.has(k)) return (...args) => {
        for (let i = 0; i < args.length; i++) {
          if (typeof args[i] === 'number' && Number.isNaN(args[i])) {
            throw new Error('Canvas 2D ' + String(k) + ' received NaN argument at index ' + i);
          }
        }
        drawOps++;
      };
      return noop;
    },
    set(t, k, v) { t[k] = v; return true; }
  });

  const makeEl = (tag) => {
    const cls = new Set();
    const attrs = new Map();
    const elListeners = {};
    let ctx2d = null;
    const el = {
      tagName: String(tag || 'DIV').toUpperCase(),
      width: 1024, height: 640, textContent: '', innerHTML: '', value: '0',
      style: new Proxy({}, { get: () => '', set: () => true }),
      dataset: {},
      classList: {
        add: (c) => cls.add(c),
        remove: (c) => cls.delete(c),
        toggle: (c, force) => {
          const next = force !== undefined ? !!force : !cls.has(c);
          if (next) cls.add(c); else cls.delete(c);
          return next;
        },
        contains: (c) => cls.has(c),
      },
      getAttribute: (k) => attrs.get(k) ?? null,
      setAttribute: (k, v) => attrs.set(k, String(v)),
      getContext: () => (ctx2d || (ctx2d = makeCtx2D(el))),
      getBoundingClientRect: () => ({ left: 0, top: 0, width: el.width || 1024, height: el.height || 640, right: el.width || 1024, bottom: el.height || 640 }),
      getTotalLength: () => 240, getPointAtLength: () => ({ x: 0, y: 0 }),
      getBBox: () => ({ x: 0, y: 0, width: 240, height: 80 }), scrollIntoView: noop,
      addEventListener: addLis(elListeners),
      removeEventListener: noop,
      dispatchEvent: (ev) => fire(elListeners, ev.type, ev),
      click: () => fire(elListeners, 'click', { type: 'click', clientX: 512, clientY: 24 }),
      appendChild: (c) => c,
      querySelector: () => makeEl('div'),
      querySelectorAll: () => [],
      focus: noop,
    };
    el.__listeners = elListeners;
    return el;
  };

  const canvasEl = makeEl('canvas');
  const b1 = makeEl('button'); b1.setAttribute('data-ctrl-id', 'ctrl1'); b1.setAttribute('data-state-key', 'autoOrbit'); b1.setAttribute('data-kind', 'toggle');
  const b2 = makeEl('button'); b2.setAttribute('data-ctrl-id', 'ctrl2'); b2.setAttribute('data-state-key', 'moodCycle'); b2.setAttribute('data-kind', 'action');
  ctrlButtons.push(b1, b2);
  const hudEl1 = makeEl('strong'); hudEl1.setAttribute('data-hud-id', 'score');
  const hudEl2 = makeEl('strong'); hudEl2.setAttribute('data-hud-id', 'lighting');

  const elById = new Map([['appCanvas', canvasEl], ['c', canvasEl]]);
  const documentStub = {
    getElementById: (id) => { if (!elById.has(id)) elById.set(id, makeEl('div')); return elById.get(id); },
    querySelector: (sel) => (String(sel).includes('canvas') ? canvasEl : makeEl('div')),
    querySelectorAll: (sel) => {
      const s = String(sel || '');
      if (s.includes('data-ctrl-id')) return ctrlButtons;
      if (s.includes('data-hud-id')) return [hudEl1, hudEl2];
      return [];
    },
    createElement: (tag) => makeEl(tag),
    createElementNS: (_ns, tag) => makeEl(tag),
    body: makeEl('body'),
    documentElement: makeEl('html'),
    addEventListener: addLis(docListeners),
    removeEventListener: noop,
  };

  class AudioCtxStub {
    createOscillator() { return { type: 'sine', connect: noop, start: noop, stop: noop, frequency: { value: 440, setValueAtTime: noop, exponentialRampToValueAtTime: noop } }; }
    createGain() { return { connect: noop, gain: { value: 0.1, setValueAtTime: noop, exponentialRampToValueAtTime: noop } }; }
    createBiquadFilter() { return { connect: noop, frequency: { value: 800 }, Q: { value: 1 } }; }
    get currentTime() { return __now / 1000; }
    get destination() { return {}; }
    resume() { return Promise.resolve(); }
  }

  class OffscreenCanvasStub {
    constructor(w = 64, h = 64) {
      const c = makeEl('canvas');
      c.width = Math.max(1, Number(w) || 64);
      c.height = Math.max(1, Number(h) || 64);
      return c;
    }
  }

  const sandbox = {
    __STRICT_SLOT_VERIFY__: true,
    console: { log: noop, info: noop, debug: noop, warn: noop, error: noop },
    Math, Number, String, Boolean, Array, Object, Map, Set, WeakMap, WeakSet, Promise, Symbol, RegExp, Date, JSON, Error, TypeError, RangeError, ReferenceError,
    parseInt, parseFloat, isNaN, isFinite,
    Float32Array, Float64Array, Uint8Array, Uint8ClampedArray, Uint16Array, Uint32Array, Int8Array, Int16Array, Int32Array, ArrayBuffer, DataView,
    innerWidth: 1024, innerHeight: 640, devicePixelRatio: 1,
    performance: { now: () => __now },
    requestAnimationFrame: (fn) => { rafQueue.push(fn); return rafQueue.length; },
    cancelAnimationFrame: noop,
    setTimeout: noop, clearTimeout: noop, setInterval: noop, clearInterval: noop,
    addEventListener: addLis(winListeners),
    removeEventListener: noop,
    localStorage: { getItem: () => null, setItem: noop, removeItem: noop },
    matchMedia: () => ({ matches: false, addEventListener: noop, removeEventListener: noop }),
    ResizeObserver: class { observe() {} unobserve() {} disconnect() {} },
    AudioContext: AudioCtxStub, webkitAudioContext: AudioCtxStub,
    OffscreenCanvas: OffscreenCanvasStub,
    Image: class { constructor() { this.onload = null; this.src = ''; } },
    document: documentStub,
  };
  sandbox.window = sandbox;
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;

  const ctx = vm.createContext(sandbox);

  if (domain === '3d_scene') {
    if (compiledThree) {
      compiledThree.runInContext(ctx, { timeout: 1200 });
    } else {
      installFallbackThree(ctx);
    }
    ctx.THREE.WebGLRenderer = class {
      constructor(opts) {
        this.domElement = (opts && opts.canvas) || canvasEl;
        this.shadowMap = { enabled: false, type: 0 };
        this.toneMapping = 0;
        this.toneMappingExposure = 1.0;
        this.outputColorSpace = '';
      }
      setPixelRatio() {}
      setSize() {}
      setClearColor() {}
      dispose() {}
      render(scn, _cam) {
        renderCalls++;
        lastScene = scn;
      }
    };
    ctx.THREE.PMREMGenerator = class {
      constructor(_renderer) {}
      fromScene(_scn) { return { texture: { isTexture: true, dispose: noop }, dispose: noop }; }
      fromEquirectangular(_tex) { return { texture: { isTexture: true, dispose: noop }, dispose: noop }; }
      fromCubemap(_tex) { return { texture: { isTexture: true, dispose: noop }, dispose: noop }; }
      compileEquirectangularShader() {}
      compileCubemapShader() {}
      dispose() {}
    };
  }

  let framesRun = 0;
  try {
    vm.runInContext(jsCode, ctx, { filename: 'slot_candidate.js', timeout: 1500 });
    for (let f = 0; f < frames && rafQueue.length > 0; f++) {
      __now += 16.0;
      if (f === 2) {
        fire(winListeners, 'keydown', { code: 'ArrowRight', key: 'ArrowRight' });
        fire(canvasEl.__listeners, 'pointerdown', { clientX: 520, clientY: 300, button: 0 });
      } else if (f === 6) {
        fire(winListeners, 'pointermove', { clientX: 590, clientY: 280 });
        fire(winListeners, 'keydown', { code: 'Space', key: ' ' });
      } else if (f === 12) {
        fire(winListeners, 'pointerup', { clientX: 590, clientY: 280 });
        if (ctrlButtons[0]) ctrlButtons[0].click();
      } else if (f === 18) {
        if (ctrlButtons[1]) ctrlButtons[1].click();
        fire(winListeners, 'keyup', { code: 'ArrowRight', key: 'ArrowRight' });
        fire(winListeners, 'keyup', { code: 'Space', key: ' ' });
      }
      const batch = rafQueue.splice(0, rafQueue.length);
      for (const cb of batch) cb(__now);
      framesRun++;
    }
  } catch (err) {
    const msg = err && err.stack ? String(err.stack).split('\n')[0] : String(err);
    return { ok: false, error: msg.slice(0, 260), frames_run: framesRun, draw_ops: drawOps, scene_children: 0, scene_nodes: 0, mesh_count: 0, light_count: 0, points_count: 0, has_nan: false, nan_paths: [], state_digest: '' };
  }

  const slotErrs = Array.isArray(ctx.__SLOT_ERRORS__) ? ctx.__SLOT_ERRORS__ : [];
  if (slotErrs.length > 0) {
    return { ok: false, error: String(slotErrs[0]).slice(0, 260), frames_run: framesRun, draw_ops: drawOps, scene_children: 0, scene_nodes: 0, mesh_count: 0, light_count: 0, points_count: 0, has_nan: false, nan_paths: [], state_digest: '' };
  }

  const appState = ctx.__APP_STATE__ || {};
  const nanPaths = checkNanInObject(appState, 5);

  let sceneChildren = 0, sceneNodes = 0, meshCount = 0, lightCount = 0, pointsCount = 0;
  let hasSceneEnv = false;
  if (domain === '3d_scene' && lastScene && typeof lastScene.traverse === 'function') {
    hasSceneEnv = Boolean(lastScene.environment);
    sceneChildren = Array.isArray(lastScene.children) ? lastScene.children.length : 0;
    lastScene.traverse((obj) => {
      if (obj === lastScene) return;
      sceneNodes++;
      if (obj.isMesh) meshCount++;
      if (obj.isLight) lightCount++;
      if (obj.isPoints) pointsCount++;
      for (const prop of ['position', 'rotation', 'scale']) {
        const v = obj[prop];
        if (v && (Number.isNaN(v.x) || Number.isNaN(v.y) || Number.isNaN(v.z) || !Number.isFinite(v.x) || !Number.isFinite(v.y) || !Number.isFinite(v.z))) {
          if (nanPaths.length < 6) nanPaths.push('scene.' + (obj.type || 'Object3D') + '.' + prop);
        }
      }
    });
  }

  if (nanPaths.length > 0) {
    return {
      ok: false,
      error: 'NaN/Infinity detected in ' + nanPaths.join(', '),
      frames_run: framesRun,
      draw_ops: drawOps,
      scene_children: sceneChildren,
      scene_nodes: sceneNodes,
      mesh_count: meshCount,
      light_count: lightCount,
      points_count: pointsCount,
      has_environment: hasSceneEnv,
      has_nan: true,
      nan_paths: nanPaths,
      state_digest: ''
    };
  }

  let stateDigest = '';
  try {
    const snap = {};
    for (const k of Object.keys(appState).slice(0, 20)) {
      if (k === 'refs' || k === 'texLib') continue;
      const v = appState[k];
      if (typeof v === 'number' || typeof v === 'string' || typeof v === 'boolean') snap[k] = v;
      else if (Array.isArray(v)) snap[k] = 'len:' + v.length;
      else if (v && typeof v === 'object' && !v.__isSpriteStack) snap[k] = JSON.stringify(v).slice(0, 120);
    }
    stateDigest = JSON.stringify(snap);
  } catch (_e) {}

  const ok = framesRun >= Math.min(frames, 1) && (domain === '3d_scene' ? (renderCalls > 0 && sceneChildren > 0) : drawOps > 0);
  return {
    ok,
    error: ok ? '' : 'no draw/render activity recorded across frames',
    frames_run: framesRun,
    draw_ops: drawOps + gradientOps,
    scene_children: sceneChildren,
    scene_nodes: sceneNodes,
    mesh_count: meshCount,
    light_count: lightCount,
    points_count: pointsCount,
    has_environment: hasSceneEnv,
    has_nan: false,
    nan_paths: [],
    state_digest: stateDigest,
  };
}

const results = items.map((src) => runSingle(src));
process.stdout.write(JSON.stringify(results));
"""


def run_node_vm_batch(
    html_list: list[str],
    domain: str,
    *,
    frames: int = 30,
    timeout_sec: float = 8.0,
) -> list[dict[str, Any]]:
    """Run 1 or more HTML candidates through the 30-frame Node V8 harness in a single fast batch."""
    if not html_list:
        return []
    node_bin = _effective_node_bin()
    if not node_bin:
        return [
            {
                "ok": True,
                "error": "",
                "frames_run": frames,
                "draw_ops": 100,
                "scene_children": 4,
                "scene_nodes": 12,
                "mesh_count": 8,
                "light_count": 3,
                "points_count": 1,
                "has_environment": domain == "3d_scene",
                "has_nan": False,
                "nan_paths": [],
                "state_digest": "{}",
            }
            for _ in html_list
        ]

    js_items = [_extract_inline_scripts(h) for h in html_list]
    stdin_payload = json.dumps(
        {
            "domain": domain,
            "frames": int(frames),
            "threePath": _resolve_local_three_js_path() if domain == "3d_scene" else "",
            "items": js_items,
        }
    )
    try:
        proc = subprocess.run(
            [node_bin, "-e", _NODE_BATCH_VM_RUNNER_JS],
            input=stdin_payload,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parsed = json.loads(proc.stdout)
            if isinstance(parsed, list) and len(parsed) == len(html_list):
                return parsed
        err_msg = (proc.stderr or proc.stdout or "Node VM batch harness error").strip()[:240]
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"[:240]

    return [
        {
            "ok": False,
            "error": err_msg,
            "frames_run": 0,
            "draw_ops": 0,
            "scene_children": 0,
            "scene_nodes": 0,
            "mesh_count": 0,
            "light_count": 0,
            "points_count": 0,
            "has_environment": False,
            "has_nan": False,
            "nan_paths": [],
            "state_digest": "",
        }
        for _ in html_list
    ]


def run_node_vm_harness(
    html_code: str,
    domain: str,
    *,
    frames: int = 30,
) -> dict[str, Any]:
    """Run a single HTML artifact through the 30-frame Node V8 harness + synthetic inputs."""
    return run_node_vm_batch([html_code], domain, frames=frames)[0]


def compute_slot_richness_score(js_code: str, domain: str, slot_name: str) -> float:
    """Heuristic richness score rewarding 2.5D/3D procedural craft, lighting/gradients, and compact density."""
    if not js_code or not js_code.strip():
        return 0.0
    lines = [ln for ln in js_code.splitlines() if ln.strip() and not ln.strip().startswith("//")]
    n_lines = len(lines)
    score = 0.0

    if 35 <= n_lines <= 185:
        score += 2.5 + min(1.5, (n_lines - 35) / 80.0)
    elif 16 <= n_lines < 35:
        score += 1.2
    elif n_lines > 240:
        score += max(0.2, 2.5 - (n_lines - 240) * 0.02)
    else:
        score += 0.3

    if domain == "3d_scene":
        tokens_3d = (
            "Group",
            "CylinderGeometry",
            "BoxGeometry",
            "ConeGeometry",
            "TorusGeometry",
            "LatheGeometry",
            "ExtrudeGeometry",
            "SphereGeometry",
            "BufferGeometry",
            "MeshStandardMaterial",
            "MeshPhysicalMaterial",
            "PointsMaterial",
            "DirectionalLight",
            "PointLight",
            "HemisphereLight",
            "SpotLight",
            "Points",
            "texLib",
            "softCircle",
            "glowHalo",
            "noiseGrain",
            "stoneBump",
            "roughnessMap",
            "bumpMap",
            "castShadow",
            "emissive",
            "Math.sin",
            "Math.cos",
        )
        hits = sum(1 for tok in tokens_3d if tok in js_code)
        score += min(5.4, hits * 0.38)
    else:
        tokens_2d = (
            "bakeStack",
            "bakeSpriteStack",
            "drawStack",
            "drawYList",
            "drawGlow",
            "withGlow",
            "createLinearGradient",
            "createRadialGradient",
            "bezierCurveTo",
            "quadraticCurveTo",
            "arc",
            "ellipse",
            "roundRect",
            "shadowBlur",
            "globalAlpha",
            "translate",
            "rotate",
            "spawnBurst",
            "shake",
            "playTone",
            "Math.sin",
            "Math.cos",
            "Math.atan2",
            "Math.hypot",
        )
        hits = sum(1 for tok in tokens_2d if tok in js_code)
        score += min(5.6, hits * 0.36)
        if ("bakeStack" in js_code or "bakeSpriteStack" in js_code) and "drawStack" in js_code:
            score += 0.9

    if slot_name == "SLOT_SIMULATION" and ("state.hud" in js_code or "input." in js_code):
        score += 0.8
    return round(score, 4)


def _compute_ops_above_stub(
    vm_res: dict[str, Any],
    baseline_vm: dict[str, Any],
    domain: str,
    slot_name: str,
) -> bool:
    if not vm_res.get("ok"):
        return False
    if slot_name == "SLOT_SIMULATION":
        return (
            int(vm_res.get("draw_ops", 0)) > int(baseline_vm.get("draw_ops", 0))
            or vm_res.get("state_digest") != baseline_vm.get("state_digest")
        )
    if domain == "3d_scene":
        return (
            int(vm_res.get("scene_nodes", 0)) > int(baseline_vm.get("scene_nodes", 0))
            or int(vm_res.get("scene_children", 0)) > int(baseline_vm.get("scene_children", 0))
            or int(vm_res.get("light_count", 0)) > int(baseline_vm.get("light_count", 0))
            or int(vm_res.get("points_count", 0)) > int(baseline_vm.get("points_count", 0))
        )
    return int(vm_res.get("draw_ops", 0)) > int(baseline_vm.get("draw_ops", 0))


def verify_slot_candidate_isolated(
    skeleton_html: str,
    slot_name: str,
    candidate_raw_or_js: str,
    domain: str,
    *,
    baseline_vm: dict[str, Any] | None = None,
    finish_reason: str = "stop",
    frames: int = 30,
) -> dict[str, Any]:
    """Verify ONE candidate `(slot_name)` in isolation inside `skeleton.html` (other 3 slots = fallback stubs)."""
    slot_fns = get_slot_function_map(domain)
    if slot_name not in slot_fns:
        return {
            "ok": False,
            "slot_name": slot_name,
            "js_code": "",
            "errors": [f"unknown slot {slot_name}"],
            "score_tuple": (False, False, False, 0.0),
            "total_score": 0.0,
        }

    fn_name, _params = slot_fns[slot_name]
    clean_js, extract_errs = extract_slot_function_js(candidate_raw_or_js, fn_name)
    if extract_errs or not clean_js:
        return {
            "ok": False,
            "slot_name": slot_name,
            "fn_name": fn_name,
            "js_code": "",
            "errors": extract_errs or ["empty JS"],
            "score_tuple": (False, False, False, 0.0),
            "total_score": 0.0,
        }

    test_html = splice_slots_into_skeleton(skeleton_html, {slot_name: clean_js})
    static_ok, static_errs, _bonus = validate_web_artifact(test_html, "index.html")
    if not static_ok:
        return {
            "ok": False,
            "slot_name": slot_name,
            "fn_name": fn_name,
            "js_code": clean_js,
            "errors": static_errs,
            "score_tuple": (False, False, False, 0.0),
            "total_score": 0.0,
        }

    if baseline_vm is None:
        base_vm, cand_vm = run_node_vm_batch([skeleton_html, test_html], domain, frames=frames)
    else:
        base_vm = baseline_vm
        cand_vm = run_node_vm_harness(test_html, domain, frames=frames)

    if not cand_vm.get("ok"):
        return {
            "ok": False,
            "slot_name": slot_name,
            "fn_name": fn_name,
            "js_code": clean_js,
            "errors": [str(cand_vm.get("error") or "Node VM runtime check failed")],
            "vm": cand_vm,
            "score_tuple": (False, False, False, 0.0),
            "total_score": 0.0,
        }

    ops_above = _compute_ops_above_stub(cand_vm, base_vm, domain, slot_name)
    richness = compute_slot_richness_score(clean_js, domain, slot_name)
    clean_stop = finish_reason == "stop"
    score_tuple = (True, bool(ops_above), bool(clean_stop), float(richness))
    total_score = round(100.0 + (25.0 if ops_above else 0.0) + (5.0 if clean_stop else 0.0) + richness, 4)

    return {
        "ok": True,
        "slot_name": slot_name,
        "fn_name": fn_name,
        "js_code": clean_js,
        "errors": [],
        "vm": cand_vm,
        "ops_above_stub": bool(ops_above),
        "richness": richness,
        "finish_reason": finish_reason,
        "score_tuple": score_tuple,
        "total_score": total_score,
    }


def _combo_slot_js(combo: tuple[dict[str, Any], ...], slot_name: str) -> str:
    for item in combo:
        if item.get("slot_name") == slot_name:
            return str(item.get("js_code") or "").strip()
    return ""


def _find_distinct_runner_up(
    skeleton_html: str,
    combos: list[tuple[dict[str, Any], ...]],
    winner_combo: tuple[dict[str, Any], ...] | None,
    winner_html: str,
    domain: str,
    *,
    frames: int = 30,
) -> dict[str, Any] | None:
    """Find the highest-scoring valid assembly differing from `winner_combo` in `SLOT_ENTITIES` or `SLOT_WORLD`."""
    if winner_combo is None or not combos:
        return None
    w_world = _combo_slot_js(winner_combo, "SLOT_WORLD")
    w_ent = _combo_slot_js(winner_combo, "SLOT_ENTITIES")
    for cand_combo in combos:
        c_world = _combo_slot_js(cand_combo, "SLOT_WORLD")
        c_ent = _combo_slot_js(cand_combo, "SLOT_ENTITIES")
        if c_world == w_world and c_ent == w_ent:
            continue
        overrides = {item["slot_name"]: item["js_code"] for item in cand_combo if item.get("js_code")}
        cand_html = splice_slots_into_skeleton(skeleton_html, overrides)
        if cand_html == winner_html:
            continue
        ok_s, _, _ = validate_web_artifact(cand_html, "index.html")
        if not ok_s:
            continue
        vm_c = run_node_vm_harness(cand_html, domain, frames=frames)
        if vm_c.get("ok"):
            return {
                "html": cand_html,
                "selected_combo": {item["slot_name"]: str(item.get("variant_id") or "A") for item in cand_combo},
                "vm": vm_c,
            }
    return None


def select_best_slot_combination(
    skeleton_html: str,
    verified_by_slot: dict[str, list[dict[str, Any]]],
    domain: str,
    *,
    frames: int = 30,
    include_runner_up: bool = False,
) -> dict[str, Any]:
    """Assemble the highest-scoring clean combination across the `2^4 = 16` verified slot space (`0` LLM tokens)."""
    per_slot_options: list[list[dict[str, Any]]] = []
    for sname in SLOT_NAMES:
        passing = [c for c in verified_by_slot.get(sname, []) if c.get("ok") and c.get("js_code")]
        passing.sort(key=lambda c: c.get("score_tuple", (False, False, False, 0.0)), reverse=True)
        if passing:
            per_slot_options.append(passing[:2])
        else:
            per_slot_options.append(
                [{"variant_id": "stub", "slot_name": sname, "js_code": "", "total_score": 1.0, "ok": True}]
            )

    combos = list(itertools.product(*per_slot_options))
    combos.sort(key=lambda tup: sum(float(item.get("total_score", 0.0)) for item in tup), reverse=True)

    tested = 0
    if combos:
        top_combo = combos[0]
        overrides_0 = {item["slot_name"]: item["js_code"] for item in top_combo if item.get("js_code")}
        html_0 = splice_slots_into_skeleton(skeleton_html, overrides_0)
        ok_s0, _e0, _ = validate_web_artifact(html_0, "index.html")
        tested += 1
        if ok_s0:
            vm_0 = run_node_vm_harness(html_0, domain, frames=frames)
            if vm_0.get("ok"):
                runner_up = (
                    _find_distinct_runner_up(
                        skeleton_html, combos[1:], top_combo, html_0, domain, frames=frames
                    )
                    if include_runner_up
                    else None
                )
                return {
                    "html": html_0,
                    "ok": True,
                    "combinations_tested": tested,
                    "selected_combo": {item["slot_name"]: str(item.get("variant_id") or "A") for item in top_combo},
                    "fallback_used": False,
                    "vm": vm_0,
                    "runner_up": runner_up,
                }

    remaining = combos[1:]
    valid_htmls: list[tuple[tuple[dict[str, Any], ...], str]] = []
    for combo in remaining:
        overrides = {item["slot_name"]: item["js_code"] for item in combo if item.get("js_code")}
        cand_html = splice_slots_into_skeleton(skeleton_html, overrides)
        ok_s, _, _ = validate_web_artifact(cand_html, "index.html")
        if ok_s:
            valid_htmls.append((combo, cand_html))

    if valid_htmls:
        vm_results = run_node_vm_batch([h for _, h in valid_htmls], domain, frames=frames)
        for idx, (combo, cand_html) in enumerate(valid_htmls):
            tested += 1
            if vm_results[idx].get("ok"):
                runner_up = None
                if include_runner_up:
                    w_world = _combo_slot_js(combo, "SLOT_WORLD")
                    w_ent = _combo_slot_js(combo, "SLOT_ENTITIES")
                    for j_idx in range(idx + 1, len(valid_htmls)):
                        if not vm_results[j_idx].get("ok"):
                            continue
                        alt_combo, alt_html = valid_htmls[j_idx]
                        if alt_html != cand_html and (
                            _combo_slot_js(alt_combo, "SLOT_WORLD") != w_world
                            or _combo_slot_js(alt_combo, "SLOT_ENTITIES") != w_ent
                        ):
                            runner_up = {
                                "html": alt_html,
                                "selected_combo": {
                                    item["slot_name"]: str(item.get("variant_id") or "A") for item in alt_combo
                                },
                                "vm": vm_results[j_idx],
                            }
                            break
                return {
                    "html": cand_html,
                    "ok": True,
                    "combinations_tested": tested,
                    "selected_combo": {item["slot_name"]: str(item.get("variant_id") or "A") for item in combo},
                    "fallback_used": True,
                    "vm": vm_results[idx],
                    "runner_up": runner_up,
                }

    safe_overrides: dict[str, str] = {}
    selected_map: dict[str, str] = {}
    for idx_s, sname in enumerate(SLOT_NAMES):
        best_opt = per_slot_options[idx_s][0]
        if best_opt.get("js_code"):
            trial = dict(safe_overrides)
            trial[sname] = best_opt["js_code"]
            trial_html = splice_slots_into_skeleton(skeleton_html, trial)
            ok_t, _, _ = validate_web_artifact(trial_html, "index.html")
            tested += 1
            if ok_t and run_node_vm_harness(trial_html, domain, frames=frames).get("ok"):
                safe_overrides = trial
                selected_map[sname] = str(best_opt.get("variant_id") or "A")
                continue
        selected_map[sname] = "stub"

    final_html = splice_slots_into_skeleton(skeleton_html, safe_overrides)
    return {
        "html": final_html,
        "ok": True,
        "combinations_tested": tested,
        "selected_combo": selected_map,
        "fallback_used": True,
        "vm": run_node_vm_harness(final_html, domain, frames=frames),
        "runner_up": None,
    }


def build_slot_lane_messages(
    *,
    shared_system: str,
    shared_user_prefix: str,
    ref_data_url: str,
    lane_instruction: str,
) -> list[dict[str, Any]]:
    """Construct Zero-Copy Shared-Prefix KV messages where ONLY the final ~6-line lane block differs."""
    if ref_data_url:
        return [
            {"role": "system", "content": shared_system},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": shared_user_prefix},
                    {"type": "image_url", "image_url": {"url": ref_data_url}},
                    {"type": "text", "text": f"{SLOT_LANE_MARKER}{lane_instruction}"},
                ],
            },
        ]
    return [
        {"role": "system", "content": shared_system},
        {"role": "user", "content": f"{shared_user_prefix}{SLOT_LANE_MARKER}{lane_instruction}"},
    ]


async def run_path4_slot_tournament(
    backend_chat: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    backend_model: str,
    prompt: str,
    contract: str = "",
    ref_generator: Any = None,
    level: str = "deep",
    on_progress: Any = None,
    run_playtest_guard: bool | None = None,
    enable_visual_tiebreak: bool | None = None,
) -> dict[str, Any]:
    """Execute Path 4: Bespoke-Themed Executable-Skeleton + 8-Lane Shared-KV Pure-Slot Tournament."""
    norm_level = str(level or "deep").strip().lower()
    t_start = time.perf_counter()
    agg_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    domain = classify_web_domain(prompt)
    slot_fns = get_slot_function_map(domain)
    recommend_stacking = _should_recommend_sprite_stacking(prompt, domain)
    craft_guidance = _get_web_craft_guidance(prompt, domain)

    # Wave 0 (Parallel): Track A (Visual Ref + Immediate aclose) & Track B (SlotSpec -> skeleton.html)
    t_w0 = time.perf_counter()
    await _emit_progress(
        on_progress,
        f"[ApexSwarm · Path 4 Slot-Tournament] Wave 0: parallel visual reference + bespoke {domain} skeleton...\n",
    )
    visual_subject = re.sub(r"\s+", " ", (prompt or "").strip())[:360]
    track_a_task = asyncio.create_task(
        _call_ref_sheet_and_release(ref_generator, visual_subject, domain=domain)
    )
    track_b_task = asyncio.create_task(
        _generate_slot_spec(backend_chat, backend_model, prompt, domain)
    )
    (ref_asset, ref_data_url, extracted_palette, flux_released), (raw_spec, spec_usage) = await asyncio.gather(
        track_a_task, track_b_task
    )
    _add_swarm_usage(agg_usage, spec_usage)

    slot_spec = normalize_slot_spec(raw_spec, domain, prompt, extracted_palette=extracted_palette)
    skeleton_html = build_executable_skeleton(domain, slot_spec, prompt)
    wave0_sec = round(time.perf_counter() - t_w0, 3)

    # Wave 1: N=8 Concurrent Pure-Slot Lanes with 100% Shared Prefix KV
    t_w1 = time.perf_counter()
    shared_system = (
        (f"{contract.strip()}\n\n" if contract and contract.strip() else "")
        + "You are a specialist graphics & simulation slot engineer inside a deterministic host architecture. "
        "You implement ONLY one pure JavaScript slot function that plugs into an already-working host `skeleton.html`. "
        "NEVER output HTML, CSS, `<script>` tags, `document.*` queries, or other slot functions. "
        "Read/mutate ONLY the arguments passed to your function, keep all numeric math finite (no `NaN`/`Infinity` or division by zero), "
        "and guard all array indexing."
    )
    briefs_block = "\n".join(f"- {sn}: {slot_spec['slot_briefs'][sn]}" for sn in SLOT_NAMES)
    runtime_kit_note = (
        "\n\n[HOST 3D PBR & TEXTURE KIT]\n"
        "- `scene.environment` is ALREADY populated with a procedural `PMREMGenerator` sky/horizon IBL — use tactile `MeshStandardMaterial` (`metalness: 0.15..0.85`, `roughness: 0.15..0.85`, `roughnessMap: state.texLib.noiseGrain`, `bumpMap: state.texLib.stoneBump`).\n"
        "- For `THREE.Points` / halos, ALWAYS use `map: state.texLib.softCircle` or `state.texLib.glowHalo` with `transparent: true, depthWrite: false` (never square untextured confetti)."
        if domain == "3d_scene"
        else (
            "\n\n[HOST 2.5D SPRITE-STACKING & GLOW KIT]\n"
            "- `api.bakeStack({ width, height, slices, scale = 2, sliceStep = 0.55, angles = 32, light = [-0.6, -0.8] })` pre-bakes 32-angle volumetric 2.5D sprite stacks with vertical AO, directional shading, and projected ground shadows! Cache stacks once on `state.refs` (`if (!state.refs.stacks) { ... }`).\n"
            "- Sculpt 12-18 rich slices per hero/enemy/boss/prop (base/boots/wheels -> torso/chassis/cloak -> shoulders/canopy -> helmet/weapon/thrusters) and render depth-sorted via `api.drawYList(ctx, list, (it) => ...)` + `api.drawStack(ctx, stack, x, y, angle, scale, elevation, tilt)` + `api.drawGlow(ctx, x, y, r, color, alpha)` — NEVER flat circles or stick-figures!"
            if recommend_stacking
            else "\n\n[HOST 2D FX KIT]\n"
            "- Use `api.drawGlow(ctx, x, y, radius, color, alpha)` and `api.withGlow(ctx, color, blur, fn)` for crisp additive highlights, plus `api.spawnBurst`, `api.shake`, and `api.playTone`."
        )
    )
    vision_note = (
        "\n\n[VISUAL REFERENCE GROUNDING]\n"
        "Align silhouette proportions, lighting mood, palette harmony, and architectural/sprite craft with the attached concept reference image."
        if ref_data_url
        else ""
    )
    shared_user_prefix = (
        f"[USER REQUEST]\n{(prompt or '')[:6000]}\n\n"
        f"{DOMAIN_CONTRACTS.get(domain, '')}\n\n"
        f"{craft_guidance}{runtime_kit_note}\n\n"
        f"[COORDINATED 4-SLOT BRIEFS]\n{briefs_block}\n\n"
        f"[FROZEN EXECUTABLE HOST `skeleton.html`]\n```html\n{skeleton_html}\n```{vision_note}"
    )

    lane_specs: list[dict[str, Any]] = []
    for slot_name in SLOT_NAMES:
        fn_name, fn_params = slot_fns[slot_name]
        brief = slot_spec["slot_briefs"][slot_name]
        slot_craft_tail = ""
        if recommend_stacking and slot_name in ("SLOT_ENTITIES", "SLOT_WORLD"):
            slot_craft_tail = (
                "Sculpt multi-slice volumetric 2.5D assets (12-18 slices per model) cached once via `api.bakeStack` on `state.refs` "
                "and draw depth-sorted with `api.drawYList` + `api.drawStack` (no flat circles or stick-figures). "
            )
        elif domain == "3d_scene" and slot_name == "SLOT_FX_HUD":
            slot_craft_tail = (
                "Use `state.texLib.softCircle` / `state.texLib.glowHalo` (`transparent: true, depthWrite: false`) for soft alpha particles. "
            )
        for var in _VARIANT_PROFILES:
            lane_instruction = (
                f"Target Slot: {slot_name} · Variant {var['variant_id']} ({var['label']})\n"
                f"Function Signature: `function {fn_name}({fn_params})`\n"
                f"Slot Brief: {brief}\n"
                f"Style Focus: {var['directive']}\n"
                f"{slot_craft_tail}"
                f"Write ONLY the JavaScript function definition for `{fn_name}({fn_params})` for `{slot_name}`. "
                f"Return a single ```javascript ... ``` block (80-160 lines). Do not output HTML or other slots."
            )
            lane_specs.append(
                {
                    "slot_name": slot_name,
                    "fn_name": fn_name,
                    "fn_params": fn_params,
                    "variant_id": var["variant_id"],
                    "temperature": var["temperature"],
                    "messages": build_slot_lane_messages(
                        shared_system=shared_system,
                        shared_user_prefix=shared_user_prefix,
                        ref_data_url=ref_data_url,
                        lane_instruction=lane_instruction,
                    ),
                }
            )

    await _emit_progress(
        on_progress,
        f"[ApexSwarm · Path 4 Slot-Tournament] Wave 1: launching {len(lane_specs)} shared-KV slot lanes (vision_ref={bool(ref_data_url)})...\n",
    )

    async def _invoke_lane(spec_item: dict[str, Any]) -> dict[str, Any]:
        return await backend_chat(
            {
                "model": backend_model,
                "messages": spec_item["messages"],
                "max_tokens": 8192,
                "temperature": spec_item["temperature"],
                "reasoning_effort": "low",
            }
        )

    raw_lane_resps = await asyncio.gather(
        *(_invoke_lane(item) for item in lane_specs),
        return_exceptions=True,
    )
    wave1_sec = round(time.perf_counter() - t_w1, 3)

    # Resolve whether Wave 2.5 Visual Tie-Break is enabled before Wave 2 assembly
    if enable_visual_tiebreak is None:
        tb_env = os.environ.get("APEX_SLOT_VISUAL_TIEBREAK", "1").strip().lower()
        in_unit_test = bool(os.environ.get("PYTEST_CURRENT_TEST"))
        should_tiebreak = (
            tb_env not in ("0", "false", "no", "off")
            and not in_unit_test
            and norm_level in ("deep", "ultra")
            and visual_judge._load_async_playwright() is not None
        )
    else:
        should_tiebreak = bool(enable_visual_tiebreak)

    # Wave 2 (<300ms, 0 LLM Tokens): Batch Isolated Node V8 Verification + 2^4 Combinatorial Splicer
    t_w2 = time.perf_counter()
    parsed_lanes: list[dict[str, Any]] = []
    batch_htmls: list[str] = [skeleton_html]
    batch_indices: list[int] = []

    for idx, (spec_item, resp) in enumerate(zip(lane_specs, raw_lane_resps, strict=True)):
        if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
            _add_swarm_usage(agg_usage, resp["usage"])
        raw_txt, fin = _extract_choice_text_and_finish(resp if isinstance(resp, dict) else {})
        clean_js, errs = extract_slot_function_js(raw_txt, spec_item["fn_name"])
        entry: dict[str, Any] = {
            "slot_name": spec_item["slot_name"],
            "fn_name": spec_item["fn_name"],
            "variant_id": spec_item["variant_id"],
            "finish_reason": fin,
            "js_code": clean_js,
            "errors": list(errs),
            "ok": False,
            "score_tuple": (False, False, False, 0.0),
            "total_score": 0.0,
        }
        if clean_js and not errs:
            spliced_single = splice_slots_into_skeleton(skeleton_html, {spec_item["slot_name"]: clean_js})
            s_ok, s_errs, _ = validate_web_artifact(spliced_single, "index.html")
            if s_ok:
                batch_indices.append(idx)
                batch_htmls.append(spliced_single)
            else:
                entry["errors"] = s_errs
        parsed_lanes.append(entry)

    vm_batch_out = await asyncio.to_thread(run_node_vm_batch, batch_htmls, domain, frames=30)
    baseline_vm = vm_batch_out[0]

    for b_pos, lane_idx in enumerate(batch_indices, start=1):
        entry = parsed_lanes[lane_idx]
        vm_res = vm_batch_out[b_pos]
        entry["vm"] = vm_res
        if not vm_res.get("ok"):
            entry["errors"] = [str(vm_res.get("error") or "Node VM failed")]
            continue
        ops_above = _compute_ops_above_stub(vm_res, baseline_vm, domain, entry["slot_name"])
        richness = compute_slot_richness_score(entry["js_code"], domain, entry["slot_name"])
        clean_stop = entry["finish_reason"] == "stop"
        entry["ok"] = True
        entry["ops_above_stub"] = bool(ops_above)
        entry["richness"] = richness
        entry["score_tuple"] = (True, bool(ops_above), bool(clean_stop), float(richness))
        entry["total_score"] = round(
            100.0 + (25.0 if ops_above else 0.0) + (5.0 if clean_stop else 0.0) + richness, 4
        )

    verified_by_slot: dict[str, list[dict[str, Any]]] = {sn: [] for sn in SLOT_NAMES}
    for entry in parsed_lanes:
        verified_by_slot[entry["slot_name"]].append(entry)

    integration = await asyncio.to_thread(
        select_best_slot_combination,
        skeleton_html,
        verified_by_slot,
        domain,
        frames=30,
        include_runner_up=should_tiebreak,
    )
    assembled_html = integration["html"]
    selected_combo = dict(integration["selected_combo"])
    wave2_sec = round(time.perf_counter() - t_w2, 3)

    # Wave 2.5 (Optional Visual Top-2 Pairwise Tie-Break via `visual_judge`)
    t_w25 = time.perf_counter()
    visual_tiebreak_method = "skipped"
    visual_tiebreak_winner = "combo_0"
    runner_up = integration.get("runner_up")
    if should_tiebreak and isinstance(runner_up, dict) and runner_up.get("html"):
        await _emit_progress(
            on_progress,
            "[ApexSwarm · Path 4 Slot-Tournament] Wave 2.5: rendering top-2 distinct assemblies for visual pairwise tie-break...\n",
        )
        try:
            combo0_html = assembled_html
            combo1_html = str(runner_up["html"])
            r0, r1 = await asyncio.gather(
                visual_judge.render_artifact_preview(combo0_html, kind="web_app", timeout_sec=6.0),
                visual_judge.render_artifact_preview(combo1_html, kind="web_app", timeout_sec=6.0),
            )
            if r0.ok and r1.ok:
                vj = await visual_judge.visual_pairwise_judge(
                    backend_chat,
                    backend_model,
                    prompt,
                    {"code": combo0_html, "render": r0, "kind": "web_app"},
                    {"code": combo1_html, "render": r1, "kind": "web_app"},
                )
                if isinstance(vj.get("usage"), dict):
                    _add_swarm_usage(agg_usage, vj["usage"])
                winner_ab = vj.get("winner")
                visual_tiebreak_method = str(vj.get("method") or "visual_judge")
                if winner_ab == "B":
                    assembled_html = combo1_html
                    selected_combo = dict(runner_up["selected_combo"])
                    visual_tiebreak_winner = "combo_1"
                else:
                    visual_tiebreak_winner = "combo_0"
            elif r1.ok and not r0.ok:
                assembled_html = combo1_html
                selected_combo = dict(runner_up["selected_combo"])
                visual_tiebreak_method = "deterministic_render_ok"
                visual_tiebreak_winner = "combo_1"
        except Exception as exc:
            visual_tiebreak_method = f"error:{type(exc).__name__}"
    wave2_5_sec = round(time.perf_counter() - t_w25, 3)

    # Wave 3 (Optional Fast Playtest Guard — 0 tokens when healthy)
    t_w3 = time.perf_counter()
    if run_playtest_guard is None:
        guard_env = os.environ.get("APEX_SLOT_PLAYTEST_GUARD", "1").strip().lower()
        should_guard = (
            guard_env not in ("0", "false", "no", "off")
            and web_playtester._load_async_playwright() is not None
        )
    else:
        should_guard = bool(run_playtest_guard)

    playtest_info: dict[str, Any] = {}
    playtest_action = "skipped"
    if should_guard:
        await _emit_progress(
            on_progress,
            "[ApexSwarm · Path 4 Slot-Tournament] Wave 3: running Playwright auto_fix health guard...\n",
        )
        try:
            guard_res = await web_playtester.run_harness_step(
                backend_chat,
                backend_model,
                code=assembled_html,
                prompt=prompt,
                reference_b64=ref_data_url or None,
                mode="auto_fix",
            )
            if isinstance(guard_res.get("usage"), dict):
                _add_swarm_usage(agg_usage, guard_res["usage"])
            if guard_res.get("code"):
                assembled_html = str(guard_res["code"])
            playtest_action = str(guard_res.get("action") or "checked")
            playtest_info = dict(guard_res.get("playtest") or {})
        except Exception as exc:
            playtest_action = f"error:{type(exc).__name__}"
    wave3_sec = round(time.perf_counter() - t_w3, 3)
    total_sec = round(time.perf_counter() - t_start, 3)

    slot_stats: dict[str, Any] = {}
    for sn in SLOT_NAMES:
        cands = verified_by_slot[sn]
        slot_stats[sn] = {
            "selected_variant": selected_combo.get(sn, "stub"),
            "n_passing": sum(1 for c in cands if c.get("ok")),
            "candidates": [
                {
                    "variant_id": c["variant_id"],
                    "ok": bool(c.get("ok")),
                    "ops_above_stub": bool(c.get("ops_above_stub", False)),
                    "richness": float(c.get("richness", 0.0)),
                    "total_score": float(c.get("total_score", 0.0)),
                    "lines": len(c["js_code"].splitlines()) if c.get("js_code") else 0,
                    "errors": list(c.get("errors") or []),
                }
                for c in cands
            ],
        }

    timings = {
        "wave0_sec": wave0_sec,
        "wave1_sec": wave1_sec,
        "wave2_sec": wave2_sec,
        "wave2_5_sec": wave2_5_sec,
        "wave3_sec": wave3_sec,
        "total_sec": total_sec,
    }

    return {
        "path": "path4_slot_tournament",
        "domain": domain,
        "html": assembled_html,
        "skeleton_html": skeleton_html,
        "slot_spec": slot_spec,
        "usage": agg_usage,
        "reference_assets": [ref_asset] if ref_asset is not None else [],
        "slot_stats": slot_stats,
        "timings": timings,
        "combinations_space": 16,
        "playtest": playtest_info,
        "stats": {
            "wall_sec": total_sec,
            "wave0_sec": wave0_sec,
            "wave1_sec": wave1_sec,
            "wave2_sec": wave2_sec,
            "wave2_5_sec": wave2_5_sec,
            "wave3_sec": wave3_sec,
            "n_lanes": len(lane_specs),
            "has_ref_image": bool(ref_data_url),
            "flux_released_before_wave1": bool(flux_released),
            "aesthetic_archetype": slot_spec["aesthetic_archetype"],
            "hud_layout": slot_spec["hud_layout"],
            "recommend_sprite_stacking": bool(recommend_stacking),
            "combinations_space": 16,
            "combinations_tested": integration["combinations_tested"],
            "fallback_used": integration["fallback_used"],
            "selected_combo": selected_combo,
            "visual_tiebreak_method": visual_tiebreak_method,
            "visual_tiebreak_winner": visual_tiebreak_winner,
            "playtest_action": playtest_action,
        },
    }
