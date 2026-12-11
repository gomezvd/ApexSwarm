"""Competitive parallel synthesis architectures for complex Web, 2D Game, and 3D Scene generation.

Implements three synthesis paths evaluated in ApexSwarm A/B benchmarks:
  - Path 1 (`run_path1_visual_grounded`): Fast Blueprint + FLUX 2x2 Concept Reference Sheet
    + Zero-Copy KV Shared-Prefix Vision-Grounded Parallel Builders + Visual Pairwise Judge.
  - Path 2 (`run_path2_contract_subagents`): True Parallel Multi-Agent Decomposition
    (Architect `ContractSpec` -> 4 concurrent tasks: FLUX Assets, Agent 1 Core Logic,
    Agent 2 Renderer/FX, Agent 3 UI/HUD/WebAudio -> Deterministic IIFE Assembler + Glue Bootstrap
    + 1-pass Linker Repair if needed).
  - Path 3 (`run_path3_hybrid_sweetspot`): Domain-adaptive router sending `3d_scene` to Path 1
    and `game_2d` / `interactive_app` to Path 2, followed by an optional 2s Playwright
    runtime smoke check + 1 surgical `SEARCH/REPLACE` repair hook.
"""

from __future__ import annotations

import asyncio
import html as html_lib
import inspect
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from apex_utils import extract_json_object, strip_thinking_tags  # noqa: E402
from inkling_lab import visual_judge  # noqa: E402
from inkling_lab.routing import (  # noqa: E402
    _add_swarm_usage,
    _node_syntax_check,
    validate_web_artifact,
)
from inkling_lab.tool_opt import (  # noqa: E402
    DESIGN_SCHOOL_MARKER,
    build_shared_prefix_web_messages,
)

THREE_CLASSIC_CDN_URL = "https://unpkg.com/three@0.160.0/build/three.min.js"
THREE_CLASSIC_SCRIPT_TAG = f'<script src="{THREE_CLASSIC_CDN_URL}"></script>'

THREE_R187_MODULE_CDN_URL = "https://unpkg.com/three@0.187.0/build/three.module.min.js"
THREE_R187_ADDONS_CDN_URL = "https://unpkg.com/three@0.187.0/examples/jsm/"

DOMAIN_CONTRACTS: dict[str, str] = {
    "3d_scene": (
        "[DOMAIN CONTRACT · 3D SCENE · THREE.JS r187 ESM]\n"
        "- Offline-Safe Three.js r187 ES Module Loading: load Three.js EXCLUSIVELY via "
        '`<script type="importmap">{"imports":{"three":"https://unpkg.com/three@0.187.0/build/three.module.min.js","three/addons/":"https://unpkg.com/three@0.187.0/examples/jsm/"}}</script>` '
        "and `<script type=\"module\">import * as THREE from 'three'; import { OrbitControls } from 'three/addons/controls/OrbitControls.js'; import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';` — "
        "NEVER use legacy `three@0.128.0`/`0.160.0` CDN URLs, NEVER reference removed `examples/js/controls/OrbitControls.js`, and NEVER use global `THREE.OrbitControls`.\n"
        "- Studio PBR Lighting, RoomEnvironment PMREM IBL & Tone Mapping: ALWAYS initialize `const pmrem = new THREE.PMREMGenerator(renderer); scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;` "
        "with `renderer.toneMapping = THREE.ACESFilmicToneMapping`, `renderer.toneMappingExposure >= 1.0`, `renderer.shadowMap.enabled = true`, `renderer.shadowMap.type = THREE.PCFSoftShadowMap`, "
        "key `DirectionalLight` (2048x2048 shadows), cool sky/warm ground `HemisphereLight`, rim light, warm emissive focal `PointLight`s, and a custom GLSL `ShaderMaterial` atmospheric sky dome (NEVER flat monochrome `scene.background`, NEVER pitch-black metallic PBR!).\n"
        "- Banned Primitive-Slop Rules & Procedural Craft: STRICTLY FORBIDDEN to build primary subjects from bare `BoxGeometry` bricks, flat `ConeGeometry` pagoda roofs or grass spikes, lollipop `SphereGeometry`/`IcosahedronGeometry` trees on straight sticks, or upside-down hemisphere mushroom sails! "
        "Build rich procedural geometry (`ExtrudeGeometry` toothed gears/brackets, `CatmullRomCurve3` + `TubeGeometry` trunks/branches/rigging/cantilevers, `LatheGeometry` finials/lanterns/urns, subdivided curved `PlaneGeometry`/`BufferGeometry` roofs/sails/hulls with `side: THREE.DoubleSide` on thin curved shells, and `InstancedMesh` foliage clusters/curved grass blades/fish/petals) paired with 3-5 bespoke 512px procedural `CanvasTexture` PBR maps (`map` + `bumpMap` + `roughnessMap`).\n"
        "- Exact Y-Grounding, Watertight Geometry & Clear Sightlines: compute explicit Y-contacts and call `geometry.center()` on custom extruded roofs/brackets before positioning so zero parts float, shift sideways, sink below waterlines, or clip into neighboring structures; keep the front-right 3/4 camera sightline corridor 100% unobstructed by foreground props; NEVER apply destructive `clippingPlanes` that slice away hero walls.\n"
        "- Exact 8-Corner `Box3` Auto-Framing (`frameHero`, `hero_clipped=false`): assemble the entire hero diorama (excluding sky dome and distant outer clouds/stars) inside `heroGroup`, then call `frameHero(heroGroup)` projecting all 8 corners of `new THREE.Box3().setFromObject(heroGroup)` to place the 3/4 elevated camera + `OrbitControls` target so the entire hero fills ~48-68% of the viewport with ~12-15% breathing margin on ALL four sides (ZERO top/bottom/side clipping!).\n"
        "- Razor-Minimal Localized Editorial HUD (`>=88%` Open Viewport): write 100% of titles, labels, and presets in the user's exact prompt language (e.g., Spanish `Día / Atardecer / Noche` for Spanish prompts — ZERO English UI drift!). Place ONLY a compact frameless title top-left and ONE sleek glass preset pill strip top-right — NEVER wide sidebars, bottom bars, or opaque cards.\n"
        "- Mandatory `window.__APEX_3D__` Telemetry Hook: ALWAYS expose `window.__APEX_3D__ = { scene, camera, renderer, controls, heroGroup, setPreset }` and drive continuous smooth `requestAnimationFrame` animation with dramatic preset transitions."
    ),
    "game_2d": (
        "[DOMAIN CONTRACT · 2D GAME]\n"
        "- Immediate Playability & State Machine: either boot directly into `'playing'` with the first active piece/entity already spawned and moving on frame 1, OR if showing a sleek translucent start overlay, wire `#start-btn` click, canvas click, `Enter`, AND `Space` to immediately transition `'menu'` -> `'playing'`, hide the overlay via `.hidden { display: none !important; }`, spawn the active piece/player immediately, and start gravity/simulation.\n"
        "- Explicit Canvas Pixel Dimensions: always set explicit positive integer `canvas.width` and `canvas.height` in JS before the first `requestAnimationFrame` (never rely on CSS size alone) so the playfield and pieces render crisply from frame 1.\n"
        "- Custom Mechanics Fidelity: implement 100% of user-requested custom rules, piece/entity types, probabilities, phase/level progressions, and background animations in real code, and surface any custom progression/probability metrics live in the HUD.\n"
        "- Strict 2D Grid & Array Bounds Checking: ALWAYS guard every 2D array lookup with `row >= 0 && row < ROWS && col >= 0 && col < COLS && grid[row] && grid[row][col] !== undefined` (prevents `TypeError: Cannot read properties of undefined`!).\n"
        "- Fixed/Clamped Timestep & Embedded Preview Liveness: clamp frame delta `const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000))` (and for Verlet/spring meshes, ALWAYS set tear threshold relative to `stick.restLength * 5.5`, NEVER a fixed pixel constant, so gravity never self-tears the mesh!). NEVER auto-pause on `window` `blur` or `!document.hasFocus()` because the app runs inside a split-pane Studio preview alongside the chat box.\n"
        "- Responsive Dual Controls: wire keyboard (`Arrow*`, `WASD`, `Space`, `C`/`Shift` hold, `P`/`Escape` pause with `e.preventDefault()` on game keys) AND pointer/click/touch buttons.\n"
        "- Non-Overlapping Crisp HUD: render score, level/phase, lines, custom rule indicators, and next/hold previews (`font-variant-numeric: tabular-nums`) in dedicated side/header panels outside the active playfield.\n"
        "- Procedural WebAudio SFX & Safe Storage: synthesize crisp movement, rotation, drop, line-clear/score, phase-up, and game-over sounds via `AudioContext` (resumed safely on user gesture inside `try/catch`), and wrap ALL `localStorage`/`sessionStorage` access inside `try/catch` so sandboxed previews never throw SecurityError."
    ),
    "interactive_app": (
        "[DOMAIN CONTRACT · INTERACTIVE WEB APP / DASHBOARD / TOOL]\n"
        "- Self-Contained Offline-Safe Architecture: inline all HTML, CSS, and JS with zero mandatory external CDN scripts/fonts so the app works identically offline and under strict CSP.\n"
        "- Responsive Layout & Zero Overflow: adapt cleanly across desktop (1280px) and mobile (390px) with `box-sizing: border-box`, zero horizontal overflow (`scrollWidth <= clientWidth`), and zero overlapping panels or clipped controls.\n"
        "- Real Interactive Controls & State: wire every button, tab, filter, form, slider, and modal with semantic HTML (`<button>`, `<input>`, `aria-label`, `data-testid`), immediate visual state feedback, and live `font-variant-numeric: tabular-nums` metrics.\n"
        "- Immediate Populated State & Split-Pane Liveness: boot directly into a richly populated, live-animating workspace on frame 1 (clamp `dt = Math.min(0.033, ...)`, set any Verlet/cloth tear threshold `>= 5.5 * restLength` rather than fixed pixels, and NEVER auto-pause on `window.blur` / `!document.hasFocus()`)."
    ),
}

_PATH1_DESIGN_SCHOOLS: tuple[str, ...] = (
    "School A — Architectural & Material Realism: prioritize unmistakable silhouette fidelity, rich layered geometry/detail, cohesive tonal lighting, and crisp non-overlapping HUD.",
    "School B — Kinetic Polish & Tactile Micro-Interactions: prioritize silky 60fps motion, responsive camera/input ergonomics, atmospheric particle depth, and rock-solid state/edge-case handling.",
    "School C — High-Contrast Editorial Clarity: prioritize bold figure-ground separation, dramatic key-vs-rim lighting contrast, tabular HUD typography, and zero visual clutter.",
)

_STRONG_3D_RE = re.compile(
    r"(?:\bthree\.?js\b|\bwebgl2?\b|\b3d\b|\bdiorama\b|\bpagoda\b|\bgalleon\b"
    r"|\bpbr\b|\borbit\s*controls?\b|\bisometric\s+3d\b|\borrery\b"
    r"|\bglsl\b|\braymarch(?:ing)?\b|\b(?:vertex|fragment)\s+shader\b)",
    re.IGNORECASE,
)
_STRICT_3D_NO_BARE_WEBGL_RE = re.compile(
    r"(?:\bthree\.?js\b|\b3d\b|\bdiorama\b|\bpagoda\b|\bgalleon\b"
    r"|\bpbr\b|\borbit\s*controls?\b|\bisometric\s+3d\b|\borrery\b"
    r"|\bglsl\b|\braymarch(?:ing)?\b|\b(?:vertex|fragment)\s+shader\b)",
    re.IGNORECASE,
)
_OPTIONAL_WEBGL_BG_RE = re.compile(
    r"(?:canvas\s+webgl2?\s+(?:o|or|/)\s+canvas\s*2d|canvas\s*2d\s+(?:o|or|/)\s+(?:canvas\s+)?webgl2?|html5\s*/\s*webgl2?)",
    re.IGNORECASE,
)
_SHADER_RE = re.compile(r"\bshaders?\b", re.IGNORECASE)
_GAME_2D_RE = re.compile(
    r"(?:\btetris\b|\barkanoid\b|\bbreakout\b|\bbrick\s*breaker\b|\bsnake\b|\bpong\b"
    r"|\bpac-?man\b|\bflappy\b|\basteroids\b|\binvaders\b|\bgalaga\b|\bshmup\b"
    r"|\bbullet\s*hell\b|\barcade\b|\bplatformer\b|\bshooter\b|\broguelike\b"
    r"|\btower\s*defense\b|\bminesweeper\b|\b2048\b|\bgameplay\b|\bhigh\s*score\b"
    r"|\bgame\s*over\b|\bpower-?ups?\b)",
    re.IGNORECASE,
)
_GENERIC_GAME_RE = re.compile(r"\bgame\b", re.IGNORECASE)
_NOT_A_GAME_RE = re.compile(r"\bnot\s+a\s+game\b", re.IGNORECASE)
_SCORE_RE = re.compile(r"\bscore\b", re.IGNORECASE)
_GAME_PROGRESSION_RE = re.compile(r"\b(?:lives|levels?|waves?|enemies|combos?)\b", re.IGNORECASE)


def classify_web_domain(prompt: str) -> str:
    """Classify a web synthesis prompt into `'3d_scene'`, `'game_2d'`, or `'interactive_app'`."""
    text = re.sub(r"\n*\[Deliver as [^\]]+\]\s*$", "", (prompt or "").strip(), flags=re.IGNORECASE).strip()
    if not text:
        return "interactive_app"

    text_no_opt_webgl = _OPTIONAL_WEBGL_BG_RE.sub("canvas 2d", text)
    if _GAME_2D_RE.search(text):
        if _STRICT_3D_NO_BARE_WEBGL_RE.search(text_no_opt_webgl):
            return "3d_scene"
        return "game_2d"

    if _STRONG_3D_RE.search(text_no_opt_webgl):
        return "3d_scene"

    if _SHADER_RE.search(text_no_opt_webgl):
        return "3d_scene"

    if _GENERIC_GAME_RE.search(text) and not _NOT_A_GAME_RE.search(text):
        return "game_2d"

    if _SCORE_RE.search(text) and _GAME_PROGRESSION_RE.search(text):
        return "game_2d"

    return "interactive_app"


async def _emit_progress(on_progress: Any, msg: str) -> None:
    if on_progress is None:
        return
    try:
        res = on_progress(msg)
        if inspect.isawaitable(res):
            await res
    except Exception:
        pass


def _extract_choice_text_and_finish(resp: Any) -> tuple[str, str]:
    if not isinstance(resp, dict):
        return "", ""
    choices = resp.get("choices") or [{}]
    ch0 = choices[0] if choices and isinstance(choices[0], dict) else {}
    msg = ch0.get("message") if isinstance(ch0.get("message"), dict) else {}
    raw = str(msg.get("content") or "")
    return strip_thinking_tags(raw).strip(), str(ch0.get("finish_reason") or "stop")


def _extract_html_artifact(raw_text: str) -> str:
    clean = strip_thinking_tags(raw_text or "").strip()
    if not clean:
        return ""
    fenced = re.findall(r"```(?:html)?\s*\n(.*?)```", clean, flags=re.IGNORECASE | re.DOTALL)
    for blk in fenced:
        low = blk.lower()
        if "<!doctype html" in low or "<html" in low:
            return blk.strip()
    if fenced:
        return max(fenced, key=len).strip()
    unclosed = re.search(r"```(?:html)?\s*\n(.*)$", clean, flags=re.IGNORECASE | re.DOTALL)
    if unclosed:
        clean = unclosed.group(1).strip()
    idx_doc = clean.lower().find("<!doctype html")
    if idx_doc >= 0:
        return clean[idx_doc:].strip()
    idx_html = clean.lower().find("<html")
    if idx_html >= 0:
        return clean[idx_html:].strip()
    return clean


def _extract_js_module_code(raw_text: str) -> str:
    """Extract clean classic-scope JavaScript from specialist LLM output."""
    clean = strip_thinking_tags(raw_text or "").strip()
    if not clean:
        return ""
    fences = re.findall(
        r"```(?:javascript|js|mjs|ts)?\s*\n(.*?)```",
        clean,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fences:
        clean = max(fences, key=len).strip()
    else:
        unclosed = re.search(
            r"```(?:javascript|js|mjs|ts)?\s*\n(.*)$",
            clean,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if unclosed:
            clean = unclosed.group(1).strip()

    script_blocks = re.findall(r"<script\b[^>]*>(.*?)</script\s*>", clean, flags=re.IGNORECASE | re.DOTALL)
    if script_blocks:
        clean = "\n\n".join(b.strip() for b in script_blocks if b.strip())

    # Strip accidental ES-module export prefixes so classic global `<script>` execution works cleanly.
    clean = re.sub(r"^\s*export\s+default\s+", "", clean, flags=re.MULTILINE)
    clean = re.sub(r"^\s*export\s+(?=(?:const|let|var|function|class)\b)", "", clean, flags=re.MULTILINE)
    clean = re.sub(r"^\s*export\s*\{[^}]*\}\s*;?\s*$", "", clean, flags=re.MULTILINE)
    return clean.replace("</script>", "<\\/script>").strip()


def _extract_asset_data_url(asset: Any) -> str:
    """Extract a `data:image/...` or HTTP URL from any reference asset representation."""
    if asset is None:
        return ""
    if getattr(asset, "ok", True) is False:
        return ""
    if isinstance(asset, str):
        s = asset.strip()
        return s if (s.startswith("data:image/") or s.startswith("http")) else ""
    if isinstance(asset, dict):
        if asset.get("ok") is False:
            return ""
        for key in ("data_url", "url", "image_data_url"):
            val = asset.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        b64 = asset.get("png_b64") or asset.get("b64_json")
        if isinstance(b64, str) and b64.strip():
            mime = str(asset.get("mime") or "image/png")
            return f"data:{mime};base64,{b64.strip()}"
        return ""
    for attr in ("data_url", "url", "image_data_url"):
        val = getattr(asset, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    b64 = getattr(asset, "png_b64", None) or getattr(asset, "b64_json", None)
    if isinstance(b64, str) and b64.strip():
        mime = str(getattr(asset, "mime", None) or "image/png")
        return f"data:{mime};base64,{b64.strip()}"
    return ""


async def _call_generate_concept_sheet(
    ref_generator: Any,
    visual_subject: str,
    *,
    domain: str,
    palette_hint: str,
) -> Any:
    if ref_generator is None or not hasattr(ref_generator, "generate_concept_sheet"):
        return None
    fn = ref_generator.generate_concept_sheet
    try:
        res = fn(visual_subject, domain=domain, palette_hint=palette_hint)
        return await res if inspect.isawaitable(res) else res
    except TypeError:
        try:
            res = fn(visual_subject)
            return await res if inspect.isawaitable(res) else res
        except Exception:
            return None
    except Exception:
        return None


def _normalize_sprite_pack(
    raw_pack: Any,
    sprite_roles: list[dict[str, str]],
) -> tuple[dict[str, str], list[Any]]:
    """Normalize any `generate_sprite_pack` output into `(role_to_data_url, asset_objects)`."""
    if raw_pack is None:
        return {}, []

    assets_map: dict[str, str] = {}
    raw_list: list[Any] = []

    if isinstance(raw_pack, dict):
        inner = raw_pack.get("assets") if isinstance(raw_pack.get("assets"), (dict, list)) else raw_pack
        if isinstance(inner, dict):
            for role, item in inner.items():
                url = _extract_asset_data_url(item)
                if url:
                    assets_map[str(role)] = url
                    raw_list.append(item)
            return assets_map, raw_list
        raw_pack = inner

    for container_attr in ("assets", "sprites", "items_list"):
        sub = getattr(raw_pack, container_attr, None)
        if isinstance(sub, dict):
            for role, item in sub.items():
                url = _extract_asset_data_url(item)
                if url:
                    assets_map[str(role)] = url
                    raw_list.append(item)
            return assets_map, raw_list
        if isinstance(sub, list):
            raw_pack = sub
            break

    if isinstance(raw_pack, (list, tuple)):
        for idx, item in enumerate(raw_pack):
            url = _extract_asset_data_url(item)
            if not url:
                continue
            role_id = ""
            if isinstance(item, dict):
                role_id = str(item.get("id") or item.get("role") or item.get("name") or "")
            else:
                role_id = str(
                    getattr(item, "id", None)
                    or getattr(item, "role", None)
                    or getattr(item, "name", None)
                    or ""
                )
            if not role_id and idx < len(sprite_roles):
                role_id = str(sprite_roles[idx].get("id") or f"sprite_{idx}")
            assets_map[role_id or f"sprite_{idx}"] = url
            raw_list.append(item)
        return assets_map, raw_list

    single_url = _extract_asset_data_url(raw_pack)
    if single_url:
        key = str(sprite_roles[0]["id"]) if sprite_roles else "primary"
        return {key: single_url}, [raw_pack]

    return {}, []


async def _call_generate_sprite_pack(
    ref_generator: Any,
    sprite_roles: list[dict[str, str]],
    *,
    subject_hint: str,
    palette_hint: str,
) -> tuple[dict[str, str], list[Any]]:
    if ref_generator is None:
        return {}, []
    if hasattr(ref_generator, "generate_sprite_pack"):
        fn = ref_generator.generate_sprite_pack
        raw = None
        try:
            sig = inspect.signature(fn)
            params = list(sig.parameters.values())
            accepts_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
            kw: dict[str, Any] = {}
            if accepts_kw or "palette_hint" in sig.parameters:
                kw["palette_hint"] = palette_hint
            if "theme" in sig.parameters:
                kw["theme"] = subject_hint
            pos_params = [
                p
                for p in params
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            if len(pos_params) >= 2 and pos_params[0].name in ("subject", "prompt", "theme", "title"):
                res = fn(subject_hint, sprite_roles, **kw)
            else:
                res = fn(sprite_roles, **kw)
            raw = await res if inspect.isawaitable(res) else res
        except TypeError:
            try:
                res = fn(sprite_roles)
                raw = await res if inspect.isawaitable(res) else res
            except Exception:
                raw = None
        except Exception:
            raw = None
        if raw is not None:
            return _normalize_sprite_pack(raw, sprite_roles)

    if hasattr(ref_generator, "generate_concept_sheet"):
        sheet = await _call_generate_concept_sheet(
            ref_generator,
            subject_hint,
            domain="game_2d",
            palette_hint=palette_hint,
        )
        url = _extract_asset_data_url(sheet)
        if url:
            return {"concept_sheet": url}, [sheet]
    return {}, []


def _apply_search_replace_blocks(original_code: str, patch_text: str) -> tuple[str, int]:
    """Apply `<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE` blocks cleanly to `original_code`."""
    clean_patch = strip_thinking_tags(patch_text or "").strip()
    if not clean_patch:
        return original_code, 0

    pattern = re.compile(
        r"<{5,9}\s*SEARCH[ \t]*\r?\n(.*?)\r?\n={5,9}[ \t]*\r?\n(.*?)\r?\n>{5,9}\s*REPLACE",
        flags=re.DOTALL,
    )
    blocks = pattern.findall(clean_patch)
    if not blocks:
        cand_html = _extract_html_artifact(clean_patch)
        if (
            cand_html
            and ("<!doctype html" in cand_html.lower() or "<html" in cand_html.lower())
            and "</html>" in cand_html.lower()
            and cand_html != original_code
        ):
            return cand_html, 1
        return original_code, 0

    updated = original_code
    applied = 0
    for search_chunk, replace_chunk in blocks:
        if not search_chunk:
            continue
        if re.search(r"(?m)^={5,9}[ \t]*$", replace_chunk):
            replace_chunk = re.split(r"(?m)^={5,9}[ \t]*\r?\n?", replace_chunk)[-1]
        if re.search(r"(?m)^(?:<{5,9}\s*SEARCH|>{5,9}\s*REPLACE)[ \t]*$", replace_chunk):
            continue
        if search_chunk in updated:
            updated = updated.replace(search_chunk, replace_chunk, 1)
            applied += 1
            continue
        src_lines = updated.splitlines(keepends=True)
        needle_lines = [ln.strip() for ln in search_chunk.splitlines() if ln.strip()]
        if not needle_lines:
            continue
        non_empty_indices = [idx for idx, ln in enumerate(src_lines) if ln.strip()]
        matched_span: tuple[int, int] | None = None
        n_needle = len(needle_lines)
        for pos in range(len(non_empty_indices) - n_needle + 1):
            window_idxs = non_empty_indices[pos : pos + n_needle]
            if window_idxs[-1] - window_idxs[0] > n_needle + 3:
                continue
            if all(src_lines[w_i].strip() == needle_lines[k] for k, w_i in enumerate(window_idxs)):
                matched_span = (window_idxs[0], window_idxs[-1] + 1)
                break
        if matched_span is not None:
            s_i, e_i = matched_span
            suffix_nl = "\n" if not replace_chunk.endswith("\n") else ""
            updated = "".join(src_lines[:s_i]) + replace_chunk + suffix_nl + "".join(src_lines[e_i:])
            applied += 1

    return updated, applied


async def surgical_search_replace_fix(
    backend_chat: Any,
    backend_model: str,
    html_code: str,
    prompt: str,
    errors: list[str],
    *,
    max_tokens: int = 4096,
    reasoning_effort: str = "low",
) -> tuple[str, dict[str, int], bool]:
    """Run 1 fast surgical `SEARCH/REPLACE` LLM pass to eliminate syntax/runtime/console errors."""
    usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if not html_code.strip() or not errors:
        return html_code, usage, False

    err_bullet_list = "\n".join(f"- {str(e)[:300]}" for e in errors[:6])
    payload: dict[str, Any] = {
        "model": backend_model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a surgical HTML5/JavaScript runtime debugger. "
                    "Fix the exact syntax, seam, or runtime errors reported below using minimal, exact "
                    "SEARCH/REPLACE blocks. Preserve all working features, styles, and logic.\n"
                    "Format EVERY edit strictly as:\n"
                    "<<<<<<< SEARCH\n"
                    "<exact existing lines from the HTML file>\n"
                    "=======\n"
                    "<corrected replacement lines>\n"
                    ">>>>>>> REPLACE\n"
                    "Output ONLY one or more SEARCH/REPLACE blocks, no prose."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Original User Request:\n{(prompt or '')[:2500]}\n\n"
                    f"Detected Errors to Fix:\n{err_bullet_list}\n\n"
                    f"Current HTML File:\n```html\n{html_code}\n```"
                ),
            },
        ],
        "max_tokens": max_tokens,
        "temperature": 0.1,
        "reasoning_effort": reasoning_effort,
    }
    try:
        resp = await backend_chat(payload)
    except Exception:
        return html_code, usage, False

    if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
        _add_swarm_usage(usage, resp["usage"])
    patch_txt, _ = _extract_choice_text_and_finish(resp)
    patched_html, n_applied = _apply_search_replace_blocks(html_code, patch_txt)
    if n_applied <= 0 or patched_html == html_code:
        return html_code, usage, False

    ok_patched, _, _ = await asyncio.to_thread(validate_web_artifact, patched_html, "index.html")
    if ok_patched:
        return patched_html, usage, True
    ok_orig, errs_orig, _ = await asyncio.to_thread(validate_web_artifact, html_code, "index.html")
    _, errs_new, _ = await asyncio.to_thread(validate_web_artifact, patched_html, "index.html")
    if not ok_orig and "</html>" in patched_html.lower() and len(errs_new) < len(errs_orig):
        return patched_html, usage, True
    return html_code, usage, False


async def default_playtest_and_fix(
    html_code: str,
    prompt: str,
    backend_chat: Any,
    backend_model: str,
    *,
    timeout_sec: float = 2.5,
) -> dict[str, Any]:
    """Quick ~2s Playwright live Chromium smoke check + 1 surgical SEARCH/REPLACE fix if errors fire."""
    render_res = await visual_judge.render_artifact_preview(
        html_code,
        kind="web_app",
        timeout_sec=timeout_sec,
    )
    if not render_res.ok:
        return {
            "html": html_code,
            "repaired": False,
            "errors": [],
            "render_ok": False,
            "usage": {},
        }
    runtime_errors = [
        *(f"PageError: {e}" for e in (render_res.page_errors or [])),
        *(f"ConsoleError: {e}" for e in (render_res.console_errors or [])),
    ]
    if not runtime_errors:
        return {
            "html": html_code,
            "repaired": False,
            "errors": [],
            "render_ok": True,
            "usage": {},
        }
    fixed_html, fix_usage, did_fix = await surgical_search_replace_fix(
        backend_chat,
        backend_model,
        html_code,
        prompt,
        runtime_errors,
    )
    return {
        "html": fixed_html,
        "repaired": did_fix,
        "errors": runtime_errors,
        "render_ok": True,
        "usage": fix_usage,
    }


async def multiview_3d_audit_and_fix(
    html_code: str,
    prompt: str,
    backend_chat: Any,
    backend_model: str,
    *,
    ref_data_url: str = "",
    max_rounds: int = 2,
    allow_full_museum_upgrade: bool = True,
    upgrade_score_threshold: int = 6,
    target_score: int = 9,
    only_fix_hard_defects: bool = False,
    on_progress: Any = None,
) -> dict[str, Any]:
    """Multi-angle (4-view) Vision + Deterministic Geometry Auditor & monotonic surgical repair loop for 3D scenes."""
    agg_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    cur_html = html_code
    best_html = html_code
    best_rank: tuple[int, int, int] = (-1, -1, -1)
    history: list[dict[str, Any]] = []
    is_cloud = any(h in str(backend_model or "").lower() for h in ("muse", "beam-", "deepseek", "kimi", "claude", "gemini", "gpt-"))

    for rnd in range(1, max(1, int(max_rounds)) + 1):
        audit = await visual_judge.audit_3d_scene_multiview(cur_html, timeout_sec=18.0)
        if not audit.get("ok"):
            history.append({"round": rnd, "ok": False, "error": audit.get("error", "")})
            break

        geo_issues = list(audit.get("geometry_issues") or [])
        runtime_errs = [
            *(f"PageError: {e}" for e in (audit.get("page_errors") or [])),
            *(f"ConsoleError: {e}" for e in (audit.get("console_errors") or [])),
        ]
        sheet_b64 = str(audit.get("contact_sheet_b64") or "")
        mesh_stats = audit.get("mesh_stats") or {}

        vision_score = 10
        vision_flaws = ""
        # In balanced/fast mode (`only_fix_hard_defects=True`), skip VLM critic unless needed and only repair hard errors
        if sheet_b64 and not only_fix_hard_defects:
            geo_block = "\n".join(f"- {g}" for g in geo_issues) if geo_issues else "- None"
            critic_text = (
                "You are a ruthless senior 3D technical artist & geometry QA inspector.\n"
                "Inspect this 2x2 multi-angle render (1: Hero 3/4, 2: Front/Bow +Z, 3: Side Profile +X, 4: Rear/Upper 3/4) "
                f"of the requested 3D scene:\n{prompt[:1200]}\n\n"
                f"Deterministic Geometry Auditor findings ({len(geo_issues)}):\n{geo_block}\n\n"
                "Check ALL 4 angles for:\n"
                "1. Open/hollow hulls, missing end-caps, or backface-culled geometry (especially Panel 2 Front/Bow).\n"
                "2. Intersecting/clipping meshes (e.g. sails slicing through masts/other sails, deck poking through hull, misaligned +Z orientation).\n"
                "3. Floating or detached parts, broken proportions, or clipped silhouettes.\n"
                'Return ONLY compact JSON: {"score": 1-10, "critical_defects": ["<concrete defect + angle>"]}'
            )
            critic_content: list[dict[str, Any]] = [
                {"type": "text", "text": critic_text},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{sheet_b64}"}},
            ]
            if ref_data_url:
                critic_content.append({"type": "text", "text": "Target 2x2 architectural reference sheet:"})
                critic_content.append({"type": "image_url", "image_url": {"url": ref_data_url}})
            try:
                c_pl: dict[str, Any] = {
                    "model": backend_model,
                    "messages": [
                        {"role": "system", "content": "You are a strict 3D geometry & visual QA critic. Output ONLY valid JSON."},
                        {"role": "user", "content": critic_content},
                    ],
                    "max_tokens": 1024,
                    "temperature": 0.1,
                }
                if not is_cloud:
                    c_pl["reasoning_effort"] = "minimal"
                    c_pl["thinking_token_budget"] = 128
                c_resp = await backend_chat(c_pl)
                if isinstance(c_resp, dict) and isinstance(c_resp.get("usage"), dict):
                    _add_swarm_usage(agg_usage, c_resp["usage"])
                c_txt, _ = _extract_choice_text_and_finish(c_resp)
                m = re.search(r"\{[\s\S]*\}", c_txt)
                if m:
                    parsed = json.loads(m.group(0))
                    vision_score = int(parsed.get("score") or 8)
                    defects = parsed.get("critical_defects") or []
                    if isinstance(defects, list):
                        vision_flaws = "; ".join(str(d).strip() for d in defects if str(d).strip())
            except Exception:
                vision_score = 7 if geo_issues else 8

        all_issues = [*runtime_errs, *geo_issues]
        if vision_flaws and (vision_score < 9 or geo_issues):
            all_issues.append(f"4-Angle Vision QA (score={vision_score}/10): {vision_flaws}")

        cand_rank = (
            1 if not runtime_errs else 0,
            -len(geo_issues),
            vision_score,
        )
        if cand_rank >= best_rank:
            best_rank = cand_rank
            best_html = cur_html
        else:
            # Roll back immediately if previous round's patch degraded visual or geometric quality!
            cur_html = best_html

        history.append(
            {
                "round": rnd,
                "ok": True,
                "vision_score": vision_score,
                "geo_issues": geo_issues,
                "runtime_errors": runtime_errs,
                "vision_flaws": vision_flaws,
                "mesh_stats": mesh_stats,
                "kept_as_best": cand_rank >= best_rank,
            }
        )

        if not all_issues or (not runtime_errs and not geo_issues and (only_fix_hard_defects or vision_score >= target_score)):
            break

        use_full_museum_upgrade = bool(allow_full_museum_upgrade and rnd == 1 and vision_score <= upgrade_score_threshold)
        mode_tag = "32K Vision Museum Upgrade" if use_full_museum_upgrade else "Surgical 4-Angle Patch"
        await _emit_progress(
            on_progress,
            f"[ApexSwarm · 3D 4-Angle QA R{rnd} · {mode_tag}] Fixing {len(all_issues)} issue(s) (score={vision_score}/10)...\n",
        )

        issues_bullet = "\n".join(f"- {iss}" for iss in all_issues[:10])
        if use_full_museum_upgrade:
            fix_text = (
                "You are a master 3D technical artist & principal Three.js r160 PBR graphics engineer.\n"
                "The initial 3D build scored poorly on our 4-angle visual & geometry QA audit (see attached 2x2 render).\n"
                "Perform a **COMPLETE MUSEUM-GRADE ARCHITECTURAL UPGRADE** (~1,000-1,400 cleanly formatted lines) "
                "that fixes EVERY framing, proportion, silhouette, material, and geometric defect while preserving all working interactivity!\n\n"
                f"User request:\n{prompt[:1800]}\n\n"
                f"Defects detected across the 4 camera angles:\n{issues_bullet}\n\n"
                "MANDATORY MUSEUM-GRADE STANDARDS:\n"
                "- **Perfect Hero Framing:** frame the ENTIRE hero + diorama cleanly with ~15% sky margin above the tallest mast/spire (NEVER clip tops or edges in Panel 1!).\n"
                "- **Watertight Closed Geometry:** every hull, roof, island, and frame must meet cleanly at exact joints (NO chopsticks/bars poking past corners, NO hollow open bows, NO backface culling, NO overhanging floating boxes).\n"
                "- **Zero Intersections:** verify Three.js rotation signs (`-Math.PI/2` vs `+Math.PI/2`) so sails/jibs/wings/props sit cleanly with visible air gaps and zero clipping.\n"
                "- **Sculpted Detail & Rich PBR:** curved multi-station hull/roofs, procedural CanvasTexture PBR maps (albedo + bump), warm emissive lanterns/windows, living animated water/particles, and dramatic Day/Sunset/Storm-or-Night presets.\n\n"
                "Output ONLY the complete, self-contained HTML5 document (`<!DOCTYPE html>...</html>`) with ZERO syntax errors.\n\n"
                f"Previous build to dramatically elevate:\n```html\n{cur_html}\n```"
            )
            fix_sys = "You are a master 3D Three.js architectural artist. Output ONLY a single complete, valid self-contained HTML5 document from <!DOCTYPE html> to </html>."
            fix_max_tok = 28672
        else:
            fix_text = (
                "You are repairing concrete 3D geometry & orientation defects detected by a 4-angle camera audit "
                "and deterministic Three.js mesh inspector.\n\n"
                f"User request:\n{prompt[:1600]}\n\n"
                f"Detected defects to fix NOW:\n{issues_bullet}\n\n"
                "CRITICAL 3D RULES:\n"
                "- Close every hull/shell completely (taper prow smoothly to width=0 at bow/stern OR use outward-facing caps; NEVER leave an open hollow bow!).\n"
                "- Check Three.js Y-rotation signs carefully: rotating +X by +Math.PI/2 points toward -Z (backward!), whereas -Math.PI/2 points toward +Z (forward!). Never let sails/jibs clip into masts or other sails.\n"
                "- Preserve ALL existing detail, presets, shaders, and animation — apply ONLY targeted SEARCH/REPLACE blocks.\n\n"
                "Return ONLY `<<<<<<< SEARCH / ======= / >>>>>>> REPLACE` blocks:\n\n"
                f"Current HTML:\n```html\n{cur_html}\n```"
            )
            fix_sys = "You are a principal Three.js geometry engineer. Return ONLY exact SEARCH/REPLACE blocks."
            fix_max_tok = 8192

        fix_content: list[dict[str, Any]] = [{"type": "text", "text": fix_text}]
        if sheet_b64:
            fix_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{sheet_b64}"}})
        if ref_data_url and use_full_museum_upgrade:
            fix_content.append({"type": "text", "text": "Target 2x2 architectural turnaround reference sheet:"})
            fix_content.append({"type": "image_url", "image_url": {"url": ref_data_url}})
        try:
            f_pl: dict[str, Any] = {
                "model": backend_model,
                "messages": [
                    {"role": "system", "content": fix_sys},
                    {"role": "user", "content": fix_content},
                ],
                "max_tokens": fix_max_tok,
                "temperature": 0.25 if use_full_museum_upgrade else 0.15,
                "x_apex_3d": True,
            }
            if not is_cloud:
                f_pl["reasoning_effort"] = "low"
                f_pl["thinking_token_budget"] = 3072 if use_full_museum_upgrade else 1024
            else:
                f_pl["reasoning_effort"] = "medium" if use_full_museum_upgrade else "low"
            f_resp = await backend_chat(f_pl)
            if isinstance(f_resp, dict) and isinstance(f_resp.get("usage"), dict):
                _add_swarm_usage(agg_usage, f_resp["usage"])
            patch_txt, _ = _extract_choice_text_and_finish(f_resp)
            if use_full_museum_upgrade:
                cand_full = _extract_html_artifact(patch_txt)
                if cand_full and "</html>" in cand_full.lower():
                    patched_html, n_app = cand_full, 1
                else:
                    patched_html, n_app = _apply_search_replace_blocks(cur_html, patch_txt)
            else:
                patched_html, n_app = _apply_search_replace_blocks(cur_html, patch_txt)
            if n_app > 0 and patched_html != cur_html:
                ok_p, _, _ = await asyncio.to_thread(validate_web_artifact, patched_html, "index.html")
                if not ok_p:
                    break
                # Monotonic runtime gate: never accept a patch that introduces new JS page/console errors or blank canvas
                verify_r = await visual_judge.render_artifact_preview(patched_html, kind="web_app", timeout_sec=10.0)
                if verify_r.ok and not verify_r.is_blank and len(verify_r.page_errors or []) <= len(audit.get("page_errors") or []):
                    cur_html = patched_html
                else:
                    history[-1]["patch_rejected_monotonic"] = list(verify_r.page_errors or [])
                    break
            else:
                break
        except Exception:
            break

    return {
        "html": best_html,
        "repaired": best_html != html_code,
        "rounds": history,
        "usage": agg_usage,
    }


# ---------------------------------------------------------------------------
# Path 1: Visual-Grounded Shared-Prefix Parallel Builders
# ---------------------------------------------------------------------------


def _load_web_craft_guidance(prompt: str, domain: str) -> str:
    """Lazily load model-level anti-AI-slop & typography/2.5D/3D craft guidance from `design_craft`."""
    try:
        from inkling_lab import design_craft  # noqa: PLC0415

        fn = getattr(design_craft, "build_web_craft_guidance", None)
        if callable(fn):
            guidance = str(fn(prompt, domain) or "").strip()
            if guidance:
                return guidance
    except Exception:
        pass
    return (
        "[DESIGN & VISUAL CRAFT] (DEFAULT DIRECTION — USER CONSTRAINTS ALWAYS OVERRIDE)\n"
        "- Typography & Tokens: pair intentional display/body/mono font stacks (`tabular-nums` on metrics) "
        "with a 4-layer surface token palette and 1 budgeted accent.\n"
        "- Anti-AI-Slop Rules: NEVER output identical dark-navy rounded-pill header bars, purple-blue SaaS gradients, "
        "emoji-as-icons, fake KPIs, overlapping HUD/controls, or `ctx.arc` stick-figure programmer art."
    )


_FOCUSED_3D_APP_RE = re.compile(
    r"\b(rubik|cube\s+puzzle|voxel|microcraft|minecraft|block\s+world|fps|first[- ]person|"
    r"chess|tetris|molecule|physics|pendulum|fractal|shader|raymarch|"
    r"calculator|cad|mesh\s+viewer|3d\s+plot|visualizer)\b",
    re.IGNORECASE,
)


def _is_focused_3d_app(prompt: str) -> bool:
    return bool(_FOCUSED_3D_APP_RE.search(prompt or ""))


def _build_path1_system_contract(contract: str, domain: str, level: str, prompt: str = "") -> str:
    base = (contract or "You are a principal creative technologist, graphics programmer, and UI/UX engineer.").strip()
    checklist = DOMAIN_CONTRACTS.get(domain, DOMAIN_CONTRACTS["interactive_app"])
    craft_guidance = _load_web_craft_guidance(prompt, domain)
    if domain == "3d_scene" and _is_focused_3d_app(prompt):
        scope_note = (
            "Build a crisp, clean, 60-FPS interactive Three.js r187 ESM application dedicated STRICTLY to the exact 3D subject requested by the user "
            "(ZERO extraneous museum dioramas, wooden pillars, pedestals, bookshelves, stone walls, rain overlays, or unrelated props obstructing the subject!). "
            "PERFORMANCE & STABILITY RULES: "
            "(1) For voxel/block/grid worlds, render blocks with `THREE.InstancedMesh` or merged chunked BufferGeometry (NEVER thousands of separate `THREE.Mesh` objects that drop FPS below 30!). "
            "(2) Always wrap `requestPointerLock()` in `try { ... } catch (e) {}`, expose `window.__APEX_3D__`, and keep OrbitControls / click-drag camera working cleanly with ZERO console or page errors in headless/file:// browsers. "
            "(3) Frame the hero subject cleanly centered in clear, crisp sunlit/studio visibility (NO default rain/snow streaks obscuring the camera, and ZERO foreground walls/blocks within 6 units of the camera lens!), with sleek modern HUD controls in the user's prompt language and complete closing `</script></body></html>`."
        )
    elif domain == "3d_scene":
        scope_note = (
            "Build an extraordinary, museum-exhibition-grade (~900-1,350 line) self-contained Three.js r187 ESM PBR 3D diorama organized into clean modular functions "
            "(`createProceduralTextures`, `createSkyDomeAndIBL`, `buildHeroSculptedAssembly`, `buildEnvironmentAndEcosystem`, `setupPresetsAndAnimation`). "
            "MANDATORY MUSEUM-GRADE 3D CRAFT INVARIANTS (100% UNIVERSAL): "
            "(1) ATMOSPHERIC GLSL SKY DOME & ROOMENVIRONMENT IBL: NEVER leave `scene.background` as a flat monochrome color — build a custom `THREE.ShaderMaterial` (`BackSide` SphereGeometry) vertical gradient sky dome with soft sun/moon disc & halo, horizon haze, and subtle night stars/storm-cloud darkening that smoothly `.lerp()`s across presets, paired with `RoomEnvironment` PMREM IBL, `ACESFilmicToneMapping`, and `PCFSoftShadowMap`. "
            "(2) 3-5 HIGH-RES PROCEDURAL PBR TEXTURES: synthesize bespoke 512x512 `THREE.CanvasTexture` suites (`map` + `bumpMap` + `roughnessMap`) for primary structural surfaces, secondary facade/fabric/roof/metal details, and ground/terrain substrates, plus warm emissive focal lights (`PointLight` + emissive glazing/lanterns/beacons) that glow dramatically in Dusk/Night/Storm presets. "
            "(3) SCULPTED WATERTIGHT GEOMETRY & LUSH ORGANIC CLUSTERS (ZERO PRIMITIVE LOLLIPOPS): sculpt the hero from clean watertight parametric geometries (`LatheGeometry`, `ExtrudeGeometry` rotated `rotation.x = -Math.PI / 2` for horizontal gears/plates, `TubeGeometry`, subdivided curved `PlaneGeometry`, outward-wound `BufferGeometry` with `DoubleSide` safety on thin curved shells — NEVER slice the hero with `clippingPlanes`!). NEVER represent organic foliage, canopies, reefs, corals, cliffs, or clouds as bare smooth spheres or plain cones — build dense multi-scale `InstancedMesh` or layered perturbed clusters (40-180 varied forms) and ALWAYS attach a soft radial-gradient `CanvasTexture` to `PointsMaterial` (never square dots!). "
            "(4) EXACT COORDINATES & FLUSH ATTACHMENTS: unify axes (`+Z` forward, `+X` width, `+Y` up); seat every grounded/floating/buoyant assembly at exact Y-coordinates so zero parts sink, float disconnected, or penetrate neighboring geometry; keep the camera sightline corridor unobstructed. "
            "(5) MATHEMATICAL `THREE.Box3` AUTO-FRAMING CAMERA (`frameHero`) & TELEMETRY HOOK: after assembling `heroGroup` (excluding sky dome and distant outer clouds/stars), project all 8 corners of `new THREE.Box3().setFromObject(heroGroup)` to position `camera` + `controls.target` so ~12-15% breathing margin surrounds EVERY edge on frame 1 (zero clipped tops or bottoms), and expose `window.__APEX_3D__ = { scene, camera, renderer, controls, heroGroup, setPreset }`. "
            "(6) CONTINUOUS LIVING PHYSICS & DRAMATIC LOCALIZED PRESETS: displace animated fluid/water `PlaneGeometry` vertices every frame (`pos.needsUpdate = true; computeVertexNormals()`), drive continuous ambient life/particles/sway/weather, smoothly `.lerp()` 10+ sky/fog/light/emissive/motion channels across dramatically distinct atmosphere presets controlled by semantic `<button>` elements written in the exact prompt language inside a razor-minimal corner HUD (>=88% open viewport), and close cleanly through `</script></body></html>`."
        )
    elif str(level).lower() == "fast":
        scope_note = "Write clean, modular CSS and JS (~400-700 lines) that completes cleanly through </html> without truncating."
    else:
        scope_note = (
            "Think carefully through architecture, state invariants, physics, and visual hierarchy before coding. "
            "Build with full geometric, visual, physics, and interactive polish — do NOT artificially compress detail — "
            "while ensuring the ENTIRE file completes cleanly through </html> without truncating."
        )
    return (
        f"{base}\n\n"
        f"{checklist}\n\n"
        f"{craft_guidance}\n\n"
        "Deliver ONE complete, self-contained, production-quality HTML5 file (inline <style> and <script>). "
        "Always define `.hidden { display: none !important; }` so hidden modals/overlays never block interaction. "
        f"{scope_note} "
        "Zero placeholders, zero TODOs, zero broken links. Output ONLY the HTML5 document."
    )

def _parse_path1_blueprint(raw_text: str, prompt: str, domain: str) -> dict[str, Any]:
    parsed = extract_json_object(raw_text)
    if isinstance(parsed, dict):
        blueprint = str(parsed.get("blueprint") or "").strip()
        visual_subject = str(parsed.get("visual_subject") or "").strip()
        palette = parsed.get("palette")
        if isinstance(palette, dict):
            palette_str = ", ".join(f"{k}:{v}" for k, v in palette.items())
        elif isinstance(palette, list):
            palette_str = ", ".join(str(x) for x in palette)
        else:
            palette_str = str(palette or "").strip()
        raw_elems = parsed.get("key_elements")
        key_elements = (
            [str(x).strip() for x in raw_elems if str(x).strip()][:10]
            if isinstance(raw_elems, list)
            else []
        )
        if blueprint:
            return {
                "blueprint": blueprint,
                "visual_subject": visual_subject or prompt[:360].strip(),
                "palette": palette_str or "deep slate neutral elevation scale + vibrant signature accent",
                "key_elements": key_elements,
            }

    fallback_bp = strip_thinking_tags(raw_text or "").strip()[:3600]
    if not fallback_bp:
        fallback_bp = (
            f"Domain: {domain}. Build a complete, responsive, self-contained HTML5 implementation fulfilling: "
            f"{prompt[:600].strip()}"
        )
    return {
        "blueprint": fallback_bp,
        "visual_subject": prompt[:360].strip(),
        "palette": "deep slate neutral elevation scale + vibrant signature accent",
        "key_elements": [],
    }



def _merge_html_continuation(best_partial: str, cont_raw: str) -> str:
    """Merge an HTML truncation continuation safely without double-document corruption or tail overlap."""
    partial = (best_partial or "").rstrip()
    cont = (cont_raw or "").strip()
    if not cont:
        return partial
    cont_clean = re.sub(r"^```(?:html|javascript|js)?\s*\n", "", cont, flags=re.IGNORECASE)
    cont_clean = re.sub(r"\n```\s*$", "", cont_clean).strip()
    low = cont_clean.lower()
    # If the model ignored continuation instructions and returned a full self-contained HTML doc, use it directly!
    if ("<!doctype html" in low or low.startswith("<html")) and "</html>" in low:
        return cont_clean
    # Deduplicate overlapping boundary lines when the model repeats the last 1..12 lines of `best_partial`
    p_lines = partial.splitlines()
    c_lines = cont_clean.splitlines()
    max_ov = min(12, len(p_lines), len(c_lines))
    overlap = 0
    for k in range(max_ov, 0, -1):
        if [x.strip() for x in p_lines[-k:]] == [x.strip() for x in c_lines[:k]]:
            overlap = k
            break
    if overlap > 0:
        cont_clean = "\n".join(c_lines[overlap:])
    sep = "\n" if (cont_clean and not partial.endswith("\n") and (overlap > 0 or partial.endswith((";", "}", ">")))) else ""
    return partial + sep + cont_clean


async def run_path1_visual_grounded(
    backend_chat: Any,
    backend_model: str,
    prompt: str,
    contract: str = "",
    ref_generator: Any = None,
    level: str = "deep",
    on_progress: Any = None,
    *,
    backend_url: str | None = None,
    fast_backend_chat: Any = None,
    specialist_backend_chat: Any = None,
    fast_backend_model: str | None = None,
    specialist_backend_model: str | None = None,
    vision_backend_chat: Any = None,
) -> dict[str, Any]:
    """Path 1: Deliberate Spatial/System Blueprint + Optional FLUX Concept Sheet + Heterogeneous Parallel Builders."""
    t0 = time.perf_counter()
    agg_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    norm_level = str(level or "deep").strip().lower()
    domain = classify_web_domain(prompt)
    craft_guidance = _load_web_craft_guidance(prompt, domain)
    _is_cloud_v4 = any(h in str(backend_model or "").lower() for h in ("muse", "beam-", "deepseek", "kimi"))

    # Step 1: Deliberate Spatial / Architectural Blueprint
    t_bp0 = time.perf_counter()
    await _emit_progress(
        on_progress,
        f"[ApexSwarm · Path 1 Deliberate] Reasoning over {domain} spatial architecture & material blueprint...\n",
    )
    if domain == "3d_scene":
        bp_sys_prompt = (
            "You are a master 3D technical art director & CAD/Three.js spatial architect. "
            "Think carefully about exact 3D coordinate axes, sculptural curvature, waterline/altitude grounding, sub-part articulation, "
            "subject-faithful environment props (ZERO unrequested houses, walls, or rain streaks!), procedural PBR textures, and ultra-minimal HUD (>=90% open viewport). "
            "Produce ONLY a JSON object with exact keys:\n"
            '{"blueprint": "<350-550 word spatial 3D scene graph specification strictly faithful to the user request: (1) Coordinate frame (+Z=forward, +Y=up) with exact physical vertical grounding matching the requested medium (liquid surface at y=0 for buoyant scenes, suspended closed underside for airborne/floating scenes, flush terrain contact for ground scenes); (2) Sculpted Hero assembly breakdown (>=22 named curved/articulated sub-meshes built from clean parametric Three.js r187 geometries — subdivided PlaneGeometry, LatheGeometry, ExtrudeGeometry, TubeGeometry — NEVER crude boxy slabs, destructive clippingPlanes on the hero, or fragile hand-indexed triangle soups, with exact dimensions & x,y,z offsets); (3) Strictly requested environment & secondary props ONLY (zero unrequested buildings, walls, or weather overlays); (4) Procedural CanvasTexture PBR maps (albedo+bump+roughness) + RoomEnvironment PMREMGenerator IBL + 8-corner Box3 frameHero leaving ~15% breathing margin + razor-minimal localized corner HUD>", '
            '"visual_subject": "<vivid 2-sentence art direction strictly matching the requested 3D hero, setting, silhouette, and PBR materials>", '
            '"palette": "<authentic multi-material hex colors for sky, water/clouds, stone/timber, accent/lacquer, foliage/reef, minimal HUD>", '
            '"key_elements": ["<sculpted hero centerpiece>", "<waterline/floating-island base>", "<requested secondary structures>", "<organic vegetation/reef/particles>", "<minimal lighting presets>"]}'
        )

    else:
        bp_sys_prompt = (
            "You are a principal graphics & interactive systems director. "
            "Think carefully through all user mechanics, state invariants, physics, and UI layout. "
            "Produce ONLY a JSON object with exact keys:\n"
            '{"blueprint": "<220-380 word concrete architecture: modules, state & custom mechanics, physics/rendering, HUD layout, and edge-case guards>", '
            '"visual_subject": "<vivid 1-2 sentence visual art direction prompt describing the hero subject, proportions, silhouette, and materials>", '
            '"palette": "<hex color palette for background, surface, primary accent, secondary accent, text>", '
            '"key_elements": ["<element 1>", "<element 2>", "<element 3>", "<element 4>"]}'
        )

    bp_payload: dict[str, Any] = {
        "model": backend_model,
        "messages": [
            {"role": "system", "content": bp_sys_prompt},
            {
                "role": "user",
                "content": (
                    f"Domain: {domain}\n{DOMAIN_CONTRACTS[domain]}\n\n"
                    f"{craft_guidance}\n\nUser Request:\n{prompt[:8000]}"
                ),
            },
        ],
        "max_tokens": 4096 if _is_cloud_v4 else 1600,
        "temperature": 0.25,
        "reasoning_effort": "medium" if _is_cloud_v4 else "low",
        "x_apex_think": bool(_is_cloud_v4),
        "x_apex_3d": bool(domain == "3d_scene" and (not _is_cloud_v4 or norm_level != "balanced")),
    }
    bp_resp: dict[str, Any] = {}
    if not _is_cloud_v4 and fast_backend_chat is not None:
        try:
            fast_pl = dict(bp_payload)
            fast_pl["enable_thinking"] = False
            bp_resp = await fast_backend_chat(fast_pl)
        except Exception:
            bp_resp = {}
    if not _extract_choice_text_and_finish(bp_resp)[0]:
        try:
            bp_resp = await backend_chat(bp_payload)
        except Exception:
            bp_resp = {}
    if isinstance(bp_resp, dict) and isinstance(bp_resp.get("usage"), dict):
        _add_swarm_usage(agg_usage, bp_resp["usage"])
    bp_raw, _ = _extract_choice_text_and_finish(bp_resp)
    bp_spec = _parse_path1_blueprint(bp_raw, prompt, domain)
    bp_sec = round(time.perf_counter() - t_bp0, 3)

    # Step 2: Optional FLUX 2x2 Visual Concept Reference Sheet
    t_ref0 = time.perf_counter()
    ref_asset: Any = None
    ref_data_url = ""
    # P0-1 / P1-3: On cloud stacks, skip mflux in balanced (<30s) tier so cold-starts never blow the fast budget;
    # enable 2x2 technical turnaround sheet automatically in Pro (deep) & Ultra for 3d_scene.
    want_ref_sheet = ref_generator is not None and (
        bool(os.environ.get("PYTEST_CURRENT_TEST"))
        or (domain == "3d_scene" and (not _is_cloud_v4 or norm_level in ("deep", "ultra")))
        or (
            not _is_cloud_v4
            and (
                domain != "interactive_app"
                or os.environ.get("APEX_INTERACTIVE_REF_SHEET", "0").strip().lower() in ("1", "true", "yes")
            )
        )
        or os.environ.get("APEX_WEB_REF_SHEET", "0").strip().lower() in ("1", "true", "yes")
    )
    if want_ref_sheet:
        await _emit_progress(
            on_progress,
            f"[ApexSwarm · Path 1 Visual-Grounded] Synthesizing visual reference sheet for '{bp_spec['visual_subject'][:72]}'...\n",
        )
        ref_asset = await _call_generate_concept_sheet(
            ref_generator,
            bp_spec["visual_subject"],
            domain=domain,
            palette_hint=bp_spec["palette"],
        )
        ref_data_url = _extract_asset_data_url(ref_asset)
        if not ref_data_url:
            ref_asset = None
        if hasattr(ref_generator, "aclose") and os.environ.get("APEX_FLUX_RELEASE_AFTER_GEN", "1").strip().lower() not in ("0", "false", "no"):
            try:
                await ref_generator.aclose()
            except Exception:
                pass
    ref_sec = round(time.perf_counter() - t_ref0, 3)

    # Step 3: Parallel Cohesive Builders with Deliberate Reasoning & Heterogeneous V4 Diversity
    t_build0 = time.perf_counter()
    n_lanes = 3 if (norm_level == "ultra" or (domain == "3d_scene" and norm_level == "deep" and specialist_backend_chat is not None)) else 2
    shared_sys = _build_path1_system_contract(contract, domain, norm_level, prompt=prompt)

    bp_lines = [bp_spec["blueprint"], f"Palette: {bp_spec['palette']}"]
    if bp_spec["key_elements"]:
        bp_lines.append("Key Elements: " + ", ".join(bp_spec["key_elements"]))
    shared_blueprint_text = "\n".join(bp_lines)

    vision_grounding_instruction = (
        "\n\n[VISUAL REFERENCE GROUNDING]\n"
        "Use the attached visual concept reference sheet to match the overall proportions, silhouette, "
        "color harmony, material richness, and key architectural/game elements faithfully."
    )

    max_tok_lane = 32768 if (_is_cloud_v4 or domain == "3d_scene") else (20480 if norm_level in ("deep", "ultra") else 16384)
    if _is_cloud_v4:
        if norm_level == "ultra":
            lane_efforts = ("high", "medium", "high")
        elif norm_level == "deep":
            lane_efforts = ("medium", "medium", "medium")
        else:
            lane_efforts = ("low", "low", "low")
    elif domain == "3d_scene":
        # Low reasoning effort + 4K think cap leaves 28K+ pure tokens for 1,000-1,600 lines of sculpted PBR code (no 15K thinking starvation!)
        lane_efforts = ("low", "none", "low")
    else:
        lane_efforts = ("low", "low", "low") if norm_level in ("deep", "ultra") else ("minimal", "low", "low")
    lane_temps = (0.35, 0.48, 0.58)
    _fm_str = str(fast_backend_model or "")
    _is_qwen4_fast = "qwen4" in _fm_str.lower()
    _text_only_hints = ("beam-", "deepseek-v4-pro", "ornith-", "qwen3-8-27b", "clover", "codestral", "devstral")
    _primary_is_text_only = any(h in str(backend_model or "").lower() for h in _text_only_hints)
    _spec_supports_vision = bool(
        specialist_backend_chat is not None
        and specialist_backend_model
        and not any(h in str(specialist_backend_model or "").lower() for h in _text_only_hints)
    )
    _can_hetero_fast = bool(
        fast_backend_chat is not None
        and (_is_cloud_v4 or (domain == "3d_scene" and _is_qwen4_fast))
        and not re.search(r"(?:-[0-4]b\b|qwen3\.?5-4b)", _fm_str, re.I)
    )

    await _emit_progress(
        on_progress,
        f"[ApexSwarm · Path 1 Deliberate V4] Launching {n_lanes} parallel thinking builders (effort={lane_efforts[0]}, hetero_v4={_can_hetero_fast})...\n",
    )

    from inkling_lab import fast_completions

    # For 3d_scene, skip the ~320-450 line fast-lane truncation so Inkling+Vision & Qwen4 build rich 850-1450 line PBR scenes
    use_fast_lane = (
        bool(backend_url and str(backend_url).strip())
        and fast_completions.is_inkling_model(backend_model)
        and domain != "3d_scene"
        and not os.environ.get("PYTEST_CURRENT_TEST")
    )

    def _make_lane_coro(lane_idx: int):
        directive = _PATH1_DESIGN_SCHOOLS[lane_idx % len(_PATH1_DESIGN_SCHOOLS)]
        text_messages = build_shared_prefix_web_messages(
            shared_sys,
            prompt,
            shared_blueprint_text,
            directive,
        )
        # Asymmetric fast plan-injected /v1/completions for non-vision local Inkling lanes only
        if use_fast_lane and (not ref_data_url or lane_idx == 0):
            injected_plan = (
                f"Execute self-contained HTML5/CSS3/SVG/JS implementation ({directive}).\n"
                f"{shared_blueprint_text[:1500]}\n"
                "Keep the complete document crisp and self-contained at ~320-450 lines so every <script>, </body>, and </html> tag closes cleanly; give any sticky header a solid opaque background + z-index: 30."
            )
            return fast_completions.plan_injected_code_completion(
                backend_url=backend_url,
                backend_chat=backend_chat,
                model=backend_model,
                system=str(text_messages[0]["content"]),
                user=str(text_messages[1]["content"]),
                injected_plan=injected_plan,
                code_fence_lang="html",
                max_tokens=11264,
                temperature=lane_temps[lane_idx % len(lane_temps)],
                timeout_sec=135.0,
            )
        _lane_gets_vision = bool(
            ref_data_url
            and (
                (lane_idx == 0 and not _primary_is_text_only)
                or (lane_idx == 1 and _can_hetero_fast)
                or (lane_idx == 2 and _spec_supports_vision)
            )
        )
        if _lane_gets_vision:
            base_msgs = build_shared_prefix_web_messages(
                shared_sys,
                prompt,
                shared_blueprint_text,
                "",
            )
            shared_user_prefix = base_msgs[1]["content"] + vision_grounding_instruction
            messages: list[dict[str, Any]] = [
                base_msgs[0],
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": shared_user_prefix},
                        {"type": "image_url", "image_url": {"url": ref_data_url}},
                        {"type": "text", "text": f"{DESIGN_SCHOOL_MARKER}{directive}"},
                    ],
                },
            ]
        else:
            messages = text_messages
        lane_payload: dict[str, Any] = {
            "model": (fast_backend_model or backend_model) if (lane_idx == 1 and _can_hetero_fast) else backend_model,
            "messages": messages,
            "max_tokens": max_tok_lane,
            "temperature": lane_temps[lane_idx % len(lane_temps)],
            "reasoning_effort": lane_efforts[lane_idx % len(lane_efforts)],
            "x_apex_think": bool(_is_cloud_v4),
            "x_apex_3d": bool(domain == "3d_scene" and (not _is_cloud_v4 or norm_level != "balanced")),
        }
        if lane_idx == 1 and _can_hetero_fast and fast_backend_chat is not None:
            if _is_qwen4_fast:
                # Official Qwen4 non-thinking sampling + language-only text messages (no image_url)
                lane_payload["messages"] = text_messages
                lane_payload["reasoning_effort"] = "none"
                lane_payload["enable_thinking"] = False
                lane_payload["chat_template_kwargs"] = {"enable_thinking": False}
                lane_payload["top_p"] = 0.80
                lane_payload["top_k"] = 20
                lane_payload["presence_penalty"] = 1.5
                lane_payload["temperature"] = 0.7
            return fast_backend_chat(lane_payload)
        if domain == "3d_scene" and not _is_cloud_v4 and lane_idx == 0:
            lane_payload["thinking_token_budget"] = 4096
        if lane_idx == 2 and specialist_backend_chat is not None:
            if domain == "3d_scene":
                lane_payload["messages"] = text_messages
                lane_payload["max_tokens"] = 20480
                lane_payload["reasoning_effort"] = "none"
                lane_payload["enable_thinking"] = False
                lane_payload["chat_template_kwargs"] = {"enable_thinking": False}
            return specialist_backend_chat(lane_payload)
        return backend_chat(lane_payload)

    if use_fast_lane:
        def _is_valid_html_resp(_sid: str, _vidx: int, resp_obj: Any) -> bool:
            if not isinstance(resp_obj, dict):
                return False
            txt_c, _ = _extract_choice_text_and_finish(resp_obj)
            h_c = _extract_html_artifact(txt_c)
            if not h_c or "</html>" not in h_c.lower():
                return False
            ok_h, _, _ = validate_web_artifact(h_c, "index.html")
            return bool(ok_h)

        q_items = await fast_completions.gather_slots_with_quorum(
            [("html", i, _make_lane_coro(i)) for i in range(n_lanes)],
            validator_fn=_is_valid_html_resp,
            grace_sec=12.0,
        )
        raw_lane_outs = [r for _sid, _vidx, r in q_items]
    else:
        _lane_timeout = (260.0 if norm_level == "ultra" else (240.0 if norm_level == "deep" else 95.0)) if (_is_cloud_v4 and domain == "3d_scene") else (320.0 if domain == "3d_scene" else (170.0 if norm_level == "ultra" else 115.0))
        # Zero-GPU-Contention on local Apple Silicon: heterogeneous multi-engine 3d_scene lanes run sequentially
        # so each engine (Inkling / Qwen4 / Qwen3.8-27B) gets 100% of the Metal bandwidth instead of 6x thrashing.
        if (not _is_cloud_v4) and domain == "3d_scene" and (_can_hetero_fast or specialist_backend_chat is not None):
            raw_lane_outs = []
            for i in range(n_lanes):
                try:
                    res_i = await asyncio.wait_for(_make_lane_coro(i), timeout=_lane_timeout)
                except Exception as exc_i:
                    res_i = exc_i
                raw_lane_outs.append(res_i)
        else:
            raw_lane_outs = await asyncio.gather(
                *(asyncio.wait_for(_make_lane_coro(i), timeout=_lane_timeout) for i in range(n_lanes)),
                return_exceptions=True,
            )
    build_sec = round(time.perf_counter() - t_build0, 3)

    # Step 4: Validate candidates, auto-complete if truncated, and select winner via `visual_judge`
    scored: list[tuple[bool, bool, float, int, str]] = []
    for out in raw_lane_outs:
        if not isinstance(out, dict):
            continue
        if isinstance(out.get("usage"), dict):
            _add_swarm_usage(agg_usage, out["usage"])
        raw_txt, fin = _extract_choice_text_and_finish(out)
        if not raw_txt:
            continue
        html_cand = _extract_html_artifact(raw_txt)
        if not html_cand:
            continue
        ok, _errs, bonus = await asyncio.to_thread(validate_web_artifact, html_cand, "index.html")
        is_complete = ("</html>" in html_cand.lower()) and (fin == "stop" or ok)
        scored.append((ok, is_complete, bonus, len(html_cand), html_cand))

    auto_completed = False
    valid_pool = [s for s in scored if s[0] and s[1]]

    if not valid_pool and scored:
        scored.sort(key=lambda s: (s[0], s[2], s[3]), reverse=True)
        best_partial = scored[0][4].rstrip()
        if "</html>" not in best_partial.lower():
            await _emit_progress(
                on_progress,
                "[ApexSwarm · Path 1 Visual-Grounded] Auto-completing truncated HTML candidate...\n",
            )
            tail_window = (
                best_partial[:4000] + "\n<!-- ... -->\n" + best_partial[-18000:]
                if len(best_partial) > 22000
                else best_partial
            )
            cont_msgs = [
                {
                    "role": "system",
                    "content": (
                        "You are completing a truncated self-contained HTML5 file. "
                        "Output ONLY the exact remaining lines to append directly after the last line "
                        "so the JavaScript/CSS/HTML is 100% valid and closes cleanly with </script></body></html>. "
                        "Do not repeat earlier code or wrap in markdown fences."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Original request:\n{prompt[:4000]}\n\n"
                        f"Truncated HTML file (continue seamlessly from the exact final character):\n{tail_window}"
                    ),
                },
            ]
            use_spec_cont = specialist_backend_chat is not None
            cont_payload: dict[str, Any] = {
                "model": backend_model,
                "messages": cont_msgs,
                "max_tokens": 8192,
                "temperature": 0.2,
            }
            if use_spec_cont:
                cont_payload["reasoning_effort"] = "none"
                cont_payload["chat_template_kwargs"] = {"enable_thinking": False}
            else:
                # Never pass reasoning_effort="none" to Splash Inkling (ignored -> unbounded thinking burn)
                cont_payload["reasoning_effort"] = "minimal"
                cont_payload["thinking_token_budget"] = 128
            try:
                cont_resp = await (specialist_backend_chat(cont_payload) if use_spec_cont else backend_chat(cont_payload))
            except Exception:
                cont_resp = {}
            if isinstance(cont_resp, dict) and isinstance(cont_resp.get("usage"), dict):
                _add_swarm_usage(agg_usage, cont_resp["usage"])
            cont_txt, _ = _extract_choice_text_and_finish(cont_resp)
            merged_html = _merge_html_continuation(best_partial, cont_txt)
            ok_m, _errs_m, bonus_m = await asyncio.to_thread(validate_web_artifact, merged_html, "index.html")
            auto_completed = True
            if ok_m and "</html>" in merged_html.lower():
                valid_pool.append((True, True, bonus_m, len(merged_html), merged_html))
            else:
                scored.insert(0, (ok_m, "</html>" in merged_html.lower(), bonus_m, len(merged_html), merged_html))
                # Clean-room specialist rescue if continuation still failed to close/validate
                if specialist_backend_chat is not None:
                    try:
                        rescue_msgs = build_shared_prefix_web_messages(
                            shared_sys,
                            prompt,
                            shared_blueprint_text,
                            "Write a crisp, complete ~300-420 line single-file HTML5/CSS3/JS app that closes cleanly through </script></body></html> with zero truncation.",
                        )
                        rescue_resp = await specialist_backend_chat(
                            {
                                "model": backend_model,
                                "messages": rescue_msgs,
                                "max_tokens": 11264,
                                "temperature": 0.2,
                                "reasoning_effort": "none",
                                "chat_template_kwargs": {"enable_thinking": False},
                            }
                        )
                        if isinstance(rescue_resp, dict) and isinstance(rescue_resp.get("usage"), dict):
                            _add_swarm_usage(agg_usage, rescue_resp["usage"])
                        r_txt, _ = _extract_choice_text_and_finish(rescue_resp)
                        r_html = _extract_html_artifact(r_txt)
                        if r_html and "</html>" in r_html.lower():
                            ok_sp, _, bonus_sp = await asyncio.to_thread(validate_web_artifact, r_html, "index.html")
                            if ok_sp:
                                valid_pool.append((True, True, bonus_sp, len(r_html), r_html))
                            else:
                                scored.insert(0, (False, True, bonus_sp, len(r_html), r_html))
                    except Exception:
                        pass
        else:
            _, errs_p, _ = await asyncio.to_thread(validate_web_artifact, best_partial, "index.html")
            repaired_html, rep_u, did_rep = await surgical_search_replace_fix(
                backend_chat, backend_model, best_partial, prompt, errs_p
            )
            _add_swarm_usage(agg_usage, rep_u)
            if did_rep:
                ok_r, _, bonus_r = await asyncio.to_thread(validate_web_artifact, repaired_html, "index.html")
                if ok_r:
                    valid_pool.append((True, True, bonus_r, len(repaired_html), repaired_html))

    t_judge0 = time.perf_counter()
    judge_method = "structural_bonus"
    candidates_ordered: list[str] = []
    pool_to_rank = valid_pool if valid_pool else scored
    pool_to_rank.sort(key=lambda s: (s[0], s[1], s[2], s[3]), reverse=True)
    for item in pool_to_rank:
        if item[4] not in candidates_ordered:
            candidates_ordered.append(item[4])

    best_html = candidates_ordered[0] if candidates_ordered else ""
    vis_enabled = os.environ.get("APEX_VISUAL_JUDGE", "1").strip().lower() not in ("0", "false", "no")
    has_clean_visual_winner = False

    if len(candidates_ordered) >= 1 and vis_enabled:
        try:
            top_cands = candidates_ordered[:3]
            preview_timeout = 11.0 if domain == "3d_scene" else 6.0
            renders = await asyncio.gather(
                *(
                    visual_judge.render_artifact_preview(c, kind="web_app", timeout_sec=preview_timeout)
                    for c in top_cands
                )
            )
            valid_renders = [(c, r) for c, r in zip(top_cands, renders) if r.ok]
            def _is_real_render_err(msg: Any) -> bool:
                s = str(msg or "")
                return "audiocontext encountered an error" not in s.lower() and "webaudio renderer" not in s.lower()

            clean_renders = [
                (c, r)
                for c, r in valid_renders
                if (
                    not r.is_blank
                    and not any(_is_real_render_err(e) for e in (r.page_errors or []))
                    and not any(_is_real_render_err(e) for e in (r.console_errors or []))
                )
            ]
            has_clean_visual_winner = bool(clean_renders)
            # If at least one candidate rendered cleanly with zero runtime errors and non-blank canvas, discard broken/blank ones immediately!
            active_pool = clean_renders if clean_renders else [
                (c, r) for c, r in valid_renders if not r.is_blank
            ] or valid_renders

            if len(active_pool) == 1:
                best_html = active_pool[0][0]
                judge_method = "deterministic_visual_gate"
            elif len(active_pool) >= 2:
                champ_code, champ_render = active_pool[0]
                for chall_code, chall_render in active_pool[1:]:
                    vj = await visual_judge.visual_pairwise_judge(
                        backend_chat,
                        backend_model,
                        prompt,
                        {"code": champ_code, "render": champ_render, "kind": "web_app"},
                        {"code": chall_code, "render": chall_render, "kind": "web_app"},
                    )
                    if isinstance(vj.get("usage"), dict):
                        _add_swarm_usage(agg_usage, vj["usage"])
                    winner = vj.get("winner")
                    if winner == "B":
                        champ_code, champ_render = chall_code, chall_render
                    if winner in ("A", "B", "TIE"):
                        judge_method = str(vj.get("method") or "visual_judge")
                best_html = champ_code
        except Exception:
            judge_method = "structural_bonus"

    # Step 5: 4-Angle Multi-View + Deterministic Geometry QA for 3D scenes
    multiview_qa_stats: dict[str, Any] = {}
    mv_enabled = (
        domain == "3d_scene"
        and bool(best_html)
        and vis_enabled
        and not bool(os.environ.get("PYTEST_CURRENT_TEST"))
        and os.environ.get("APEX_3D_MULTIVIEW_QA", "1").strip().lower() not in ("0", "false", "no")
    )
    if mv_enabled:
        try:
            # P0-2: Pick the strongest Vision-capable model for 4-angle QA (prefer Muse-816B specialist in v4_turbo!)
            if _primary_is_text_only and _spec_supports_vision and specialist_backend_chat is not None:
                _qa_chat = specialist_backend_chat
                _qa_model = str(specialist_backend_model or backend_model)
            elif _primary_is_text_only and vision_backend_chat is not None:
                _qa_chat = vision_backend_chat
                _qa_model = str(fast_backend_model or backend_model)
            elif _primary_is_text_only and fast_backend_chat is not None:
                _qa_chat = fast_backend_chat
                _qa_model = str(fast_backend_model or backend_model)
            else:
                _qa_chat = backend_chat
                _qa_model = backend_model

            # P0-1 & P1-4: Tier-scaled 3D QA budgets (balanced=fast 0-token gate, deep=Pro 2R, ultra=3R)
            _env_rounds = os.environ.get("APEX_3D_MULTIVIEW_ROUNDS", "").strip()
            if norm_level == "ultra":
                _mv_rounds = int(_env_rounds) if _env_rounds else 3
                _mv_allow_up = True
                _mv_up_thr = 7
                _mv_hard_only = False
            elif norm_level == "deep":
                _mv_rounds = int(_env_rounds) if _env_rounds else 2
                _mv_allow_up = True
                _mv_up_thr = 6
                _mv_hard_only = False
            else:
                _mv_rounds = int(_env_rounds) if _env_rounds else 1
                _mv_allow_up = False
                _mv_up_thr = 0
                _mv_hard_only = True

            mv_res = await multiview_3d_audit_and_fix(
                best_html,
                prompt,
                _qa_chat,
                _qa_model,
                ref_data_url=ref_data_url,
                max_rounds=_mv_rounds,
                allow_full_museum_upgrade=_mv_allow_up,
                upgrade_score_threshold=_mv_up_thr,
                target_score=9,
                only_fix_hard_defects=_mv_hard_only,
                on_progress=on_progress,
            )
            if isinstance(mv_res.get("usage"), dict):
                _add_swarm_usage(agg_usage, mv_res["usage"])
            if mv_res.get("html"):
                best_html = str(mv_res["html"])
            _mv_rounds_list = mv_res.get("rounds") or []
            if _mv_rounds_list and not (_mv_rounds_list[-1].get("runtime_errors") or []):
                has_clean_visual_winner = True
            multiview_qa_stats = {
                "repaired": bool(mv_res.get("repaired")),
                "rounds": len(_mv_rounds_list),
                "qa_model": _qa_model,
                "tier": norm_level,
            }
        except Exception:
            pass

    judge_sec = round(time.perf_counter() - t_judge0, 3)

    return {
        "html": best_html,
        "domain": domain,
        "path": "path1_visual_grounded",
        "reference_assets": [ref_asset] if ref_asset is not None else [],
        "usage": agg_usage,
        "stats": {
            "wall_sec": round(time.perf_counter() - t0, 3),
            "blueprint_sec": bp_sec,
            "ref_sec": ref_sec,
            "build_sec": build_sec,
            "judge_sec": judge_sec,
            "n_lanes": n_lanes,
            "n_valid": len(valid_pool),
            "auto_completed": auto_completed,
            "judge_method": judge_method,
            "clean_visual_winner": has_clean_visual_winner,
            "playtest_verified": has_clean_visual_winner,
            "has_ref_image": bool(ref_data_url),
            "multiview_qa": multiview_qa_stats,
        },
    }


# ---------------------------------------------------------------------------
# Path 2: Contract-Driven 4-Way Parallel Specialist Subagents + Glue Assembler
# ---------------------------------------------------------------------------


def _default_sprite_roles(domain: str, title: str) -> list[dict[str, str]]:
    if domain != "game_2d":
        return []
    return [
        {"id": "hero", "desc": f"Primary player or active piece icon for {title}"},
        {"id": "hazard", "desc": f"Primary obstacle, enemy, or target sprite for {title}"},
        {"id": "pickup", "desc": f"Glowing bonus collectible or power-up emblem for {title}"},
    ]


def _normalize_contract_spec(raw_spec: Any, prompt: str, classified_domain: str) -> dict[str, Any]:
    """Normalize Architect output into a strict, complete `ContractSpec` dictionary."""
    spec = raw_spec if isinstance(raw_spec, dict) else {}

    raw_domain = str(spec.get("domain") or "").strip().lower()
    if classified_domain in ("3d_scene", "game_2d"):
        domain = classified_domain
    elif raw_domain in ("3d_scene", "game_2d", "interactive_app"):
        domain = raw_domain
    else:
        domain = classified_domain

    title = str(spec.get("title") or "").strip()[:80] or "Apex Interactive Experience"

    raw_pal = spec.get("palette") if isinstance(spec.get("palette"), dict) else {}
    palette = {
        "bg": str(raw_pal.get("bg") or "#0b0f19"),
        "surface": str(raw_pal.get("surface") or "#131b2e"),
        "accent": str(raw_pal.get("accent") or "#38bdf8"),
        "text": str(raw_pal.get("text") or "#f1f5f9"),
    }

    raw_canvas = str(spec.get("canvas_id") or "stage-canvas").strip()
    canvas_id = re.sub(r"[^a-zA-Z0-9_-]", "-", raw_canvas) or "stage-canvas"

    raw_huds = spec.get("hud_ids")
    hud_ids: list[str] = []
    if isinstance(raw_huds, list):
        for h in raw_huds:
            clean_h = re.sub(r"[^a-zA-Z0-9_-]", "-", str(h).strip())
            if clean_h and clean_h not in hud_ids:
                hud_ids.append(clean_h)
    if not hud_ids:
        hud_ids = ["score-val", "level-val", "status-overlay", "start-btn"]

    raw_roles = spec.get("sprite_roles")
    sprite_roles: list[dict[str, str]] = []
    if isinstance(raw_roles, list):
        for idx, item in enumerate(raw_roles[:6]):
            if isinstance(item, dict):
                r_id = re.sub(r"[^a-zA-Z0-9_]", "_", str(item.get("id") or f"sprite_{idx}").strip())
                r_desc = str(item.get("desc") or item.get("description") or r_id).strip()
                if r_id:
                    sprite_roles.append({"id": r_id, "desc": r_desc})
            elif isinstance(item, str) and item.strip():
                r_id = re.sub(r"[^a-zA-Z0-9_]", "_", item.strip().lower()[:24]) or f"sprite_{idx}"
                sprite_roles.append({"id": r_id, "desc": item.strip()})
    if not sprite_roles and domain == "game_2d":
        sprite_roles = _default_sprite_roles(domain, title)

    default_mode = "'playing'" if domain != "game_2d" else "'playing' (starts playable immediately; overlay optional/dismissible)"
    state_contract = str(spec.get("state_contract") or "").strip() or (
        f"window.ApexCore.createState(cfg) returns {{ mode: {default_mode}, width: 800, height: 600, time: 0, "
        "score: 0, level: 1, lives: 3, entities: [], particles: [], params: {}, events: [] }}; "
        "window.ApexCore.step(state, input, dt) mutates/returns state; "
        "window.ApexCore.dispatch(state, action) handles {type:'START'|'PAUSE'|'RESUME'|'RESTART'|'SET_PARAM'}; "
        "window.ApexCore.getMetrics(state) returns {score, level, lives, mode}."
    )
    render_contract = str(spec.get("render_contract") or "").strip() or (
        "window.ApexRender.init(canvas, assets, state) -> ctxObj; "
        "window.ApexRender.draw(ctxObj, state, assets, dt) renders background, entities/meshes, and particles "
        "(using procedural Canvas/THREE fallback geometry whenever an asset image is absent or still loading); "
        "window.ApexRender.resize(ctxObj, width, height, dpr)."
    )
    ui_contract = str(spec.get("ui_contract") or "").strip() or (
        f"Markup with #{canvas_id} and HUD IDs {hud_ids} + CSS with `.hidden {{ display: none !important; }}` + "
        "window.ApexUI = { bind(getState, dispatch, restart), update(state, metrics) } + "
        "window.ApexAudio = { play(eventName) }."
    )

    return {
        "title": title,
        "domain": domain,
        "palette": palette,
        "canvas_id": canvas_id,
        "hud_ids": hud_ids,
        "sprite_roles": sprite_roles,
        "state_contract": state_contract,
        "render_contract": render_contract,
        "ui_contract": ui_contract,
    }


def _parse_ui_specialist_output(raw_text: str, spec: dict[str, Any]) -> tuple[str, str, str]:
    """Extract `(ui_css, ui_html, ui_js)` from Agent 3 output (supports JSON, tagged HTML, or fenced blocks)."""
    clean = strip_thinking_tags(raw_text or "").strip()
    if not clean:
        return "", "", ""

    if clean.startswith("{") or "```json" in clean.lower():
        obj = extract_json_object(clean)
        if isinstance(obj, dict) and any(k in obj for k in ("css", "html", "js", "script", "style")):
            css_part = str(obj.get("css") or obj.get("style") or "").strip()
            html_part = str(obj.get("html") or obj.get("markup") or "").strip()
            js_part = _extract_js_module_code(str(obj.get("js") or obj.get("script") or ""))
            css_part = re.sub(r"</?style\b[^>]*>", "", css_part, flags=re.IGNORECASE).strip()
            return css_part, html_part, js_part

    outer_html = re.findall(r"```(?:html)?\s*\n(.*?)```", clean, flags=re.IGNORECASE | re.DOTALL)
    working = "\n".join(outer_html) if outer_html and ("<style" in "\n".join(outer_html).lower() or "<div" in "\n".join(outer_html).lower()) else clean

    styles = re.findall(r"<style\b[^>]*>(.*?)</style\s*>", working, flags=re.IGNORECASE | re.DOTALL)
    scripts = re.findall(r"<script\b[^>]*>(.*?)</script\s*>", working, flags=re.IGNORECASE | re.DOTALL)

    css_text = "\n\n".join(s.strip() for s in styles if s.strip())
    if not css_text:
        css_fences = re.findall(r"```css\s*\n(.*?)```", clean, flags=re.IGNORECASE | re.DOTALL)
        css_text = "\n\n".join(s.strip() for s in css_fences if s.strip())

    js_raw = "\n\n".join(s.strip() for s in scripts if s.strip())
    if not js_raw:
        js_fences = re.findall(r"```(?:javascript|js)\s*\n(.*?)```", clean, flags=re.IGNORECASE | re.DOTALL)
        js_raw = "\n\n".join(s.strip() for s in js_fences if s.strip())
    js_text = _extract_js_module_code(js_raw)

    markup = re.sub(r"<style\b[^>]*>.*?</style\s*>", "", working, flags=re.IGNORECASE | re.DOTALL)
    markup = re.sub(r"<script\b[^>]*>.*?</script\s*>", "", markup, flags=re.IGNORECASE | re.DOTALL)
    markup = re.sub(r"```[a-zA-Z0-9_-]*\s*\n.*?```", "", markup, flags=re.DOTALL) if not outer_html else markup
    body_match = re.search(r"<body\b[^>]*>(.*?)</body\s*>", markup, flags=re.IGNORECASE | re.DOTALL)
    if body_match:
        markup = body_match.group(1)
    else:
        markup = re.sub(r"<!doctype[^>]*>", "", markup, flags=re.IGNORECASE)
        markup = re.sub(r"<head\b[^>]*>.*?</head\s*>", "", markup, flags=re.IGNORECASE | re.DOTALL)
        markup = re.sub(r"</?(?:html|body)\b[^>]*>", "", markup, flags=re.IGNORECASE)
    markup = markup.strip()

    return css_text, markup, js_text


def _default_ui_markup(spec: dict[str, Any]) -> str:
    canvas_id = html_lib.escape(str(spec.get("canvas_id") or "stage-canvas"), quote=True)
    title = html_lib.escape(str(spec.get("title") or "Apex Experience"))
    hud_ids = [str(x) for x in (spec.get("hud_ids") or [])]
    stat_spans = []
    for hid in hud_ids:
        if "overlay" in hid or "btn" in hid or "button" in hid:
            continue
        label = html_lib.escape(hid.replace("-val", "").replace("-", " ").replace("_", " ").upper())
        stat_spans.append(
            f'<div class="apex-hud-item"><span class="apex-hud-label">{label}</span>'
            f'<span id="{html_lib.escape(hid, quote=True)}" class="apex-hud-val">0</span></div>'
        )
    overlay_id = next((h for h in hud_ids if "overlay" in h), "status-overlay")
    start_id = next((h for h in hud_ids if "btn" in h or "start" in h), "start-btn")
    stats_html = "".join(stat_spans)
    return (
        '<div id="app" class="apex-shell">\n'
        '  <header class="apex-topbar">\n'
        f'    <h1 class="apex-title">{title}</h1>\n'
        f'    <div class="apex-hud-bar">{stats_html}</div>\n'
        '  </header>\n'
        '  <main class="apex-stage-wrap">\n'
        f'    <canvas id="{canvas_id}"></canvas>\n'
        f'    <div id="{html_lib.escape(overlay_id, quote=True)}" class="apex-overlay hidden">\n'
        f'      <button id="{html_lib.escape(start_id, quote=True)}" type="button">Start / Restart</button>\n'
        '    </div>\n'
        '  </main>\n'
        '</div>'
    )


def _ensure_canvas_in_markup(ui_html: str, canvas_id: str, spec: dict[str, Any]) -> str:
    if not ui_html.strip():
        return _default_ui_markup(spec)
    id_pat = re.compile(rf'\bid\s*=\s*["\']{re.escape(canvas_id)}["\']', re.IGNORECASE)
    if id_pat.search(ui_html):
        return ui_html
    bare_canvas = re.search(r"<canvas\b(?![^>]*\bid\s*=)([^>]*)>", ui_html, flags=re.IGNORECASE)
    if bare_canvas:
        escaped_id = html_lib.escape(canvas_id, quote=True)
        return (
            ui_html[: bare_canvas.start()]
            + f'<canvas id="{escaped_id}"{bare_canvas.group(1)}>'
            + ui_html[bare_canvas.end() :]
        )
    escaped_id = html_lib.escape(canvas_id, quote=True)
    close_div = ui_html.rfind("</div>")
    if close_div >= 0:
        return ui_html[:close_div] + f'\n  <canvas id="{escaped_id}"></canvas>\n' + ui_html[close_div:]
    return f'<div id="app">\n  <canvas id="{escaped_id}"></canvas>\n  {ui_html}\n</div>'


def assemble_contract_html(
    spec: dict[str, Any],
    core_js: str,
    render_js: str,
    *,
    ui_css: str = "",
    ui_html: str = "",
    ui_js: str = "",
    assets_map: dict[str, str] | None = None,
) -> str:
    """Deterministically assemble specialist outputs + glue bootstrap into one valid HTML5 file."""
    domain = str(spec.get("domain") or "interactive_app")
    title = html_lib.escape(str(spec.get("title") or "Apex Interactive App"))
    palette = spec.get("palette") if isinstance(spec.get("palette"), dict) else {}
    bg = str(palette.get("bg") or "#0b0f19")
    surface = str(palette.get("surface") or "#131b2e")
    accent = str(palette.get("accent") or "#38bdf8")
    text_col = str(palette.get("text") or "#f1f5f9")
    canvas_id = str(spec.get("canvas_id") or "stage-canvas")

    clean_core = _extract_js_module_code(core_js)
    clean_render = _extract_js_module_code(render_js)
    clean_ui_js = _extract_js_module_code(ui_js)
    clean_css = re.sub(r"</?style\b[^>]*>", "", ui_css or "", flags=re.IGNORECASE).strip()
    body_markup = _ensure_canvas_in_markup(ui_html, canvas_id, spec)

    needs_three = (
        domain == "3d_scene"
        or "THREE." in clean_render
        or "new THREE" in clean_render
        or "THREE." in clean_core
    ) and ("three" not in body_markup.lower() or "<script" not in body_markup.lower())
    three_tag = f"  {THREE_CLASSIC_SCRIPT_TAG}\n" if needs_three else ""

    base_css = (
        f":root {{ --bg: {bg}; --surface: {surface}; --accent: {accent}; --text: {text_col}; }}\n"
        "*, *::before, *::after { box-sizing: border-box; }\n"
        "html, body { margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; "
        "background: var(--bg); color: var(--text); "
        "font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; "
        "font-variant-numeric: tabular-nums; }\n"
        ".hidden { display: none !important; }\n"
        ".apex-shell { display: flex; flex-direction: column; width: 100vw; height: 100vh; }\n"
        ".apex-topbar { display: flex; align-items: center; justify-content: space-between; "
        "padding: 10px 18px; background: var(--surface); border-bottom: 1px solid rgba(255,255,255,0.08); z-index: 2; }\n"
        ".apex-title { margin: 0; font-size: 1rem; font-weight: 600; letter-spacing: 0.02em; }\n"
        ".apex-hud-bar { display: flex; gap: 18px; align-items: center; }\n"
        ".apex-hud-item { display: flex; gap: 6px; align-items: baseline; }\n"
        ".apex-hud-label { font-size: 0.72rem; opacity: 0.7; }\n"
        ".apex-hud-val { font-size: 0.95rem; font-weight: 700; color: var(--accent); }\n"
        ".apex-stage-wrap { position: relative; flex: 1; min-height: 0; display: flex; align-items: center; justify-content: center; }\n"
        f"#{canvas_id} {{ display: block; max-width: 100%; max-height: 100%; }}\n"
    )
    combined_css = base_css + ("\n" + clean_css if clean_css else "")

    safe_assets_json = json.dumps(assets_map or {}, ensure_ascii=True).replace("</script>", "<\\/script>")
    safe_canvas_id_json = json.dumps(canvas_id)

    bootstrap_js = f"""// === [5/5] Apex Deterministic Glue Bootstrap ===
(function() {{
  const CANVAS_ID = {safe_canvas_id_json};
  const __IS_SMOKE_VM = (
    (typeof navigator !== "undefined" && /^(?:Node[.]js|ApexSmoke)/i.test(String(navigator.userAgent || "")))
    || (typeof document !== "undefined" && typeof document.createTextNode !== "function")
  );
  const loadedAssets = Object.create(null);
  const rawAssets = window.APEX_ASSETS || {{}};
  for (const k of Object.keys(rawAssets)) {{
    try {{
      const img = new Image();
      img.src = rawAssets[k];
      loadedAssets[k] = img;
    }} catch (_e) {{}}
  }}
  window.APEX_LOADED_ASSETS = loadedAssets;

  const canvas = document.getElementById(CANVAS_ID) || document.querySelector("canvas");
  const input = {{
    keys: Object.create(null),
    justPressed: Object.create(null),
    pointer: {{ x: 0, y: 0, normX: 0.5, normY: 0.5, down: false, clicked: false }},
  }};
  const setKey = (e, down) => {{
    const k = String(e.key || "");
    const c = String(e.code || "");
    const low = k.toLowerCase();
    if (down && !input.keys[c || k]) {{
      if (c) input.justPressed[c] = true;
      if (k) input.justPressed[k] = true;
      if (low) input.justPressed[low] = true;
    }}
    if (c) input.keys[c] = down;
    if (k) input.keys[k] = down;
    if (low) input.keys[low] = down;
    if (c === "ArrowLeft" || low === "a") input.keys.left = down;
    if (c === "ArrowRight" || low === "d") input.keys.right = down;
    if (c === "ArrowUp" || low === "w") input.keys.up = down;
    if (c === "ArrowDown" || low === "s") input.keys.down = down;
    if (c === "Space" || k === " ") {{ input.keys.space = down; input.keys.action = down; }}
    if (["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", " "].includes(k) && typeof e.preventDefault === "function") e.preventDefault();
  }};
  window.addEventListener("keydown", (e) => setKey(e, true));
  window.addEventListener("keyup", (e) => setKey(e, false));
  if (canvas) {{
    const syncPtr = (e) => {{
      const r = canvas.getBoundingClientRect();
      const w = Math.max(1, r.width || canvas.width || 800);
      const h = Math.max(1, r.height || canvas.height || 600);
      input.pointer.x = ((e.clientX || 0) - r.left) * ((canvas.width || w) / w);
      input.pointer.y = ((e.clientY || 0) - r.top) * ((canvas.height || h) / h);
      input.pointer.normX = Math.max(0, Math.min(1, ((e.clientX || 0) - r.left) / w));
      input.pointer.normY = Math.max(0, Math.min(1, ((e.clientY || 0) - r.top) / h));
    }};
    canvas.addEventListener("pointermove", syncPtr);
    canvas.addEventListener("pointerdown", (e) => {{ syncPtr(e); input.pointer.down = true; input.pointer.clicked = true; }});
    window.addEventListener("pointerup", () => {{ input.pointer.down = false; }});
  }}

  const Core = window.ApexCore || {{ createState: () => ({{ mode: "playing", events: [] }}), step: (s) => s, dispatch: (s) => s, getMetrics: (s) => s }};
  const Render = window.ApexRender || {{ init: () => ({{}}), draw: () => {{}}, resize: () => {{}} }};
  const UI = window.ApexUI || null;
  const AudioMod = window.ApexAudio || null;

  let state = null;
  let ctxObj = null;
  const syncSize = () => {{
    if (!canvas) return {{ width: 800, height: 600, dpr: 1 }};
    const host = canvas.parentElement || document.body;
    const rect = host && typeof host.getBoundingClientRect === "function" ? host.getBoundingClientRect() : {{ width: 0, height: 0 }};
    const w = Math.max(320, Math.floor(rect.width || window.innerWidth || 800));
    const h = Math.max(240, Math.floor(rect.height || window.innerHeight || 600));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (!canvas.width || Math.abs(canvas.width - w) > 2) canvas.width = w;
    if (!canvas.height || Math.abs(canvas.height - h) > 2) canvas.height = h;
    if (ctxObj && typeof Render.resize === "function") Render.resize(ctxObj, canvas.width, canvas.height, dpr);
    return {{ width: canvas.width, height: canvas.height, dpr }};
  }};

  const drainEvents = () => {{
    if (state && Array.isArray(state.events)) {{
      while (state.events.length > 0) {{
        const ev = state.events.shift();
        if (AudioMod && typeof AudioMod.play === "function") {{
          try {{ AudioMod.play(ev); }} catch (_ae) {{}}
        }}
      }}
    }}
  }};
  const syncUI = () => {{
    if (UI && typeof UI.update === "function" && state) {{
      const metrics = typeof Core.getMetrics === "function" ? Core.getMetrics(state) : state;
      UI.update(state, metrics);
    }}
  }};

  try {{
    const dims = syncSize();
    state = Core.createState({{ width: dims.width, height: dims.height, canvasId: CANVAS_ID }});
    ctxObj = Render.init(canvas, loadedAssets, state);
    if (typeof Render.resize === "function") Render.resize(ctxObj, dims.width, dims.height, dims.dpr);
    const dispatch = (action) => {{
      if (typeof Core.dispatch === "function") {{
        const next = Core.dispatch(state, action);
        if (next !== undefined) state = next;
      }}
      drainEvents();
      syncUI();
      return state;
    }};
    const restart = () => {{
      const d = syncSize();
      state = Core.createState({{ width: d.width, height: d.height, canvasId: CANVAS_ID }});
      dispatch({{ type: "START" }});
      return state;
    }};
    if (UI && typeof UI.bind === "function") UI.bind(() => state, dispatch, restart);
    if (typeof ResizeObserver !== "undefined" && canvas) {{
      const ro = new ResizeObserver(() => {{ try {{ syncSize(); }} catch (_re) {{}} }});
      ro.observe(canvas.parentElement || canvas);
    }}
    window.addEventListener("resize", () => {{ try {{ syncSize(); }} catch (_re) {{}} }});
    syncUI();
  }} catch (bootErr) {{
    console.error("[ApexBootstrap Init Error]", bootErr);
    if (__IS_SMOKE_VM) throw bootErr;
  }}

  let lastNow = performance.now();
  const loop = (now) => {{
    const dt = Math.min(0.05, Math.max(0.001, (now - lastNow) / 1000));
    lastNow = now;
    try {{
      if (state && typeof Core.step === "function") {{
        const next = Core.step(state, input, dt);
        if (next !== undefined) state = next;
      }}
      drainEvents();
      if (state && typeof Render.draw === "function") Render.draw(ctxObj, state, loadedAssets, dt);
      syncUI();
    }} catch (frameErr) {{
      console.error("[ApexBootstrap Frame Error]", frameErr);
      if (__IS_SMOKE_VM) throw frameErr;
    }}
    for (const k in input.justPressed) delete input.justPressed[k];
    input.pointer.clicked = false;
    requestAnimationFrame(loop);
  }};
  requestAnimationFrame(loop);
}})();"""

    inline_js = (
        "// === [1/5] Runtime Shims & FLUX Asset Registry ===\n"
        'if (typeof globalThis.Image === "undefined") {\n'
        '  globalThis.Image = class { constructor() { this.complete = false; this.naturalWidth = 0; this.naturalHeight = 0; this.src = ""; } };\n'
        "}\n"
        'if (typeof globalThis.navigator === "undefined") {\n'
        '  globalThis.navigator = { userAgent: "ApexSmoke", maxTouchPoints: 0, language: "en-US" };\n'
        "}\n"
        f"window.APEX_ASSETS = {safe_assets_json};\n\n"
        "// === [2/5] Agent 1: ApexCore (Pure State & Physics Engine) ===\n"
        "(function() {\n"
        f"{clean_core}\n"
        'if (typeof window.ApexCore === "undefined" && typeof ApexCore !== "undefined") { window.ApexCore = ApexCore; }\n'
        "})();\n\n"
        "// === [3/5] Agent 2: ApexRender (Renderer, Shaders & Visual FX) ===\n"
        "(function() {\n"
        f"{clean_render}\n"
        'if (typeof window.ApexRender === "undefined" && typeof ApexRender !== "undefined") { window.ApexRender = ApexRender; }\n'
        "})();\n\n"
        "// === [4/5] Agent 3: ApexUI & ApexAudio (HUD & WebAudio Synth) ===\n"
        "(function() {\n"
        f"{clean_ui_js}\n"
        'if (typeof window.ApexUI === "undefined" && typeof ApexUI !== "undefined") { window.ApexUI = ApexUI; }\n'
        'if (typeof window.ApexAudio === "undefined" && typeof ApexAudio !== "undefined") { window.ApexAudio = ApexAudio; }\n'
        "})();\n\n"
        f"{bootstrap_js}\n"
    )

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="UTF-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1.0">\n'
        f"  <title>{title}</title>\n"
        "  <style>\n"
        f"{combined_css}\n"
        "  </style>\n"
        f"{three_tag}"
        "</head>\n"
        "<body>\n"
        f"{body_markup}\n"
        "  <script>\n"
        f"{inline_js}"
        "  </script>\n"
        "</body>\n"
        "</html>\n"
    )


async def run_path2_contract_subagents(
    backend_chat: Any,
    backend_model: str,
    prompt: str,
    contract: str = "",
    ref_generator: Any = None,
    level: str = "deep",
    on_progress: Any = None,
) -> dict[str, Any]:
    """Path 2: True Parallel Multi-Agent Decomposition ('Divide & Conquer in 1/3 Wall Time')."""
    t0 = time.perf_counter()
    agg_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    classified_domain = classify_web_domain(prompt)

    # Step 1: Architect (~3-4s, `reasoning_effort="low"`, `max_tokens=1800`)
    t_arch0 = time.perf_counter()
    await _emit_progress(
        on_progress,
        f"[ApexSwarm · Path 2 Contract-Subagents] Architect designing immutable ContractSpec ({classified_domain})...\n",
    )
    arch_payload: dict[str, Any] = {
        "model": backend_model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are the Lead Systems Architect for a parallel multi-agent HTML5 synthesis team. "
                    "Emit ONLY a strict, valid JSON `ContractSpec` object with these exact keys:\n"
                    "{\n"
                    '  "title": "<short app/game title>",\n'
                    f'  "domain": "{classified_domain}",\n'
                    '  "palette": {"bg": "#0b0f19", "surface": "#131b2e", "accent": "#38bdf8", "text": "#f1f5f9"},\n'
                    '  "canvas_id": "stage-canvas",\n'
                    '  "hud_ids": ["score-val", "level-val", "status-overlay", "start-btn"],\n'
                    '  "sprite_roles": [{"id": "hero", "desc": "..."}],\n'
                    '  "state_contract": "<EXACT JS property names and types of the state object returned by window.ApexCore.createState({width, height, canvasId}), stepped by window.ApexCore.step(state, input, dt), mutated by window.ApexCore.dispatch(state, action), and summarized by window.ApexCore.getMetrics(state). Include `events: string[]` queue for audio cues and exact arrays/grids/fields so Renderer and UI never guess property names!>",\n'
                    '  "render_contract": "<EXACT signature & visual responsibilities of window.ApexRender = { init(canvas, assets, state), draw(ctxObj, state, assets, dt), resize(ctxObj, width, height, dpr) } consuming `state` fields from state_contract>",\n'
                    '  "ui_contract": "<EXACT HTML element IDs, controls, CSS layout rules, window.ApexUI = { bind(getState, dispatch, restart), update(state, metrics) }, and window.ApexAudio = { play(eventName) }>"\n'
                    "}\n"
                    "Honor any user-requested color theme or mechanics literally. Output ONLY JSON, no markdown prose."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"{(contract or '').strip()}\n"
                    f"{DOMAIN_CONTRACTS[classified_domain]}\n\n"
                    f"User Request:\n{prompt[:8000]}"
                ).strip(),
            },
        ],
        "max_tokens": 1800,
        "temperature": 0.15,
        "reasoning_effort": "low",
    }
    try:
        arch_resp = await backend_chat(arch_payload)
    except Exception:
        arch_resp = {}
    if isinstance(arch_resp, dict) and isinstance(arch_resp.get("usage"), dict):
        _add_swarm_usage(agg_usage, arch_resp["usage"])
    arch_raw, _ = _extract_choice_text_and_finish(arch_resp)
    spec = _normalize_contract_spec(extract_json_object(arch_raw), prompt, classified_domain)
    domain = spec["domain"]
    arch_sec = round(time.perf_counter() - t_arch0, 3)

    contract_json_str = json.dumps(spec, indent=2, ensure_ascii=False)
    shared_specialist_context = (
        f"User Request:\n{prompt[:6000]}\n\n"
        f"{DOMAIN_CONTRACTS[domain]}\n\n"
        f"Immutable ContractSpec (follow EVERY property name, ID, and function signature verbatim):\n"
        f"```json\n{contract_json_str}\n```"
    )
    palette_hint_str = ", ".join(f"{k}:{v}" for k, v in spec["palette"].items())

    # Step 2: 4 Concurrent Specialist Tasks via `asyncio.gather`!
    t_spec0 = time.perf_counter()
    await _emit_progress(
        on_progress,
        "[ApexSwarm · Path 2 Contract-Subagents] Running 4 specialists in parallel (FLUX Assets + Core + Render + UI/Audio)...\n",
    )

    async def _task_flux_assets() -> tuple[dict[str, str], list[Any]]:
        if ref_generator is None:
            return {}, []
        if domain == "3d_scene":
            sheet = await _call_generate_concept_sheet(
                ref_generator,
                f"{spec['title']}: {prompt[:300]}",
                domain="3d_scene",
                palette_hint=palette_hint_str,
            )
            url = _extract_asset_data_url(sheet)
            return ({"concept_sheet": url}, [sheet]) if url else ({}, [])
        if domain == "game_2d" or spec["sprite_roles"]:
            return await _call_generate_sprite_pack(
                ref_generator,
                spec["sprite_roles"],
                subject_hint=f"{spec['title']}: {prompt[:260]}",
                palette_hint=palette_hint_str,
            )
        return {}, []

    async def _task_agent1_core() -> tuple[str, str | None, dict[str, int]]:
        u_core: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        resp = await backend_chat(
            {
                "model": backend_model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are Agent 1 — Core Logic, State Machine & Physics Engine Specialist. "
                            "Write ONLY pure, self-contained classic JavaScript (~200-350 lines) defining:\n"
                            "`window.ApexCore = { createState, step, dispatch, getMetrics };`\n"
                            "STRICT RULES:\n"
                            "1. ZERO DOM queries (`document.*`, `canvas`, `alert`) inside `ApexCore`! Pure state & math only.\n"
                            "2. Follow `state_contract` property names and shapes EXACTLY.\n"
                            "3. `input` passed to `step(state, input, dt)` has `{ keys: { ArrowLeft, ArrowRight, ArrowUp, ArrowDown, Space, left, right, up, down, space, ... }, justPressed: {...}, pointer: { x, y, normX, normY, down, clicked } }`.\n"
                            "4. Guard EVERY 2D array/grid index (`row >= 0 && row < ROWS && col >= 0 && col < COLS && grid[row] && grid[row][col] !== undefined`).\n"
                            "5. Boot in an immediately active/playable state (or transition cleanly on `dispatch(state, {type: 'START'})`), and push event strings (e.g. `'move'`, `'score'`, `'hit'`, `'gameover'`) to `state.events`.\n"
                            "Output ONLY valid JavaScript code (no HTML tags, no ES module `import`/`export`)."
                        ),
                    },
                    {"role": "user", "content": shared_specialist_context},
                ],
                "max_tokens": 8192,
                "temperature": 0.25,
                "reasoning_effort": "medium",
            }
        )
        if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
            _add_swarm_usage(u_core, resp["usage"])
        raw_js, _ = _extract_choice_text_and_finish(resp)
        code_js = _extract_js_module_code(raw_js)
        syn_err = await asyncio.to_thread(_node_syntax_check, code_js, is_module=False)
        return code_js, syn_err, u_core

    async def _task_agent2_render() -> tuple[str, str | None, dict[str, int]]:
        u_ren: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        three_rule = (
            "Use global `THREE` (loaded via `<script src=\"https://unpkg.com/three@0.160.0/build/three.min.js\"></script>`). "
            "Do NOT use ES module `import` statements or assume `THREE.OrbitControls` exists on the global `THREE` namespace — "
            "implement smooth damped spherical camera orbit/zoom via pointer/wheel listeners on `canvas`, 3-point lighting, "
            "`THREE.ACESFilmicToneMapping`, and multi-part `THREE.Group` composite meshes."
            if domain == "3d_scene"
            else "Use HTML5 2D Canvas (`canvas.getContext('2d')`) with layered atmospheric backgrounds, crisp glowing shapes/gradients, and particle FX. "
            "Check `if (assets && assets[role] && assets[role].complete && assets[role].naturalWidth > 0)` when drawing optional `window.APEX_ASSETS` sprites, "
            "ALWAYS rendering rich procedural fallback geometry/shapes whenever an image key is missing or still loading!"
        )
        resp = await backend_chat(
            {
                "model": backend_model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are Agent 2 — Renderer, Shaders & Visual FX Specialist. "
                            "Write ONLY classic JavaScript (~250-400 lines) defining:\n"
                            "`window.ApexRender = { init(canvas, assets, state), draw(ctxObj, state, assets, dt), resize(ctxObj, width, height, dpr) };`\n"
                            "STRICT RULES:\n"
                            "1. Consume the exact `state` fields specified in `state_contract` defensively (`(state.entities || [])`, safe optional chaining, strict 2D grid bounds).\n"
                            f"2. {three_rule}\n"
                            "3. Do NOT start your own `requestAnimationFrame` loop — the host Bootstrap calls `init` once, `resize` on viewport changes, and `draw` every frame.\n"
                            "Output ONLY valid JavaScript code (no HTML tags, no ES module `import`/`export`)."
                        ),
                    },
                    {"role": "user", "content": shared_specialist_context},
                ],
                "max_tokens": 10240,
                "temperature": 0.35,
                "reasoning_effort": "low",
            }
        )
        if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
            _add_swarm_usage(u_ren, resp["usage"])
        raw_js, _ = _extract_choice_text_and_finish(resp)
        code_js = _extract_js_module_code(raw_js)
        syn_err = await asyncio.to_thread(_node_syntax_check, code_js, is_module=False)
        return code_js, syn_err, u_ren

    async def _task_agent3_ui() -> tuple[str, str, str, str | None, dict[str, int]]:
        u_ui: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        resp = await backend_chat(
            {
                "model": backend_model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are Agent 3 — UI/HUD, CSS Layout & Procedural WebAudio Specialist. "
                            "Produce (~150-260 lines total) three tagged blocks:\n"
                            "1. `<style>...</style>`: responsive dark/themed layout matching `palette`, tabular numerals, non-overlapping HUD panels, and explicit `.hidden { display: none !important; }`.\n"
                            f"2. `<div id=\"app\">...</div>`: clean HTML markup containing `<canvas id=\"{spec['canvas_id']}\"></canvas>` and all `hud_ids` ({spec['hud_ids']}). Any start/gameover modal overlay MUST hide cleanly when `state.mode === 'playing'`.\n"
                            "3. `<script>...</script>`: classic JS defining `window.ApexAudio = { play(eventName) }` (procedural WebAudio `AudioContext` synth wrapped in `try/catch`) AND `window.ApexUI = { bind(getState, dispatch, restart), update(state, metrics) }` wiring buttons/sliders/keyboard shortcuts to `dispatch(...)` and `restart()`.\n"
                            "If the UI needs raster photos, illustrations, or hero artwork in HTML, emit <img data-apex-prompt=\"concise English visual description\" src=\"\" alt=\"...\"> and ApexSwarm will synthesize and embed them locally. "
                            "Output ONLY the `<style>`, `<div id=\"app\">`, and `<script>` blocks."
                        ),
                    },
                    {"role": "user", "content": shared_specialist_context},
                ],
                "max_tokens": 6144,
                "temperature": 0.3,
                "reasoning_effort": "minimal",
            }
        )
        if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
            _add_swarm_usage(u_ui, resp["usage"])
        raw_txt, _ = _extract_choice_text_and_finish(resp)
        css_part, html_part, js_part = _parse_ui_specialist_output(raw_txt, spec)
        syn_err = await asyncio.to_thread(_node_syntax_check, js_part, is_module=False) if js_part.strip() else None
        return css_part, html_part, js_part, syn_err, u_ui

    res_assets, res_core, res_render, res_ui = await asyncio.gather(
        _task_flux_assets(),
        _task_agent1_core(),
        _task_agent2_render(),
        _task_agent3_ui(),
        return_exceptions=True,
    )
    spec_parallel_sec = round(time.perf_counter() - t_spec0, 3)

    assets_map: dict[str, str] = {}
    reference_assets: list[Any] = []
    if isinstance(res_assets, tuple) and len(res_assets) == 2:
        assets_map, reference_assets = res_assets

    core_js, core_syn_err = "", "Agent 1 failed"
    if isinstance(res_core, tuple) and len(res_core) == 3:
        core_js, core_syn_err, u_c = res_core
        _add_swarm_usage(agg_usage, u_c)

    render_js, render_syn_err = "", "Agent 2 failed"
    if isinstance(res_render, tuple) and len(res_render) == 3:
        render_js, render_syn_err, u_r = res_render
        _add_swarm_usage(agg_usage, u_r)

    ui_css, ui_html, ui_js, ui_syn_err = "", "", "", None
    if isinstance(res_ui, tuple) and len(res_ui) == 5:
        ui_css, ui_html, ui_js, ui_syn_err, u_u = res_ui
        _add_swarm_usage(agg_usage, u_u)

    # Step 3: Deterministic Assembler + Glue Bootstrap (<0.2s) + Validation + 1-Shot Linker Repair
    t_asm0 = time.perf_counter()
    assembled_html = assemble_contract_html(
        spec,
        core_js,
        render_js,
        ui_css=ui_css,
        ui_html=ui_html,
        ui_js=ui_js,
        assets_map=assets_map,
    )
    assemble_sec = round(time.perf_counter() - t_asm0, 4)

    ok_valid, val_errors, val_bonus = await asyncio.to_thread(
        validate_web_artifact, assembled_html, "index.html"
    )
    seam_issues = list(val_errors)
    if core_syn_err and not any(core_syn_err in e for e in seam_issues):
        seam_issues.append(f"ApexCore syntax error: {core_syn_err}")
    if render_syn_err and not any(render_syn_err in e for e in seam_issues):
        seam_issues.append(f"ApexRender syntax error: {render_syn_err}")
    if ui_syn_err and not any(ui_syn_err in e for e in seam_issues):
        seam_issues.append(f"ApexUI syntax error: {ui_syn_err}")

    linker_repaired = False
    final_html = assembled_html
    if not ok_valid or seam_issues:
        await _emit_progress(
            on_progress,
            f"[ApexSwarm · Path 2 Linker Repair] Fixing {len(seam_issues)} seam/syntax issue(s)...\n",
        )
        repaired_html, link_usage, did_repair = await surgical_search_replace_fix(
            backend_chat,
            backend_model,
            assembled_html,
            prompt,
            seam_issues,
            max_tokens=4096,
            reasoning_effort="low",
        )
        _add_swarm_usage(agg_usage, link_usage)
        if did_repair:
            linker_repaired = True
            final_html = repaired_html
            ok_valid, val_errors, val_bonus = await asyncio.to_thread(
                validate_web_artifact, final_html, "index.html"
            )

    return {
        "html": final_html,
        "domain": domain,
        "path": "path2_contract_subagents",
        "contract_spec": spec,
        "reference_assets": reference_assets,
        "usage": agg_usage,
        "stats": {
            "wall_sec": round(time.perf_counter() - t0, 3),
            "architect_sec": arch_sec,
            "specialists_parallel_sec": spec_parallel_sec,
            "assemble_sec": assemble_sec,
            "linker_repaired": linker_repaired,
            "core_syntax_ok": core_syn_err is None,
            "render_syntax_ok": render_syn_err is None,
            "ui_syntax_ok": ui_syn_err is None,
            "valid": ok_valid,
            "validation_errors": val_errors,
            "bonus": val_bonus,
            "n_assets": len(assets_map),
        },
    }


# ---------------------------------------------------------------------------
# Path 3: Domain-Adaptive Hybrid Sweetspot + Live Smoke-Fix Hook
# ---------------------------------------------------------------------------


async def _invoke_playtest_hook(
    playtest_and_fix_fn: Any,
    html_code: str,
    prompt: str,
    backend_chat: Any,
    backend_model: str,
) -> Any:
    try:
        sig = inspect.signature(playtest_and_fix_fn)
        params = list(sig.parameters.values())
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        pos_params = [
            p
            for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        n_pos = len(pos_params)
        if has_varargs or n_pos >= 4:
            res = playtest_and_fix_fn(html_code, prompt, backend_chat, backend_model)
        elif n_pos == 3:
            res = playtest_and_fix_fn(html_code, prompt, backend_chat)
        elif n_pos == 2:
            res = playtest_and_fix_fn(html_code, prompt)
        else:
            res = playtest_and_fix_fn(html_code)
    except (TypeError, ValueError):
        res = playtest_and_fix_fn(html_code)
    return await res if inspect.isawaitable(res) else res


async def run_path3_hybrid_sweetspot(
    backend_chat: Any,
    backend_model: str,
    prompt: str,
    contract: str = "",
    ref_generator: Any = None,
    level: str = "deep",
    on_progress: Any = None,
    playtest_and_fix_fn: Any = None,
) -> dict[str, Any]:
    """Path 3: Domain-adaptive hybrid orchestrator (`3d_scene` -> Path 1, `game_2d`/`interactive_app` -> Path 2) + smoke-fix hook."""
    t0 = time.perf_counter()
    domain = classify_web_domain(prompt)

    if domain == "3d_scene":
        await _emit_progress(
            on_progress,
            "[ApexSwarm · Path 3 Hybrid] Routing `3d_scene` -> Path 1 (Visual-Grounded Holistic 3D)...\n",
        )
        base_res = await run_path1_visual_grounded(
            backend_chat,
            backend_model,
            prompt,
            contract=contract,
            ref_generator=ref_generator,
            level=level,
            on_progress=on_progress,
        )
    else:
        await _emit_progress(
            on_progress,
            f"[ApexSwarm · Path 3 Hybrid] Routing `{domain}` -> Path 2 (4-Way Parallel Contract Subagents)...\n",
        )
        base_res = await run_path2_contract_subagents(
            backend_chat,
            backend_model,
            prompt,
            contract=contract,
            ref_generator=ref_generator,
            level=level,
            on_progress=on_progress,
        )

    delegated_path = str(base_res.get("path") or "")
    current_html = str(base_res.get("html") or "")
    agg_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if isinstance(base_res.get("usage"), dict):
        _add_swarm_usage(agg_usage, base_res["usage"])

    smoke_checked = False
    smoke_fixed = False
    smoke_errors: list[str] = []

    if playtest_and_fix_fn is not None and current_html.strip():
        smoke_checked = True
        hook_out = await _invoke_playtest_hook(
            playtest_and_fix_fn,
            current_html,
            prompt,
            backend_chat,
            backend_model,
        )
        if isinstance(hook_out, str) and hook_out.strip():
            ok_h, _, _ = await asyncio.to_thread(validate_web_artifact, hook_out, "index.html")
            if ok_h and hook_out != current_html:
                current_html = hook_out
                smoke_fixed = True
        elif isinstance(hook_out, dict):
            if isinstance(hook_out.get("usage"), dict):
                _add_swarm_usage(agg_usage, hook_out["usage"])
            raw_errs = (
                list(hook_out.get("errors") or [])
                + list(hook_out.get("page_errors") or [])
                + list(hook_out.get("console_errors") or [])
            )
            smoke_errors = [str(e) for e in raw_errs if str(e).strip()]
            cand_fixed = hook_out.get("html")
            if isinstance(cand_fixed, str) and cand_fixed.strip() and cand_fixed != current_html:
                ok_h, _, _ = await asyncio.to_thread(validate_web_artifact, cand_fixed, "index.html")
                if ok_h:
                    current_html = cand_fixed
                    smoke_fixed = True
            elif smoke_errors:
                await _emit_progress(
                    on_progress,
                    f"[ApexSwarm · Path 3 Smoke-Fix] Applying 1 surgical SEARCH/REPLACE fix for {len(smoke_errors)} runtime error(s)...\n",
                )
                patched_html, fix_u, did_fix = await surgical_search_replace_fix(
                    backend_chat,
                    backend_model,
                    current_html,
                    prompt,
                    smoke_errors,
                )
                _add_swarm_usage(agg_usage, fix_u)
                if did_fix:
                    current_html = patched_html
                    smoke_fixed = True
        elif hook_out is not None:
            raw_errs = list(getattr(hook_out, "page_errors", []) or []) + list(
                getattr(hook_out, "console_errors", []) or []
            )
            smoke_errors = [str(e) for e in raw_errs if str(e).strip()]
            if smoke_errors:
                patched_html, fix_u, did_fix = await surgical_search_replace_fix(
                    backend_chat,
                    backend_model,
                    current_html,
                    prompt,
                    smoke_errors,
                )
                _add_swarm_usage(agg_usage, fix_u)
                if did_fix:
                    current_html = patched_html
                    smoke_fixed = True

    merged_stats = dict(base_res.get("stats") or {})
    merged_stats.update(
        {
            "delegated_path": delegated_path,
            "smoke_checked": smoke_checked,
            "smoke_fixed": smoke_fixed,
            "smoke_errors": smoke_errors,
            "wall_sec": round(time.perf_counter() - t0, 3),
        }
    )

    out_dict: dict[str, Any] = {
        **base_res,
        "html": current_html,
        "domain": domain,
        "path": "path3_hybrid_sweetspot",
        "delegated_path": delegated_path,
        "usage": agg_usage,
        "stats": merged_stats,
    }
    return out_dict
