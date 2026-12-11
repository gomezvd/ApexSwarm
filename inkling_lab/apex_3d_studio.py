"""ApexSwarm 3D Studio v6.2 — Local-MLX-First, Model-Agnostic Multi-View 3D Synthesis Engine.

Designed around a 5-stage synthesis, verification, and monotonic surgical elevation loop
optimized for Apple Silicon local MLX inference (`oMLX` / `vllm-mlx` RadixAttention /
Prefix Caching) across both 48 GB Eco-VRAM single-model setups and 128 GB M5 Max
co-resident multi-backend setups, as well as any OpenAI-compatible multimodal endpoint:

  - Stage 1: Spatial Y-Grounding, Sightline & PBR Material Blueprint JSON (`max_tokens=3072`).
  - Stage 2: Complementary Design-School Parallel 3D Builder Race with Zero-Copy KV
             Shared-Prefix prompts (identical system + blueprint prefix across lanes so
             local RadixAttention / Prefix Caching achieves near-100% cache reuse).
  - Stage 3: `<5ms` deterministic `web_runtime_heal` + parallel Warm-Chromium 4-panel
             multi-view capture + Layer-1 `aesthetic_oracle.evaluate_3d_scene_aesthetics()`.
  - Stage 4: Combined 10-item Multimodal 3D VGR Critique & Tournament when a vision
             backend is available — or graceful deterministic Layer-1 Artistic Oracle
             selection & directive synthesis in Text-Only Local Mode (zero errors).
  - Stage 5: Fast Surgical-Only `SEARCH/REPLACE` Elevation (`max_tokens=4096` when healthy:
             `craft_3d >= 70.0` and `js_errors == 0`; full repair only on broken builds)
             gated by a strict Monotonic Lock (Vision side-by-side lock when multimodal,
             strict deterministic anti-regression lock when text-only).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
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
from inkling_lab import visual_judge, web_parallel_paths  # noqa: E402
from inkling_lab.routing import _add_swarm_usage, validate_web_artifact  # noqa: E402
from inkling_lab.tool_opt import DESIGN_SCHOOL_MARKER  # noqa: E402

# ---------------------------------------------------------------------------
# Complementary Design Schools & Local-MLX Hardware-Tier Lane Resolution
# ---------------------------------------------------------------------------

_LANE_SCHOOLS: tuple[tuple[str, str], ...] = (
    (
        "Dense Procedural Geometry & Shaders",
        "Maximize architectural, mechanical, and organic mesh craft: build richly layered "
        "multi-part assemblies using curved subdivided surfaces, ExtrudeGeometry (rotated "
        "rotation.x = -Math.PI/2 for horizontal gears/plates), LatheGeometry, TubeGeometry, "
        "and dense InstancedMesh foliage/grass/particles (with soft radial CanvasTexture "
        "sprites) paired with 4-5 bespoke 512px CanvasTexture PBR maps (albedo + bump + "
        "roughness) and zero runtime errors.",
    ),
    (
        "Studio PBR Lighting & Atmosphere",
        "Maximize cinematic lighting mood and exhibition beauty: craft a luminous custom GLSL "
        "ShaderMaterial sky dome with cerulean zenith-to-horizon gradient + sun/moon/stars and "
        "animated water/caustics shaders, jewel-like PBR specular/roughness contrast via "
        "RoomEnvironment PMREM IBL, dramatic distinct presets, strict Y-grounding (zero sunken "
        "hulls or buried elements), clear front-right camera sightline (zero foreground props "
        "blocking hero), and a razor-minimal editorial corner HUD (>=90% open viewport).",
    ),
    (
        "Structural Precision & Kinematics",
        "Maximize exact 3D mathematical grounding, symmetry, and mechanical/architectural "
        "integrity: seat every sub-assembly cleanly on its exact Y-support equation with zero "
        "floating parts, zero sunken meshes, zero collisions, clean 360-degree silhouette "
        "completeness from every orbit angle, buoyant hull freeboard / translucent cutaway "
        "walls where requested, and bulletproof 8-corner Box3 camera framing via frameHero.",
    ),
)

_TINY_ROUTER_MODEL_RE = re.compile(r"(?:^|[-_/])(?:0\.\d+b|[1-4](?:\.\d+)?b)(?:$|[-_/.])", re.IGNORECASE)

_MULTIMODAL_MODEL_HINTS: tuple[str, ...] = (
    "-vl",
    "_vl",
    "vl-",
    "vision",
    "vlm",
    "pixtral",
    "llava",
    "internvl",
    "minicpm-v",
    "molmo",
    "gemma-3",
    "gemma3",
    "gemma-4",
    "gemma4",
    "qwen3.5",
    "qwen3_5",
    "qwen4",
    "claude-3",
    "claude-4",
    "gpt-4o",
    "gemini-",
)

_TEXT_ONLY_MODEL_HINTS: tuple[str, ...] = (
    "coder",
    "codestral",
    "devstral",
    "deepseek-r1",
    "text-only",
    "textonly",
    "math-",
    "starcoder",
    "qwen2.5-coder",
    "qwen3-coder",
)

_SPANISH_PROMPT_RE = re.compile(
    r"(?:[áéíóúñ¿¡]|\b(?:crea|dise[ñn]a|construye|escena|pagoda|flotante|gale[oó]n|"
    r"estanque|atardecer|noche|tormenta|relojero|observatorio|despiece|c[aá]usticos|"
    r"iluminaci[oó]n|interactiva?|arrecife|santuario)\b)",
    re.IGNORECASE,
)

# Verified Offline-Safe Three.js r187 Bootstrap Skeleton Pattern embedded into Stage 2 prompts
_R187_BOOTSTRAP_SKELETON = """```html
<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Hero 3D Title</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { width: 100%; height: 100%; overflow: hidden; background: #0c121e; font-family: system-ui, -apple-system, sans-serif; }
  canvas { display: block; width: 100vw; height: 100vh; }
  .hud-title { position: fixed; top: 18px; left: 22px; pointer-events: none; z-index: 10; color: #f6f1e7; text-shadow: 0 2px 12px rgba(0,0,0,0.65); }
  .hud-title h1 { font-size: 18px; font-weight: 600; letter-spacing: 0.04em; }
  .hud-title p { font-size: 12px; opacity: 0.85; margin-top: 3px; }
  .hud-pills { position: fixed; top: 18px; right: 22px; z-index: 10; display: flex; gap: 6px; padding: 5px; border-radius: 999px; background: rgba(12,18,28,0.62); backdrop-filter: blur(12px); border: 1px solid rgba(255,255,255,0.16); }
  .hud-pills button { border: 0; border-radius: 999px; padding: 6px 13px; font-size: 12px; font-weight: 600; color: #eef3fa; background: transparent; cursor: pointer; transition: background 0.2s, color 0.2s; }
  .hud-pills button.active, .hud-pills button:hover { background: rgba(255,235,195,0.22); color: #fff6e0; }
</style>
<script type="importmap">
{
  "imports": {
    "three": "https://unpkg.com/three@0.187.0/build/three.module.min.js",
    "three/addons/": "https://unpkg.com/three@0.187.0/examples/jsm/"
  }
}
</script>
</head>
<body>
<div class="hud-title"><h1>...</h1><p>...</p></div>
<div class="hud-pills"><button class="active" data-preset="0">...</button><button data-preset="1">...</button><button data-preset="2">...</button></div>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.12;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.85;

const camera = new THREE.PerspectiveCamera(42, window.innerWidth / window.innerHeight, 0.1, 400);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;

const heroGroup = new THREE.Group();
scene.add(heroGroup);
// IMPORTANT: Keep sky dome, outer clouds, distant stars, and wide outer desk OUTSIDE heroGroup!
// Only put the core hero + island/plinth/vessel inside heroGroup so frameHero fills 48-68% of viewport.

// SOFT RADIAL PARTICLE SPRITE (ALWAYS pass to PointsMaterial so particles are soft bokeh dots, NEVER squares!)
function makeRoundParticleTexture() {
  const c = document.createElement('canvas'); c.width = 64; c.height = 64;
  const g = c.getContext('2d');
  const grad = g.createRadialGradient(32, 32, 2, 32, 32, 30);
  grad.addColorStop(0, 'rgba(255,255,255,1)'); grad.addColorStop(0.45, 'rgba(255,255,255,0.65)'); grad.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = grad; g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}

// EXACT 8-CORNER BOX3 AUTO-FRAMING (guarantees hero_clipped === false AND 48-68% viewport fill!)
function frameHero(group, dirVec = new THREE.Vector3(0.68, 0.42, 0.72), margin = 1.10) {
  group.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(group);
  const center = box.getCenter(new THREE.Vector3());
  const dir = dirVec.clone().normalize();
  const up = new THREE.Vector3(0, 1, 0);
  const right = new THREE.Vector3().crossVectors(up, dir).normalize();
  const camUp = new THREE.Vector3().crossVectors(dir, right).normalize();
  const corners = [
    new THREE.Vector3(box.min.x, box.min.y, box.min.z), new THREE.Vector3(box.min.x, box.min.y, box.max.z),
    new THREE.Vector3(box.min.x, box.max.y, box.min.z), new THREE.Vector3(box.min.x, box.max.y, box.max.z),
    new THREE.Vector3(box.max.x, box.min.y, box.min.z), new THREE.Vector3(box.max.x, box.min.y, box.max.z),
    new THREE.Vector3(box.max.x, box.max.y, box.min.z), new THREE.Vector3(box.max.x, box.max.y, box.max.z),
  ];
  const vFov = THREE.MathUtils.degToRad(camera.fov);
  const hFov = 2 * Math.atan(Math.tan(vFov * 0.5) * camera.aspect);
  let dist = 1.0;
  for (const c of corners) {
    const rel = c.clone().sub(center);
    const xProj = Math.abs(rel.dot(right));
    const yProj = Math.abs(rel.dot(camUp));
    const zProj = rel.dot(dir);
    dist = Math.max(dist, zProj + (yProj / Math.tan(vFov * 0.5)) * margin, zProj + (xProj / Math.tan(hFov * 0.5)) * margin);
  }
  controls.target.copy(center);
  camera.position.copy(center).addScaledVector(dir, dist);
  camera.lookAt(center);
  controls.update();
}

// Always expose telemetry & preset API after building heroGroup + setPreset:
// window.__APEX_3D__ = { scene, camera, renderer, controls, heroGroup, setPreset };
</script>
</body>
</html>
```"""

_FALLBACK_3D_VGR_CHECKLIST: list[dict[str, str]] = [
    {"id": "silhouette_authenticity", "criterion": "Primary subject has unmistakable, authentic, museum-grade silhouette faithful to the prompt."},
    {"id": "non_primitive_curved_craft", "criterion": "Uses curved/parametric/extruded/instanced craft — zero toy primitive slop (no cone roofs/grass, lollipop sphere trees, boxy hulls, or mushroom sails)."},
    {"id": "pbr_ibl_lighting_depth", "criterion": "Balanced PBR lighting with RoomEnvironment IBL, specular highlights, readable shadow depth (no crushed blacks, no flat washed-out plastic)."},
    {"id": "zero_floating_or_clipping", "criterion": "Every sub-assembly is physically grounded at exact Y contacts — zero sunken hulls, buried planets, floating parts, or intersecting/colliding props."},
    {"id": "framing_breathing_room", "criterion": "Entire hero subject fits inside Panel 1 frame with ~10-18% breathing margin on all four edges (no top/bottom/side clipping, no foreground prop blocking camera)."},
    {"id": "atmosphere_sky_water_depth", "criterion": "Rich atmospheric gradient sky dome (never flat solid color) plus convincing water/reflections/particles/environment depth."},
    {"id": "multi_angle_completeness", "criterion": "Panels 2 & 3 (opposite 3/4 and high oblique) look structurally complete, cohesive, and well-crafted from all sides."},
    {"id": "preset_transformation_live", "criterion": "Panel 4 (Preset #2) shows a dramatic, cohesive visual transformation in sky, lighting, emissive glows, or mode."},
    {"id": "minimalist_spanish_hud", "criterion": "Razor-minimal HUD (>=88% unobstructed viewport, zero sidebars/bottom bars, crisp contrast) written 100% in the prompt's language."},
    {"id": "museum_wonder_parity", "criterion": "Overall composition evokes gallery/exhibition-grade wonder and fine detail density rather than a quick developer demo."},
]


@dataclass(frozen=True)
class StudioLane:
    """Resolved Stage 2 synthesis lane bound to a concrete caller backend."""

    slot: str
    model: str
    chat_fn: Any
    school_name: str
    school_desc: str
    reasoning_effort: str = "low"
    temperature: float = 0.45


async def _emit_progress(on_progress: Callable[[str], Awaitable[Any]] | None, msg: str) -> None:
    if not callable(on_progress):
        return
    try:
        res = on_progress(msg)
        if asyncio.iscoroutine(res):
            await res
    except Exception:
        pass


def _detect_prompt_language(prompt: str) -> str:
    return "es" if _SPANISH_PROMPT_RE.search(prompt or "") else "en"


def _is_tiny_router_model(model_name: str | None) -> bool:
    name = str(model_name or "").strip().lower()
    if not name:
        return True
    return bool(_TINY_ROUTER_MODEL_RE.search(name))


def _is_multimodal_available(
    *,
    vision_backend_chat: Any,
    backend_model: str,
    vision_backend_model: str | None = None,
) -> bool:
    """Return True if multimodal image_url evaluation is available on the configured stack."""
    if callable(vision_backend_chat):
        return True
    probe = str(vision_backend_model or backend_model or "").strip().lower()
    if not probe:
        return False
    if any(h in probe for h in _TEXT_ONLY_MODEL_HINTS):
        return False
    return any(h in probe for h in _MULTIMODAL_MODEL_HINTS)


def _extract_choice_text(resp: Any) -> tuple[str, str]:
    if not isinstance(resp, dict):
        return "", ""
    choices = resp.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return "", ""
    msg = choices[0].get("message") or {}
    txt = msg.get("content") or ""
    if isinstance(txt, list):
        txt = "\n".join(str(p.get("text") or "") for p in txt if isinstance(p, dict))
    fin = str(choices[0].get("finish_reason") or "")
    return strip_thinking_tags(str(txt)).strip(), fin


def _extract_html_clean(raw_text: str, finish_reason: str = "") -> tuple[str, bool]:
    """Extract self-contained HTML5 document and detect truncation."""
    txt = strip_thinking_tags(raw_text or "").strip()
    if not txt:
        return "", True

    fence_m = re.search(r"```(?:html|htm)?\s*\n([\s\S]*?)(?:\n```|$)", txt, re.IGNORECASE)
    if fence_m:
        cand = fence_m.group(1).strip()
        if "<html" in cand.lower() or "<!doctype" in cand.lower() or "<script" in cand.lower():
            txt = cand

    start_m = re.search(r"<!doctype\s+html|<html\b", txt, re.IGNORECASE)
    if start_m:
        txt = txt[start_m.start() :]
    end_m = re.search(r"</html>", txt, re.IGNORECASE)
    has_close = end_m is not None
    if end_m:
        txt = txt[: end_m.end()]

    open_s = len(re.findall(r"<script\b", txt, re.IGNORECASE))
    close_s = len(re.findall(r"</script>", txt, re.IGNORECASE))
    truncated = (finish_reason == "length") or (not has_close) or (open_s > close_s)
    return txt.strip(), truncated


def _resolve_studio_lanes(
    level: str,
    *,
    backend_chat: Any,
    backend_model: str,
    specialist_backend_chat: Any = None,
    specialist_backend_model: str | None = None,
    fast_backend_chat: Any = None,
    fast_backend_model: str | None = None,
    race_models: list[tuple[str, str, str]] | None = None,
) -> list[StudioLane]:
    """Build hardware-tier aware Stage 2 lanes dynamically from configured caller backends.

    Hardware-tier lane counts (unless overridden by `APEX_3D_STUDIO_LANES`):
      - `fast`:     1 lane on single-model 48 GB Eco-VRAM; 2 lanes when co-resident backends exist.
      - `balanced`: 2 lanes on single-model 48 GB Eco-VRAM (sharing KV prefix); 2-3 lanes when
                    co-resident specialist/fast backends are available (e.g., 128 GB unified RAM).
      - `deep` / `ultra`: 3 lanes cycling across available co-resident backends and all 3 schools.
    """
    norm_lvl = str(level or "balanced").strip().lower()
    temps = (0.42, 0.52, 0.36)

    # Collect configured codegen backend slots without any hardcoded model roster.
    slots: list[tuple[str, str, Any]] = []
    if callable(backend_chat) and backend_model:
        slots.append(("primary", str(backend_model), backend_chat))
    if callable(specialist_backend_chat) and specialist_backend_model:
        slots.append(("specialist", str(specialist_backend_model), specialist_backend_chat))
    if (
        callable(fast_backend_chat)
        and fast_backend_model
        and not _is_tiny_router_model(fast_backend_model)
    ):
        slots.append(("fast", str(fast_backend_model), fast_backend_chat))

    if not slots and callable(backend_chat):
        slots.append(("primary", str(backend_model or "local-model"), backend_chat))

    # Determine target lane count from explicit env override or hardware tier + level.
    env_lanes_raw = os.environ.get("APEX_3D_STUDIO_LANES", "").strip()
    want_n: int
    if env_lanes_raw.isdigit():
        want_n = max(1, min(4, int(env_lanes_raw)))
    elif norm_lvl == "fast":
        want_n = 2 if len(slots) >= 2 else 1
    elif norm_lvl in ("deep", "ultra"):
        want_n = 3
    else:
        # balanced: 2 lanes on 48 GB single-model Eco-VRAM; 3 lanes if 3 co-resident backends exist.
        want_n = 3 if len(slots) >= 3 else 2

    if race_models:
        out_custom: list[StudioLane] = []
        slot_by_model = {m.lower(): (s_name, fn) for s_name, m, fn in slots}
        for idx, item in enumerate(race_models[:want_n]):
            m_id = str(item[0]).strip()
            eff = str(item[1]).strip() if len(item) >= 2 and item[1] else "low"
            sch_name, default_desc = _LANE_SCHOOLS[idx % len(_LANE_SCHOOLS)]
            sch_desc = str(item[2]).strip() if len(item) >= 3 and item[2] else default_desc
            slot_name, fn = slot_by_model.get(m_id.lower(), ("primary", backend_chat))
            out_custom.append(
                StudioLane(
                    slot=slot_name,
                    model=m_id,
                    chat_fn=fn,
                    school_name=sch_name,
                    school_desc=sch_desc,
                    reasoning_effort=eff,
                    temperature=temps[idx % len(temps)],
                )
            )
        if out_custom:
            return out_custom

    resolved: list[StudioLane] = []
    for idx in range(want_n):
        slot_name, m_id, fn = slots[idx % len(slots)]
        sch_name, sch_desc = _LANE_SCHOOLS[idx % len(_LANE_SCHOOLS)]
        m_low = m_id.lower()
        eff = "none" if ("flash" in m_low or slot_name == "fast") else "low"
        resolved.append(
            StudioLane(
                slot=slot_name,
                model=m_id,
                chat_fn=fn,
                school_name=sch_name,
                school_desc=sch_desc,
                reasoning_effort=eff,
                temperature=temps[idx % len(temps)],
            )
        )
    return resolved


async def _call_chat_backend(
    chat_fn: Any,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    temperature: float,
    timeout_sec: float,
    reasoning_effort: str | None = None,
    thinking_token_budget: int | None = None,
) -> dict[str, Any]:
    """Invoke a configured chat backend cleanly with optional local-MLX reasoning hints."""
    if not callable(chat_fn):
        raise RuntimeError(f"No callable chat backend available for model={model!r}")
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if thinking_token_budget is not None and thinking_token_budget > 0:
        payload["thinking_token_budget"] = int(thinking_token_budget)
    return await asyncio.wait_for(chat_fn(payload), timeout=timeout_sec)


# ---------------------------------------------------------------------------
# Layer-1 3D Artistic Oracle Integration (with Calibrated Local Fallback)
# ---------------------------------------------------------------------------


def _score_3d_layer1(
    html_code: str,
    telemetry: Mapping[str, Any],
    prompt: str,
) -> dict[str, Any]:
    """Run `aesthetic_oracle.evaluate_3d_scene_aesthetics` with calibrated fallback if unavailable."""
    hero_png = telemetry.get("hero_png_bytes") or b""
    try:
        from inkling_lab import aesthetic_oracle as ao  # noqa: PLC0415

        fn = getattr(ao, "evaluate_3d_scene_aesthetics", None)
        if callable(fn):
            rep = fn(
                html_code,
                scene_telemetry=telemetry,
                screenshot_bytes=hero_png if isinstance(hero_png, (bytes, bytearray)) else None,
                prompt=prompt,
            )
            details = getattr(rep, "details", None) or {}
            metrics = getattr(rep, "metrics", None) or {}
            craft_100 = float(
                details.get("craft_3d_100")
                or metrics.get("craft_3d_100")
                or (float(getattr(rep, "overall_score", 0.0)) * 10.0)
            )
            hard_defects = list(
                details.get("hard_defects")
                or getattr(rep, "hard_fails", None)
                or []
            )
            hints = list(
                details.get("elevation_hints")
                or getattr(rep, "diagnostics", None)
                or []
            )
            return {
                "craft_3d_100": round(max(0.0, min(100.0, craft_100)), 2),
                "score_10": round(max(0.0, min(10.0, float(getattr(rep, "overall_score", craft_100 / 10.0)))), 2),
                "hard_defects": [str(d) for d in hard_defects[:10]],
                "elevation_hints": [str(h) for h in hints[:10]],
                "source": "aesthetic_oracle",
            }
    except Exception:
        pass

    low = (html_code or "").lower()
    js_errs = list(telemetry.get("js_errors") or []) + list(telemetry.get("console_errors") or [])
    meshes = int(telemetry.get("webgl_mesh_count") or 0)
    tris = int(telemetry.get("webgl_triangle_count") or 0)
    tex = int(telemetry.get("webgl_texture_count") or 0)
    lights = int(telemetry.get("webgl_light_count") or 0)
    has_ibl = bool(telemetry.get("has_ibl")) or ("roomenvironment" in low and "pmremgenerator" in low)
    has_shadows = bool(telemetry.get("has_shadows")) or ("shadowmap.enabled" in low)
    hero_clipped = telemetry.get("hero_clipped")
    canvas_dead = bool(telemetry.get("canvas_dead"))
    luma_p90 = float(telemetry.get("luma_p90") or 0.0)
    luma_p10 = float(telemetry.get("luma_p10") or 0.0)
    hud_cov = float(telemetry.get("hud_coverage_ratio") or 0.0)
    min_apca = float(telemetry.get("min_apca_lc") or 70.0)
    spanish_ok = bool(telemetry.get("spanish_ok", True))
    preset_delta = float(telemetry.get("preset_visual_delta") or telemetry.get("preset_delta") or 0.0)
    dom_overlaps = int(telemetry.get("dom_overlaps") or 0)

    hard_defects: list[str] = []
    hints: list[str] = []

    if canvas_dead or not telemetry.get("ok"):
        return {
            "craft_3d_100": 8.0,
            "score_10": 0.8,
            "hard_defects": ["CANVAS_DEAD: 3D canvas failed to render visible geometry."],
            "elevation_hints": ["Ensure Three.js r187 ESM imports and WebGLRenderer render without runtime errors."],
            "source": "fallback",
        }

    adv_geo_hits = sum(
        1
        for kw in (
            "extrudegeometry",
            "tubegeometry",
            "lathegeometry",
            "catmullromcurve3",
            "instancedmesh",
            "shadermaterial",
            "canvastexture",
            "shapegeometry",
        )
        if kw in low
    )
    geo_pts = min(12.0, (meshes / 60.0) * 12.0) + min(11.0, (tris / 35000.0) * 11.0) + min(12.0, adv_geo_hits * 2.4)
    if meshes < 25 or tris < 5000:
        hard_defects.append(f"PRIMITIVE_SLOP: too few meshes/triangles (meshes={meshes}, tris={tris}).")
        geo_pts *= 0.45
    elif adv_geo_hits < 2:
        hints.append("Upgrade bare primitives using ExtrudeGeometry/TubeGeometry/LatheGeometry/InstancedMesh + CanvasTexture.")

    mat_pts = (8.0 if has_ibl else 0.0) + (4.0 if has_shadows else 0.0) + min(5.0, tex * 1.4) + min(3.0, lights * 0.75)
    if not has_ibl:
        hard_defects.append("NO_IBL: missing RoomEnvironment PMREMGenerator scene.environment IBL.")
    if not has_shadows:
        hints.append("Enable PCFSoftShadowMap and castShadow/receiveShadow on key directional light and meshes.")
    luma_span = max(0.0, luma_p90 - luma_p10)
    if luma_p90 < 68.0:
        hard_defects.append(f"CRUSHED_DARKS: image luminance is too dark (p90={luma_p90:.1f}/255).")
        mat_pts += 1.0
    elif luma_span < 35.0:
        hints.append(f"Flat low-contrast lighting (luma_span={luma_span:.1f}); boost key/rim contrast and sky dome depth.")
        mat_pts += 2.5
    else:
        mat_pts += 5.0

    frame_pts = 22.0
    if js_errs:
        hard_defects.append(f"JS_RUNTIME_ERRORS: {len(js_errs)} runtime/console error(s).")
        frame_pts -= min(14.0, len(js_errs) * 6.0)
    if hero_clipped is True:
        hard_defects.append("HERO_CLIPPED: initial camera clips hero bounding box — run 8-corner frameHero(heroGroup, dirVec, 1.10).")
        frame_pts -= 8.0
    if preset_delta < 2.0:
        hints.append("Make preset buttons dramatically transform sky dome, lighting mood, fog, and emissive glows.")
        frame_pts -= 3.0
    frame_pts = max(0.0, frame_pts)

    hud_pts = 18.0
    if hud_cov > 0.18:
        hard_defects.append(f"HUD_BLOAT: HUD covers {hud_cov * 100:.1f}% of viewport (target <= 12%, zero sidebars/bottom bars).")
        hud_pts -= min(9.0, (hud_cov - 0.14) * 35.0)
    if not spanish_ok:
        hard_defects.append("HUD_LANGUAGE_DRIFT: Spanish prompt has English HUD labels — localize 100% into Spanish.")
        hud_pts -= 6.0
    if min_apca < 45.0:
        hints.append(f"Improve HUD text contrast (min APCA Lc={min_apca:.1f}, target >= 50).")
        hud_pts -= 3.0
    if dom_overlaps > 0:
        hints.append(f"Resolve {dom_overlaps} overlapping HUD DOM text element(s).")
        hud_pts -= min(4.0, dom_overlaps * 2.0)
    hud_pts = max(0.0, hud_pts)

    total = round(max(0.0, min(100.0, geo_pts + mat_pts + frame_pts + hud_pts)), 2)
    return {
        "craft_3d_100": total,
        "score_10": round(total / 10.0, 2),
        "hard_defects": hard_defects,
        "elevation_hints": hints,
        "source": "fallback",
    }


def _get_3d_vgr_checklist(prompt: str) -> list[dict[str, str]]:
    try:
        from inkling_lab import aesthetic_oracle as ao  # noqa: PLC0415

        fn = getattr(ao, "build_3d_vgr_binary_checklist", None)
        if callable(fn):
            items = fn(prompt)
            if isinstance(items, list) and len(items) >= 8:
                return [
                    {
                        "id": str(it.get("key") or it.get("channel") or it.get("id") or f"item_{i}"),
                        "code": str(it.get("id") or f"VGR3D_{i + 1:02d}"),
                        "criterion": str(it.get("question") or it.get("criterion") or it.get("check") or ""),
                    }
                    for i, it in enumerate(items[:10])
                    if isinstance(it, dict)
                ]
    except Exception:
        pass
    return list(_FALLBACK_3D_VGR_CHECKLIST)


def _format_telemetry_compact(label: str, tel: Mapping[str, Any], l1: Mapping[str, Any]) -> str:
    js_n = len(tel.get("js_errors") or []) + len(tel.get("console_errors") or [])
    ndc = tel.get("ndc_bounds") or {}
    ndc_s = (
        f"x=[{ndc.get('minX')},{ndc.get('maxX')}], y=[{ndc.get('minY')},{ndc.get('maxY')}]"
        if isinstance(ndc, dict) and ndc
        else "n/a"
    )
    defects = "; ".join(l1.get("hard_defects") or []) or "none"
    p_delta = tel.get("preset_visual_delta", tel.get("preset_delta", 0.0))
    return (
        f"[{label}] craft_3d={l1.get('craft_3d_100', 0):.1f}/100 | js_errs={js_n} | "
        f"meshes={tel.get('webgl_mesh_count', 0)} tris={tel.get('webgl_triangle_count', 0)} "
        f"tex={tel.get('webgl_texture_count', 0)} lights={tel.get('webgl_light_count', 0)} | "
        f"IBL={tel.get('has_ibl')} shadows={tel.get('has_shadows')} | "
        f"clipped={tel.get('hero_clipped')} fill={tel.get('hero_fill_ratio')} ndc=({ndc_s}) | "
        f"luma(p10/p50/p90)={tel.get('luma_p10')}/{tel.get('luma_p50')}/{tel.get('luma_p90')} | "
        f"preset_delta={p_delta} hud_cov={float(tel.get('hud_coverage_ratio') or 0) * 100:.1f}% "
        f"apca={tel.get('min_apca_lc')} lang_ok={tel.get('spanish_ok')} | defects: {defects}"
    )


def _build_text_only_oracle_result(
    finalist: Mapping[str, Any],
    checklist: list[dict[str, str]],
) -> dict[str, Any]:
    """Build deterministic Stage 4 winner & surgical directives when running in Text-Only Local Mode."""
    tel = finalist["telemetry"]
    l1 = finalist["layer1"]
    craft = float(l1.get("craft_3d_100") or 0.0)
    hard_defects = [str(d) for d in (l1.get("hard_defects") or []) if str(d).strip()]
    hints = [str(h) for h in (l1.get("elevation_hints") or []) if str(h).strip()]
    directives: list[str] = list(hard_defects)

    p_delta = float(tel.get("preset_visual_delta", tel.get("preset_delta", 0.0)) or 0.0)
    if p_delta < 2.5:
        directives.append(
            f"WEAK_PRESET_DELTA: preset_visual_delta={p_delta:.2f} -> make Preset buttons dramatically "
            "transform sky dome colors, directional/hemisphere light mood, fog, and emissive glow intensity."
        )
    fill = tel.get("hero_fill_ratio")
    if fill is not None and float(fill) < 0.42:
        directives.append(
            f"ZOOMED_OUT_FRAMING: hero_fill_ratio={float(fill):.2f} -> move sky dome, outer clouds, stars, "
            "and wide desk table OUTSIDE heroGroup, then call frameHero(heroGroup, dirVec, 1.10)."
        )
    if tel.get("hero_clipped") is True:
        directives.append(
            "HERO_CLIPPED: adjust frameHero(heroGroup, dirVec, 1.10) so all 8 Box3 corners sit inside NDC [-0.92, 0.92]."
        )
    for h in hints:
        if h not in directives:
            directives.append(h)

    est_vgr = max(1, min(len(checklist), int(round(craft / 10.0)) - (1 if hard_defects else 0)))
    return {
        "winner_idx": 0,
        "winner_reason": f"Selected top deterministic Layer-1 3D Oracle finalist (craft_3d={craft:.1f}/100, text-only local mode).",
        "art_direction_score": round(craft, 1),
        "vgr_checks": {},
        "vgr_pass": est_vgr,
        "vgr_total": len(checklist),
        "vgr_failed": hard_defects,
        "directives": directives[:5],
    }


# ---------------------------------------------------------------------------
# Stage 1 — Spatial, Grounding & Material Blueprint JSON (`max_tokens=3072`)
# ---------------------------------------------------------------------------


async def _stage1_spatial_blueprint(
    prompt: str,
    lang: str,
    *,
    chat_fn: Any,
    model: str,
    agg_usage: dict[str, int],
) -> dict[str, Any]:
    lang_label = (
        "Spanish (100% natural Spanish, ZERO English UI drift)"
        if lang == "es"
        else "the exact language of the user prompt"
    )
    sys_msg = (
        "You are a principal 3D technical art director designing a museum-grade Three.js r187 ESM scene blueprint.\n"
        "Output ONLY a single compact, valid JSON object (STRICTLY <= 700 words total — terse values, zero prose bloat!) "
        "with concrete spatial math, exact Y-grounding coordinates, clear sightline rules, material craft rules, "
        "tight hero framing rules, and the EXACT 3 presets requested by the user.\n"
        f"CRITICAL: `title`, `presets`, and `hud_spec` MUST be written in {lang_label}."
    )
    user_msg = (
        f"User 3D Scene Request:\n{prompt[:2800]}\n\n"
        "Return ONLY ONE compact valid JSON object (<=700 words total, no markdown prose outside JSON) with these exact keys:\n"
        "{\n"
        '  "title": "<evocative 2-5 word title in prompt language>",\n'
        '  "subtitle": "<short 4-7 word subtitle in prompt language>",\n'
        '  "palette": {"sky_zenith": "#2c6fbb", "sky_horizon": "#cfe8ff", "water_or_ground": "#...", "key_light": "#...", "rim_light": "#...", "accent_emissive": "#..."},\n'
        '  "y_grounding_stack": [\n'
        '    {"part": "<name>", "y_min": -3.0, "y_max": 0.0, "contact": "<exact Y math so NOTHING floats, sinks below waterY, or buries into a plate!>"}\n'
        "  ],\n"
        '  "camera_sightline_rule": "Place tall secondary props (desk lamps, large trees, torii/arches) at BACK-LEFT (-X, -Z) or sides — keep front-right (+X, +Z) camera corridor 100% unobstructed; orient primary focal features toward front-right 3/4 view.",\n'
        '  "hero_framing_rule": "Put ONLY core hero + plinth/island/vessel inside heroGroup; keep outer clouds, sky dome, stars, and wide outer desk table OUTSIDE heroGroup; call frameHero(heroGroup, dirVec, 1.10) so hero fills 48-68% of viewport with 0 clipping.",\n'
        '  "material_rules": [\n'
        '    "<domain-specific material law: azure daytime sky dome (#2c6fbb -> #cfe8ff); high architectural albedo contrast (dark charcoal-slate #28303d roofs vs vermilion #b63228 columns); translucent cutaway water walls (opacity 0.30-0.38, transparent:true, depthWrite:false); rich matte dark walnut (#2a1810, roughness >= 0.72); curved buoyant hulls with tall bulwarks rising 1.4-2.2 units above waterY>"\n'
        "  ],\n"
        '  "procedural_geometry_plan": [\n'
        '    {"part": "<subassembly>", "builder": "<concrete Three.js builder: subdivided curved eaves / ExtrudeGeometry rotated rotation.x=-Math.PI/2 / lofted hull / CatmullRomCurve3+TubeGeometry / LatheGeometry / InstancedMesh>"}\n'
        "  ],\n"
        '  "procedural_textures": ["<3-4 concise 512px CanvasTexture color+bump+roughness specs>"],\n'
        '  "shaders_and_fx": {"sky_dome": "<GLSL gradient+sun/moon/stars>", "water_or_caustics": "<animated ripples/caustics>", "particles": "<round CanvasTexture sprite mist/petals/dust/spray>"},\n'
        '  "presets": [\n'
        '    {"label": "<EXACT Preset 1 from user prompt>", "change": "<sky/lighting/mode change>"},\n'
        '    {"label": "<EXACT Preset 2 from user prompt>", "change": "<dramatically distinct change>"},\n'
        '    {"label": "<EXACT Preset 3 from user prompt>", "change": "<dramatically distinct change>"}\n'
        "  ],\n"
        '  "hud_spec": {"layout": "frameless top-left title + single compact glass pill strip top-right", "max_coverage_pct": 10}\n'
        "}"
    )
    try:
        resp = await _call_chat_backend(
            chat_fn,
            model,
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
            max_tokens=3072,
            temperature=0.25,
            timeout_sec=40.0,
            reasoning_effort="low",
        )
        if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
            _add_swarm_usage(agg_usage, resp["usage"])
        raw_txt, _ = _extract_choice_text(resp)
        parsed = extract_json_object(raw_txt)
        if isinstance(parsed, dict) and parsed:
            return parsed
    except Exception:
        pass

    return {
        "title": prompt[:64].strip(),
        "palette": {
            "sky_zenith": "#2c6fbb",
            "sky_horizon": "#cfe8ff",
            "key_light": "#fff1d6",
            "rim_light": "#88b8ff",
        },
        "y_grounding_stack": [
            {
                "part": "base_plinth_or_water",
                "y_min": -3.0,
                "y_max": 0.0,
                "contact": "Anchor all hero elements strictly on exact top surface Y with zero sinking or floating.",
            }
        ],
        "camera_sightline_rule": "Place tall secondary props at BACK-LEFT (-X, -Z); keep front-right (+X, +Z) camera corridor 100% unobstructed.",
        "hero_framing_rule": "Put ONLY core hero + plinth/island/vessel inside heroGroup; keep outer clouds, sky dome, stars, and wide outer desk OUTSIDE heroGroup; frameHero(heroGroup, dirVec, 1.10) so hero fills 48-68% of viewport.",
        "material_rules": [
            "Daytime exterior skies use a crisp cerulean-to-horizon gradient dome (#2c6fbb -> #cfe8ff).",
            "Cutaway ocean tank walls use translucent aquamarine water (opacity 0.30-0.38, transparent: true, depthWrite: false).",
            "Dark walnut surfaces use rich matte-satin #2a1810 (roughness >= 0.72).",
        ],
        "procedural_geometry_plan": [
            {"part": "hero_architecture", "builder": "ExtrudeGeometry, LatheGeometry, TubeGeometry, subdivided curved PlaneGeometry, InstancedMesh"}
        ],
        "procedural_textures": ["512px procedural CanvasTexture albedo+bump+roughness maps"],
        "shaders_and_fx": {
            "sky_dome": "Custom GLSL BackSide SphereGeometry zenith/horizon gradient + sun/moon disc",
            "water_or_caustics": "Animated vertex ripples + reflective surface or glowing caustics",
            "particles": "Soft radial makeRoundParticleTexture() sprites (never square PointsMaterial)",
        },
        "presets": [
            {"label": "Día" if lang == "es" else "Day", "change": "Bright sunlit studio/daylight"},
            {"label": "Atardecer" if lang == "es" else "Sunset", "change": "Golden hour warm glow & long shadows"},
            {"label": "Noche" if lang == "es" else "Night", "change": "Moonlit cool rim + bright warm emissive lanterns"},
        ],
        "hud_spec": {"layout": "top-left frameless title + top-right glass preset pill strip", "max_coverage_pct": 10},
    }


# ---------------------------------------------------------------------------
# Stage 2 — Zero-Copy KV Shared-Prefix Parallel 3D Builder Race
# ---------------------------------------------------------------------------


def _build_stage2_shared_prefix(
    prompt: str,
    blueprint: Mapping[str, Any],
    lang: str,
    contract: str = "",
) -> tuple[str, str]:
    """Build the 100% identical `(sys_msg, user_prefix)` shared across ALL Stage 2 lanes.

    Keeping `sys_msg` and `user_prefix` byte-identical across lanes enables near-100%
    RadixAttention / KV Prefix Cache reuse on local `oMLX` / `vllm-mlx` backends!
    """
    bp_json = json.dumps(blueprint, ensure_ascii=False, indent=2)[:5500]
    domain_contract = web_parallel_paths.DOMAIN_CONTRACTS["3d_scene"]
    lang_rule = (
        "100% SPANISH HUD MANDATE: Every visible title, subtitle, button, slider label, and tooltip MUST be in natural Spanish "
        "(e.g., Día / Atardecer / Noche, Estudio / Observatorio / Despiece). ZERO English UI words!"
        if lang == "es"
        else "Write 100% of visible HUD titles, buttons, and labels in the user's exact prompt language."
    )
    sys_msg = (
        "You are an exhibition-grade Three.js r187 technical artist and graphics engineer.\n"
        "Output ONLY ONE complete, self-contained HTML5 document (`<!DOCTYPE html>` through `</html>`) "
        "with ~850-1,250 crisp, modular lines and ZERO console/runtime errors.\n\n"
        f"{domain_contract}\n\n"
        "CRITICAL EMPIRICAL QUALITY INVARIANTS (NEVER VIOLATE):\n"
        "1. STRICT Y-GROUNDING & ZERO SINKING/FLOATING: follow the Blueprint `y_grounding_stack` equations literally — "
        "buoyant hulls sit PROUD above the waterline (keel submerged, full tapered freeboard & deck well above `waterY`), "
        "structures rest flush on their ground/plinth top Y, articulated arms/planets clear all base plates, and ZERO parts penetrate each other.\n"
        "2. CLEAR CAMERA SIGHTLINE & FRONT-3/4 HERO SHOWCASE: place tall secondary props (desk lamps, large trees, arches) strictly at BACK-LEFT (`-X, -Z`) or sides — "
        "keep the front-right 3/4 camera corridor (`+X, +Z`) 100% unobstructed! Orient signature features clearly toward the front-right 3/4 camera.\n"
        "3. UNIVERSAL THREE.JS CRAFT & MATERIAL REALISM INVARIANTS:\n"
        "   - ANTI-PRIMITIVE-SLOP: NEVER build pagoda roofs or grass from bare `ConeGeometry`, NEVER build trees from lollipop spheres/icosahedrons on sticks, NEVER build sails from upside-down hemispheres, and NEVER build ship hulls as boxy bricks or oval loaves.\n"
        "   - ROUND PARTICLE SPRITE RULE: NEVER render untextured `THREE.PointsMaterial` (produces ugly square artifacts in WebGL) — ALWAYS pass `map: makeRoundParticleTexture()`, `transparent: true`, `depthWrite: false`, `alphaTest: 0.01`!\n"
        "   - EXTRUDEGEOMETRY HORIZONTAL ORIENTATION RULE: `THREE.ExtrudeGeometry` extrudes along `+Z`; any flat horizontal toothed gear, clockwork plate, dial, or ring MUST be rotated `mesh.rotation.x = -Math.PI / 2` so gears lie flat and mesh coaxially in the XZ plane!\n"
        "   - EXTERIOR SKY & ARCHITECTURAL ALBEDO CONTRAST RULE: Daytime exterior skies MUST use a crisp luminous blue gradient dome (cerulean zenith `#2c6fbb` -> bright horizon `#cfe8ff`, NEVER muddy brown/gray/olive); architectural roofs & facades MUST maintain bold tonal value contrast (e.g., dark charcoal-slate roofs `#28303d` against lacquered vermilion columns `#b63228` and warm ivory shoji — NEVER bleached white-on-white!).\n"
        "   - BUOYANT HULL FREEBOARD & CUTAWAY CLARITY RULE: Any floating watercraft hull MUST have curved tapering bow/stern ribs with tall wooden bulwarks rising proudly `1.4-2.2` units above `waterY` (NEVER a flat raft flush with the water!), and cutaway fluid volumes MUST use crystal-translucent aquamarine side walls (`opacity: 0.30-0.38, transparent: true, depthWrite: false, side: THREE.DoubleSide`) revealing vibrant underwater coral, fish, lighting & Voronoi caustics!\n"
        "   - SURFACE AUTHENTICITY: dark walnut desks/tables MUST be rich matte-satin `#2a1810` (`roughness: 0.72, metalness: 0.05`, NEVER blown-out pale yellow); basalt cliffs/rocks MUST use sculpted faceted vertex-displaced & vertex-colored geometry (NEVER scribbled canvas lines!).\n"
        "4. MANDATORY r187 IBL + LIGHTING BALANCE: always attach `RoomEnvironment` PMREM `scene.environment` + `ACESFilmicToneMapping` (`toneMappingExposure` ~1.08-1.16) + `PCFSoftShadowMap` + key/hemi/rim/warm focal lights + custom atmospheric GLSL sky dome (NEVER flat black void or monochrome sky, NEVER crushed darks!).\n"
        "5. TIGHT 48-68% HERO FRAMING (`frameHero`) + `window.__APEX_3D__`: put ONLY the core hero + island/plinth/vessel inside `heroGroup` — keep outer clouds, sky dome, stars, distant particles, and wide outer desk table OUTSIDE `heroGroup`, then call `frameHero(heroGroup, dirVec, 1.10)` so `hero_clipped` is FALSE AND `hero_fill_ratio` lands cleanly at **0.45-0.65**. Expose `window.__APEX_3D__ = { scene, camera, renderer, controls, heroGroup, setPreset }`.\n"
        f"6. {lang_rule} Keep HUD razor-minimal (top-left frameless title + top-right compact pill strip ONLY; >=88% unobstructed canvas; ZERO sidebars or bottom bars!).\n"
        + (f"\nAdditional User Contract:\n{contract[:1200]}\n" if contract else "")
    )
    user_prefix = (
        f"User 3D Scene Request:\n{prompt}\n\n"
        "3D Studio Spatial, Grounding & Material Blueprint JSON (follow exact Y contacts, sightline, material laws, procedural builders & exact presets):\n"
        f"```json\n{bp_json}\n```\n\n"
        "Verified Self-Contained Three.js r187 Bootstrap Skeleton (use this exact importmap, PMREM RoomEnvironment, `makeRoundParticleTexture()`, `frameHero(heroGroup, dirVec, 1.10)`, and `window.__APEX_3D__` contract):\n"
        f"{_R187_BOOTSTRAP_SKELETON}\n\n"
        "Build the complete, breathtaking Three.js r187 HTML5 scene now. Output ONLY the complete HTML document from `<!DOCTYPE html>` to `</html>`."
    )
    return sys_msg, user_prefix


def _build_stage2_messages(
    prompt: str,
    blueprint: Mapping[str, Any],
    school_name: str,
    school_desc: str,
    lang: str,
    contract: str = "",
) -> list[dict[str, Any]]:
    """Append per-lane Design School strictly at the tail of user message for KV prefix sharing."""
    sys_msg, user_prefix = _build_stage2_shared_prefix(prompt, blueprint, lang, contract=contract)
    user_msg = f"{user_prefix}{DESIGN_SCHOOL_MARKER}{school_name}: {school_desc}"
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


# ---------------------------------------------------------------------------
# Stage 4 — Multimodal 3D Artistic Oracle Tournament & 10-Item VGR Critique
# ---------------------------------------------------------------------------


async def _stage4_multimodal_oracle_tournament(
    prompt: str,
    finalists: list[dict[str, Any]],
    *,
    vision_chat_fn: Any,
    vision_model: str,
    agg_usage: dict[str, int],
) -> dict[str, Any]:
    """Select the visual winner from top 1-2 finalists AND emit 10-item VGR grades + surgical directives."""
    checklist = _get_3d_vgr_checklist(prompt)
    checklist_lines = "\n".join(f"  - `{it['id']}`: {it['criterion']}" for it in checklist)
    has_pair = len(finalists) >= 2

    if has_pair:
        f_a, f_b = finalists[0], finalists[1]
        tel_block = (
            _format_telemetry_compact("CANDIDATE A", f_a["telemetry"], f_a["layer1"])
            + "\n"
            + _format_telemetry_compact("CANDIDATE B", f_b["telemetry"], f_b["layer1"])
        )
        text_prompt = (
            "You are a ruthless, museum-grade 3D Art Director & Graphics Technical Director.\n"
            f"User 3D Scene Request:\n{prompt[:1800]}\n\n"
            "You are shown TWO competing Three.js r187 3D scenes — each as a 4-panel multi-view contact sheet "
            "(1: Hero Initial, 2: Opposite 3/4 Orbit, 3: High Oblique/Detail, 4: Preset #2 Live).\n\n"
            f"Deterministic Layer-1 Forensic Telemetry:\n{tel_block}\n\n"
            "TASK (in ONE JSON response):\n"
            "1. Compare Candidate A vs Candidate B visually across ALL 4 panels and pick `winner` (`\"A\"` or `\"B\"`) "
            "based on authentic 3D silhouette craft, non-primitive curved geometry, PBR material/lighting depth, "
            "exact Y-grounding (no sunken hulls / buried parts / floating pieces), clear framing (no clipping / no foreground prop blocking camera), "
            "multi-angle completeness, live preset drama, and minimalist localized HUD.\n"
            "2. Grade the WINNING candidate strictly on EVERY ONE of these 10 binary YES/NO (true/false) 3D VGR items:\n"
            f"{checklist_lines}\n"
            "3. Emit 3-5 concrete, surgical Three.js elevation directives for the WINNER (prioritizing any failed VGR items: "
            "fixing primitive-slop silhouettes, sunken/floating Y-coordinates, blocking foreground props, frustum clipping, "
            "dark crushed shadows / missing IBL, weak preset transitions, or HUD bloat / language drift).\n\n"
            "Return ONLY valid JSON:\n"
            "{\n"
            '  "winner": "A" | "B",\n'
            '  "winner_reason": "<1-2 crisp sentences>",\n'
            '  "art_direction_score": 0-100,\n'
            '  "vgr_checks": {"<item_id>": true|false, ...},\n'
            '  "directives": ["<concrete Three.js fix 1>", "<concrete Three.js fix 2>", ...]\n'
            "}"
        )
        content_parts: list[dict[str, Any]] = [
            {"type": "text", "text": text_prompt},
            {"type": "text", "text": "CANDIDATE A — 4-Panel Multi-View Sheet:"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{f_a['telemetry']['contact_4panel_jpg_b64']}"}},
            {"type": "text", "text": "CANDIDATE B — 4-Panel Multi-View Sheet:"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{f_b['telemetry']['contact_4panel_jpg_b64']}"}},
        ]
    else:
        f_a = finalists[0]
        tel_block = _format_telemetry_compact("CANDIDATE A", f_a["telemetry"], f_a["layer1"])
        text_prompt = (
            "You are a ruthless, museum-grade 3D Art Director & Graphics Technical Director.\n"
            f"User 3D Scene Request:\n{prompt[:1800]}\n\n"
            "Inspect this 4-panel multi-view contact sheet (1: Hero Initial, 2: Opposite 3/4 Orbit, "
            "3: High Oblique/Detail, 4: Preset #2 Live).\n\n"
            f"Deterministic Layer-1 Forensic Telemetry:\n{tel_block}\n\n"
            "Grade strictly on EVERY ONE of these 10 binary YES/NO (true/false) 3D VGR items:\n"
            f"{checklist_lines}\n"
            "Then emit 3-5 concrete, surgical Three.js visual elevation directives fixing the biggest flaws.\n\n"
            "Return ONLY valid JSON:\n"
            "{\n"
            '  "winner": "A",\n'
            '  "winner_reason": "<1-2 crisp sentences>",\n'
            '  "art_direction_score": 0-100,\n'
            '  "vgr_checks": {"<item_id>": true|false, ...},\n'
            '  "directives": ["<concrete Three.js fix 1>", "<concrete Three.js fix 2>", ...]\n'
            "}"
        )
        content_parts = [
            {"type": "text", "text": text_prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{f_a['telemetry']['contact_4panel_jpg_b64']}"}},
        ]

    msgs = [
        {"role": "system", "content": "You are a strict museum 3D Art Director evaluating rendered Three.js scenes. Output ONLY valid JSON."},
        {"role": "user", "content": content_parts},
    ]

    parsed: dict[str, Any] | None = None
    try:
        resp = await _call_chat_backend(
            vision_chat_fn,
            vision_model,
            msgs,
            max_tokens=1600,
            temperature=0.1,
            timeout_sec=30.0,
            reasoning_effort="low",
        )
        if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
            _add_swarm_usage(agg_usage, resp["usage"])
        raw_txt, _ = _extract_choice_text(resp)
        cand = extract_json_object(raw_txt)
        if isinstance(cand, dict) and cand:
            parsed = cand
    except Exception:
        parsed = None

    if not isinstance(parsed, dict):
        return _build_text_only_oracle_result(finalists[0], checklist)

    win_letter = str(parsed.get("winner") or "A").strip().upper()
    winner_idx = 1 if (has_pair and win_letter == "B") else 0
    raw_checks = parsed.get("vgr_checks") if isinstance(parsed.get("vgr_checks"), dict) else {}
    vgr_checks: dict[str, bool] = {}
    vgr_failed: list[str] = []
    for it in checklist:
        cid = it["id"]
        alt_code = it.get("code", "")
        raw_val = raw_checks.get(cid, raw_checks.get(alt_code, False))
        val = bool(raw_val)
        vgr_checks[cid] = val
        if not val:
            vgr_failed.append(f"{cid}: {it['criterion']}")
    vgr_pass = sum(1 for v in vgr_checks.values() if v)
    raw_dirs = parsed.get("directives") if isinstance(parsed.get("directives"), list) else []
    directives = [str(d).strip() for d in raw_dirs if str(d).strip()][:5]
    art_score = float(parsed.get("art_direction_score") or (vgr_pass * 9.5))

    return {
        "winner_idx": winner_idx,
        "winner_reason": str(parsed.get("winner_reason") or "").strip(),
        "art_direction_score": round(max(0.0, min(100.0, art_score)), 1),
        "vgr_checks": vgr_checks,
        "vgr_pass": vgr_pass,
        "vgr_total": len(checklist),
        "vgr_failed": vgr_failed,
        "directives": directives,
    }


# ---------------------------------------------------------------------------
# Stage 5 — Surgical Elevation + Monotonic Lock (Vision or Deterministic)
# ---------------------------------------------------------------------------


async def _vision_confirm_improvement(
    prompt: str,
    before_sheet_b64: str,
    after_sheet_b64: str,
    before_summary: str,
    after_summary: str,
    directives: list[str],
    *,
    vision_chat_fn: Any,
    vision_model: str,
    agg_usage: dict[str, int],
) -> tuple[bool, str]:
    """Side-by-side Vision confirmation lock preventing any visual regression."""
    dir_txt = "\n".join(f"- {d}" for d in directives[:5]) or "- General 3D elevation"
    text_prompt = (
        "You are a strict 3D Visual QA Gatekeeper enforcing a monotonic quality lock.\n"
        f"User prompt: {prompt[:900]}\n\n"
        f"Target fixes requested:\n{dir_txt}\n\n"
        f"Telemetry:\n{before_summary}\n{after_summary}\n\n"
        "Compare IMAGE 1 (BEFORE) vs IMAGE 2 (AFTER) across all 4 panels.\n"
        "Accept AFTER (`\"accept\": true`) ONLY if AFTER is visually superior OR cleanly fixes critical defects "
        "(clipping, sunken/floating parts, dark lighting, primitive slop, HUD issues) WITHOUT regressing silhouette, "
        "detail richness, framing, or visual polish.\n"
        'Return ONLY JSON: {"accept": true|false, "winner": "AFTER"|"BEFORE", "reason": "<1 crisp sentence>"}'
    )
    msgs = [
        {"role": "system", "content": "You are a strict side-by-side 3D visual verifier. Output ONLY valid JSON."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": text_prompt},
                {"type": "text", "text": "IMAGE 1 — BEFORE (4-panel):"},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{before_sheet_b64}"}},
                {"type": "text", "text": "IMAGE 2 — AFTER (4-panel):"},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{after_sheet_b64}"}},
            ],
        },
    ]
    try:
        resp = await _call_chat_backend(
            vision_chat_fn,
            vision_model,
            msgs,
            max_tokens=360,
            temperature=0.0,
            timeout_sec=25.0,
            reasoning_effort="low",
        )
        if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
            _add_swarm_usage(agg_usage, resp["usage"])
        raw_txt, _ = _extract_choice_text(resp)
        parsed = extract_json_object(raw_txt)
        if isinstance(parsed, dict):
            acc = bool(parsed.get("accept")) and str(parsed.get("winner") or "AFTER").upper() != "BEFORE"
            return acc, str(parsed.get("reason") or "").strip()
    except Exception:
        pass
    return False, "vision_lock_unavailable"


def _apply_deterministic_heal_safe(html_code: str) -> str:
    """Run <5ms web_runtime_heal safely honoring both `.modified` and `.changed`."""
    try:
        from inkling_lab import web_runtime_heal as _wrh  # noqa: PLC0415

        res = _wrh.apply_deterministic_web_heals(html_code)
        if getattr(res, "modified", getattr(res, "changed", False)) and getattr(res, "html", None):
            return str(res.html)
    except Exception:
        pass
    return html_code


def _apply_surgical_search_replace(original_code: str, patch_text: str) -> tuple[str, int]:
    """Apply `<<<SEARCH / === / >>>REPLACE` (3-9 markers) with exact + whitespace-tolerant matching."""
    clean_patch = strip_thinking_tags(patch_text or "").strip()
    if not clean_patch:
        return original_code, 0

    block_re = re.compile(
        r"<{3,9}\s*SEARCH[ \t]*\r?\n(.*?)\r?\n={3,9}[ \t]*\r?\n(.*?)\r?\n>{3,9}\s*REPLACE",
        flags=re.DOTALL,
    )
    blocks = block_re.findall(clean_patch)
    if not blocks:
        return original_code, 0

    updated = original_code
    applied = 0

    def _norm_ws(line: str) -> str:
        return re.sub(r"\s+", " ", line.strip())

    for search_chunk, replace_chunk in blocks:
        if not search_chunk or not search_chunk.strip():
            continue
        if re.search(r"(?m)^={3,9}[ \t]*$", replace_chunk):
            replace_chunk = re.split(r"(?m)^={3,9}[ \t]*\r?\n?", replace_chunk)[-1]
        if re.search(r"(?m)^(?:<{3,9}\s*SEARCH|>{3,9}\s*REPLACE)[ \t]*$", replace_chunk):
            continue

        # 1. Exact substring match
        if search_chunk in updated:
            updated = updated.replace(search_chunk, replace_chunk, 1)
            applied += 1
            continue

        # 2. Indentation- & blank-line-tolerant line span match
        src_lines = updated.splitlines(keepends=True)
        needle_stripped = [ln.strip() for ln in search_chunk.splitlines() if ln.strip()]
        if not needle_stripped:
            continue
        non_empty_idxs = [i for i, ln in enumerate(src_lines) if ln.strip()]
        n_needle = len(needle_stripped)
        matched_span: tuple[int, int] | None = None

        for mode in ("stripped", "ws_norm"):
            target_seq = needle_stripped if mode == "stripped" else [_norm_ws(x) for x in needle_stripped]
            for pos in range(len(non_empty_idxs) - n_needle + 1):
                win = non_empty_idxs[pos : pos + n_needle]
                if win[-1] - win[0] > n_needle + 4:
                    continue
                if mode == "stripped":
                    ok = all(src_lines[wi].strip() == target_seq[k] for k, wi in enumerate(win))
                else:
                    ok = all(_norm_ws(src_lines[wi]) == target_seq[k] for k, wi in enumerate(win))
                if ok:
                    matched_span = (win[0], win[-1])
                    break
            if matched_span is not None:
                break

        if matched_span is not None:
            start_i, end_i = matched_span
            rep_body = replace_chunk if replace_chunk.endswith("\n") else (replace_chunk + "\n")
            updated = "".join(src_lines[:start_i]) + rep_body + "".join(src_lines[end_i + 1 :])
            applied += 1

    return updated, applied


# ---------------------------------------------------------------------------
# Public Entry Point: `run_apex_3d_studio`
# ---------------------------------------------------------------------------


async def run_apex_3d_studio(
    backend_chat: Any,
    backend_model: str,
    prompt: str,
    *,
    contract: str = "",
    level: str = "balanced",
    on_progress: Callable[[str], Awaitable[Any]] | None = None,
    backend_url: str | None = None,
    fast_backend_chat: Any = None,
    specialist_backend_chat: Any = None,
    fast_backend_model: str | None = None,
    specialist_backend_model: str | None = None,
    vision_backend_chat: Any = None,
    vision_backend_model: str | None = None,
    race_models: list[tuple[str, str, str]] | None = None,
    budget_sec: float | None = None,
) -> dict[str, Any]:
    """Execute the full local-MLX-first ApexSwarm 3D Studio v6.2 pipeline (Stages 1-5)."""
    _ = backend_url  # Retained for caller parity; all chat traffic flows through backend_chat slots.
    t0 = time.perf_counter()
    agg_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    norm_level = str(level or "balanced").strip().lower()
    lang = _detect_prompt_language(prompt)
    deadline_ts = (t0 + float(budget_sec)) if budget_sec else None

    lanes = _resolve_studio_lanes(
        norm_level,
        backend_chat=backend_chat,
        backend_model=backend_model,
        specialist_backend_chat=specialist_backend_chat,
        specialist_backend_model=specialist_backend_model,
        fast_backend_chat=fast_backend_chat,
        fast_backend_model=fast_backend_model,
        race_models=race_models,
    )

    has_vision = _is_multimodal_available(
        vision_backend_chat=vision_backend_chat,
        backend_model=backend_model,
        vision_backend_model=vision_backend_model,
    )
    active_vision_chat = vision_backend_chat if callable(vision_backend_chat) else (backend_chat if has_vision else None)
    active_vision_model = str(vision_backend_model or backend_model)

    # Prefer fast backend for compact Stage 1 JSON blueprint when available and capable.
    if callable(fast_backend_chat) and fast_backend_model and not _is_tiny_router_model(fast_backend_model):
        bp_chat_fn = fast_backend_chat
        bp_model = str(fast_backend_model)
    else:
        bp_chat_fn = backend_chat
        bp_model = str(backend_model)

    # --- Stage 1: Spatial, Grounding & Material Blueprint (`max_tokens=3072`) ---
    await _emit_progress(
        on_progress,
        f"[ApexSwarm · 3D Studio v6] Stage 1/5 — Drafting Spatial Y-Stack & PBR Blueprint ({bp_model})...\n",
    )
    t_s1 = time.perf_counter()
    blueprint = await _stage1_spatial_blueprint(
        prompt,
        lang,
        chat_fn=bp_chat_fn,
        model=bp_model,
        agg_usage=agg_usage,
    )
    blueprint_sec = round(time.perf_counter() - t_s1, 2)

    # --- Stage 2: Shared-Prefix Complementary-School Parallel 3D Builder Race ---
    lane_names = ", ".join(f"{ln.slot}:{ln.model}" for ln in lanes)
    await _emit_progress(
        on_progress,
        f"[ApexSwarm · 3D Studio v6] Stage 2/5 — Launching {len(lanes)} r187 builder lane(s) [{lane_names}]...\n",
    )
    t_s2 = time.perf_counter()

    async def _run_lane(idx: int, lane: StudioLane) -> dict[str, Any]:
        lt0 = time.perf_counter()
        msgs = _build_stage2_messages(
            prompt,
            blueprint,
            lane.school_name,
            lane.school_desc,
            lang,
            contract=contract,
        )
        try:
            resp = await _call_chat_backend(
                lane.chat_fn,
                lane.model,
                msgs,
                max_tokens=28672,
                temperature=lane.temperature,
                timeout_sec=180.0,
                reasoning_effort=lane.reasoning_effort,
            )
            usage = resp.get("usage") if isinstance(resp, dict) else None
            raw_txt, fin = _extract_choice_text(resp)
            html, truncated = _extract_html_clean(raw_txt, fin)
            if not html or len(html) < 400:
                return {
                    "ok": False,
                    "model": lane.model,
                    "slot": lane.slot,
                    "lane": idx,
                    "error": "empty_or_short_html",
                    "usage": usage,
                    "sec": round(time.perf_counter() - lt0, 2),
                }
            ok_val, _, val_err = await asyncio.to_thread(validate_web_artifact, html, "index.html")
            if not ok_val and truncated:
                return {
                    "ok": False,
                    "model": lane.model,
                    "slot": lane.slot,
                    "lane": idx,
                    "error": f"truncated:{val_err}",
                    "usage": usage,
                    "sec": round(time.perf_counter() - lt0, 2),
                }
            healed = _apply_deterministic_heal_safe(html)
            return {
                "ok": True,
                "model": lane.model,
                "slot": lane.slot,
                "school": lane.school_name,
                "effort": lane.reasoning_effort,
                "lane": idx,
                "html": healed,
                "truncated": truncated,
                "valid_syntax": ok_val,
                "usage": usage,
                "sec": round(time.perf_counter() - lt0, 2),
            }
        except asyncio.CancelledError:
            return {
                "ok": False,
                "model": lane.model,
                "slot": lane.slot,
                "lane": idx,
                "error": "straggler_cancelled",
                "usage": None,
                "sec": round(time.perf_counter() - lt0, 2),
            }
        except Exception as exc:
            return {
                "ok": False,
                "model": lane.model,
                "slot": lane.slot,
                "lane": idx,
                "error": f"{type(exc).__name__}: {str(exc)[:140]}",
                "usage": None,
                "sec": round(time.perf_counter() - lt0, 2),
            }

    lane_tasks: set[asyncio.Task[dict[str, Any]]] = {
        asyncio.create_task(_run_lane(i, ln)) for i, ln in enumerate(lanes)
    }
    valid_candidates: list[dict[str, Any]] = []
    grace_deadline: float | None = None
    straggler_grace_sec = 28.0

    while lane_tasks:
        wait_timeout: float | None = None
        if grace_deadline is not None:
            wait_timeout = max(0.05, grace_deadline - time.perf_counter())
        done, lane_tasks = await asyncio.wait(
            lane_tasks,
            timeout=wait_timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for t_done in done:
            try:
                item = t_done.result()
            except Exception:
                continue
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("usage"), dict):
                _add_swarm_usage(agg_usage, item["usage"])
            if item.get("ok") and item.get("html"):
                valid_candidates.append(item)
        if len(valid_candidates) >= 2 and grace_deadline is None and lane_tasks:
            grace_deadline = time.perf_counter() + straggler_grace_sec
        if grace_deadline is not None and time.perf_counter() >= grace_deadline and lane_tasks:
            cancelled_n = len(lane_tasks)
            for t_strag in list(lane_tasks):
                t_strag.cancel()
            await asyncio.gather(*lane_tasks, return_exceptions=True)
            await _emit_progress(
                on_progress,
                f"[ApexSwarm · 3D Studio v6] Stage 2/5 — {len(valid_candidates)} lanes ready; cancelled {cancelled_n} straggler(s).\n",
            )
            lane_tasks.clear()
            break

    race_sec = round(time.perf_counter() - t_s2, 2)

    if not valid_candidates:
        return {
            "html": "",
            "path": "apex_3d_studio_v6",
            "usage": agg_usage,
            "reference_assets": [],
            "stats": {
                "engine": "apex_3d_studio_v6",
                "level": norm_level,
                "vision_mode": "multimodal_vgr" if has_vision else "text_only_layer1",
                "lanes_configured": len(lanes),
                "wall_sec": round(time.perf_counter() - t0, 2),
                "blueprint_sec": blueprint_sec,
                "race_sec": race_sec,
                "candidates_generated": 0,
                "error": "all_lanes_failed",
            },
        }

    # --- Stage 3: Parallel Warm-Chromium 4-Panel Render + Layer-1 3D Oracle ---
    await _emit_progress(
        on_progress,
        f"[ApexSwarm · 3D Studio v6] Stage 3/5 — Rendering {len(valid_candidates)} candidate(s) in Warm Chromium & screening with Layer-1 3D Oracle...\n",
    )
    t_s3 = time.perf_counter()

    async def _render_and_score(cand: dict[str, Any]) -> dict[str, Any]:
        tel = await visual_judge.capture_3d_multiview_telemetry(
            cand["html"],
            prompt=prompt,
            timeout_sec=20.0,
        )
        l1 = _score_3d_layer1(cand["html"], tel, prompt)
        enriched = dict(cand)
        enriched["telemetry"] = tel
        enriched["layer1"] = l1
        js_n = len(tel.get("js_errors") or []) + len(tel.get("console_errors") or [])
        enriched["rank_key"] = (
            1 if (tel.get("ok") and not tel.get("canvas_dead")) else 0,
            1 if js_n == 0 else 0,
            1 if int(tel.get("webgl_mesh_count") or 0) >= 15 else 0,
            float(l1.get("craft_3d_100") or 0.0),
            len(cand["html"]),
        )
        return enriched

    rendered = await asyncio.gather(*(_render_and_score(c) for c in valid_candidates))
    render_sec = round(time.perf_counter() - t_s3, 2)
    rendered.sort(key=lambda c: c["rank_key"], reverse=True)

    healthy = [
        c
        for c in rendered
        if c["telemetry"].get("ok")
        and not c["telemetry"].get("canvas_dead")
        and float(c["layer1"].get("craft_3d_100") or 0.0) >= 35.0
    ]
    finalists = (healthy if healthy else rendered)[:2]

    # --- Stage 4: Multimodal 10-Item VGR Critique OR Deterministic Layer-1 Local Mode ---
    t_s4 = time.perf_counter()
    checklist = _get_3d_vgr_checklist(prompt)
    can_vision_judge = bool(
        has_vision
        and callable(active_vision_chat)
        and finalists
        and any(f["telemetry"].get("contact_4panel_jpg_b64") for f in finalists)
    )
    if can_vision_judge:
        await _emit_progress(
            on_progress,
            f"[ApexSwarm · 3D Studio v6] Stage 4/5 — Multimodal 3D Artistic Oracle Tournament ({len(finalists)} finalist(s), 10-item VGR)...\n",
        )
        oracle_res = await _stage4_multimodal_oracle_tournament(
            prompt,
            finalists,
            vision_chat_fn=active_vision_chat,
            vision_model=active_vision_model,
            agg_usage=agg_usage,
        )
        vision_mode = "multimodal_vgr"
    else:
        await _emit_progress(
            on_progress,
            f"[ApexSwarm · 3D Studio v6] Stage 4/5 — Text-Only Local Mode: Layer-1 3D Artistic Oracle selection ({len(finalists)} finalist(s))...\n",
        )
        oracle_res = _build_text_only_oracle_result(finalists[0], checklist)
        vision_mode = "text_only_layer1"
    oracle_sec = round(time.perf_counter() - t_s4, 2)

    winner = finalists[int(oracle_res.get("winner_idx") or 0)]
    best_html: str = winner["html"]
    best_tel: dict[str, Any] = winner["telemetry"]
    best_l1: dict[str, Any] = winner["layer1"]
    best_model: str = str(winner.get("model") or backend_model)
    vgr_pass = int(oracle_res.get("vgr_pass") or 0)
    vgr_total = int(oracle_res.get("vgr_total") or 10)
    art_score = float(oracle_res.get("art_direction_score") or 0.0)
    oracle_directives: list[str] = list(oracle_res.get("directives") or [])
    directives: list[str] = list(oracle_directives)
    raw_fill = best_tel.get("hero_fill_ratio")
    min_fill_target = 0.42 if norm_level == "balanced" else 0.45
    fill_too_small = (raw_fill is not None) and (float(raw_fill) < min_fill_target)
    if fill_too_small:
        directives.insert(
            0,
            f"ZOOMED_OUT_FRAMING: hero_fill_ratio={float(raw_fill):.2f} (<{min_fill_target:.2f}) -> move outer clouds, sky dome, stars, "
            "and wide outer desk table OUTSIDE heroGroup, then call frameHero(heroGroup, dirVec, 1.10) so the core hero "
            "fills 48-65% of the viewport cleanly with zero clipping!",
        )
    for d in (best_l1.get("hard_defects") or []):
        if d not in directives:
            directives.insert(0, d)
    directives = directives[:6]

    # --- Stage 5: Surgical-Only SEARCH/REPLACE Elevation + Monotonic Lock ---
    t_s5 = time.perf_counter()
    elevation_accepted = False
    elevation_rounds_run = 0
    last_elevation_mode = "none"

    best_craft_now = float(best_l1.get("craft_3d_100") or 0.0)
    best_js_err_n = len(best_tel.get("js_errors") or []) + len(best_tel.get("console_errors") or [])
    best_hard_defects = list(best_l1.get("hard_defects") or [])
    if can_vision_judge:
        already_museum_ready = (
            vgr_pass >= 9
            and best_craft_now >= (88.0 if norm_level == "balanced" else 90.0)
            and best_js_err_n == 0
            and bool(best_tel.get("has_ibl"))
            and best_tel.get("hero_clipped") is False
            and not fill_too_small
            and (norm_level == "balanced" or len(oracle_directives) < 2)
        )
    else:
        already_museum_ready = (
            best_craft_now >= (88.0 if norm_level == "balanced" else 90.0)
            and best_js_err_n == 0
            and bool(best_tel.get("has_ibl"))
            and best_tel.get("hero_clipped") is False
            and not fill_too_small
            and not best_hard_defects
        )

    max_rounds = 0 if norm_level == "fast" else (2 if norm_level in ("deep", "ultra") else 1)
    if already_museum_ready:
        await _emit_progress(
            on_progress,
            f"[ApexSwarm · 3D Studio v6] Stage 5/5 — Early-Exit Museum Lock! (vgr={vgr_pass}/{vgr_total}, craft={best_craft_now:.1f}, fill={raw_fill}, 0 errs, IBL=True, clip=False)\n",
        )
    elif max_rounds > 0 and directives:
        for rnd in range(1, max_rounds + 1):
            if deadline_ts is not None and (deadline_ts - time.perf_counter()) < 25.0:
                break
            elevation_rounds_run = rnd

            cur_craft = float(best_l1.get("craft_3d_100") or 0.0)
            cur_js_errs = len(best_tel.get("js_errors") or [])
            # Healthy base builds strictly use fast Surgical SEARCH/REPLACE mode (max_tokens=4096)
            # so working lighting/presets/syntax are NEVER regressed by full-file rewrites!
            surgical_only = (
                cur_js_errs == 0
                and not best_tel.get("canvas_dead")
                and cur_craft >= 70.0
            )
            last_elevation_mode = "surgical_patch" if surgical_only else "full_repair"

            use_vision_elev = bool(can_vision_judge and best_tel.get("contact_4panel_jpg_b64"))
            if use_vision_elev:
                polisher_chat = active_vision_chat
                polisher_model = active_vision_model
            elif callable(specialist_backend_chat) and specialist_backend_model and not surgical_only:
                polisher_chat = specialist_backend_chat
                polisher_model = str(specialist_backend_model)
            else:
                polisher_chat = backend_chat
                polisher_model = str(backend_model)

            await _emit_progress(
                on_progress,
                f"[ApexSwarm · 3D Studio v6] Stage 5/5 R{rnd}/{max_rounds} — {'Multimodal' if use_vision_elev else 'Text-Only'} 3D Elevation on {polisher_model} ({last_elevation_mode} · craft={cur_craft:.1f})...\n",
            )

            before_summary = _format_telemetry_compact("BEFORE", best_tel, best_l1)
            vgr_fail_txt = "\n".join(f"- {x}" for x in (oracle_res.get("vgr_failed") or [])[:6]) or "- None"
            dir_txt = "\n".join(f"{i + 1}. {d}" for i, d in enumerate(directives))
            html_payload = best_html[:90000]

            if surgical_only:
                format_inst = (
                    "STRICT SURGICAL PATCH MODE — DO NOT REWRITE THE WHOLE FILE!\n"
                    "Emit ONLY **2 to 5 exact, minimal `<<<<<<< SEARCH / ======= / >>>>>>> REPLACE` blocks** "
                    "targeting ONLY the top flaws above while leaving 100% of working r187 bootstrap, IBL, presets, and unaffected geometry untouched!\n"
                    "Exact format for each hunk:\n"
                    "<<<<<<< SEARCH\n<exact contiguous lines copied verbatim from CURRENT FULL HTML>\n=======\n<clean upgraded lines>\n>>>>>>> REPLACE"
                )
                elev_max_tok = 4096
                elev_timeout = 60.0
            else:
                format_inst = (
                    "The current build has runtime errors or low craft (<70). Output ONE complete, repaired, self-contained HTML5 document (`<!DOCTYPE html>` through `</html>`) "
                    "preserving all working structure and balanced exposure while fixing EVERY defect above."
                )
                elev_max_tok = 28672
                elev_timeout = 140.0

            elev_text = (
                f"You are a principal Three.js r187 technical artist performing a {'Multimodal' if use_vision_elev else 'Forensic Telemetry'} Visual Elevation pass.\n"
                + (
                    "Inspect the attached 4-panel rendered contact sheet of the CURRENT build alongside its telemetry and VGR critique.\n\n"
                    if use_vision_elev
                    else "Review the forensic WebGL/Box3/APCA/HUD telemetry and Layer-1 Artistic Oracle directives below.\n\n"
                )
                + f"User 3D Scene Request:\n{prompt[:1600]}\n\n"
                + f"Current Build Forensic Telemetry:\n{before_summary}\n\n"
                + f"Failed 3D VGR / Oracle Items:\n{vgr_fail_txt}\n\n"
                + f"Priority Surgical Elevation Directives (FIX EVERY ONE):\n{dir_txt}\n\n"
                + "PRESERVE LIGHTING CALIBRATION & SURGICAL ELEVATION RULES:\n"
                + "- Keep the working Three.js r187 ESM bootstrap (`three@0.187.0/build/three.module.min.js`, `OrbitControls`, `RoomEnvironment` PMREM IBL), `ACESFilmicToneMapping`, and balanced exposure (~1.05-1.18).\n"
                + "- Framing: if hero looks zoomed out (`fill < 0.42`) or clipped, keep sky dome/clouds/stars/wide desk OUTSIDE `heroGroup` and call `frameHero(heroGroup, dirVec, 1.10)`.\n"
                + "- Universal Craft Fixes: use soft radial-gradient `CanvasTexture` on `PointsMaterial` (never square dots), set `rotation.x = -Math.PI / 2` on flat horizontal `ExtrudeGeometry` gears/plates, keep cerulean daytime skies (`#2c6fbb` -> `#cfe8ff`) with high architectural albedo contrast, keep buoyant ship bulwarks rising proudly above `waterY`, and keep cutaway water walls crystal-translucent (`opacity: 0.30-0.38`).\n"
                + "- Keep `window.__APEX_3D__ = { scene, camera, renderer, controls, heroGroup, setPreset }` and 100% localized minimalist HUD intact.\n"
                + f"- {format_inst}\n\n"
                + f"CURRENT FULL HTML ({len(html_payload)} chars):\n```html\n{html_payload}\n```"
            )
            elev_sys = (
                "You are an exhibition-grade Three.js r187 artist applying minimal, surgical SEARCH/REPLACE patches. Output ONLY exact SEARCH/REPLACE blocks; never rewrite the full file, never regress working IBL or presets."
                if surgical_only
                else "You are an exhibition-grade Three.js r187 artist repairing and elevating a live 3D scene. Preserve balanced exposure and IBL; zero console errors."
            )
            if use_vision_elev:
                elev_msgs: list[dict[str, Any]] = [
                    {"role": "system", "content": elev_sys},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": elev_text},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{best_tel['contact_4panel_jpg_b64']}"}},
                        ],
                    },
                ]
            else:
                elev_msgs = [
                    {"role": "system", "content": elev_sys},
                    {"role": "user", "content": elev_text},
                ]

            try:
                elev_resp = await _call_chat_backend(
                    polisher_chat,
                    polisher_model,
                    elev_msgs,
                    max_tokens=elev_max_tok,
                    temperature=0.25,
                    timeout_sec=elev_timeout,
                    reasoning_effort="low",
                )
                if isinstance(elev_resp, dict) and isinstance(elev_resp.get("usage"), dict):
                    _add_swarm_usage(agg_usage, elev_resp["usage"])
                raw_elev, fin_elev = _extract_choice_text(elev_resp)
            except Exception:
                break

            cand_html = ""
            patched, n_app = _apply_surgical_search_replace(best_html, raw_elev)
            if n_app > 0 and patched != best_html:
                cand_html = patched
            if not cand_html:
                extracted, trunc_e = _extract_html_clean(raw_elev, fin_elev)
                if extracted and not trunc_e and len(extracted) >= 500:
                    cand_html = extracted

            if not cand_html or cand_html == best_html:
                break

            cand_html = _apply_deterministic_heal_safe(cand_html)
            ok_syn, _, _ = await asyncio.to_thread(validate_web_artifact, cand_html, "index.html")
            if not ok_syn:
                break

            cand_tel = await visual_judge.capture_3d_multiview_telemetry(
                cand_html,
                prompt=prompt,
                timeout_sec=20.0,
            )
            cand_l1 = _score_3d_layer1(cand_html, cand_tel, prompt)

            before_errs = len(best_tel.get("js_errors") or []) + len(best_tel.get("console_errors") or [])
            after_errs = len(cand_tel.get("js_errors") or []) + len(cand_tel.get("console_errors") or [])
            before_meshes = int(best_tel.get("webgl_mesh_count") or 0)
            after_meshes = int(cand_tel.get("webgl_mesh_count") or 0)
            before_craft = float(best_l1.get("craft_3d_100") or 0.0)
            after_craft = float(cand_l1.get("craft_3d_100") or 0.0)
            after_luma_p90 = float(cand_tel.get("luma_p90") or 120.0)
            before_defects_n = len(best_l1.get("hard_defects") or [])
            after_defects_n = len(cand_l1.get("hard_defects") or [])

            det_ok = bool(
                cand_tel.get("ok")
                and not cand_tel.get("canvas_dead")
                and after_luma_p90 >= 65.0
                and after_errs <= before_errs
                and (before_meshes == 0 or after_meshes >= int(before_meshes * 0.60))
                and after_craft >= (before_craft - 6.0)
            )
            if not det_ok:
                await _emit_progress(
                    on_progress,
                    f"[ApexSwarm · 3D Studio v6] Stage 5 R{rnd} rejected by deterministic guard (errs={after_errs}, craft={after_craft:.1f} vs {before_craft:.1f}) -> keeping verified winner!\n",
                )
                break

            if use_vision_elev and cand_tel.get("contact_4panel_jpg_b64"):
                after_summary = _format_telemetry_compact("AFTER", cand_tel, cand_l1)
                vis_ok, vis_reason = await _vision_confirm_improvement(
                    prompt,
                    best_tel["contact_4panel_jpg_b64"],
                    cand_tel.get("contact_4panel_jpg_b64") or "",
                    before_summary,
                    after_summary,
                    directives,
                    vision_chat_fn=active_vision_chat,
                    vision_model=active_vision_model,
                    agg_usage=agg_usage,
                )
                strong_det_win = (
                    after_craft >= before_craft + 10.0
                    and after_errs == 0
                    and after_defects_n < before_defects_n
                )
                accepted = bool(vis_ok or (vis_reason == "vision_lock_unavailable" and strong_det_win))
                lock_reason = vis_reason
            else:
                # Text-Only Local Mode: strict deterministic Monotonic Lock (must demonstrably improve!)
                accepted = bool(
                    (after_craft >= before_craft + 1.5 and after_errs <= before_errs)
                    or (after_errs < before_errs and after_craft >= before_craft)
                    or (after_defects_n < before_defects_n and after_craft >= before_craft)
                )
                lock_reason = (
                    f"deterministic_monotonic_gain (craft {before_craft:.1f}->{after_craft:.1f}, defects {before_defects_n}->{after_defects_n})"
                    if accepted
                    else f"deterministic_monotonic_no_gain (craft {before_craft:.1f}->{after_craft:.1f}, defects {before_defects_n}->{after_defects_n})"
                )

            if accepted:
                best_html = cand_html
                best_tel = cand_tel
                best_l1 = cand_l1
                elevation_accepted = True
                await _emit_progress(
                    on_progress,
                    f"[ApexSwarm · 3D Studio v6] Stage 5 R{rnd} ACCEPTED by Monotonic Lock! (craft {before_craft:.1f} -> {after_craft:.1f}; {lock_reason[:120]})\n",
                )
                if (
                    after_craft >= 90.0
                    and after_errs == 0
                    and bool(best_tel.get("has_ibl"))
                    and best_tel.get("hero_clipped") is False
                ):
                    break
            else:
                await _emit_progress(
                    on_progress,
                    f"[ApexSwarm · 3D Studio v6] Stage 5 R{rnd} rejected by Monotonic Lock ({lock_reason[:120]}) -> rollback preserved!\n",
                )
                break

    elevation_sec = round(time.perf_counter() - t_s5, 2)
    wall_sec = round(time.perf_counter() - t0, 2)

    final_js_errs = len(best_tel.get("js_errors") or []) + len(best_tel.get("console_errors") or [])
    clean_winner = bool(best_tel.get("ok") and not best_tel.get("canvas_dead") and final_js_errs == 0)

    compact_tel = {
        k: v
        for k, v in best_tel.items()
        if k not in ("hero_png_bytes", "hero_jpg_b64", "contact_4panel_jpg_b64")
    }

    return {
        "html": best_html,
        "path": "apex_3d_studio_v6",
        "usage": agg_usage,
        "reference_assets": [],
        "stats": {
            "engine": "apex_3d_studio_v6",
            "level": norm_level,
            "vision_mode": vision_mode,
            "lanes_configured": len(lanes),
            "lane_models": [ln.model for ln in lanes],
            "wall_sec": wall_sec,
            "blueprint_sec": blueprint_sec,
            "race_sec": race_sec,
            "render_sec": render_sec,
            "oracle_sec": oracle_sec,
            "elevation_sec": elevation_sec,
            "candidates_generated": len(valid_candidates),
            "candidates_rendered": len(rendered),
            "winner_model": best_model,
            "craft_3d_100": float(best_l1.get("craft_3d_100") or 0.0),
            "vgr_pass": vgr_pass,
            "vgr_total": vgr_total,
            "art_direction_score": art_score,
            "elevation_rounds": elevation_rounds_run,
            "elevation_mode": last_elevation_mode,
            "elevation_accepted": elevation_accepted,
            "clean_visual_winner": clean_winner,
            "playtest_verified": clean_winner,
            "telemetry": compact_tel,
        },
    }


__all__ = [
    "StudioLane",
    "run_apex_3d_studio",
]
