"""Comprehensive unit & Warm-Chromium integration tests for ApexSwarm 3D Studio v6.2."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_ROOT = REPO_ROOT / "scripts"
for _p in (str(REPO_ROOT), str(SCRIPTS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from inkling_lab import (  # noqa: E402
    aesthetic_oracle as ao,
    apex_3d_studio,
    studio_browser_lab,
    tool_opt,
    visual_judge,
    visual_taste_refiner as vtr,
    web_parallel_paths,
    web_playtester,
    web_runtime_heal,
)


def _make_sample_jpeg_b64() -> str:
    """Create a valid high-contrast JPEG sample for mocked Vision/telemetry unit tests."""
    try:
        from PIL import Image, ImageDraw

        w, h = 256, 160
        im = Image.new("RGB", (w, h), (32, 84, 164))
        draw = ImageDraw.Draw(im)
        for y in range(h):
            t = y / max(1, h - 1)
            r = int(44 + 160 * t)
            g = int(110 + 120 * t)
            b = int(188 + 62 * (1.0 - t))
            draw.line([(0, y), (w, y)], fill=(r, g, b))
        draw.rectangle([72, 92, 184, 138], fill=(32, 24, 20), outline=(245, 220, 150))
        draw.polygon([(58, 92), (128, 60), (198, 92)], fill=(182, 50, 40), outline=(252, 232, 180))
        draw.polygon([(74, 62), (128, 34), (182, 62)], fill=(40, 48, 61), outline=(255, 242, 200))
        for lx in range(84, 176, 18):
            draw.ellipse([lx - 4, 98, lx + 4, 108], fill=(255, 245, 190), outline=(45, 25, 15))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return base64.b64encode(b"\xff\xd8\xff\xd9").decode("ascii")


def _make_rich_3d_html(
    marker: str = "MUSEUM_PAGODA_V6",
    *,
    extra_pad: int = 0,
    include_external_font: bool = False,
) -> str:
    pad = ("\n<!-- " + ("x" * 120) + " -->") * extra_pad if extra_pad else ""
    font_link = (
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap" />'
        if include_external_font
        else ""
    )
    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Pagoda Flotante — {marker}</title>
{font_link}
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ width: 100%; height: 100%; overflow: hidden; background: #0c1424; font-family: system-ui, sans-serif; }}
  canvas {{ display: block; width: 100vw; height: 100vh; }}
  .hud-title {{ position: fixed; top: 18px; left: 22px; color: #f6f1e7; pointer-events: none; }}
  .hud-pills {{ position: fixed; top: 18px; right: 22px; display: flex; gap: 6px; padding: 6px; border-radius: 999px; background: rgba(12,18,28,0.68); }}
  .hud-pills button {{ border: 0; border-radius: 999px; padding: 6px 12px; color: #f2f5fb; background: transparent; cursor: pointer; }}
</style>
<script type="importmap">
{{
  "imports": {{
    "three": "https://unpkg.com/three@0.187.0/build/three.module.min.js",
    "three/addons/": "https://unpkg.com/three@0.187.0/examples/jsm/"
  }}
}}
</script>
</head>
<body>
<div class="hud-title"><h1>Pagoda Flotante</h1><p>Jardín imperial en el cielo</p></div>
<div class="hud-pills">
  <button class="active" data-preset="0">Día</button>
  <button data-preset="1">Atardecer</button>
  <button data-preset="2">Noche de Faroles</button>
</div>
<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';
import {{ RoomEnvironment }} from 'three/addons/environments/RoomEnvironment.js';

const renderer = new THREE.WebGLRenderer({{ antialias: true, preserveDrawingBuffer: true }});
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.14;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.9;

const camera = new THREE.PerspectiveCamera(42, window.innerWidth / window.innerHeight, 0.1, 400);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

function makePbrTexture(baseHex, accentHex) {{
  const c = document.createElement('canvas');
  c.width = 256; c.height = 256;
  const ctx = c.getContext('2d');
  ctx.fillStyle = baseHex; ctx.fillRect(0, 0, 256, 256);
  ctx.fillStyle = accentHex; ctx.fillRect(0, 0, 256, 32);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}}

const woodMap = makePbrTexture('#b63228', '#6e2018');
const roofMap = makePbrTexture('#28303d', '#18202c');
const stoneMap = makePbrTexture('#7c8288', '#5c636a');
const bumpMap = makePbrTexture('#808080', '#b8b8b8');
const roughMap = makePbrTexture('#999999', '#555555');

const skyMat = new THREE.ShaderMaterial({{
  side: THREE.BackSide,
  uniforms: {{
    uTop: {{ value: new THREE.Color('#2c6fbb') }},
    uBot: {{ value: new THREE.Color('#cfe8ff') }},
  }},
  vertexShader: 'varying vec3 vPos; void main(){{ vPos = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }}',
  fragmentShader: 'varying vec3 vPos; uniform vec3 uTop; uniform vec3 uBot; void main(){{ float h = clamp(normalize(vPos).y * 0.5 + 0.5, 0.0, 1.0); gl_FragColor = vec4(mix(uBot, uTop, h), 1.0); }}'
}});
scene.add(new THREE.Mesh(new THREE.SphereGeometry(180, 32, 20), skyMat));

const heroGroup = new THREE.Group();
scene.add(heroGroup);

const roofShape = new THREE.Shape();
roofShape.moveTo(-2.2, 0); roofShape.quadraticCurveTo(0, 1.5, 2.2, 0);
const bracketGeo = new THREE.ExtrudeGeometry(roofShape, {{ depth: 0.45, bevelEnabled: true, bevelThickness: 0.08, bevelSize: 0.06 }});
bracketGeo.center();
const finialGeo = new THREE.LatheGeometry([new THREE.Vector2(0.02, 0), new THREE.Vector2(0.35, 0.4), new THREE.Vector2(0.06, 1.5)], 20);
const branchCurve = new THREE.CatmullRomCurve3([new THREE.Vector3(-1.4, 0, 0), new THREE.Vector3(-0.6, 1.2, 0.3), new THREE.Vector3(0.5, 2.0, -0.2)]);
const branchGeo = new THREE.TubeGeometry(branchCurve, 24, 0.14, 12, false);

const woodMat = new THREE.MeshStandardMaterial({{ map: woodMap, bumpMap, roughnessMap: roughMap, roughness: 0.58, metalness: 0.08 }});
const tileMat = new THREE.MeshStandardMaterial({{ map: roofMap, bumpMap, roughness: 0.46, metalness: 0.18 }});
const stoneMat = new THREE.MeshStandardMaterial({{ map: stoneMap, roughness: 0.85, metalness: 0.04 }});

const roofMesh = new THREE.Mesh(bracketGeo, tileMat);
roofMesh.position.set(0, 1.6, 0);
const finialMesh = new THREE.Mesh(finialGeo, woodMat);
finialMesh.position.set(0, 2.4, 0);
const branchMesh = new THREE.Mesh(branchGeo, stoneMat);
heroGroup.add(roofMesh, finialMesh, branchMesh);

const bladeGeo = new THREE.PlaneGeometry(0.12, 0.55, 2, 4);
const grassInst = new THREE.InstancedMesh(bladeGeo, new THREE.MeshStandardMaterial({{ color: 0x3b7a42, side: THREE.DoubleSide }}), 180);
const dummy = new THREE.Object3D();
for (let i = 0; i < 180; i++) {{
  const a = (i / 180) * Math.PI * 2;
  const r = 0.8 + (i % 7) * 0.25;
  dummy.position.set(Math.cos(a) * r, 0.1, Math.sin(a) * r);
  dummy.rotation.y = a;
  dummy.updateMatrix();
  grassInst.setMatrixAt(i, dummy.matrix);
}}
heroGroup.add(grassInst);

const hemi = new THREE.HemisphereLight(0xdceeff, 0x3d3024, 0.9);
const keyLight = new THREE.DirectionalLight(0xfff1d6, 2.6);
keyLight.position.set(14, 22, 12);
keyLight.castShadow = true;
const rimLight = new THREE.DirectionalLight(0x88b8ff, 1.15);
rimLight.position.set(-14, 10, -12);
scene.add(hemi, keyLight, rimLight);

function frameHero(group, dirVec = new THREE.Vector3(0.68, 0.42, 0.72), margin = 1.10) {{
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
  for (const c of corners) {{
    const rel = c.clone().sub(center);
    const xProj = Math.abs(rel.dot(right));
    const yProj = Math.abs(rel.dot(camUp));
    const zProj = rel.dot(dir);
    dist = Math.max(dist, zProj + (yProj / Math.tan(vFov * 0.5)) * margin, zProj + (xProj / Math.tan(hFov * 0.5)) * margin);
  }}
  controls.target.copy(center);
  camera.position.copy(center).addScaledVector(dir, dist);
  camera.lookAt(center);
  controls.update();
}}
frameHero(heroGroup);

function setPreset(idx) {{
  if (idx === 1) {{
    skyMat.uniforms.uTop.value.set('#3d2252');
    skyMat.uniforms.uBot.value.set('#ff8f4a');
    keyLight.intensity = 1.9;
  }} else if (idx === 2) {{
    skyMat.uniforms.uTop.value.set('#081024');
    skyMat.uniforms.uBot.value.set('#1e3154');
    keyLight.intensity = 0.65;
  }} else {{
    skyMat.uniforms.uTop.value.set('#2c6fbb');
    skyMat.uniforms.uBot.value.set('#cfe8ff');
    keyLight.intensity = 2.6;
  }}
}}
document.querySelectorAll('.hud-pills button').forEach((btn, idx) => {{
  btn.addEventListener('click', () => setPreset(idx));
}});
window.__APEX_3D__ = {{ scene, camera, renderer, controls, heroGroup, setPreset, marker: '{marker}' }};
function animate() {{
  requestAnimationFrame(animate);
  heroGroup.rotation.y += 0.002;
  controls.update();
  renderer.render(scene, camera);
}}
animate();
</script>{pad}
</body>
</html>"""


_PRIMITIVE_SLOP_3D_HTML = """<!DOCTYPE html>
<html><head><title>Ship</title></head>
<body>
<script src="https://unpkg.com/three@0.160.0/build/three.min.js"></script>
<script>
const renderer = new THREE.WebGLRenderer();
renderer.setSize(window.innerWidth, window.innerHeight);
document.body.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(60, 1.6, 0.1, 100);
camera.position.set(0, 2, 5);
scene.add(new THREE.Mesh(new THREE.BoxGeometry(3, 1, 1), new THREE.MeshBasicMaterial({color: 0x663300})));
scene.add(new THREE.Mesh(new THREE.ConeGeometry(0.6, 2, 4), new THREE.MeshBasicMaterial({color: 0xffffff})));
scene.add(new THREE.Mesh(new THREE.BoxGeometry(0.3, 2, 0.3), new THREE.MeshBasicMaterial({color: 0x332211})));
renderer.render(scene, camera);
</script>
</body></html>"""


# ---------------------------------------------------------------------------
# 1. Offline Three.js r160 + r187 Asset Resolver & WebRuntimeHeal
# ---------------------------------------------------------------------------


def test_offline_three_asset_resolver_and_runtime_heal() -> None:
    expected_hits = [
        ("https://unpkg.com/three@0.160.0/build/three.min.js", 500_000),
        ("https://cdn.jsdelivr.net/npm/three@0.128.0/build/three.js", 500_000),
        ("https://unpkg.com/three@0.187.0/build/three.module.min.js", 300_000),
        ("https://unpkg.com/three@0.160.0/build/three.module.js", 300_000),
        ("https://cdn.jsdelivr.net/npm/three@0.158.0/build/three.module.js", 300_000),
        ("https://esm.sh/three@0.172.0", 300_000),
        ("https://unpkg.com/three@0.187.0/build/three.core.min.js", 300_000),
        ("https://unpkg.com/three@0.187.0/build/three.webgpu.min.js", 350_000),
        ("https://unpkg.com/three@0.187.0/build/three.tsl.min.js", 250_000),
        ("https://unpkg.com/three@0.187.0/examples/jsm/controls/OrbitControls.js", 10_000),
        ("https://unpkg.com/three@0.187.0/examples/jsm/environments/RoomEnvironment.js", 1_000),
    ]
    for url, min_bytes in expected_hits:
        res = studio_browser_lab.resolve_local_three_asset(url)
        assert res is not None, f"Expected offline hit for {url}"
        raw_bytes, ctype = res
        assert ctype == "application/javascript; charset=utf-8"
        assert len(raw_bytes) >= min_bytes

        vj_res = visual_judge._resolve_local_three_asset(url)
        assert vj_res is not None and len(vj_res[0]) >= min_bytes

    assert studio_browser_lab.resolve_local_three_asset("https://cdn.example.com/unrelated.js") is None
    assert (
        studio_browser_lab.resolve_local_three_asset(
            "https://unpkg.com/three@0.128.0/examples/js/controls/OrbitControls.js"
        )
        is None
    )
    assert hasattr(web_playtester, "_resolve_local_three_asset")

    # WebHealResult.changed property alias + idempotent r187 micro-heals
    legacy_3d = _make_rich_3d_html().replace(
        "https://unpkg.com/three@0.187.0/build/three.module.min.js",
        "https://unpkg.com/three@0.160.0/build/three.module.js",
    ).replace(
        "https://unpkg.com/three@0.187.0/examples/jsm/",
        "https://unpkg.com/three@0.160.0/examples/js/",
    )
    h1 = web_runtime_heal.apply_deterministic_web_heals(legacy_3d)
    assert h1.modified is True and h1.changed is True
    assert h1.to_dict().get("changed") is True
    assert "https://unpkg.com/three@0.187.0/build/three.module.min.js" in h1.html
    assert "https://unpkg.com/three@0.187.0/examples/jsm/" in h1.html
    h2 = web_runtime_heal.apply_deterministic_web_heals(h1.html)
    assert h2.modified is False and h2.changed is False and h2.applied_patches == []

    # Classic non-module UMD three.min.js stays untouched
    classic_res = web_runtime_heal.apply_deterministic_web_heals(_PRIMITIVE_SLOP_3D_HTML)
    assert "https://unpkg.com/three@0.160.0/build/three.min.js" in classic_res.html


# ---------------------------------------------------------------------------
# 2. Native 3D Artistic Oracle & 10-Item VGR Checklist
# ---------------------------------------------------------------------------


def test_aesthetic_oracle_3d_scene_scoring_and_vgr_checklist() -> None:
    rich_html = _make_rich_3d_html()
    assert ao.ArtifactKind.SCENE_3D.value == "3d_scene"
    assert ao.detect_artifact_kind(rich_html) == ao.ArtifactKind.SCENE_3D
    assert "3d_museum_craft" in ao.PUBLIC_TASTE_PRIORS

    checklist = ao.build_3d_vgr_binary_checklist(
        "Crea una escena 3D interactiva de una pagoda flotante con iluminación y presets en español"
    )
    assert len(checklist) == 10
    expected_keys = {
        "silhouette_authenticity",
        "non_primitive_curved_craft",
        "pbr_ibl_lighting_depth",
        "zero_floating_or_clipping",
        "framing_breathing_room",
        "atmosphere_sky_water_depth",
        "multi_angle_completeness",
        "preset_transformation_live",
        "minimalist_spanish_hud",
        "museum_wonder_parity",
    }
    assert {item["key"] for item in checklist} == expected_keys

    slop_rep = ao.evaluate_3d_scene_aesthetics(
        _PRIMITIVE_SLOP_3D_HTML,
        scene_telemetry={
            "webgl_mesh_count": 3,
            "webgl_triangle_count": 1800,
            "webgl_texture_count": 0,
            "webgl_light_count": 0,
            "has_ibl": False,
            "has_shadows": False,
            "hero_clipped": True,
            "hero_fill_ratio": 0.14,
            "hud_coverage_ratio": 0.02,
            "preset_delta": 0.0,
            "js_errors": [],
            "console_errors": [],
        },
        prompt="Crea un galeón pirata 3D en tormenta",
    )
    rich_rep = ao.evaluate_3d_scene_aesthetics(
        rich_html,
        scene_telemetry={
            "webgl_mesh_count": 380,
            "webgl_triangle_count": 165_000,
            "webgl_texture_count": 5,
            "webgl_light_count": 3,
            "has_ibl": True,
            "has_shadows": True,
            "hero_clipped": False,
            "hero_fill_ratio": 0.62,
            "hud_coverage_ratio": 0.06,
            "min_apca_lc": 72.0,
            "preset_delta": 14.5,
            "orbit_delta": 18.0,
            "luma_p10": 32.0,
            "luma_p50": 112.0,
            "luma_p90": 214.0,
            "spanish_ok": True,
            "js_errors": [],
            "console_errors": [],
        },
        prompt="Crea una pagoda flotante 3D interactiva",
    )

    slop_craft = float(slop_rep.details["craft_3d_100"])
    rich_craft = float(rich_rep.details["craft_3d_100"])
    assert slop_rep.kind == ao.ArtifactKind.SCENE_3D
    assert rich_rep.kind == ao.ArtifactKind.SCENE_3D
    assert slop_craft < 40.0, f"Primitive slop scored too high: {slop_craft}"
    assert rich_craft >= 85.0, f"Rich r187 PBR/IBL scene scored too low: {rich_craft}"
    assert (rich_craft - slop_craft) >= 45.0


# ---------------------------------------------------------------------------
# 3. Visual Taste Refiner 3D Protection & r187 Web Parallel Paths Routing
# ---------------------------------------------------------------------------


def test_visual_taste_refiner_3d_protection_and_parallel_paths_r187() -> None:
    large_3d_html = _make_rich_3d_html(marker="TAIL_SENTINEL_48KB", extra_pad=380)
    assert len(large_3d_html) > 45_000
    assert vtr.is_3d_scene_artifact(large_3d_html, "Crea una pagoda 3D flotante") is True
    assert vtr.is_3d_scene_artifact("<!doctype html><html><body><h1>Finance Dashboard</h1></body></html>", "dashboard") is False

    audit = vtr.VisualTasteAudit(
        ok=True,
        is_3d_scene=True,
        craft_index_100=68.0,
        ao_score=6.8,
        hard_defects=["HERO_CLIPPED"],
        taste_defects=["Add stronger rim light contrast"],
        scene_3d_telemetry={"webgl_mesh_count": 210, "has_ibl": True, "hero_clipped": True},
    )
    msgs = vtr.build_refinement_prompt(
        "Crea una pagoda 3D flotante",
        large_3d_html,
        audit,
        round_idx=1,
        clean_room_rebuild=True,
        surgical_diff_mode=False,
    )
    combined = "\n".join(str(m.get("content") or "") for m in msgs)
    assert "ZERO external links" not in combined
    assert "11–18 KB" not in combined and "11-18 KB" not in combined
    assert "TAIL_SENTINEL_48KB" in combined, "3D HTML was truncated at 36 KB!"
    assert "three@0.187.0/build/three.module.min.js" in combined

    # web_parallel_paths r187 contract + full diorama routing for orrery & solar system
    contract_3d = web_parallel_paths.DOMAIN_CONTRACTS["3d_scene"]
    assert "three@0.187.0/build/three.module.min.js" in contract_3d
    assert "RoomEnvironment" in contract_3d
    assert "window.__APEX_3D__" in contract_3d
    assert web_parallel_paths._is_focused_3d_app("Interactive brass clockwork orrery diorama") is False
    assert web_parallel_paths._is_focused_3d_app("Interactive 3D solar system observatory") is False
    assert web_parallel_paths._is_focused_3d_app("Interactive 3D Rubik cube solver") is True


# ---------------------------------------------------------------------------
# 4. Warm Chromium Offline r187 Multi-View Capture Smoke Test
# ---------------------------------------------------------------------------


def test_warm_chromium_offline_r187_multiview_capture() -> None:
    if visual_judge._load_async_playwright() is None:
        pytest.skip("Playwright not installed")

    html = _make_rich_3d_html(marker="WARM_CHROMIUM_SMOKE", include_external_font=True)

    async def _run() -> None:
        try:
            tel = await visual_judge.capture_3d_multiview_telemetry(
                html,
                prompt="Crea una pagoda flotante 3D con presets en español",
                timeout_sec=20.0,
            )
            assert tel["ok"] is True, f"Capture failed: {tel.get('error')}"
            assert tel["js_errors"] == []
            assert tel["console_errors"] == []
            assert tel["hook_captured"] is True
            assert tel["has_ibl"] is True
            assert tel["has_shadows"] is True
            assert tel["canvas_dead"] is False
            assert tel["webgl_mesh_count"] >= 4
            assert tel["webgl_triangle_count"] > 500
            assert tel["spanish_ok"] is True
            assert len(tel["hero_png_bytes"]) > 5_000
            assert tel["preset_visual_delta"] > 1.0

            # Contact sheet is exact 1280x720 4-panel JPEG
            from PIL import Image

            sheet_raw = base64.b64decode(tel["contact_4panel_jpg_b64"])
            with Image.open(io.BytesIO(sheet_raw)) as im:
                assert im.size == (1280, 720)
        finally:
            await visual_judge.close_warm_browser()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. Local-MLX Dynamic Lanes, KV Shared Prefix & Surgical Patch Applier
# ---------------------------------------------------------------------------


def test_local_mlx_lane_resolution_shared_prefix_and_surgical_applier(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APEX_3D_STUDIO_LANES", raising=False)

    async def _dummy_chat(_pl: dict[str, Any]) -> dict[str, Any]:
        return {}

    # 48 GB Eco-VRAM single-model tier: fast->1, balanced->2, deep->3
    l_fast = apex_3d_studio._resolve_studio_lanes("fast", backend_chat=_dummy_chat, backend_model="qwen3-coder-30b-mlx")
    l_bal = apex_3d_studio._resolve_studio_lanes("balanced", backend_chat=_dummy_chat, backend_model="qwen3-coder-30b-mlx")
    l_deep = apex_3d_studio._resolve_studio_lanes("deep", backend_chat=_dummy_chat, backend_model="qwen3-coder-30b-mlx")
    assert len(l_fast) == 1
    assert len(l_bal) == 2
    assert len(l_deep) == 3
    assert all(ln.model == "qwen3-coder-30b-mlx" for ln in l_bal)

    # 128 GB M5 Max co-resident multi-backend tier: uses primary + specialist + fast (skips tiny 4B router)
    l_cores = apex_3d_studio._resolve_studio_lanes(
        "balanced",
        backend_chat=_dummy_chat,
        backend_model="qwen3-coder-30b-mlx",
        specialist_backend_chat=_dummy_chat,
        specialist_backend_model="llama-3.3-70b-mlx",
        fast_backend_chat=_dummy_chat,
        fast_backend_model="gemma-4-26b-mlx",
    )
    assert [ln.model for ln in l_cores] == ["qwen3-coder-30b-mlx", "llama-3.3-70b-mlx", "gemma-4-26b-mlx"]
    assert [ln.slot for ln in l_cores] == ["primary", "specialist", "fast"]

    l_skip_tiny = apex_3d_studio._resolve_studio_lanes(
        "balanced",
        backend_chat=_dummy_chat,
        backend_model="qwen3-coder-30b-mlx",
        fast_backend_chat=_dummy_chat,
        fast_backend_model="qwen3.5-4b-mlx",
    )
    assert all(ln.model == "qwen3-coder-30b-mlx" for ln in l_skip_tiny)

    # Zero-Copy KV Prefix Sharing across Stage 2 lanes for oMLX / vllm-mlx RadixAttention
    bp = {"title": "Pagoda", "y_grounding_stack": [{"part": "base", "y_min": -1, "y_max": 0}]}
    m0 = apex_3d_studio._build_stage2_messages("Pagoda 3D", bp, "School A", "Desc A", "es")
    m1 = apex_3d_studio._build_stage2_messages("Pagoda 3D", bp, "School B", "Desc B", "es")
    assert m0[0]["content"] == m1[0]["content"], "System prompt must be byte-identical across lanes"
    p0 = m0[1]["content"].split(tool_opt.DESIGN_SCHOOL_MARKER)[0]
    p1 = m1[1]["content"].split(tool_opt.DESIGN_SCHOOL_MARKER)[0]
    assert p0 == p1, "User prefix before DESIGN_SCHOOL_MARKER must be byte-identical across lanes"

    # Surgical SEARCH/REPLACE applier (exact + whitespace-tolerant + 3-marker form)
    src = "const exposure = 0.85;\n  function frameHero(g) { return 1.04; }\n"
    patch = (
        "<<<SEARCH\nconst exposure = 0.85;\n===\nconst exposure = 1.14;\n>>>REPLACE\n"
        "<<<<<<< SEARCH\nfunction frameHero(g) { return 1.04; }\n=======\n  function frameHero(g) { return 1.10; }\n>>>>>>> REPLACE"
    )
    updated, n_app = apex_3d_studio._apply_surgical_search_replace(src, patch)
    assert n_app == 2
    assert "const exposure = 1.14;" in updated
    assert "return 1.10;" in updated


# ---------------------------------------------------------------------------
# 6. End-to-End 3D Studio v6.2: 48 GB Text-Only Mode + 128 GB Multimodal VGR Mode
# ---------------------------------------------------------------------------


def _make_mock_tel(
    img_b64: str,
    *,
    has_ibl: bool,
    hero_clipped: bool,
    meshes: int = 360,
    tris: int = 180_000,
    js_errors: list[str] | None = None,
    hero_fill_ratio: float = 0.62,
) -> dict[str, Any]:
    return {
        "ok": True,
        "canvas_dead": False,
        "canvas_rgb_std": 52.0,
        "js_errors": list(js_errors or []),
        "console_errors": [],
        "webgl_mesh_count": meshes,
        "webgl_triangle_count": tris,
        "webgl_texture_count": 5,
        "webgl_light_count": 3,
        "has_ibl": has_ibl,
        "has_shadows": True,
        "hero_clipped": hero_clipped,
        "hero_fill_ratio": hero_fill_ratio,
        "hud_coverage_ratio": 0.06,
        "min_apca_lc": 76.0,
        "preset_delta": 14.0,
        "preset_visual_delta": 14.0,
        "orbit_delta": 16.0,
        "luma_p10": 35.0,
        "luma_p50": 118.0,
        "luma_p90": 212.0,
        "spanish_ok": True,
        "hero_png_bytes": base64.b64decode(img_b64),
        "contact_4panel_jpg_b64": img_b64,
    }


def test_apex_3d_studio_48gb_text_only_graceful_mode_accept_and_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    img_b64 = _make_sample_jpeg_b64()
    base_html = _make_rich_3d_html(marker="LOCAL_48GB_BASE")
    seen_payloads: list[dict[str, Any]] = []

    async def fake_tel_accept(html_code: str, prompt: str = "", timeout_sec: float = 18.0) -> dict[str, Any]:
        if "LOCAL_48GB_SURGICAL_OK" in html_code:
            return _make_mock_tel(img_b64, has_ibl=True, hero_clipped=False, meshes=380, tris=190_000)
        return _make_mock_tel(img_b64, has_ibl=True, hero_clipped=True, meshes=300, tris=140_000, hero_fill_ratio=0.36)

    async def fake_text_only_chat(pl: dict[str, Any]) -> dict[str, Any]:
        seen_payloads.append(pl)
        # Assert ZERO image_url payloads ever sent in Text-Only Local Mode!
        for m in pl.get("messages") or []:
            assert not isinstance(m.get("content"), list), "Text-only backend must never receive multimodal image_url lists!"
        txt = json.dumps(pl.get("messages") or [])
        if "y_grounding_stack" in txt and "importmap" not in txt:
            return {"choices": [{"message": {"content": json.dumps({"title": "Pagoda Flotante", "y_grounding_stack": []})}, "finish_reason": "stop"}]}
        if "STRICT SURGICAL PATCH MODE" in txt:
            assert pl["max_tokens"] == 4096
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                "<<<<<<< SEARCH\n"
                                "window.__APEX_3D__ = { scene, camera, renderer, controls, heroGroup, setPreset, marker: 'LOCAL_48GB_BASE' };\n"
                                "=======\n"
                                "window.__APEX_3D__ = { scene, camera, renderer, controls, heroGroup, setPreset, marker: 'LOCAL_48GB_SURGICAL_OK' };\n"
                                ">>>>>>> REPLACE"
                            )
                        },
                        "finish_reason": "stop",
                    }
                ]
            }
        return {"choices": [{"message": {"content": f"```html\n{base_html}\n```"}, "finish_reason": "stop"}]}

    monkeypatch.setattr(visual_judge, "capture_3d_multiview_telemetry", fake_tel_accept)
    res_ok = asyncio.run(
        apex_3d_studio.run_apex_3d_studio(
            fake_text_only_chat,
            "qwen3-coder-30b-mlx",
            "Crea una pagoda flotante 3D interactiva",
            level="balanced",
            vision_backend_chat=None,
        )
    )
    assert res_ok["path"] == "apex_3d_studio_v6"
    assert res_ok["stats"]["vision_mode"] == "text_only_layer1"
    assert res_ok["stats"]["lanes_configured"] == 2
    assert res_ok["stats"]["elevation_mode"] == "surgical_patch"
    assert res_ok["stats"]["elevation_accepted"] is True
    assert "LOCAL_48GB_SURGICAL_OK" in res_ok["html"]

    # Monotonic rollback in Text-Only Local Mode when patch introduces a regression
    async def fake_tel_regress(html_code: str, prompt: str = "", timeout_sec: float = 18.0) -> dict[str, Any]:
        if "LOCAL_48GB_SURGICAL_OK" in html_code:
            return _make_mock_tel(img_b64, has_ibl=False, hero_clipped=True, meshes=20, tris=2_000, js_errors=["ReferenceError: x"])
        return _make_mock_tel(img_b64, has_ibl=True, hero_clipped=True, meshes=300, tris=140_000, hero_fill_ratio=0.36)

    monkeypatch.setattr(visual_judge, "capture_3d_multiview_telemetry", fake_tel_regress)
    res_rb = asyncio.run(
        apex_3d_studio.run_apex_3d_studio(
            fake_text_only_chat,
            "qwen3-coder-30b-mlx",
            "Crea una pagoda flotante 3D interactiva",
            level="balanced",
            vision_backend_chat=None,
        )
    )
    assert res_rb["stats"]["elevation_rounds"] == 1
    assert res_rb["stats"]["elevation_accepted"] is False
    assert "LOCAL_48GB_BASE" in res_rb["html"]
    assert "LOCAL_48GB_SURGICAL_OK" not in res_rb["html"]


def test_apex_3d_studio_128gb_coresident_multimodal_vgr_accept_and_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    img_b64 = _make_sample_jpeg_b64()
    lane_primary_html = _make_rich_3d_html(marker="CORESIDENT_PRIMARY")
    lane_spec_html = _make_rich_3d_html(marker="CORESIDENT_SPEC")
    lane_fast_html = _make_rich_3d_html(marker="CORESIDENT_FAST")

    called_slots: list[str] = []

    async def primary_chat(pl: dict[str, Any]) -> dict[str, Any]:
        called_slots.append("primary")
        return {"choices": [{"message": {"content": f"```html\n{lane_primary_html}\n```"}, "finish_reason": "stop"}]}

    async def spec_chat(pl: dict[str, Any]) -> dict[str, Any]:
        called_slots.append("specialist")
        return {"choices": [{"message": {"content": f"```html\n{lane_spec_html}\n```"}, "finish_reason": "stop"}]}

    async def fast_chat(pl: dict[str, Any]) -> dict[str, Any]:
        called_slots.append("fast")
        txt = json.dumps(pl.get("messages") or [])
        if "y_grounding_stack" in txt and "importmap" not in txt:
            return {"choices": [{"message": {"content": json.dumps({"title": "Pagoda Flotante", "y_grounding_stack": []})}, "finish_reason": "stop"}]}
        return {"choices": [{"message": {"content": f"```html\n{lane_fast_html}\n```"}, "finish_reason": "stop"}]}

    # Case 1: Multimodal VGR + Stage 5 Surgical SEARCH/REPLACE Accepted via Vision Lock
    vision_calls_accept: list[dict[str, Any]] = []

    async def vision_chat_accept(pl: dict[str, Any]) -> dict[str, Any]:
        vision_calls_accept.append(pl)
        txt = json.dumps(pl.get("messages") or [])
        if "STRICT SURGICAL PATCH MODE" in txt:
            assert pl["max_tokens"] == 4096
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                "<<<<<<< SEARCH\n"
                                "window.__APEX_3D__ = { scene, camera, renderer, controls, heroGroup, setPreset, marker: 'CORESIDENT_PRIMARY' };\n"
                                "=======\n"
                                "window.__APEX_3D__ = { scene, camera, renderer, controls, heroGroup, setPreset, marker: 'CORESIDENT_VGR_ELEVATED' };\n"
                                ">>>>>>> REPLACE"
                            )
                        },
                        "finish_reason": "stop",
                    }
                ]
            }
        if "BEFORE" in txt and "AFTER" in txt:
            return {"choices": [{"message": {"content": json.dumps({"accept": True, "winner": "AFTER", "reason": "Tighter framing and cleaner silhouette"})}, "finish_reason": "stop"}]}
        checks = {f"VGR3D_{i:02d}": (i <= 7) for i in range(1, 11)}
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({
                            "winner": "A",
                            "winner_reason": "Primary lane has richer silhouettes",
                            "art_direction_score": 78,
                            "vgr_checks": checks,
                            "directives": ["Tighten hero framing margin to 1.10"],
                        })
                    },
                    "finish_reason": "stop",
                }
            ]
        }

    async def fake_tel_multi(html_code: str, prompt: str = "", timeout_sec: float = 18.0) -> dict[str, Any]:
        if "CORESIDENT_VGR_ELEVATED" in html_code:
            return _make_mock_tel(img_b64, has_ibl=True, hero_clipped=False, meshes=420, tris=210_000, hero_fill_ratio=0.58)
        if "CORESIDENT_PRIMARY" in html_code:
            return _make_mock_tel(img_b64, has_ibl=True, hero_clipped=False, meshes=360, tris=180_000, hero_fill_ratio=0.38)
        return _make_mock_tel(img_b64, has_ibl=True, hero_clipped=False, meshes=260, tris=120_000, hero_fill_ratio=0.38)

    monkeypatch.setattr(visual_judge, "capture_3d_multiview_telemetry", fake_tel_multi)
    res_acc = asyncio.run(
        apex_3d_studio.run_apex_3d_studio(
            primary_chat,
            "qwen3-coder-30b-mlx",
            "Crea una pagoda flotante 3D interactiva",
            level="balanced",
            specialist_backend_chat=spec_chat,
            specialist_backend_model="llama-3.3-70b-mlx",
            fast_backend_chat=fast_chat,
            fast_backend_model="gemma-4-26b-mlx",
            vision_backend_chat=vision_chat_accept,
            vision_backend_model="gemma-4-26b-vlm-mlx",
        )
    )
    assert res_acc["stats"]["vision_mode"] == "multimodal_vgr"
    assert res_acc["stats"]["lanes_configured"] == 3
    assert {"primary", "specialist", "fast"}.issubset(set(called_slots))
    assert res_acc["stats"]["elevation_mode"] == "surgical_patch"
    assert res_acc["stats"]["elevation_accepted"] is True
    assert "CORESIDENT_VGR_ELEVATED" in res_acc["html"]
    assert len(vision_calls_accept) == 3  # Stage 4 VGR + Stage 5 Surgical Patch + Vision Monotonic Lock

    # Case 2: Vision Monotonic Lock rejects regression -> preserves CORESIDENT_PRIMARY
    async def vision_chat_reject(pl: dict[str, Any]) -> dict[str, Any]:
        txt = json.dumps(pl.get("messages") or [])
        if "STRICT SURGICAL PATCH MODE" in txt:
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                "<<<<<<< SEARCH\n"
                                "window.__APEX_3D__ = { scene, camera, renderer, controls, heroGroup, setPreset, marker: 'CORESIDENT_PRIMARY' };\n"
                                "=======\n"
                                "window.__APEX_3D__ = { scene, camera, renderer, controls, heroGroup, setPreset, marker: 'CORESIDENT_VGR_ELEVATED' };\n"
                                ">>>>>>> REPLACE"
                            )
                        },
                        "finish_reason": "stop",
                    }
                ]
            }
        if "BEFORE" in txt and "AFTER" in txt:
            return {"choices": [{"message": {"content": json.dumps({"accept": False, "winner": "BEFORE", "reason": "Regressed shadow balance"})}, "finish_reason": "stop"}]}
        checks = {f"VGR3D_{i:02d}": (i <= 7) for i in range(1, 11)}
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({
                            "winner": "A",
                            "winner_reason": "Primary lane selected",
                            "art_direction_score": 78,
                            "vgr_checks": checks,
                            "directives": ["Tighten hero framing margin to 1.10"],
                        })
                    },
                    "finish_reason": "stop",
                }
            ]
        }

    res_rej = asyncio.run(
        apex_3d_studio.run_apex_3d_studio(
            primary_chat,
            "qwen3-coder-30b-mlx",
            "Crea una pagoda flotante 3D interactiva",
            level="balanced",
            specialist_backend_chat=spec_chat,
            specialist_backend_model="llama-3.3-70b-mlx",
            fast_backend_chat=fast_chat,
            fast_backend_model="gemma-4-26b-mlx",
            vision_backend_chat=vision_chat_reject,
            vision_backend_model="gemma-4-26b-vlm-mlx",
        )
    )
    assert res_rej["stats"]["elevation_rounds"] == 1
    assert res_rej["stats"]["elevation_accepted"] is False
    assert "CORESIDENT_PRIMARY" in res_rej["html"]
    assert "CORESIDENT_VGR_ELEVATED" not in res_rej["html"]
