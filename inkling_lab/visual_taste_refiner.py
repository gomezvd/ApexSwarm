"""Closed-Loop Visual Taste, VGR Vision Gate & DOM/Canvas Refinement Ratchet (`visual_taste_refiner.py` v5.7.2 — Multimodal Screenshot-Grounded Studio Elevation & Visual Tournament Lock).

Combines:
  - Layer 1 Deterministic Real-Browser Forensic Audit (1440x900 headless Chromium):
      1. Cropped Canvas RGB Health (`canvas_rgb_std`, `canvas_content_ratio`, `canvas_luma_span`, `canvas_is_dead`)
      2. Real DOM Geometry, Occlusion (`elementFromPoint`), Slider/Label Collision & Clipping
      3. Real Computed DOM APCA Contrast (walking opaque ancestor backgrounds)
      4. Language Fidelity (Spanish prompt vs English UI drift) & System-Prompt Leak Detection
      5. Custom Range-Slider Styling Audit + Layer-1 Aesthetic Oracle + Empirical WebDev-Arena Prior
  - Layer 2 Mandatory 8-Item Binary VGR Vision Art-Director Gate (when `vision_chat` is available):
      Prevents Layer-1 Goodharting (e.g. a clean but boring static word scoring 94/100 deterministically)
      by inspecting the actual rendered 1440x900 JPEG screenshot against 8 award-jury YES/NO criteria.
  - Dual-Mode Monotonic Refinement Ratchet (max 2 rounds):
      - Surgical `<<<SEARCH / === / REPLACE>>>` diff patches for layout/font/contrast/language polish
      - Focused Clean-Room Gallery Rebuild (11-18 KB) when primary canvas is dead, aesthetic was
        betrayed, or centerpiece fails VGR Wonder check.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import io
import json
import os
from pathlib import Path
import re
import tempfile
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Callable

from inkling_lab import aesthetic_oracle as ao
from inkling_lab import visual_judge, web_playtester

_BENIGN_AUDIO_RE = re.compile(
    r"AudioContext encountered an error from the audio device|WebAudio renderer|"
    r"Failed to load resource: net::ERR_INTERNET_DISCONNECTED|ERR_INTERNET_DISCONNECTED|"
    r"ERR_BLOCKED_BY_CLIENT|blockedbyclient|fonts\.googleapis|fonts\.gstatic|"
    r"favicon\.ico|deprecated with r150\+",
    re.IGNORECASE,
)

_INDUSTRIAL_LIGHT_RE = re.compile(
    r"\b(?:dieter\s+rams|braun|teenage\s+engineering|op-1|tp-7|dise[ñn]o\s+industrial)\b",
    re.IGNORECASE,
)
_ARCHIVAL_LIGHT_RE = re.compile(
    r"\b(?:washi|sumi(?:-e)?|papel\s+artesanal|editorial\s+suiz|ret[ií]cula\s+suiz|swiss\s+editorial|herbario|museo\s+editorial)\b",
    re.IGNORECASE,
)
_DARK_OPTICAL_RE = re.compile(
    r"\b(?:[oó]ptic[ao]|c[aá]ustic[ao]s?|dispersi[oó]n|prisma|refracci[oó]n|interferencia|astrolabio|astron[oó]mic[ao]|observatorio|efem[eé]rides|kepler|celestial)\b",
    re.IGNORECASE,
)
_PROMPT_3D_RE = re.compile(
    r"(?:\bthree\.?js\b|\bwebgl2?\b|\borbit\s*controls?\b|\bescena\s+3d\b|\b3d\s+scene\b|\bdiorama\b|\borrery\b|\b3d\b)",
    re.IGNORECASE,
)

_SPANISH_PROMPT_RE = re.compile(
    r"\b(?:crea|dise[ñn]o|tipograf[ií]a|tiempo\s+real|controles|ret[ií]cula|buen\s+gusto|escultura|"
    r"sintetizador|astrolabio|instalaci[oó]n|autocontenido|dominio\s+t[eé]cnico|"
    r"escena|pagoda|gale[oó]n|planetario|isla|estanque|cascada|arrecife|iluminaci[oó]n|"
    r"atardecer|tormenta|escritorio|engranajes|c[uú]pula|c[aá]usticos|modos?|santuario|puente|cerezos|lat[oó]n|cristal)\b",
    re.IGNORECASE,
)
_ENGLISH_UI_TOKENS_RE = re.compile(
    r"\b(?:Speed|Amplitude|Damping|Tracking|Gravity|Reset\s+Field|Two\s+Sources|Three\s+Sources|"
    r"Standing\s+Wave|Oscillator|Envelope|Keyboard|Randomize|Clear|Presets|Controls|Decay|"
    r"Audio\s+reactive|Drag\s+to\s+disturb|Tap\s+to\s+compose|Click\s*/\s*Touch\s+to\s+play|"
    r"Day|Sunset|Night|Storm|Lantern(?:\s+Night)?|Observatory|Studio|Exploded|Explode|"
    r"Floating\s+Pagoda|Galleon|Time\s+Speed|Lighting|Weather|Reset\s+View|Auto\s*Rotate|Drag\s+to\s+orbit)\b"
)
_SPANISH_UI_TOKENS_RE = re.compile(
    r"\b(?:Velocidad|Amplitud|Frecuencia|Controles|Reiniciar|Pausar|Reanudar|Reproducir|Limpiar|Semilla|"
    r"Filtro|Teclado|Secuenciador|Escultura|Dispersi[oó]n|Edici[oó]n|Par[aá]metros|Arrastra(?:r)?|"
    r"Mezclador|Osciloscopio|Espectro|Astrolabio|[ÓO]ptica|Herbario|Tipograf[ií]a|C[aá]usticas|"
    r"D[ií]a|Atardecer|Noche|Tormenta|Estudio|Observatorio|Despiece|Iluminaci[oó]n|Clima|C[aá]mara|"
    r"Centrar|Restablecer|Santuario|Pagoda|Gale[oó]n|Planetario|Orrery|Orbitar|Vista|Modos?|Relojer[ií]a)\b",
    re.IGNORECASE,
)
_PROMPT_LEAK_RE = re.compile(
    r"(?:FRAME\s*0\s*LIVE|NO\s+PLACEHOLDERS|ZERO\s+PLACEHOLDERS|HIGH\s+APCA\s+CONTRAST|>=?\s*11\s*PX|ALL\s+CONTROLS\s*[≥>=]+\s*11)",
    re.IGNORECASE,
)

# Offline Three.js r160 (classic UMD) + r187 (ESM + addons) fallback asset cache
_LOCAL_THREE_CACHE: dict[str, bytes] | None = None
_THREE_CDN_PASSTHROUGH_RE = re.compile(
    r"(?:three|orbitcontrols|roomenvironment|effectcomposer|renderpass|unrealbloompass|postprocessing|/examples/jsm?/|/addons/)",
    re.IGNORECASE,
)


def is_3d_scene_artifact(html_code: str, prompt: str = "") -> bool:
    """Return True when the artifact is a Three.js / WebGL 3D scene."""
    if ao.is_3d_scene_html(html_code or ""):
        return True
    low = (html_code or "").lower()
    if _PROMPT_3D_RE.search(prompt or "") and ("three" in low or "webgl" in low or "<canvas" in low) and "<script" in low:
        return bool(
            re.search(r"\b(?:webglrenderer|perspectivecamera|orbitcontrols|meshstandardmaterial|three\.scene)\b", low)
        )
    return False


def _load_local_three_fallback_cache() -> dict[str, bytes]:
    global _LOCAL_THREE_CACHE
    if _LOCAL_THREE_CACHE is not None:
        return _LOCAL_THREE_CACHE
    cache: dict[str, bytes] = {}
    here = Path(__file__).resolve()
    roots = [
        here.parents[1] / "assets" / "webgl",
        here.parents[2] / "assets" / "webgl",
    ]
    r160_bytes = web_playtester._get_local_three_js_bytes()
    if r160_bytes:
        cache["__r160_classic__"] = r160_bytes
    for root in roots:
        if "__r160_classic__" not in cache:
            p160 = root / "three-r160" / "three.min.js"
            if p160.is_file():
                try:
                    cache["__r160_classic__"] = p160.read_bytes()
                except OSError:
                    pass
        r187_dir = root / "three-r187"
        if r187_dir.is_dir():
            mapping = {
                "three.module.min.js": r187_dir / "three.module.min.js",
                "three.module.js": r187_dir / "three.module.min.js",
                "three.core.min.js": r187_dir / "three.core.min.js",
                "three.core.js": r187_dir / "three.core.min.js",
                "three.webgpu.min.js": r187_dir / "three.webgpu.min.js",
                "three.webgpu.js": r187_dir / "three.webgpu.min.js",
                "three.tsl.min.js": r187_dir / "three.tsl.min.js",
                "three.tsl.js": r187_dir / "three.tsl.min.js",
                "orbitcontrols.js": r187_dir / "addons" / "controls" / "OrbitControls.js",
                "roomenvironment.js": r187_dir / "addons" / "environments" / "RoomEnvironment.js",
            }
            for k, fp in mapping.items():
                if k not in cache and fp.is_file():
                    try:
                        cache[k] = fp.read_bytes()
                    except OSError:
                        pass
            if "three.module.min.js" in cache:
                break
    _LOCAL_THREE_CACHE = cache
    return cache


def _resolve_local_three_asset(url: str) -> tuple[bytes, str] | None:
    """Resolve classic r160 UMD and r187 ESM Three.js assets from disk (0ms offline)."""
    try:
        from inkling_lab import studio_browser_lab  # noqa: PLC0415

        shared_fn = getattr(studio_browser_lab, "resolve_local_three_asset", None)
        if callable(shared_fn):
            res = shared_fn(url)
            if res is not None:
                return res
    except Exception:
        pass

    try:
        path_l = (urllib.parse.urlsplit(url or "").path or "").lower()
    except Exception:
        path_l = (url or "").split("?", 1)[0].lower()
    if not path_l:
        return None
    fname = path_l.rsplit("/", 1)[-1]
    is_three_url = (
        "three" in path_l
        or "/addons/" in path_l
        or "/jsm/" in path_l
        or fname in ("orbitcontrols.js", "roomenvironment.js")
    )
    if not is_three_url:
        return None

    cache = _load_local_three_fallback_cache()
    # Classic non-module UMD three.min.js / three.js
    if fname in ("three.min.js", "three.js") and not any(
        seg in path_l for seg in ("/examples/", "/addons/", "/jsm/")
    ):
        if "__r160_classic__" in cache:
            return cache["__r160_classic__"], "application/javascript; charset=utf-8"

    # Never feed ESM r187 modules into classic non-module /examples/js/ script tags
    if "/examples/js/" in path_l and "/jsm/" not in path_l:
        return None

    if fname in cache:
        return cache[fname], "application/javascript; charset=utf-8"
    if (
        "three.module.min.js" in cache
        and "three" in path_l
        and (
            path_l.endswith("/+esm")
            or fname == "+esm"
            or re.search(r"/three(?:@[^/]+)?/?$", path_l)
        )
    ):
        return cache["three.module.min.js"], "application/javascript; charset=utf-8"
    return None


def _inject_three_capture_hook(html: str) -> str:
    """Non-invasively capture (renderer, scene, camera) in window.__APEX_3D__ if not already exposed."""
    if "__APEX_3D__" in (html or ""):
        return html
    comp_re = re.compile(r"\bnew\s+((?:THREE\.)?EffectComposer)\s*\(\s*([A-Za-z_$][\w$.]*)")
    out = comp_re.sub(
        r"new \1(((__r)=>{if(__r&&__r.isWebGLRenderer)window.__APEX_3D_R__=__r;return __r;})(\2)",
        html,
    )
    rp_re = re.compile(
        r"\bnew\s+((?:THREE\.)?RenderPass)\s*\(\s*([A-Za-z_$][\w$.]*)\s*,\s*([A-Za-z_$][\w$.]*)"
    )
    out = rp_re.sub(
        r"new \1(((__s,__c)=>{if(__s&&__s.isScene&&__c&&__c.isCamera&&!window.__APEX_3D__)"
        r"{window.__APEX_3D__={renderer:window.__APEX_3D_R__||null,scene:__s,camera:__c};}return __s;})(\2,\3),\3",
        out,
    )
    render_re = re.compile(
        r"(?<!function\s)(?<!\.)\b([A-Za-z_$][\w$.]*)\.render\s*\(\s*([A-Za-z_$][\w$.]*)\s*,\s*([A-Za-z_$][\w$.]*)\s*\)"
    )

    def _repl(m: re.Match[str]) -> str:
        r_expr, s_expr, c_expr = m.group(1), m.group(2), m.group(3)
        if r_expr.endswith("prototype") or r_expr in ("ReactDOM", "DOM", "Math"):
            return m.group(0)
        return (
            f"(((__r,__s,__c)=>{{if(__r&&__r.isWebGLRenderer&&__s&&__s.isScene&&__c&&__c.isCamera&&!window.__APEX_3D__)"
            f"{{window.__APEX_3D__={{renderer:__r,scene:__s,camera:__c}};}}return __r.render(__s,__c);}})"
            f"({r_expr},{s_expr},{c_expr}))"
        )

    return render_re.sub(_repl, out)


_WEBGL_INIT_HOOK_JS = r"""
(() => {
  window.__APEX_GL_STATS__ = {
    frame_draws: 0, frame_tris: 0,
    last_frame_draws: 0, last_frame_tris: 0, max_frame_tris: 0,
    webgl_contexts: 0, webgl2: false,
  };
  function triCount(mode, count) {
    if (!count || count <= 0) return 0;
    if (mode === 4) return Math.floor(count / 3);
    if (mode === 5 || mode === 6) return Math.max(0, count - 2);
    return 0;
  }
  function patchProto(proto, isGL2) {
    if (!proto || proto.__apexVtrPatched) return;
    proto.__apexVtrPatched = true;
    const origDE = proto.drawElements;
    if (origDE) {
      proto.drawElements = function(mode, count, type, offset) {
        const s = window.__APEX_GL_STATS__;
        s.frame_draws++; s.frame_tris += triCount(mode, count);
        return origDE.call(this, mode, count, type, offset);
      };
    }
    const origDA = proto.drawArrays;
    if (origDA) {
      proto.drawArrays = function(mode, first, count) {
        const s = window.__APEX_GL_STATS__;
        s.frame_draws++; s.frame_tris += triCount(mode, count);
        return origDA.call(this, mode, first, count);
      };
    }
    if (isGL2) {
      const origDEI = proto.drawElementsInstanced;
      if (origDEI) {
        proto.drawElementsInstanced = function(mode, count, type, offset, primcount) {
          const s = window.__APEX_GL_STATS__;
          s.frame_draws++; s.frame_tris += triCount(mode, count) * Math.max(1, primcount || 1);
          return origDEI.call(this, mode, count, type, offset, primcount);
        };
      }
      const origDAI = proto.drawArraysInstanced;
      if (origDAI) {
        proto.drawArraysInstanced = function(mode, first, count, primcount) {
          const s = window.__APEX_GL_STATS__;
          s.frame_draws++; s.frame_tris += triCount(mode, count) * Math.max(1, primcount || 1);
          return origDAI.call(this, mode, first, count, primcount);
        };
      }
    }
  }
  if (typeof WebGLRenderingContext !== "undefined") patchProto(WebGLRenderingContext.prototype, false);
  if (typeof WebGL2RenderingContext !== "undefined") patchProto(WebGL2RenderingContext.prototype, true);
  const origGetCtx = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function(type, attrs) {
    const ctx = origGetCtx.call(this, type, attrs);
    if (ctx && typeof type === "string" && type.toLowerCase().includes("webgl")) {
      window.__APEX_GL_STATS__.webgl_contexts++;
      if (type.toLowerCase().includes("webgl2")) window.__APEX_GL_STATS__.webgl2 = true;
    }
    return ctx;
  };
  function tick() {
    const s = window.__APEX_GL_STATS__;
    if (s.frame_draws > 0) {
      s.last_frame_draws = s.frame_draws;
      s.last_frame_tris = s.frame_tris;
      if (s.frame_tris > s.max_frame_tris) s.max_frame_tris = s.frame_tris;
      s.frame_draws = 0; s.frame_tris = 0;
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
})();
"""

SCENE_3D_PROBE_JS = r"""
() => {
  const vw = Math.max(1, window.innerWidth);
  const vh = Math.max(1, window.innerHeight);
  const glStats = window.__APEX_GL_STATS__ || {};
  const ctx = window.__APEX_3D__;
  const out = {
    hook_captured: false,
    webgl_contexts: glStats.webgl_contexts || 0,
    webgl2: !!glStats.webgl2,
    webgl_mesh_count: 0,
    instanced_mesh_count: 0,
    instanced_total_instances: 0,
    webgl_triangle_count: glStats.max_frame_tris || glStats.last_frame_tris || 0,
    webgl_texture_count: 0,
    webgl_light_count: 0,
    has_ibl: false,
    has_shadows: false,
    tone_mapping: -1,
    hero_clipped: null,
    hero_fill_ratio: null,
    ndc_bounds: null,
    hud_coverage_ratio: 0.0,
  };

  // Measure visible HUD coverage ratio using a 72x45 union grid (ignores <canvas> and transparent full-screen wrappers)
  const GW = 72, GH = 45;
  const grid = new Uint8Array(GW * GH);
  function parseAlpha(str) {
    if (!str || str === "transparent") return 0;
    const m = str.match(/rgba?\(\s*[\d.]+\s*,\s*[\d.]+\s*,\s*[\d.]+(?:\s*,\s*([\d.]+))?\s*\)/i);
    if (!m) return 0;
    return m[1] === undefined ? 1 : Number(m[1]);
  }
  function markRect(r) {
    const x0 = Math.max(0, Math.min(GW, Math.floor((r.left / vw) * GW)));
    const x1 = Math.max(0, Math.min(GW, Math.ceil((r.right / vw) * GW)));
    const y0 = Math.max(0, Math.min(GH, Math.floor((r.top / vh) * GH)));
    const y1 = Math.max(0, Math.min(GH, Math.ceil((r.bottom / vh) * GH)));
    for (let y = y0; y < y1; y++) {
      const row = y * GW;
      for (let x = x0; x < x1; x++) grid[row + x] = 1;
    }
  }
  for (const el of document.querySelectorAll("body *")) {
    const tag = el.tagName.toLowerCase();
    if (tag === "canvas" || tag === "script" || tag === "style" || tag === "svg") continue;
    const cs = getComputedStyle(el);
    if (cs.display === "none" || cs.visibility === "hidden" || parseFloat(cs.opacity) < 0.08) continue;
    const r = el.getBoundingClientRect();
    if (r.width < 4 || r.height < 4) continue;
    const areaRatio = (r.width * r.height) / (vw * vh);
    const bgA = parseAlpha(cs.backgroundColor);
    const hasBg = bgA >= 0.06 || (cs.backgroundImage && cs.backgroundImage !== "none");
    const hasBlur = (cs.backdropFilter && cs.backdropFilter !== "none") || (cs.webkitBackdropFilter && cs.webkitBackdropFilter !== "none");
    // Skip transparent full-viewport host/overlay wrappers
    if (areaRatio > 0.72 && !hasBg && !hasBlur) continue;
    // Skip opaque host wrapper whose only purpose is holding the fullscreen canvas
    if (areaRatio > 0.72 && el.querySelector("canvas")) continue;
    const isInteractiveOrLeaf = (tag === "button" || tag === "input" || tag === "select" || tag === "h1" || tag === "h2" || tag === "p" || tag === "label");
    if (hasBg || hasBlur || isInteractiveOrLeaf) {
      markRect(r);
    }
  }
  let occ = 0;
  for (let i = 0; i < grid.length; i++) occ += grid[i];
  out.hud_coverage_ratio = Number((occ / (GW * GH)).toFixed(4));

  if (!ctx || !ctx.scene || !ctx.camera) {
    return out;
  }
  out.hook_captured = true;
  const { scene, camera, renderer, heroGroup } = ctx;
  try { scene.updateMatrixWorld(true); } catch (_e) {}
  try { camera.updateMatrixWorld(true); } catch (_e) {}

  let rendererTris = 0;
  if (renderer) {
    try {
      out.has_shadows = !!(renderer.shadowMap && renderer.shadowMap.enabled);
      out.tone_mapping = typeof renderer.toneMapping === "number" ? renderer.toneMapping : -1;
      if (renderer.info) {
        rendererTris = Number(renderer.info.render?.triangles || 0);
        out.webgl_texture_count = Number(renderer.info.memory?.textures || 0);
      }
    } catch (_e) {}
  }
  out.has_ibl = !!scene.environment;

  const texSet = new Set();
  const heroMeshes = [];
  const allMeshes = [];
  let sceneTris = 0;
  const texKeys = [
    "map", "normalMap", "bumpMap", "roughnessMap", "metalnessMap",
    "alphaMap", "aoMap", "emissiveMap", "envMap", "displacementMap",
    "clearcoatMap", "transmissionMap",
  ];
  function collectTex(mat) {
    if (!mat) return;
    const mats = Array.isArray(mat) ? mat : [mat];
    for (const m of mats) {
      if (!m) continue;
      for (const k of texKeys) {
        if (m[k] && m[k].isTexture) texSet.add(m[k].uuid || m[k]);
      }
      if (m.uniforms && typeof m.uniforms === "object") {
        for (const u of Object.values(m.uniforms)) {
          if (u && u.value && u.value.isTexture) texSet.add(u.value.uuid || u.value);
        }
      }
    }
  }

  scene.traverse((obj) => {
    if (!obj || !obj.visible) return;
    if (obj.isLight) { out.webgl_light_count++; return; }
    if (obj.isPoints) { collectTex(obj.material); return; }
    if (!obj.isMesh || !obj.geometry) return;
    out.webgl_mesh_count++;
    const geo = obj.geometry;
    collectTex(obj.material);

    let tris = 0;
    try {
      if (geo.index) tris = Math.floor(geo.index.count / 3);
      else if (geo.attributes && geo.attributes.position) tris = Math.floor(geo.attributes.position.count / 3);
      if (obj.isInstancedMesh) {
        out.instanced_mesh_count++;
        const cnt = Math.max(0, Number(obj.count || 0));
        out.instanced_total_instances += cnt;
        tris *= Math.max(1, cnt);
      }
    } catch (_e) {}
    sceneTris += tris;

    try {
      if (!geo.boundingBox) geo.computeBoundingBox();
      if (geo.boundingBox) {
        const wb = geo.boundingBox.clone().applyMatrix4(obj.matrixWorld);
        const sx = wb.max.x - wb.min.x, sy = wb.max.y - wb.min.y, sz = wb.max.z - wb.min.z;
        const maxDim = Math.max(sx, sy, sz);
        const mat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
        const isBackSide = !!(mat && mat.side === 1);
        const info = { wb, maxDim };
        allMeshes.push(info);
        const isSky = isBackSide && maxDim > 35;
        const isHugePlane = maxDim > 60 && sy < 3.5;
        const isHugeSphere = maxDim > 85;
        if (!isSky && !isHugePlane && !isHugeSphere && maxDim > 0.02) {
          heroMeshes.push(info);
        }
      }
    } catch (_e) {}
  });

  out.webgl_texture_count = Math.max(out.webgl_texture_count, texSet.size);
  out.webgl_triangle_count = Math.max(sceneTris, rendererTris, out.webgl_triangle_count);

  let minX = 1e9, minY = 1e9, minZ = 1e9, maxX = -1e9, maxY = -1e9, maxZ = -1e9;
  const targetMeshes = [];
  if (heroGroup && typeof heroGroup.traverse === "function") {
    heroGroup.traverse((o) => {
      if (!o || !o.isMesh || !o.visible || !o.geometry) return;
      try {
        if (!o.geometry.boundingBox) o.geometry.computeBoundingBox();
        if (!o.geometry.boundingBox) return;
        const wb = o.geometry.boundingBox.clone().applyMatrix4(o.matrixWorld);
        const maxDim = Math.max(wb.max.x - wb.min.x, wb.max.y - wb.min.y, wb.max.z - wb.min.z);
        if (maxDim < 80 && maxDim > 0.01) targetMeshes.push({ wb });
      } catch (_e) {}
    });
  }
  const sourceList = targetMeshes.length >= 2 ? targetMeshes : (heroMeshes.length >= 1 ? heroMeshes : allMeshes);
  for (const h of sourceList) {
    if (!h.wb || !isFinite(h.wb.min.x) || !isFinite(h.wb.max.x)) continue;
    minX = Math.min(minX, h.wb.min.x); minY = Math.min(minY, h.wb.min.y); minZ = Math.min(minZ, h.wb.min.z);
    maxX = Math.max(maxX, h.wb.max.x); maxY = Math.max(maxY, h.wb.max.y); maxZ = Math.max(maxZ, h.wb.max.z);
  }
  if (isFinite(minX) && camera.projectionMatrix) {
    try {
      const mvp = camera.projectionMatrix.clone().multiply(camera.matrixWorldInverse);
      const e = mvp.elements;
      let ndcMinX = 9, ndcMaxX = -9, ndcMinY = 9, ndcMaxY = -9;
      let anyInFront = false;
      const xs = [minX, (minX + maxX) * 0.5, maxX];
      const ys = [minY, (minY + maxY) * 0.5, maxY];
      const zs = [minZ, (minZ + maxZ) * 0.5, maxZ];
      for (const vx of xs) for (const vy of ys) for (const vz of zs) {
        const w = e[3] * vx + e[7] * vy + e[11] * vz + e[15];
        if (w > 1e-4) {
          anyInFront = true;
          const nx = (e[0] * vx + e[4] * vy + e[8] * vz + e[12]) / w;
          const ny = (e[1] * vx + e[5] * vy + e[9] * vz + e[13]) / w;
          if (nx < ndcMinX) ndcMinX = nx; if (nx > ndcMaxX) ndcMaxX = nx;
          if (ny < ndcMinY) ndcMinY = ny; if (ny > ndcMaxY) ndcMaxY = ny;
        }
      }
      if (anyInFront) {
        const clamp = (v) => Math.max(-1, Math.min(1, v));
        const fillW = Math.max(0, (clamp(ndcMaxX) - clamp(ndcMinX)) * 0.5);
        const fillH = Math.max(0, (clamp(ndcMaxY) - clamp(ndcMinY)) * 0.5);
        out.hero_fill_ratio = Number((fillW * fillH).toFixed(4));
        const maxAbsX = Math.max(Math.abs(ndcMinX), Math.abs(ndcMaxX));
        out.hero_clipped = (ndcMaxY > 0.94 || ndcMinY < -0.96 || maxAbsX > 0.96);
        out.ndc_bounds = {
          minX: Number(ndcMinX.toFixed(3)),
          maxX: Number(ndcMaxX.toFixed(3)),
          minY: Number(ndcMinY.toFixed(3)),
          maxY: Number(ndcMaxY.toFixed(3)),
        };
      }
    } catch (_e) {}
  }
  return out;
}
"""

DOM_TASTE_PROBE_JS = r"""
() => {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const overflowX = Math.max(0, document.documentElement.scrollWidth - vw);
  const overflowY = Math.max(0, document.documentElement.scrollHeight - vh);

  const visibleTextRects = [];
  const controlRects = [];
  let tinyTextCount = 0;
  let clippedControls = 0;
  const contrastSamples = [];
  const clippedDetails = [];
  const visibleTexts = [];

  function parseRgba(str) {
    if (!str) return null;
    const m = str.match(/rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)/i);
    if (!m) return null;
    return [Number(m[1]), Number(m[2]), Number(m[3]), m[4] === undefined ? 1 : Number(m[4])];
  }

  function effectiveBg(el) {
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const bg = parseRgba(getComputedStyle(cur).backgroundColor);
      if (bg && bg[3] >= 0.45) return bg;
      cur = cur.parentElement;
    }
    const bodyBg = parseRgba(getComputedStyle(document.body).backgroundColor);
    return (bodyBg && bodyBg[3] > 0.1) ? bodyBg : [255, 255, 255, 1];
  }

  const bodyBg = parseRgba(getComputedStyle(document.body).backgroundColor) || [255, 255, 255, 1];
  const bodyLuma = 0.2126 * bodyBg[0] + 0.7152 * bodyBg[1] + 0.0722 * bodyBg[2];

  const allEls = Array.from(document.querySelectorAll("body *"));
  for (const el of allEls) {
    const cs = getComputedStyle(el);
    if (cs.display === "none" || cs.visibility === "hidden" || parseFloat(cs.opacity) < 0.25) continue;
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) continue;

    const tag = el.tagName.toLowerCase();
    if (tag === "button" || tag === "input" || tag === "select") {
      let isClipped = (r.right > vw + 4 || r.left < -4 || r.bottom > vh + 4 || r.top < -4);
      if (!isClipped) {
        let p = el.parentElement;
        while (p && p !== document.body) {
          const pcs = getComputedStyle(p);
          if (pcs.overflow === "hidden" || pcs.overflowX === "hidden" || pcs.overflowY === "hidden") {
            const pr = p.getBoundingClientRect();
            if (r.right > pr.right + 4 || r.left < pr.left - 4 || r.bottom > pr.bottom + 4 || r.top < pr.top - 4) {
              isClipped = true;
              break;
            }
          }
          p = p.parentElement;
        }
      }
      if (isClipped) {
        clippedControls++;
        if (clippedDetails.length < 5) clippedDetails.push((el.innerText || el.id || tag).trim().slice(0, 24));
      }
      controlRects.push({
        el,
        tag,
        label: (el.innerText || el.id || tag).trim().slice(0, 24),
        left: r.left, top: r.top, right: r.right, bottom: r.bottom,
        area: r.width * r.height
      });
    }

    const directText = Array.from(el.childNodes)
      .filter(n => n.nodeType === 3)
      .map(n => (n.textContent || "").trim())
      .join(" ")
      .trim();
    if (directText.length >= 2) {
      const fs = parseFloat(cs.fontSize) || 12;
      if (fs < 10.2) tinyTextCount++;
      if (visibleTexts.length < 120) visibleTexts.push(directText.slice(0, 80));
      visibleTextRects.push({
        el,
        text: directText.slice(0, 32),
        left: r.left, top: r.top, right: r.right, bottom: r.bottom,
        area: r.width * r.height,
        pointerEvents: cs.pointerEvents
      });
      if (contrastSamples.length < 44) {
        const fg = parseRgba(cs.color);
        const bg = effectiveBg(el);
        if (fg && bg) {
          contrastSamples.push({ fg: fg.slice(0, 3), bg: bg.slice(0, 3), fs, text: directText.slice(0, 24) });
        }
      }
    }
  }

  let textOverlaps = 0;
  const overlapDetails = [];
  for (let i = 0; i < visibleTextRects.length; i++) {
    for (let j = i + 1; j < visibleTextRects.length; j++) {
      const a = visibleTextRects[i], b = visibleTextRects[j];
      if (a.el.contains(b.el) || b.el.contains(a.el)) continue;
      const ix = Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left));
      const iy = Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));
      const inter = ix * iy;
      const minArea = Math.min(a.area, b.area);
      if (inter > 28 && minArea > 0 && (inter / minArea) > 0.18) {
        textOverlaps++;
        if (overlapDetails.length < 5) overlapDetails.push(a.text + " <-> " + b.text);
      }
    }
  }

  let controlOverlaps = 0;
  const controlOverlapDetails = [];
  for (const c of controlRects) {
    const padY = (c.tag === "input" && c.el.type === "range") ? 4 : 0;
    const cTop = c.top - padY, cBot = c.bottom + padY;
    for (const t of visibleTextRects) {
      if (c.el.contains(t.el) || t.el.contains(c.el)) continue;
      if (t.pointerEvents === "none") continue;
      const ix = Math.max(0, Math.min(c.right, t.right) - Math.max(c.left, t.left));
      const iy = Math.max(0, Math.min(cBot, t.bottom) - Math.max(cTop, t.top));
      if (ix > 8 && iy > 3) {
        controlOverlaps++;
        if (controlOverlapDetails.length < 5) controlOverlapDetails.push(c.label + " hits " + t.text);
        break;
      }
    }
  }

  let occludedTextCount = 0;
  const occludedDetails = [];
  for (const item of visibleTextRects) {
    if (item.pointerEvents === "none") continue;
    const cx = Math.min(vw - 2, Math.max(2, (item.left + item.right) * 0.5));
    const cy = Math.min(vh - 2, Math.max(2, (item.top + item.bottom) * 0.5));
    const topEl = document.elementFromPoint(cx, cy);
    if (topEl && !item.el.contains(topEl) && !topEl.contains(item.el)) {
      const topCs = getComputedStyle(topEl);
      if (topCs.pointerEvents !== "none") {
        occludedTextCount++;
        if (occludedDetails.length < 5) {
          occludedDetails.push(item.text + " covered by " + topEl.tagName + "." + String(topEl.className || "").slice(0, 24));
        }
      }
    }
  }

  const canvasRects = [];
  let maxStageArea = 0;
  for (const el of document.querySelectorAll("canvas")) {
    const cs = getComputedStyle(el);
    if (cs.display === "none" || cs.visibility === "hidden") continue;
    const r = el.getBoundingClientRect();
    if (r.width >= 80 && r.height >= 60) {
      const area = r.width * r.height;
      maxStageArea = Math.max(maxStageArea, area);
      canvasRects.push({
        id: el.id || "canvas",
        x: Math.max(0, Math.round(r.left)),
        y: Math.max(0, Math.round(r.top)),
        w: Math.max(1, Math.min(vw, Math.round(r.right)) - Math.max(0, Math.round(r.left))),
        h: Math.max(1, Math.min(vh, Math.round(r.bottom)) - Math.max(0, Math.round(r.top))),
        area: Math.round(area)
      });
    }
  }
  for (const el of document.querySelectorAll("svg")) {
    const r = el.getBoundingClientRect();
    if (r.width >= 80 && r.height >= 60) {
      maxStageArea = Math.max(maxStageArea, r.width * r.height);
    }
  }
  canvasRects.sort((a, b) => b.area - a.area);

  let emptyDateInputs = 0;
  for (const inp of document.querySelectorAll('input[type="date"], input[type="time"]')) {
    if (!inp.value) emptyDateInputs++;
  }

  return {
    viewport: [vw, vh],
    body_luma: Math.round(bodyLuma),
    overflow_x: Math.round(overflowX),
    overflow_y: Math.round(overflowY),
    text_nodes: visibleTextRects.length,
    tiny_text_count: tinyTextCount,
    clipped_controls: clippedControls,
    clipped_details: clippedDetails,
    text_overlap_count: textOverlaps,
    overlap_details: overlapDetails,
    control_overlap_count: controlOverlaps,
    control_overlap_details: controlOverlapDetails,
    occluded_text_count: occludedTextCount,
    occluded_details: occludedDetails,
    canvas_rects: canvasRects.slice(0, 3),
    empty_date_inputs: emptyDateInputs,
    stage_area_ratio: Number((maxStageArea / (vw * vh)).toFixed(4)),
    contrast_samples: contrastSamples,
    control_count: controlRects.length,
    visible_text_blob: visibleTexts.join(" | "),
  };
}
"""


@dataclass
class VisualTasteAudit:
    ok: bool = False
    craft_index_100: float = 0.0
    ao_score: float = 0.0
    empirical_ui_score: float | None = None
    js_error_count: int = 0
    page_errors: list[str] = field(default_factory=list)
    console_errors: list[str] = field(default_factory=list)
    canvas_is_dead: bool = False
    canvas_rgb_std: float = 0.0
    canvas_content_ratio: float = 0.0
    canvas_luma_span: float = 180.0
    dead_canvas_ids: list[str] = field(default_factory=list)
    is_blank: bool = False
    color_std: float = 0.0
    pixel_delta_interact: float = 0.0
    fps: int = 0
    overflow_x: int = 0
    overflow_y: int = 0
    text_overlap_count: int = 0
    control_overlap_count: int = 0
    occluded_text_count: int = 0
    clipped_controls: int = 0
    tiny_text_count: int = 0
    text_nodes: int = 0
    empty_date_inputs: int = 0
    dom_apca_failures: int = 0
    dom_mean_apca_lc: float = 75.0
    body_luma: float = 128.0
    stage_area_ratio: float = 0.0
    language_mismatch: bool = False
    prompt_leak: bool = False
    aesthetic_betrayal: bool = False
    unstyled_sliders: bool = False
    vgr_pass_count: int | None = None
    vgr_total: int = 8
    vgr_failed_items: list[str] = field(default_factory=list)
    vgr_critique_text: str = ""
    art_direction_score: float | None = None
    visual_reward_100: float | None = None
    visual_reward_margin: float | None = None
    weak_composition_vrm: bool = False
    upgrade_directives: list[str] = field(default_factory=list)
    hard_defects: list[str] = field(default_factory=list)
    taste_defects: list[str] = field(default_factory=list)
    screenshot_jpeg_b64: str = ""
    elapsed_ms: float = 0.0
    is_3d_scene: bool = False
    scene_3d_telemetry: dict[str, Any] = field(default_factory=dict)
    contact_sheet_jpeg_b64: str = ""

    @property
    def is_ship_ready(self) -> bool:
        if self.is_3d_scene:
            vgr_ok = (self.vgr_pass_count is None) or (self.vgr_pass_count >= 8)
            art_ok = (self.art_direction_score is None) or (self.art_direction_score >= 87.0)
            tel = self.scene_3d_telemetry or {}
            if tel.get("hook_captured"):
                if not tel.get("has_ibl", False):
                    return False
                if tel.get("hero_clipped", False):
                    return False
            return bool(
                self.ok
                and self.js_error_count == 0
                and not self.is_blank
                and not self.canvas_is_dead
                and not self.hard_defects
                and not self.language_mismatch
                and not self.prompt_leak
                and vgr_ok
                and art_ok
                and self.craft_index_100 >= 87.5
            )
        tiny_ratio = (self.tiny_text_count / max(1, self.text_nodes)) if self.text_nodes else 0.0
        sparse_canvas = self.stage_area_ratio >= 0.35 and self.canvas_content_ratio < 0.045
        vgr_ok = (self.vgr_pass_count is None) or (self.vgr_pass_count >= 7)
        art_ok = (self.art_direction_score is None) or (self.art_direction_score >= 87.0)
        vrm_ok = (self.visual_reward_100 is None) or (not self.weak_composition_vrm)
        return bool(
            self.ok
            and self.js_error_count == 0
            and not self.is_blank
            and not self.canvas_is_dead
            and not self.hard_defects
            and not sparse_canvas
            and not self.language_mismatch
            and not self.prompt_leak
            and not self.aesthetic_betrayal
            and tiny_ratio <= 0.20
            and self.dom_apca_failures <= 4
            and vgr_ok
            and art_ok
            and vrm_ok
            and self.craft_index_100 >= 87.5
        )

    def rank_key(self) -> tuple[int, int, int, int, float, float]:
        """Strict lexicographic ranking key for monotonic ratchet (fuses runtime, DOM, Craft, VGR & Art Direction)."""
        vgr_pts = float(self.vgr_pass_count) if self.vgr_pass_count is not None else 6.0
        art_pts = float(self.art_direction_score) * 0.6 if self.art_direction_score is not None else 0.0
        vrm_pts = float(self.visual_reward_100) * 0.35 if (self.visual_reward_100 is not None and not self.is_3d_scene) else 0.0
        sev_pen = min(6, len(self.hard_defects))
        return (
            1 if (self.ok and not self.is_blank) else 0,
            1 if self.js_error_count == 0 else 0,
            1 if not self.canvas_is_dead else 0,
            -sev_pen,
            round(self.craft_index_100 + vgr_pts * 2.5 + art_pts + vrm_pts, 3),
            round(self.ao_score, 3),
        )


def _analyze_canvas_crops(
    img_bytes: bytes,
    canvas_rects: list[dict[str, Any]],
) -> tuple[bool, float, float, float, list[str]]:
    """Measure true RGB variance, non-background visual content, and P96-P04 luminance span inside <canvas>."""
    if not canvas_rects:
        return False, 25.0, 0.25, 180.0, []
    try:
        from PIL import Image
        import numpy as np

        im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        arr = np.asarray(im, dtype=np.float32)
        H, W = arr.shape[0], arr.shape[1]

        primary_std = 25.0
        primary_content = 0.25
        primary_span = 180.0
        dead_ids: list[str] = []

        for idx, cr in enumerate(canvas_rects):
            x0 = max(0, min(W - 2, int(cr.get("x", 0))))
            y0 = max(0, min(H - 2, int(cr.get("y", 0))))
            x1 = max(x0 + 2, min(W, x0 + int(cr.get("w", 0))))
            y1 = max(y0 + 2, min(H, y0 + int(cr.get("h", 0))))
            crop = arr[y0:y1, x0:x1]
            if crop.size < 300:
                continue
            rgb_std = float(crop.std())
            med = np.median(crop.reshape(-1, 3), axis=0)
            dist = np.abs(crop - med).max(axis=2)
            content_ratio = float((dist > 14.0).mean())
            luma = 0.2126 * crop[:, :, 0] + 0.7152 * crop[:, :, 1] + 0.0722 * crop[:, :, 2]
            p96, p04 = float(np.percentile(luma, 96)), float(np.percentile(luma, 4))
            luma_span = max(0.0, p96 - p04)
            gx = np.abs(np.diff(luma, axis=1))
            gy = np.abs(np.diff(luma, axis=0))
            edge_density = float(((gx > 12.0).mean() + (gy > 12.0).mean()) * 0.5)
            if idx == 0:
                primary_std = rgb_std
                primary_content = content_ratio
                primary_span = luma_span
            area_frac = float(cr.get("area", 0)) / max(1.0, float(W * H))
            # Also inspect the inner 56% core so full-bleed canvases behind HUD sidebars cannot hide a dead center!
            ch, cw = crop.shape[0], crop.shape[1]
            core = crop[int(ch * 0.22):max(int(ch * 0.22) + 2, int(ch * 0.78)), int(cw * 0.22):max(int(cw * 0.22) + 2, int(cw * 0.78))]
            core_luma = 0.2126 * core[:, :, 0] + 0.7152 * core[:, :, 1] + 0.0722 * core[:, :, 2]
            core_std = float(core.std()) if core.size >= 100 else rgb_std
            core_span = float(np.percentile(core_luma, 96) - np.percentile(core_luma, 4)) if core.size >= 100 else luma_span
            cgx = np.abs(np.diff(core_luma, axis=1))
            cgy = np.abs(np.diff(core_luma, axis=0))
            core_edges = float(((cgx > 10.0).mean() + (cgy > 10.0).mean()) * 0.5) if core.size >= 100 else edge_density

            if (idx == 0 and area_frac >= 0.10) or area_frac >= 0.18:
                core_dead = area_frac >= 0.35 and core_span < 42.0 and core_edges < 0.0045
                if rgb_std < 4.5 or content_ratio < 0.008 or edge_density < 0.0035 or core_dead:
                    dead_ids.append(
                        f"{cr.get('id', 'canvas')} (std={rgb_std:.1f}, core_std={core_std:.1f}, core_span={core_span:.1f}, core_edges={core_edges*100:.2f}%)"
                    )
            elif area_frac >= 0.04 and rgb_std < 2.2 and content_ratio < 0.003:
                dead_ids.append(f"{cr.get('id', 'canvas')} (empty visualizer: std={rgb_std:.1f})")

        is_dead = len(dead_ids) > 0
        return is_dead, round(primary_std, 2), round(primary_content, 4), round(primary_span, 1), dead_ids
    except Exception:
        return False, 25.0, 0.25, 180.0, []


def _compute_dom_apca_stats(samples: list[dict[str, Any]]) -> tuple[int, float, list[str]]:
    if not samples:
        return 0, 75.0, []
    lcs: list[float] = []
    fails = 0
    bad_examples: list[str] = []
    for s in samples:
        fg = tuple(int(round(c)) for c in s["fg"])
        bg = tuple(int(round(c)) for c in s["bg"])
        lc = abs(float(ao.apca_contrast_lc(fg, bg)))
        lcs.append(lc)
        fs = float(s.get("fs") or 12.0)
        threshold = 42.0 if fs >= 18.0 else 50.0
        if lc < threshold:
            fails += 1
            if len(bad_examples) < 3:
                bad_examples.append(f"'{s.get('text', '')[:18]}' (Lc={lc:.0f})")
    return fails, round(sum(lcs) / len(lcs), 1), bad_examples


def _prompt_aesthetic_mismatch(prompt: str, body_luma: float) -> list[str]:
    issues: list[str] = []
    p = prompt or ""
    if _INDUSTRIAL_LIGHT_RE.search(p) and body_luma < 85:
        issues.append(
            f"AESTHETIC BETRAYAL: Prompt asked for Dieter Rams / Teenage Engineering industrial design, "
            f"but body surface is dark (luma={body_luma:.0f}/255). Use warm matte anodized aluminum/ceramic "
            f"(#e5e1d8 / #efece4), charcoal hardware keys (#1e1f22), and Braun safety orange (#e04f1a)."
        )
    elif _DARK_OPTICAL_RE.search(p) and body_luma > 180:
        issues.append(
            f"AESTHETIC BETRAYAL: Prompt asked for dark-room optical caustics / celestial observatory, "
            f"but outer shell is bright white/beige paper (luma={body_luma:.0f}/255). Use deep gallery obsidian "
            f"(#07080c) or Prussian observatory navy (#0b1320) with luminous glass/brass HUD."
        )
    elif _ARCHIVAL_LIGHT_RE.search(p) and not _DARK_OPTICAL_RE.search(p) and body_luma < 85:
        issues.append(
            f"AESTHETIC BETRAYAL: Prompt asked for archival/Swiss/washi paper exhibition aesthetic, "
            f"but background is dark (luma={body_luma:.0f}/255). Use warm archival paper (#f4f0e7) with crisp ink (#161513)."
        )
    return issues


def _detect_language_and_leak(
    prompt: str,
    visible_text_blob: str,
    *,
    is_3d: bool = False,
) -> tuple[bool, bool, list[str]]:
    hard: list[str] = []
    lang_mismatch = False
    prompt_leak = False
    if _PROMPT_LEAK_RE.search(visible_text_blob or ""):
        prompt_leak = True
        hard.append(
            "SYSTEM PROMPT LEAK IN VISIBLE UI: Remove internal spec slogans like 'FRAME 0 LIVE', 'NO PLACEHOLDERS', "
            "or 'APCA contrast >=11px' from visible captions/footers!"
        )
    if _SPANISH_PROMPT_RE.search(prompt or ""):
        en_hits = len(_ENGLISH_UI_TOKENS_RE.findall(visible_text_blob or ""))
        es_hits = len(_SPANISH_UI_TOKENS_RE.findall(visible_text_blob or ""))
        if (is_3d and en_hits >= 2 and en_hits > es_hits) or (en_hits >= 3 and en_hits > es_hits * 1.5):
            lang_mismatch = True
            hard.append(
                f"LANGUAGE MISMATCH: User prompt is in Spanish, but visible UI controls/labels are in English "
                f"(EN={en_hits} vs ES={es_hits}). Translate 100% of titles, buttons, sliders, and captions into natural Spanish!"
            )
    return lang_mismatch, prompt_leak, hard


async def audit_rendered_html(
    html_code: str,
    prompt: str = "",
    *,
    width: int = 1440,
    height: int = 900,
    timeout_sec: float = 12.0,
) -> VisualTasteAudit:
    """Render HTML in real 1440x900 headless Chromium and run complete DOM + Canvas/3D + Aesthetic Oracle audit."""
    t0 = time.perf_counter()
    if not html_code or not html_code.strip():
        return VisualTasteAudit(ok=False, is_blank=True, hard_defects=["Empty HTML artifact"])

    is_3d = is_3d_scene_artifact(html_code, prompt)

    async_pw = web_playtester._load_async_playwright()
    if async_pw is None:
        if is_3d:
            ao_res = ao.evaluate_3d_scene_aesthetics(html_code, prompt=prompt)
            craft_3d = float(ao_res.details.get("craft_3d_100", ao_res.overall_score * 10.0))
            return VisualTasteAudit(
                ok=True,
                is_3d_scene=True,
                vgr_total=10,
                ao_score=round(float(ao_res.overall_score), 3),
                craft_index_100=round(craft_3d, 2),
                hard_defects=list(ao_res.details.get("hard_defects") or []),
                taste_defects=list(ao_res.details.get("elevation_hints") or []),
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )
        ao_res = ao.evaluate_visual_code_aesthetics(html_code)
        return VisualTasteAudit(
            ok=True,
            ao_score=round(float(ao_res.overall_score), 3),
            craft_index_100=round(min(100.0, float(ao_res.overall_score) * 10.0), 2),
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )

    doc = visual_judge._prepare_html_document(html_code, "web_app")
    served_doc = _inject_three_capture_hook(doc) if is_3d else doc
    page_errors: list[str] = []
    console_errors: list[str] = []
    dom_probe: dict[str, Any] = {}
    scene_3d_probe: dict[str, Any] = {}
    fps_est = 0
    png_init_bytes = b""
    png_orbit_bytes = b""
    png_inter_bytes = b""
    jpeg_b64 = ""

    pw_own = None
    browser = None
    context = None
    try:
        browser = await web_playtester._acquire_warm_browser(async_pw)
        if browser is None:
            pw_own = await async_pw().start()
            browser = await pw_own.chromium.launch(headless=True)
        context = await browser.new_context(
            viewport={"width": width, "height": height},
            device_scale_factor=1,
        )
        page = await context.new_page()
        if is_3d:
            await page.add_init_script(_WEBGL_INIT_HOOK_JS)
        page.on("pageerror", lambda err: page_errors.append(str(err)[:220]))
        page.on(
            "console",
            lambda msg: console_errors.append(str(msg.text)[:220]) if getattr(msg, "type", "") == "error" else None,
        )
        page.on("dialog", lambda d: asyncio.create_task(d.dismiss()))

        async def _route_handler(route: Any) -> None:
            url = str(getattr(route.request, "url", "") or "")
            if url.startswith("http://apex.local/"):
                await route.fulfill(status=200, content_type="text/html; charset=utf-8", body=served_doc)
                return
            local_asset = _resolve_local_three_asset(url)
            if local_asset is not None:
                js_bytes, ctype = local_asset
                await route.fulfill(
                    status=200,
                    content_type=ctype,
                    headers={"Access-Control-Allow-Origin": "*"},
                    body=js_bytes,
                )
                return
            low_u = url.lower()
            path_no_q = low_u.split("?", 1)[0]
            res_type = str(getattr(route.request, "resource_type", "") or "").lower()
            if (
                res_type in ("stylesheet", "font")
                or "fonts.googleapis.com" in low_u
                or "fonts.gstatic.com" in low_u
                or path_no_q.endswith((".css", ".woff2", ".woff", ".ttf", ".otf"))
            ):
                ct_stub = (
                    "text/css; charset=utf-8"
                    if (res_type == "stylesheet" or "googleapis" in low_u or path_no_q.endswith(".css"))
                    else "font/woff2"
                )
                await route.fulfill(
                    status=200,
                    content_type=ct_stub,
                    headers={"Access-Control-Allow-Origin": "*"},
                    body=b"",
                )
                return
            if is_3d and _THREE_CDN_PASSTHROUGH_RE.search(url):
                try:
                    await route.continue_()
                    return
                except Exception:
                    pass
            await route.abort("internetdisconnected")

        await page.route(re.compile(r"^https?://"), _route_handler)
        nav_timeout = int(max(timeout_sec, 14.0 if is_3d else timeout_sec) * 650)
        await page.goto("http://apex.local/index.html", wait_until="domcontentloaded", timeout=nav_timeout)
        if is_3d:
            await page.wait_for_timeout(1350)
            try:
                await page.evaluate(
                    "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"
                )
            except Exception:
                pass
        else:
            await page.wait_for_timeout(850)

        png_init_bytes = await page.screenshot(type="png", full_page=False, timeout=5000)
        jpeg_bytes = await page.screenshot(type="jpeg", quality=80, full_page=False, timeout=3500)
        jpeg_b64 = base64.b64encode(jpeg_bytes).decode("ascii")

        dom_probe = await page.evaluate(DOM_TASTE_PROBE_JS)
        if is_3d:
            try:
                scene_3d_probe = await page.evaluate(SCENE_3D_PROBE_JS)
            except Exception:
                scene_3d_probe = {}
        try:
            fps_est = int(
                await page.evaluate(
                    """() => new Promise(resolve => {
                        let frames = 0; const t0 = performance.now();
                        function step(now) {
                            frames++;
                            if (now - t0 >= 320) resolve(Math.round((frames * 1000) / Math.max(1, now - t0)));
                            else requestAnimationFrame(step);
                        }
                        requestAnimationFrame(step);
                    })"""
                )
            )
        except Exception:
            fps_est = 0

        try:
            await page.mouse.move(width * 0.45, height * 0.45)
            await page.mouse.down()
            await page.mouse.move(width * 0.62, height * 0.54, steps=6)
            await page.mouse.up()
            if is_3d:
                await page.wait_for_timeout(280)
                png_orbit_bytes = await page.screenshot(type="png", full_page=False, timeout=3000)
            else:
                await page.mouse.click(width * 0.50, height * 0.50)
            btns = page.locator("button:visible")
            cnt = await btns.count()
            if cnt >= 2:
                await btns.nth(1).click(timeout=900)
            elif cnt == 1:
                await btns.nth(0).click(timeout=900)
            await page.wait_for_timeout(500 if is_3d else 450)
            png_inter_bytes = await page.screenshot(type="png", full_page=False, timeout=3500)
        except Exception:
            png_inter_bytes = png_orbit_bytes or b""
    except Exception as exc:
        return VisualTasteAudit(
            ok=False,
            is_3d_scene=is_3d,
            vgr_total=10 if is_3d else 8,
            is_blank=True,
            hard_defects=[f"Playwright render failed: {str(exc)[:140]}"],
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )
    finally:
        if context is not None:
            try:
                await context.close()
            except Exception:
                pass
        if pw_own is not None and browser is not None:
            try:
                await browser.close()
            except Exception:
                pass
            try:
                await pw_own.stop()
            except Exception:
                pass

    real_page_errs = [e for e in page_errors if not _BENIGN_AUDIO_RE.search(e)]
    real_console_errs = [e for e in console_errors if not _BENIGN_AUDIO_RE.search(e)]
    n_js_err = len(real_page_errs) + len(real_console_errs)

    from PIL import Image
    import numpy as np

    im0 = Image.open(io.BytesIO(png_init_bytes)).convert("RGB")
    arr0 = np.asarray(im0, dtype=np.float32)
    color_std = float(arr0.std())
    is_blank = color_std < 3.5

    orbit_delta = 0.0
    preset_delta = 0.0
    delta_interact = 0.0
    if png_orbit_bytes:
        im_orb = Image.open(io.BytesIO(png_orbit_bytes)).convert("RGB").resize(im0.size)
        arr_orb = np.asarray(im_orb, dtype=np.float32)
        orbit_delta = float(np.abs(arr0 - arr_orb).mean() / 255.0)
    if png_inter_bytes:
        im1 = Image.open(io.BytesIO(png_inter_bytes)).convert("RGB").resize(im0.size)
        arr1 = np.asarray(im1, dtype=np.float32)
        delta_interact = float(np.abs(arr0 - arr1).mean() / 255.0)
        if png_orbit_bytes:
            preset_delta = float(np.abs(arr_orb - arr1).mean() / 255.0)
        else:
            preset_delta = delta_interact

    canvas_is_dead, canvas_rgb_std, canvas_content_ratio, canvas_luma_span, dead_canvas_ids = _analyze_canvas_crops(
        png_init_bytes, dom_probe.get("canvas_rects") or []
    )
    # For moody/dark 3D scenes (e.g. Orrery) that genuinely rendered WebGL meshes & edge structure,
    # distinguish crushed-dark lighting (handled by CRUSHED_DARKS in 3D Oracle) from a truly dead/blank canvas.
    if is_3d and canvas_is_dead and not is_blank and canvas_rgb_std >= 4.0 and canvas_content_ratio >= 0.008:
        if scene_3d_probe.get("webgl_mesh_count", 0) > 0 or scene_3d_probe.get("webgl_triangle_count", 0) > 0:
            canvas_is_dead = False
            dead_canvas_ids = []

    apca_fails, mean_dom_lc, apca_examples = _compute_dom_apca_stats(dom_probe.get("contrast_samples") or [])

    ov_x = int(dom_probe.get("overflow_x") or 0)
    ov_y = int(dom_probe.get("overflow_y") or 0)
    n_ov = int(dom_probe.get("text_overlap_count") or 0)
    n_cov = int(dom_probe.get("control_overlap_count") or 0)
    n_occ = int(dom_probe.get("occluded_text_count") or 0)
    n_clip = int(dom_probe.get("clipped_controls") or 0)
    tiny_t = int(dom_probe.get("tiny_text_count") or 0)
    text_nodes = int(dom_probe.get("text_nodes") or 0)
    empty_dates = int(dom_probe.get("empty_date_inputs") or 0)
    body_luma = float(dom_probe.get("body_luma") or 128.0)
    stage_cov = float(dom_probe.get("stage_area_ratio") or 0.0)
    vis_blob = str(dom_probe.get("visible_text_blob") or "")

    lang_mismatch, prompt_leak, lang_hard = _detect_language_and_leak(prompt, vis_blob, is_3d=is_3d)

    low_html = html_code.lower()
    unstyled_sliders = ('type="range"' in low_html or "type='range'" in low_html) and (
        "-webkit-slider-thumb" not in low_html and "slider-thumb" not in low_html
    )

    # -----------------------------------------------------------------------
    # Native 3D Artistic Oracle Path (replaces broken 2D DOM/bodyLuma rubric!)
    # -----------------------------------------------------------------------
    if is_3d:
        scene_telemetry: dict[str, Any] = dict(scene_3d_probe)
        scene_telemetry.update(
            {
                "js_errors": n_js_err,
                "console_errors": len(real_console_errs),
                "canvas_dead": canvas_is_dead or is_blank,
                "canvas_rgb_std": canvas_rgb_std,
                "fps": fps_est,
                "orbit_delta": round(orbit_delta, 5),
                "preset_delta": round(preset_delta, 5),
                "preset_visual_delta": round(preset_delta, 5),
                "dom_overlaps": n_ov + n_occ + n_cov,
                "dom_mean_apca_lc": mean_dom_lc,
                "dom_apca_failures": apca_fails,
                "visible_text_blob": vis_blob,
                "spanish_ok": not lang_mismatch,
            }
        )
        ao_res = ao.evaluate_3d_scene_aesthetics(
            html_code,
            scene_telemetry=scene_telemetry,
            screenshot_bytes=png_init_bytes,
            prompt=prompt,
        )
        ao_score = float(ao_res.overall_score)
        craft_3d = float(ao_res.details.get("craft_3d_100", ao_score * 10.0))
        empirical_3d_score = None
        try:
            oracle_3d = ao.PersonalTasteOracle.from_public_prior("3d_museum_craft")
            if ao_res.feature_vector:
                empirical_3d_score = round(float(oracle_3d.score(ao_res.feature_vector)), 3)
        except Exception:
            empirical_3d_score = None

        hard_defects_3d: list[str] = list(ao_res.details.get("hard_defects") or [])
        taste_defects_3d: list[str] = list(ao_res.details.get("elevation_hints") or [])

        if n_js_err > 0 and not any("JS_RUNTIME_ERROR" in d for d in hard_defects_3d):
            hard_defects_3d.append(
                f"JS runtime/console errors ({n_js_err}): {'; '.join((real_page_errs + real_console_errs)[:3])}"
            )
        if is_blank and not any("DEAD_WEBGL_CANVAS" in d for d in hard_defects_3d):
            hard_defects_3d.append(f"DEAD_WEBGL_CANVAS: Entire viewport is visually blank (color_std={color_std:.1f}).")
        if n_ov > 0:
            hard_defects_3d.append(f"HUD text collisions ({n_ov}): {', '.join((dom_probe.get('overlap_details') or [])[:3])}")
        if n_occ > 0:
            hard_defects_3d.append(f"Occluded HUD text ({n_occ}): {', '.join((dom_probe.get('occluded_details') or [])[:3])}")
        if n_cov > 0:
            hard_defects_3d.append(f"Controls colliding with labels ({n_cov}): {', '.join((dom_probe.get('control_overlap_details') or [])[:3])}")
        if n_clip > 0:
            hard_defects_3d.append(f"Clipped/off-screen HUD controls ({n_clip}): {', '.join((dom_probe.get('clipped_details') or [])[:3])}")
        if ov_x > 6:
            hard_defects_3d.append(f"Horizontal overflow at 1440x900: +{ov_x}px.")
        for lh in lang_hard:
            if not any("LANGUAGE_MISMATCH" in d for d in hard_defects_3d) or "PROMPT LEAK" in lh:
                hard_defects_3d.append(lh)
        if unstyled_sliders:
            taste_defects_3d.append(
                "Unstyled default browser <input type='range'> sliders detected. Add custom `-webkit-appearance: none` track and thumb styling."
            )
        if apca_fails >= 3 or mean_dom_lc < 48.0:
            taste_defects_3d.append(
                f"Low HUD APCA contrast (mean Lc={mean_dom_lc:.1f}, {apca_fails} failing labels: {', '.join(apca_examples)})."
            )

        # Minor adjustment for DOM clipped controls / unstyled sliders not already inside ao_res
        if n_clip > 0:
            craft_3d = max(0.0, craft_3d - min(6.0, n_clip * 2.5))
        if ov_x > 6:
            craft_3d = max(0.0, craft_3d - 3.0)
        if unstyled_sliders:
            craft_3d = max(0.0, craft_3d - 2.0)

        # Attach pixel stats from 3D oracle into scene_telemetry for downstream inspection
        px_stats = ao_res.details.get("pixel_stats") or {}
        if isinstance(px_stats, dict):
            for pk, pv in px_stats.items():
                scene_telemetry[pk] = pv
        scene_telemetry["craft_3d_100"] = round(craft_3d, 2)
        scene_telemetry["subscores"] = ao_res.channels

        return VisualTasteAudit(
            ok=True,
            is_3d_scene=True,
            vgr_total=10,
            scene_3d_telemetry=scene_telemetry,
            craft_index_100=round(max(0.0, min(100.0, craft_3d)), 2),
            ao_score=round(ao_score, 3),
            empirical_ui_score=empirical_3d_score,
            js_error_count=n_js_err,
            page_errors=real_page_errs,
            console_errors=real_console_errs,
            canvas_is_dead=canvas_is_dead,
            canvas_rgb_std=canvas_rgb_std,
            canvas_content_ratio=canvas_content_ratio,
            canvas_luma_span=canvas_luma_span,
            dead_canvas_ids=dead_canvas_ids,
            is_blank=is_blank,
            color_std=round(color_std, 2),
            pixel_delta_interact=round(max(delta_interact, orbit_delta, preset_delta), 5),
            fps=fps_est,
            overflow_x=ov_x,
            overflow_y=ov_y,
            text_overlap_count=n_ov,
            control_overlap_count=n_cov,
            occluded_text_count=n_occ,
            clipped_controls=n_clip,
            tiny_text_count=tiny_t,
            text_nodes=text_nodes,
            empty_date_inputs=empty_dates,
            dom_apca_failures=apca_fails,
            dom_mean_apca_lc=mean_dom_lc,
            body_luma=body_luma,
            stage_area_ratio=stage_cov,
            language_mismatch=lang_mismatch,
            prompt_leak=prompt_leak,
            aesthetic_betrayal=False,  # NEVER trigger 2D bodyLuma aesthetic betrayal on 3D scenes!
            unstyled_sliders=unstyled_sliders,
            hard_defects=hard_defects_3d,
            taste_defects=taste_defects_3d,
            screenshot_jpeg_b64=jpeg_b64,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )

    tmp_png_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tf.write(png_init_bytes)
            tmp_png_path = tf.name
        ao_res = ao.evaluate_visual_code_aesthetics(html_code, screenshot_path=tmp_png_path)
    finally:
        if tmp_png_path:
            try:
                os.unlink(tmp_png_path)
            except OSError:
                pass

    ao_score = float(ao_res.overall_score)
    empirical_ui_score = None
    try:
        oracle_ui = ao.PersonalTasteOracle.from_public_prior("empirical_webdev_arena_ui")
        if ao_res.feature_vector:
            empirical_ui_score = round(float(oracle_ui.score(ao_res.feature_vector)), 3)
    except Exception:
        empirical_ui_score = None

    hard_defects: list[str] = []
    taste_defects: list[str] = []

    if n_js_err > 0:
        hard_defects.append(f"JS runtime/console errors ({n_js_err}): {'; '.join((real_page_errs + real_console_errs)[:3])}")
    if is_blank:
        hard_defects.append(f"Entire viewport is visually blank (color_std={color_std:.1f}).")
    if canvas_is_dead:
        hard_defects.append(
            f"DEAD/EMPTY PRIMARY CANVAS DETECTED: {', '.join(dead_canvas_ids)}. "
            "Check canvas.width/height sizing, initial draw call before rAF, non-empty date/state defaults (no NaN!), and visible foreground contrast."
        )
    elif dead_canvas_ids:
        taste_defects.append(f"Secondary visualizer canvas is empty/flat: {', '.join(dead_canvas_ids)}. Populate with live waveform/spectrum at Frame 0.")
    if empty_dates > 0:
        hard_defects.append(
            f"{empty_dates} <input type='date'/'time'> element(s) lack default value='...' attributes (causes Invalid Date / NaN coordinates)."
        )
    if n_ov > 0:
        hard_defects.append(f"Text-to-text collisions ({n_ov}): {', '.join((dom_probe.get('overlap_details') or [])[:3])}")
    if n_occ > 0:
        hard_defects.append(f"Occluded text covered by sibling panels ({n_occ}): {', '.join((dom_probe.get('occluded_details') or [])[:3])}")
    if n_cov > 0:
        hard_defects.append(f"Controls/sliders colliding with text labels ({n_cov}): {', '.join((dom_probe.get('control_overlap_details') or [])[:3])}")
    if n_clip > 0:
        hard_defects.append(f"Clipped/off-screen controls ({n_clip}): {', '.join((dom_probe.get('clipped_details') or [])[:3])}")
    if ov_x > 6:
        hard_defects.append(f"Horizontal overflow at 1440x900: +{ov_x}px (must fit cleanly with 0px horizontal scroll).")

    hard_defects.extend(lang_hard)

    mismatches = _prompt_aesthetic_mismatch(prompt, body_luma)
    aesthetic_betrayal = len(mismatches) > 0
    hard_defects.extend(mismatches)

    if unstyled_sliders:
        taste_defects.append(
            "Unstyled default browser <input type='range'> sliders detected (generic Chrome blue). "
            "Add `-webkit-appearance: none; appearance: none;` with custom track and thumb colors matching the palette."
        )

    tiny_ratio = (tiny_t / max(1, text_nodes)) if text_nodes else 0.0
    if tiny_t >= 5 or tiny_ratio > 0.16:
        taste_defects.append(
            f"Unreadable micro-typography: {tiny_t}/{text_nodes} text labels are <10.2px. Raise ALL UI labels, kickers, buttons, and captions to >=11px."
        )
    if apca_fails >= 3 or mean_dom_lc < 56.0:
        taste_defects.append(
            f"Low rendered APCA text contrast (mean Lc={mean_dom_lc:.1f}, {apca_fails} failing labels: {', '.join(apca_examples)}). Increase foreground/background contrast."
        )
    if not canvas_is_dead and stage_cov >= 0.30 and canvas_luma_span < 95.0:
        taste_defects.append(
            f"Washed-out/low-contrast centerpiece canvas (luminance span={canvas_luma_span:.0f}/255). "
            "Use bold, authoritative ink or luminous light contrast so the centerpiece commands the gallery stage."
        )
    if canvas_content_ratio < 0.065 and stage_cov >= 0.35 and not canvas_is_dead:
        taste_defects.append(
            f"Main canvas feels sparse ({canvas_content_ratio*100:.1f}% foreground coverage). "
            "Enrich the centerpiece artwork with layered geometry, crisp framing marks, multi-slice/spectral depth, or lush Frame-0 composition."
        )
    if delta_interact < 0.0012 and stage_cov >= 0.20:
        taste_defects.append(
            f"Weak interactive visual response (pixel delta={delta_interact:.4f} after drag/click). Ensure pointer drag, stage click, and mode buttons visibly transform the artwork."
        )
    for diag in (ao_res.diagnostics or [])[:3]:
        taste_defects.append(f"AestheticOracle: {diag}")

    craft = 0.0
    if n_js_err == 0 and not is_blank and not canvas_is_dead:
        craft += 25.0
    elif n_js_err == 0 and not is_blank:
        craft += 6.0
    else:
        craft += max(0.0, 12.0 - n_js_err * 8.0)

    craft += min(35.0, ao_score * 3.5)

    geom_pts = 25.0
    geom_pts -= min(12.0, (n_ov + n_occ) * 4.0)
    geom_pts -= min(8.0, n_cov * 3.5)
    geom_pts -= min(8.0, n_clip * 3.5)
    geom_pts -= 5.0 if ov_x > 6 else 0.0
    geom_pts -= 3.0 if ov_y > 80 else 0.0
    geom_pts -= min(5.0, tiny_t * 0.4)
    geom_pts -= min(6.0, apca_fails * 1.1)
    geom_pts -= 6.0 if empty_dates > 0 else 0.0
    geom_pts -= 8.0 if lang_mismatch else 0.0
    geom_pts -= 6.0 if prompt_leak else 0.0
    geom_pts -= 10.0 if aesthetic_betrayal else 0.0
    geom_pts -= 3.0 if unstyled_sliders else 0.0
    craft += max(0.0, geom_pts)

    inter_pts = 0.0
    if not canvas_is_dead:
        if delta_interact >= 0.002:
            inter_pts += 7.0
        elif delta_interact >= 0.0005:
            inter_pts += 4.0
        if stage_cov >= 0.25 and canvas_content_ratio >= 0.04:
            inter_pts += 4.0
        if fps_est >= 24:
            inter_pts += 4.0
    craft += inter_pts

    vrm_score_100: float | None = None
    vrm_margin: float | None = None
    vrm_weak = False
    if jpeg_b64 and not is_blank:
        try:
            from inkling_lab import visual_reward_model as _vrm  # noqa: PLC0415
            if _vrm.is_visual_reward_model_enabled():
                _vrm_res = await asyncio.to_thread(_vrm.score_screenshot_b64, jpeg_b64, prompt=prompt)
                if _vrm_res.available:
                    vrm_score_100 = _vrm_res.visual_reward_100
                    vrm_margin = _vrm_res.ui_craft_margin
                    vrm_weak = _vrm_res.weak_composition
                    if vrm_weak:
                        taste_defects.append(
                            f"Neural Visual Reward Model flagged weak pixel composition (SigLIP VRM={vrm_score_100:.1f}/100 < 54). "
                            "Re-architect focal hierarchy, typographic contrast, and visual richness."
                        )
        except Exception:
            pass

    return VisualTasteAudit(
        ok=True,
        craft_index_100=round(max(0.0, min(100.0, craft)), 2),
        ao_score=round(ao_score, 3),
        empirical_ui_score=empirical_ui_score,
        js_error_count=n_js_err,
        page_errors=real_page_errs,
        console_errors=real_console_errs,
        canvas_is_dead=canvas_is_dead,
        canvas_rgb_std=canvas_rgb_std,
        canvas_content_ratio=canvas_content_ratio,
        canvas_luma_span=canvas_luma_span,
        dead_canvas_ids=dead_canvas_ids,
        is_blank=is_blank,
        color_std=round(color_std, 2),
        pixel_delta_interact=round(delta_interact, 5),
        fps=fps_est,
        overflow_x=ov_x,
        overflow_y=ov_y,
        text_overlap_count=n_ov,
        control_overlap_count=n_cov,
        occluded_text_count=n_occ,
        clipped_controls=n_clip,
        tiny_text_count=tiny_t,
        text_nodes=text_nodes,
        empty_date_inputs=empty_dates,
        dom_apca_failures=apca_fails,
        dom_mean_apca_lc=mean_dom_lc,
        body_luma=body_luma,
        stage_area_ratio=stage_cov,
        language_mismatch=lang_mismatch,
        prompt_leak=prompt_leak,
        aesthetic_betrayal=aesthetic_betrayal,
        unstyled_sliders=unstyled_sliders,
        visual_reward_100=vrm_score_100,
        visual_reward_margin=vrm_margin,
        weak_composition_vrm=vrm_weak,
        hard_defects=hard_defects,
        taste_defects=taste_defects,
        screenshot_jpeg_b64=jpeg_b64,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
    )


VGR_VISION_KEYS = (
    "centerpiece_wonder",
    "no_empty_visualizers",
    "bespoke_controls",
    "language_and_style_fidelity",
    "visual_depth",
    "spatial_balance",
    "typographic_authority",
    "award_caliber",
)

VGR_3D_VISION_KEYS = (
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
)


async def run_vgr_vision_gate(
    vision_chat: Callable[[dict[str, Any]], Any] | None,
    model_name: str,
    prompt: str,
    audit: VisualTasteAudit,
    *,
    contact_sheet_b64: str = "",
) -> tuple[VisualTasteAudit, dict[str, int]]:
    """Run mandatory Binary VGR Vision Gate (10-item 3D checklist for 3D scenes; 8-item for 2D UI/canvas)."""
    img_b64 = (contact_sheet_b64 or audit.contact_sheet_jpeg_b64 or audit.screenshot_jpeg_b64) if audit.is_3d_scene else audit.screenshot_jpeg_b64
    if vision_chat is None or not img_b64 or not audit.ok:
        return audit, {}

    if audit.is_3d_scene:
        checklist = ao.build_3d_vgr_binary_checklist(prompt)
        keys = tuple(item.get("key", item["channel"]) for item in checklist)
        checklist_lines = "\n".join(f"{i}. {item['channel']}: {item['question']}" for i, item in enumerate(checklist, start=1))
        json_schema = ",".join(f'"{k}":bool' for k in keys)
        sheet_note = (
            "a 2x2 multi-view contact sheet (Hero, Orbit-Right, Oblique/Top, Preset-2)"
            if (contact_sheet_b64 or audit.contact_sheet_jpeg_b64)
            else "a real 1440x900 rendered 3D WebGL screenshot"
        )
        tel = audit.scene_3d_telemetry or {}
        tel_line = (
            f"Telemetry: meshes={tel.get('webgl_mesh_count', '?')}, tris={tel.get('webgl_triangle_count', '?')}, "
            f"textures={tel.get('webgl_texture_count', '?')}, has_ibl={tel.get('has_ibl', '?')}, "
            f"hero_clipped={tel.get('hero_clipped', '?')}, hud_coverage={tel.get('hud_coverage_ratio', '?')}, "
            f"luma_p90={tel.get('luma_p90', '?')}."
        )
        vgr_prompt = (
            f"You are an uncompromising 3D Studio Art Director (Pixar / ILM / Awwwards SOTD WebGL Jury) inspecting {sheet_note}.\n"
            f"User Brief: {prompt[:950]}\n"
            f"{tel_line}\n\n"
            "Grade STRICTLY with boolean true/false on these 10 3D visual craft criteria (do NOT be generous — reject box/cone/sphere "
            "primitive toy geometry, mushroom-cap sails, lollipop icosahedron trees, crushed pitch-black unlit brass/metals, cropped finials "
            "or floating island undersides, z-fighting artifacts, oversized sidebars, flat solid cyan sky, or English HUD on Spanish prompts):\n"
            f"{checklist_lines}\n\n"
            "ALSO assign a brutally honest `art_direction_score` (0-100): <50 primitive slop/broken, 50-72 toy/dark/clipped first draft, "
            "73-85 decent 3D scene needing curved geometry/IBL/framing polish, 86-93 museum-grade Three.js exhibition masterwork, 94+ iconic.\n"
            f'Return JSON ONLY: {{{json_schema},"art_direction_score":0-100,"top_fixes":["concrete Three.js visual upgrade 1","upgrade 2","upgrade 3","upgrade 4"]}}'
        )
        total_items = len(keys)
    else:
        keys = VGR_VISION_KEYS
        total_items = len(keys)
        vgr_prompt = (
            "You are an uncompromising Apple Design Award / Pentagram / Awwwards jury director inspecting a real 1440x900 rendered screenshot.\n"
            f"User Brief: {prompt[:900]}\n\n"
            "Grade STRICTLY with boolean true/false on these 8 visual criteria (do NOT be generous — reject plain static words, "
            "single thin beams, blurry low-res blobs, empty black boxes, unstyled blue browser sliders, clipped edges, or wrong UI language):\n"
            "1. centerpiece_wonder: Is the centerpiece artwork visually breathtaking and technically rich at first glance?\n"
            "2. no_empty_visualizers: Are ALL canvases/scopes/panels populated with living graphics (zero empty black boxes)?\n"
            "3. bespoke_controls: Are ALL sliders, knobs, buttons, and keys custom-styled cleanly with zero clipping?\n"
            "4. language_and_style_fidelity: Does the UI match BOTH the prompt language (e.g. Spanish, zero meta-prompt leaks) AND requested design movement?\n"
            "5. visual_depth: Does the art show genuine multi-layer craft (optical refraction/slicing/ticks/brushwork/specular rims)?\n"
            "6. spatial_balance: Is the composition balanced and commanding (neither >75% empty void nor cramped)?\n"
            "7. typographic_authority: Are fonts crisp, hierarchical, and >=11px readable everywhere?\n"
            "8. award_caliber: Honestly, would this stand side-by-side with top human creative-coding exhibition work?\n\n"
            "ALSO assign a brutally honest `art_direction_score` (0-100): <60 broken/amateur, 60-74 clean but sparse/timid first draft, "
            "75-85 solid studio work that still needs richer focal lighting/depth/density, 86-93 museum/Awwwards SOTD gallery masterwork, 94+ iconic.\n"
            'Return JSON ONLY: {"centerpiece_wonder":bool,"no_empty_visualizers":bool,"bespoke_controls":bool,'
            '"language_and_style_fidelity":bool,"visual_depth":bool,"spatial_balance":bool,"typographic_authority":bool,'
            '"award_caliber":bool,"art_direction_score":0-100,"top_fixes":["concrete visual upgrade 1","upgrade 2","upgrade 3"]}'
        )
    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": vgr_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                ],
            }
        ],
        "max_tokens": 1200 if audit.is_3d_scene else 1024,
        "temperature": 0.05,
        "enable_thinking": False,
    }
    try:
        resp = await asyncio.wait_for(vision_chat(payload), timeout=35.0 if audit.is_3d_scene else 30.0)
        if not isinstance(resp, dict):
            return audit, {}
        usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
        txt = str((((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "")).strip()
        m = re.search(r"\{[\s\S]*\}", txt)
        if not m:
            return audit, usage
        obj = json.loads(m.group(0))
        passed = 0
        failed: list[str] = []
        for k in keys:
            if bool(obj.get(k)):
                passed += 1
            else:
                failed.append(k)
        fixes = [str(x).strip() for x in (obj.get("top_fixes") or []) if str(x).strip()][:5]
        raw_ad = obj.get("art_direction_score")
        ad_score: float | None = None
        if raw_ad is not None:
            try:
                ad_score = max(0.0, min(100.0, float(raw_ad)))
            except Exception:
                ad_score = None
        audit.vgr_total = total_items
        audit.vgr_pass_count = passed
        audit.vgr_failed_items = failed
        audit.art_direction_score = ad_score
        audit.upgrade_directives = fixes
        ad_tag = f" | Art-Direction: {ad_score:.0f}/100" if ad_score is not None else ""
        prefix = "3D VGR Vision Jury Score" if audit.is_3d_scene else "VGR Vision Jury Score"
        audit.vgr_critique_text = (
            f"{prefix}: {passed}/{total_items}{ad_tag} (failed: {', '.join(failed) or 'none'}). "
            + ("Top visual upgrades seen in render: " + "; ".join(fixes) if fixes else "")
        )
        return audit, usage
    except Exception:
        return audit, {}


async def compare_rendered_screenshots(
    vision_chat: Callable[[dict[str, Any]], Any] | None,
    model_name: str,
    prompt: str,
    audit_a: VisualTasteAudit,
    audit_b: VisualTasteAudit,
) -> dict[str, Any]:
    """Side-by-side multimodal blind visual tournament between two 1440x900 renders (A=current, B=candidate)."""
    if (
        vision_chat is None
        or not audit_a.screenshot_jpeg_b64
        or not audit_b.screenshot_jpeg_b64
    ):
        return {"winner": "TIE", "score_a": 0.0, "score_b": 0.0, "reason": "no_vision", "usage": {}}

    cmp_prompt = (
        "You are an uncompromising Apple Design Award / Pentagram Jury Director comparing TWO rendered 1440x900 screenshots "
        "for the same creative web brief.\n"
        f"Brief: {prompt[:800]}\n\n"
        "Image 1 is Candidate A. Image 2 is Candidate B.\n"
        "Compare strictly on real visual craft visible in the screenshots:\n"
        "1. Focal Visual Richness & Wonder (lush layered canvas/lighting/physics/brushwork vs sparse/dim/empty).\n"
        "2. Aesthetic & Palette Fidelity (authentic materials, typography authority, exact prompt language, zero clipping).\n"
        "3. Overall Gallery Presence (which single screen looks closer to a museum/Awwwards SOTD masterwork?).\n\n"
        'Return JSON ONLY: {"winner":"A"|"B"|"TIE","score_a":0-100,"score_b":0-100,"reason":"concise 1-sentence visual reason"}'
    )
    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": cmp_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{audit_a.screenshot_jpeg_b64}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{audit_b.screenshot_jpeg_b64}"}},
                ],
            }
        ],
        "max_tokens": 768,
        "temperature": 0.0,
        "enable_thinking": False,
    }
    try:
        resp = await asyncio.wait_for(vision_chat(payload), timeout=35.0)
        if not isinstance(resp, dict):
            return {"winner": "TIE", "score_a": 0.0, "score_b": 0.0, "reason": "invalid_resp", "usage": {}}
        usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
        txt = str((((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "")).strip()
        m = re.search(r"\{[\s\S]*\}", txt)
        if not m:
            return {"winner": "TIE", "score_a": 0.0, "score_b": 0.0, "reason": "unparsed", "usage": usage}
        obj = json.loads(m.group(0))
        w = str(obj.get("winner", "TIE")).strip().upper()
        if w not in ("A", "B", "TIE"):
            w = "TIE"
        return {
            "winner": w,
            "score_a": max(0.0, min(100.0, float(obj.get("score_a", 50.0)))),
            "score_b": max(0.0, min(100.0, float(obj.get("score_b", 50.0)))),
            "reason": str(obj.get("reason", ""))[:220],
            "usage": usage,
        }
    except Exception:
        return {"winner": "TIE", "score_a": 0.0, "score_b": 0.0, "reason": "exception", "usage": {}}


async def race_visual_drafts(
    drafts: list[str],
    prompt: str,
    *,
    vision_chat: Callable[[dict[str, Any]], Any] | None = None,
    model_name: str = "",
) -> dict[str, Any]:
    """Audit N candidate HTML drafts in Playwright + side-by-side VLM visual tournament to select the strongest base."""
    valid_drafts = [d for d in drafts if d and "</html>" in d.lower() and len(d) >= 1200]
    if not valid_drafts:
        return {"winner_idx": 0, "html": drafts[0] if drafts else "", "audits": [], "usage": {}}
    audits = [await audit_rendered_html(d, prompt) for d in valid_drafts]
    agg_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def _acc(u: Any) -> None:
        if isinstance(u, dict):
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                agg_usage[k] += int(u.get(k, 0) or 0)

    if vision_chat is not None and model_name:
        for i in range(len(audits)):
            audits[i], u = await run_vgr_vision_gate(vision_chat, model_name, prompt, audits[i])
            _acc(u)

    best_idx = 0
    for i in range(1, len(valid_drafts)):
        a_best, a_cand = audits[best_idx], audits[i]
        both_clean = (
            a_best.ok
            and a_cand.ok
            and a_best.js_error_count == 0
            and a_cand.js_error_count == 0
            and not a_best.canvas_is_dead
            and not a_cand.canvas_is_dead
            and len(a_best.hard_defects) == 0
            and len(a_cand.hard_defects) == 0
        )
        if both_clean and vision_chat is not None and model_name:
            cmp_ab = await compare_rendered_screenshots(vision_chat, model_name, prompt, a_best, a_cand)
            _acc(cmp_ab.get("usage"))
            if cmp_ab["winner"] == "B" or (
                cmp_ab["winner"] == "TIE" and cmp_ab["score_b"] > cmp_ab["score_a"] + 1.0
            ):
                best_idx = i
        elif a_cand.rank_key() > a_best.rank_key():
            best_idx = i

    return {
        "winner_idx": best_idx,
        "html": valid_drafts[best_idx],
        "audit": audits[best_idx],
        "audits": audits,
        "usage": agg_usage,
    }


def _build_3d_refinement_prompt(
    prompt: str,
    html_code: str,
    audit: VisualTasteAudit,
    round_idx: int,
    *,
    surgical_diff_mode: bool = False,
    attach_screenshot: bool = False,
) -> list[dict[str, Any]]:
    """Build a dedicated Three.js r187 3D Studio Elevation Prompt (90 KB cap, non-destructive)."""
    hard_block = "\n".join(f"  - [HARD 3D DEFECT] {d}" for d in audit.hard_defects) or "  - None"
    taste_block = "\n".join(f"  - [3D CRAFT UPGRADE] {d}" for d in audit.taste_defects) or "  - Elevate PBR materials, silhouette curvature, and atmosphere."
    dirs_block = "\n".join(f"  {i + 1}. {d}" for i, d in enumerate(audit.upgrade_directives))
    vis_block = f"\n[3D VISION JURY CRITIQUE]\n{audit.vgr_critique_text}\n" if audit.vgr_critique_text else ""
    tel = audit.scene_3d_telemetry or {}
    tel_summary = (
        f"- 3D Craft: {audit.craft_index_100:.1f}/100 | AO-3D: {audit.ao_score:.2f}/10 | "
        f"VGR: {audit.vgr_pass_count}/{audit.vgr_total} | AD: {audit.art_direction_score}\n"
        f"- Scene Telemetry: meshes={tel.get('webgl_mesh_count', '?')}, tris={tel.get('webgl_triangle_count', '?')}, "
        f"textures={tel.get('webgl_texture_count', '?')}, lights={tel.get('webgl_light_count', '?')}, "
        f"has_ibl={tel.get('has_ibl', '?')}, shadows={tel.get('has_shadows', '?')}, "
        f"hero_clipped={tel.get('hero_clipped', '?')}, fill={tel.get('hero_fill_ratio', '?')}, "
        f"luma_p90={tel.get('luma_p90', '?')}, hud_coverage={tel.get('hud_coverage_ratio', '?')}, "
        f"preset_delta={tel.get('preset_delta', '?')}"
    )
    src_slice = html_code[:90000]
    img_b64 = audit.contact_sheet_jpeg_b64 or audit.screenshot_jpeg_b64

    if surgical_diff_mode:
        sys_msg = (
            "You are a principal Three.js r187 Graphics & Museum 3D Studio Director applying SURGICAL SEARCH/REPLACE patches "
            "to fix exact rendered 3D defects WITHOUT discarding working scene geometry.\n"
            "Emit ONLY 1 to 6 surgical patch blocks using EXACTLY:\n"
            "<<<SEARCH\nexact verbatim lines from the current HTML\n===\nreplacement lines\n>>>\n"
            "Preserve 100% of working scene architecture while fixing IBL (`RoomEnvironment` + `PMREMGenerator`), `Box3` 8-corner auto-framing "
            "(`hero_clipped=false`), curved procedural geometry upgrades, PBR `CanvasTexture` maps, sky/water shaders, and minimalist prompt-language HUD."
        )
        user_msg = (
            f"[USER 3D BRIEF]\n{prompt[:2800]}\n\n"
            f"[LIVE 3D AUDIT — ROUND {round_idx}]\n{tel_summary}\n"
            f"HARD 3D DEFECTS:\n{hard_block}\n"
            f"3D CRAFT UPGRADES:\n{taste_block}\n"
            + (f"VISION DIRECTIVES:\n{dirs_block}\n" if dirs_block else "")
            + f"{vis_block}\n"
            f"[CURRENT 3D HTML SOURCE]\n```html\n{src_slice}\n```"
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    sys_msg = (
        "You are an elite Pixar / ILM / Awwwards SOTD Three.js r187 3D Studio Director performing a NON-DESTRUCTIVE 3D ELEVATION PASS.\n"
        "PRESERVE 100% of working scene architecture, interactivity, and assets while surgically elevating the render to museum-grade 92+/100 parity.\n"
        "MANDATORY THREE.JS r187 STUDIO DIRECTIVES:\n"
        "1. OFFLINE-SAFE THREE.JS r187 ESM IMPORTMAP:\n"
        '   `{"imports":{"three":"https://unpkg.com/three@0.187.0/build/three.module.min.js","three/addons/":"https://unpkg.com/three@0.187.0/examples/jsm/"}}`\n'
        "   with `OrbitControls` (`three/addons/controls/OrbitControls.js`) and `RoomEnvironment` (`three/addons/environments/RoomEnvironment.js`).\n"
        "2. PHYSICALLY REALISTIC IBL & LIGHTING (ZERO CRUSHED BLACKS):\n"
        "   Initialize `THREE.PMREMGenerator` with `RoomEnvironment` -> `scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture`, "
        "`renderer.toneMapping = THREE.ACESFilmicToneMapping`, `renderer.toneMappingExposure = 1.15..1.35`, `renderer.shadowMap.enabled = true`, "
        "`THREE.PCFSoftShadowMap`, plus a balanced 3-point Hemisphere + Directional key + rim light rig calibrated for physical decay=2.\n"
        "3. NON-PRIMITIVE CURVED & PROCEDURAL GEOMETRY:\n"
        "   Replace bare boxes/cones/lollipop spheres with curved subdivided roofs/hulls (`BufferGeometry`), `ExtrudeGeometry` gears/brackets, "
        "`CatmullRomCurve3` + tapered `TubeGeometry` branches/rigging/corals, `LatheGeometry` pedestals/cannons/lanterns, and `InstancedMesh` foliage/grass/fish/petals.\n"
        "4. PROCEDURAL PBR TEXTURES & ATMOSPHERE:\n"
        "   Author 3–6 crisp `256–512px` `CanvasTexture` PBR maps (`map`, `bumpMap`, `roughnessMap`) + custom GLSL `ShaderMaterial` gradient sky dome / water / caustics.\n"
        "5. ZERO CLIPPING (`Box3` 8-CORNER AUTO-FRAMING) & GROUNDED CONTACTS:\n"
        "   Compute `new THREE.Box3().setFromObject(heroGroup)` and solve exact camera distance so ALL 8 corners (including spires/masts/plinth bottom) "
        "sit cleanly inside NDC `[-0.86, +0.86]` (10–14% breathing room). Ground every prop analytically via shared `getGroundY(x, z)` / Y-stack heights.\n"
        "6. ULTRA-MINIMALIST LOCALIZED HUD (`<= 12%` VIEWPORT COVERAGE):\n"
        "   Floating corner title + compact preset pill bar in the EXACT language of the user prompt (100% Spanish if prompted in Spanish!), "
        "high APCA contrast (Lc >= 55), custom-styled range sliders, ZERO giant sidebars/top bars. Expose `window.__APEX_3D__ = { renderer, scene, camera, controls, heroGroup, setPreset }`.\n"
        "NEVER downgrade into a 2D canvas or strip Three.js. Output ONE complete ```html ... ``` block closing cleanly through `</html>`."
    )
    user_msg = (
        f"[USER 3D BRIEF]\n{prompt[:3500]}\n\n"
        f"[LIVE 3D CHROMIUM + ORACLE AUDIT — ROUND {round_idx}]\n{tel_summary}\n"
        f"HARD 3D DEFECTS TO FIX IMMEDIATELY:\n{hard_block}\n"
        f"3D STUDIO ELEVATION UPGRADES:\n{taste_block}\n"
        + (f"[VISION JURY PRIORITY DIRECTIVES]\n{dirs_block}\n" if dirs_block else "")
        + f"{vis_block}\n"
        f"[CURRENT 3D HTML SOURCE TO ELEVATE (PRESERVE ALL WORKING ARCHITECTURE)]\n```html\n{src_slice}\n```\n\n"
        "Inspect the attached render carefully and return the complete elevated museum-grade Three.js r187 HTML5 document inside ONE ```html ... ``` block."
    )
    if attach_screenshot and img_b64:
        return [
            {"role": "system", "content": sys_msg},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_msg},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                ],
            },
        ]
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def build_refinement_prompt(
    prompt: str,
    html_code: str,
    audit: VisualTasteAudit,
    round_idx: int,
    *,
    clean_room_rebuild: bool = False,
    surgical_diff_mode: bool = False,
    studio_elevation_mode: bool = False,
    visual_backtrack_mode: bool = False,
    attach_screenshot: bool = False,
) -> list[dict[str, Any]]:
    """Construct either a 3D Studio elevation prompt, surgical diff-patch, 2D elevation, or 2D clean-room rebuild prompt."""
    if audit.is_3d_scene or is_3d_scene_artifact(html_code, prompt):
        return _build_3d_refinement_prompt(
            prompt,
            html_code,
            audit,
            round_idx,
            surgical_diff_mode=surgical_diff_mode,
            attach_screenshot=attach_screenshot,
        )

    hard_block = "\n".join(f"  - [HARD DEFECT] {d}" for d in audit.hard_defects) or "  - None"
    taste_block = "\n".join(f"  - [TASTE/POLISH] {d}" for d in audit.taste_defects) or "  - Elevate centerpiece depth and finish."
    vis_block = f"\n[VISION JURY CRITIQUE OF REAL 1440x900 PNG]\n{audit.vgr_critique_text}\n" if audit.vgr_critique_text else ""

    if visual_backtrack_mode:
        vrm_note = f" | Neural SigLIP VRM: {audit.visual_reward_100:.1f}/100" if audit.visual_reward_100 is not None else ""
        sys_msg = (
            "You are an Apple Design Award & Pentagram creative director performing **VISUAL BACKTRACKING** on a 1440x900 HTML5 piece.\n"
            "Look carefully at the rendered screenshot of the first draft: while it runs, its overall layout composition, visual density, "
            "or art direction scored BELOW museum/studio standard.\n"
            "DO NOT merely tweak CSS padding or recolor buttons on this mediocre layout!\n"
            "DISCARD the timid layout architecture and RE-INVENT the composition into a bold, radically stronger visual concept:\n"
            "1. Establish ONE unmistakable, breathtaking hero centerpiece occupying >= 50% of the 1440x900 viewport with crisp depth, tactile materials, or luminous visual geometry from Frame 0.\n"
            "2. Introduce dramatic typographic scale contrast (authoritative display title vs crisp micro-labels, zero overlapping text, high APCA contrast).\n"
            "3. Match the user's exact language and aesthetic movement literally with bespoke tactile controls (zero default browser sliders, zero generic template cards, zero external URLs).\n"
            "4. Output ONLY the complete, self-contained HTML5 document (`<!DOCTYPE html>...</html>`)."
        )
        user_txt = (
            f"[USER BRIEF]\n{prompt[:2200]}\n\n"
            f"[VISUAL BACKTRACKING TRIGGER — ROUND {round_idx}]\n"
            f"- Craft: {audit.craft_index_100:.1f}/100 | VGR: {audit.vgr_pass_count}/8 | AD: {audit.art_direction_score}{vrm_note}\n"
            f"HARD DEFECTS:\n{hard_block}\n"
            f"TASTE / COMPOSITION DEFECTS:\n{taste_block}\n"
            f"{vis_block}\n"
            f"[DISCARDED DRAFT SUMMARY — RE-ARCHITECT, DO NOT PATCH]\n```html\n{html_code[:12000]}\n```"
        )
        if attach_screenshot and audit.screenshot_jpeg_b64:
            return [
                {"role": "system", "content": sys_msg},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_txt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{audit.screenshot_jpeg_b64}"}},
                    ],
                },
            ]
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_txt}]

    if clean_room_rebuild:
        sys_msg = (
            "You are an Apple Design Award & Pentagram creative director and graphics/WebAudio engineer.\n"
            "The previous HTML build failed fundamental visual/canvas checks (dead/empty canvas, aesthetic betrayal, or shallow centerpiece). "
            "DO NOT copy broken code — author a CLEAN, FOCUSED, MUSEUM-GRADE 1440x900 self-contained HTML5 masterpiece (~11-18 KB, "
            "100% complete through `</html>`, ZERO truncation, ZERO external links).\n"
            "NON-NEGOTIABLE GUARANTEES:\n"
            "1. Match the EXACT language of the user prompt (e.g. Spanish if prompted in Spanish; NEVER leak system instructions into visible UI!).\n"
            "2. Match the requested aesthetic movement literally (Dieter Rams / TE = warm matte ceramic #e5e1d8 + charcoal + Braun orange; "
            "Optical / Astrolabe = deep gallery obsidian #07080c / Prussian navy #0b1320 + luminous optics/brass; Swiss / Sumi-e = warm archival/washi paper #f3efe6 + bold ink + vermilion).\n"
            "3. GUARANTEED LIVING FRAME-0 CANVAS: call `resize()` (with fallback `|| 900`) and draw a rich, bold, high-contrast centerpiece BEFORE the first animation tick. "
            "Every `<input type='date'>` MUST carry an explicit default `value='2026-12-11'` (no NaN!).\n"
            "4. Custom-style ALL range sliders (`appearance: none` + custom thumb), keep ALL UI labels >= 11px with APCA Lc >= 60, and set `min-height: 0; overflow: hidden;` on Grid rows so zero controls clip or collide.\n"
            "Output ONE complete ```html ... ``` block."
        )
        user_msg = (
            f"[USER BRIEF]\n{prompt[:3500]}\n\n"
            f"[WHY PREVIOUS BUILD FAILED — DO NOT REPEAT THESE]\n"
            f"HARD DEFECTS:\n{hard_block}\n"
            f"TASTE DEFECTS:\n{taste_block}\n"
            f"{vis_block}\n"
            "Build the clean, compact (~11-18 KB), museum-grade HTML5 replacement now inside ONE ```html ... ``` block."
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    if surgical_diff_mode:
        sys_msg = (
            "You are a principal Pentagram / Apple Design Award creative director applying SURGICAL SEARCH/REPLACE patches "
            "to fix exact rendered 1440x900 Playwright/Vision defects WITHOUT rewriting the entire file.\n"
            "Emit ONLY 1 to 6 surgical patch blocks using EXACTLY this format:\n"
            "<<<SEARCH\nexact verbatim lines from the current HTML\n===\nreplacement lines\n>>>\n"
            "Every SEARCH block must match verbatim. Keep patches focused, complete, and bug-free. "
            "Fix 100% of HARD DEFECTS (clipped controls, overlaps, language mismatch, prompt leaks, dead secondary visualizers) and TASTE upgrades."
        )
        user_msg = (
            f"[USER BRIEF]\n{prompt[:2200]}\n\n"
            f"[LIVE 1440x900 AUDIT — ROUND {round_idx}]\n"
            f"- Craft: {audit.craft_index_100:.1f}/100 | AO: {audit.ao_score:.2f}/10 | VGR Vision: {audit.vgr_pass_count}/8\n"
            f"HARD DEFECTS:\n{hard_block}\n"
            f"TASTE UPGRADES:\n{taste_block}\n"
            f"{vis_block}\n"
            f"[CURRENT HTML SOURCE]\n```html\n{html_code[:36000]}\n```"
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    sys_msg = (
        "You are a principal Pentagram / Apple Design Award creative director and graphics engineer "
        "performing a visual & technical elevation pass on an interactive 1440x900 HTML5 masterpiece.\n"
        "MANDATORY RULES:\n"
        "1. Eliminate 100% of HARD DEFECTS (dead canvas, overlaps, clipped controls, language mismatch, prompt leaks, aesthetic betrayal).\n"
        "2. Elevate the centerpiece artwork to unmistakable museum-gallery Wonder (bold high-contrast kinetic slicing/Moiré, "
        "multi-ray Cauchy spectral caustics, live animated oscilloscope/topography + preloaded sequencer, engraved Keplerian astrolabe, "
        "or lush bloomed Sumi-e brushwork) — NEVER plain static words, blurry blobs, or empty visualizers.\n"
        "3. Custom-style ALL sliders, keep ALL labels >= 11px with APCA Lc >= 60, match user prompt language 100%, zero system-prompt slogans.\n"
        "Output ONE complete self-contained ```html ... ``` block closing cleanly through `</html>`."
    )
    user_msg = (
        f"[USER BRIEF]\n{prompt[:3500]}\n\n"
        f"[LIVE 1440x900 CHROMIUM + VISION AUDIT — ROUND {round_idx}]\n"
        f"- Craft: {audit.craft_index_100:.1f}/100 | AO: {audit.ao_score:.2f}/10 | VGR Vision: {audit.vgr_pass_count}/8\n"
        f"- Primary Canvas RGB Std: {audit.canvas_rgb_std} | Coverage: {audit.canvas_content_ratio*100:.1f}% | Luma Span: {audit.canvas_luma_span}\n"
        f"- DOM: overflow_x={audit.overflow_x}px, ov={audit.text_overlap_count}, occ={audit.occluded_text_count}, "
        f"ctrl_ov={audit.control_overlap_count}, clip={audit.clipped_controls}, tiny={audit.tiny_text_count}/{audit.text_nodes}, Lc={audit.dom_mean_apca_lc}\n"
        f"HARD DEFECTS:\n{hard_block}\n"
        f"TASTE UPGRADES:\n{taste_block}\n"
        f"{vis_block}\n"
        f"[CURRENT HTML SOURCE TO ELEVATE]\n```html\n{html_code[:36000]}\n```\n\n"
        "Return the complete elevated HTML5 document inside ONE ```html ... ``` block."
    )
    if studio_elevation_mode:
        ad_s = f"{audit.art_direction_score:.0f}/100" if audit.art_direction_score is not None else "75/100"
        dirs_block = "\n".join(f"  {i + 1}. {d}" for i, d in enumerate(audit.upgrade_directives)) or (
            "  1. Dramatically enrich focal canvas visual depth, layered lighting/material craft, and visual authority.\n"
            "  2. Eliminate any sparse/empty dead zones or timid thin strokes so the centerpiece commands >=65% of the frame.\n"
            "  3. Polish typographic scale (use clamp() to prevent headline clipping), tactile controls, and 100% prompt-language labels."
        )
        sys_msg = (
            "You are an Apple Design Award & Pentagram Executive Creative Director performing a STUDIO ART-DIRECTION ELEVATION pass.\n"
            "Look directly at the attached real 1440x900 screenshot of the current build. Layer-1 functionality already works, "
            f"but the visual art-direction jury graded it {ad_s} — NOT yet 92+ museum/Awwwards SOTD caliber.\n"
            "ELEVATION PRINCIPLES (generalizable museum-grade craft):\n"
            "- KEEP everything that already works (live interactivity, clean zero-overlap layout, zero JS errors, 100% prompt language).\n"
            "- DRAMATICALLY UPGRADE the visual centerpiece depth and material richness:\n"
            "  * For dark optical/scientific/astronomical labs: layer multi-wavelength spectral separation, `globalCompositeOperation = 'lighter'` "
            "luminous halos/caustics, calibrated engraved graticules/rings, and dense multi-scale starfields/wavefronts filling >=65% of the stage at Frame 0.\n"
            "  * For warm archival/gallery/botanical/editorial posters: layer tactile procedural paper grain, 4+ depth planes of organic ink/wash/blossom "
            "or monumental Swiss poster raster/kinetic typography (with `clamp()` anti-clipping), archival seals/colophons, and museum grid hierarchy.\n"
            "  * For tactile industrial hardware instruments: matte anodized/ceramic chamfered chassis, recessed glowing CRT oscilloscope with phosphor persistence, "
            "and complete tactile playable controls (keyboard + step sequencer + physical rotary/fader telemetry).\n"
            "- NEVER regress legibility, NEVER clip headings/buttons, NEVER lose controls, NEVER truncate `</html>`.\n"
            "Output ONE complete, self-contained ```html ... ``` block."
        )
        user_msg = (
            f"[USER BRIEF]\n{prompt[:3500]}\n\n"
            f"[ATTACHED 1440x900 SCREENSHOT AUDIT — ART-DIRECTION {ad_s} -> TARGET 92+]\n"
            f"{vis_block}"
            f"[SPECIFIC VISUAL UPGRADES TO REACH 92+ GALLERY PARITY]\n{dirs_block}\n\n"
            f"[CURRENT HTML SOURCE TO ELEVATE]\n```html\n{html_code[:36000]}\n```\n\n"
            "Inspect the attached rendered screenshot carefully and return the complete elevated museum-grade HTML5 document inside ONE ```html ... ``` block."
        )

    if attach_screenshot and audit.screenshot_jpeg_b64:
        return [
            {"role": "system", "content": sys_msg},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_msg},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{audit.screenshot_jpeg_b64}"},
                    },
                ],
            },
        ]
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


async def _emit(on_progress: Any, msg: str) -> None:
    if on_progress is None:
        return
    try:
        res = on_progress(msg)
        if inspect.isawaitable(res):
            await res
    except Exception:
        pass


def _extract_html_clean(raw: str) -> str:
    txt = re.sub(r"<think>[\s\S]*?</think>", "", (raw or "").strip(), flags=re.I).strip()
    fences = re.findall(r"```(?:html)?\s*\n(.*?)```", txt, flags=re.I | re.S)
    for blk in fences:
        low = blk.lower()
        if "<!doctype html" in low or "<html" in low:
            return blk.strip()
    if fences:
        return max(fences, key=len).strip()
    m = re.search(r"(<!DOCTYPE html[\s\S]*?</html>|<html[\s\S]*?</html>)", txt, flags=re.I)
    return m.group(1).strip() if m else ""


def is_visual_taste_ratchet_enabled() -> bool:
    return os.environ.get("APEX_VISUAL_TASTE_RATCHET", "1").strip().lower() not in ("0", "false", "no", "off")


async def refine_html_taste_ratchet(
    html_code: str,
    prompt: str,
    *,
    chat_fn: Callable[[dict[str, Any]], Any],
    model_name: str,
    vision_chat: Callable[[dict[str, Any]], Any] | None = None,
    max_rounds: int = 2,
    target_craft: float = 88.5,
    wall_budget_s: float = 140.0,
    prefer_surgical_diff: bool = False,
    attach_screenshot_to_refiner: bool | None = None,
    target_art_direction: float = 87.0,
    on_progress: Any = None,
) -> dict[str, Any]:
    """Run <=2 closed-loop Playwright + VGR Vision refinement rounds with strict monotonic ratchet."""
    t_start = time.perf_counter()
    agg_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def _acc(u: Any) -> None:
        if not isinstance(u, dict):
            return
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            try:
                agg_usage[k] += int(u.get(k) or 0)
            except Exception:
                pass

    best_html = html_code
    best_audit = await audit_rendered_html(best_html, prompt)
    if vision_chat is not None:
        best_audit, vu0 = await run_vgr_vision_gate(vision_chat, model_name, prompt, best_audit)
        _acc(vu0)
    initial_audit = best_audit
    rounds_run = 0
    accepted_rounds = 0

    vgr_tag = f" · VGR={best_audit.vgr_pass_count}/{best_audit.vgr_total}" if best_audit.vgr_pass_count is not None else ""
    await _emit(
        on_progress,
        f"[ApexSwarm · Visual Taste Audit] Craft={best_audit.craft_index_100:.1f}/100 · "
        f"AO={best_audit.ao_score:.2f}/10{vgr_tag} · js_err={best_audit.js_error_count} · "
        f"canvas_dead={best_audit.canvas_is_dead} · hard={len(best_audit.hard_defects)}\n",
    )

    if best_audit.is_ship_ready and best_audit.craft_index_100 >= target_craft:
        return {
            "html": best_html,
            "changed": False,
            "initial_craft": initial_audit.craft_index_100,
            "final_craft": best_audit.craft_index_100,
            "initial_vgr": initial_audit.vgr_pass_count,
            "final_vgr": best_audit.vgr_pass_count,
            "initial_audit": initial_audit,
            "final_audit": best_audit,
            "rounds_run": 0,
            "accepted_rounds": 0,
            "usage": agg_usage,
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
        }

    _attach_vis = bool(vision_chat is not None) if attach_screenshot_to_refiner is None else bool(attach_screenshot_to_refiner)
    for r_idx in range(1, max(0, int(max_rounds)) + 1):
        if time.perf_counter() - t_start >= wall_budget_s:
            break
        _ad_met = (best_audit.art_direction_score is None) or (best_audit.art_direction_score >= target_art_direction)
        if best_audit.is_ship_ready and best_audit.craft_index_100 >= target_craft and _ad_met:
            break

        rounds_run = r_idx
        is_3d_round = bool(best_audit.is_3d_scene or is_3d_scene_artifact(best_html, prompt))
        # NEVER trigger destructive 2D 11-18KB clean-room rebuild on 3D Three.js scenes!
        needs_clean_rebuild = False if is_3d_round else bool(
            best_audit.canvas_is_dead
            or best_audit.aesthetic_betrayal
            or (best_audit.vgr_pass_count is not None and best_audit.vgr_pass_count <= 4 and "centerpiece_wonder" in best_audit.vgr_failed_items)
        )
        vgr_pass_min = 8 if is_3d_round else 7
        needs_visual_backtrack = False if is_3d_round else bool(
            not needs_clean_rebuild
            and accepted_rounds == 0
            and (
                best_audit.weak_composition_vrm
                or (best_audit.art_direction_score is not None and best_audit.art_direction_score < 74.0)
            )
        )
        needs_studio_elevation = bool(
            not needs_clean_rebuild
            and not needs_visual_backtrack
            and best_audit.js_error_count == 0
            and not best_audit.hard_defects
            and (best_audit.vgr_pass_count is None or best_audit.vgr_pass_count >= vgr_pass_min)
            and best_audit.art_direction_score is not None
            and best_audit.art_direction_score < target_art_direction
        )
        use_surgical = bool(
            prefer_surgical_diff
            and not needs_clean_rebuild
            and not needs_visual_backtrack
            and not needs_studio_elevation
            and len(best_html) >= 10000
            and not best_audit.language_mismatch
        )
        mode_lbl = (
            "3d-studio-elevation"
            if (is_3d_round and not use_surgical)
            else (
                "clean-room-rebuild"
                if needs_clean_rebuild
                else (
                    "visual-backtrack"
                    if needs_visual_backtrack
                    else ("studio-elevation" if needs_studio_elevation else ("surgical-diff" if use_surgical else "full-elevation"))
                )
            )
        )

        await _emit(
            on_progress,
            f"[ApexSwarm · Visual Taste Ratchet R{r_idx}/{max_rounds} ({mode_lbl})] "
            f"Craft={best_audit.craft_index_100:.1f} VGR={best_audit.vgr_pass_count}/{best_audit.vgr_total} AD={best_audit.art_direction_score} "
            f"(fixing {len(best_audit.hard_defects)} hard + {len(best_audit.taste_defects)} taste)...\n",
        )

        msgs = build_refinement_prompt(
            prompt,
            best_html,
            best_audit,
            r_idx,
            clean_room_rebuild=needs_clean_rebuild,
            surgical_diff_mode=use_surgical,
            studio_elevation_mode=needs_studio_elevation,
            visual_backtrack_mode=needs_visual_backtrack,
            attach_screenshot=_attach_vis and not use_surgical,
        )
        rem_to = max(40.0, wall_budget_s - (time.perf_counter() - t_start))
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": msgs,
            "max_tokens": (6144 if use_surgical else 24576) if is_3d_round else (4096 if use_surgical else 14000),
            "temperature": 0.35 if r_idx == 1 else 0.45,
            "reasoning_effort": "low",
            "thinking_token_budget": 256 if use_surgical else 512,
        }
        try:
            resp = await asyncio.wait_for(chat_fn(payload), timeout=rem_to)
        except Exception:
            break

        if not isinstance(resp, dict):
            break
        _acc(resp.get("usage"))
        raw_txt = str((((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""))

        cand_html = ""
        if use_surgical and "<<<SEARCH" in raw_txt:
            patched, n_applied = web_playtester.apply_surgical_blocks(best_html, raw_txt)
            if n_applied > 0 and "</html>" in patched.lower():
                cand_html = patched
        if not cand_html:
            cand_html = _extract_html_clean(raw_txt)
        if not cand_html or "</html>" not in cand_html.lower() or len(cand_html) < 1200:
            await _emit(on_progress, f"[ApexSwarm · Visual Taste Ratchet R{r_idx}] Skipped incomplete/unapplied patch.\n")
            continue

        cand_audit = await audit_rendered_html(cand_html, prompt)
        if vision_chat is not None:
            cand_audit, vu_r = await run_vgr_vision_gate(vision_chat, model_name, prompt, cand_audit)
            _acc(vu_r)

        # Monotonic Visual Tournament Lock: when both builds pass Layer-1 hard hygiene,
        # require actual side-by-side visual confirmation so a subtle Layer-1 tick never causes a visual regression!
        _vgr_clean_min = 8 if is_3d_round else 7
        _both_hygiene_clean = (
            best_audit.ok
            and cand_audit.ok
            and best_audit.js_error_count == 0
            and cand_audit.js_error_count == 0
            and not best_audit.canvas_is_dead
            and not cand_audit.canvas_is_dead
            and len(best_audit.hard_defects) == 0
            and len(cand_audit.hard_defects) == 0
            and (best_audit.vgr_pass_count is None or best_audit.vgr_pass_count >= _vgr_clean_min)
            and (cand_audit.vgr_pass_count is None or cand_audit.vgr_pass_count >= _vgr_clean_min)
        )
        _accept = False
        _cmp_note = ""
        if _both_hygiene_clean and vision_chat is not None:
            _cmp = await compare_rendered_screenshots(vision_chat, model_name, prompt, best_audit, cand_audit)
            _acc(_cmp.get("usage"))
            _cmp_note = f" | visual_cmp={_cmp['winner']} ({_cmp['score_a']:.0f}->{_cmp['score_b']:.0f})"
            _vrm_tie_win = bool(
                (not is_3d_round)
                and _cmp["winner"] == "TIE"
                and cand_audit.visual_reward_100 is not None
                and best_audit.visual_reward_100 is not None
                and cand_audit.visual_reward_100 >= best_audit.visual_reward_100 + 4.0
            )
            if _cmp["winner"] == "B" or (_cmp["winner"] == "TIE" and _cmp["score_b"] >= _cmp["score_a"] + 1.0) or _vrm_tie_win:
                _accept = True
        else:
            _accept = cand_audit.rank_key() > best_audit.rank_key()

        if _accept:
            await _emit(
                on_progress,
                f"[ApexSwarm · Visual Taste Ratchet R{r_idx}] ACCEPTED: Craft {best_audit.craft_index_100:.1f} -> {cand_audit.craft_index_100:.1f}/100 "
                f"(VGR: {best_audit.vgr_pass_count}->{cand_audit.vgr_pass_count}/{cand_audit.vgr_total}, AD: {best_audit.art_direction_score}->{cand_audit.art_direction_score}, "
                f"dead: {best_audit.canvas_is_dead}->{cand_audit.canvas_is_dead}, "
                f"hard: {len(best_audit.hard_defects)}->{len(cand_audit.hard_defects)}{_cmp_note})!\n",
            )
            best_html = cand_html
            best_audit = cand_audit
            accepted_rounds += 1
        else:
            await _emit(
                on_progress,
                f"[ApexSwarm · Visual Taste Ratchet R{r_idx}] REJECTED by monotonic visual lock "
                f"(cand {cand_audit.craft_index_100:.1f} VGR={cand_audit.vgr_pass_count}/{cand_audit.vgr_total} AD={cand_audit.art_direction_score} "
                f"vs best {best_audit.craft_index_100:.1f} VGR={best_audit.vgr_pass_count}/{best_audit.vgr_total} AD={best_audit.art_direction_score}{_cmp_note}).\n",
            )

    return {
        "html": best_html,
        "changed": best_html != html_code,
        "initial_craft": initial_audit.craft_index_100,
        "final_craft": best_audit.craft_index_100,
        "initial_vgr": initial_audit.vgr_pass_count,
        "final_vgr": best_audit.vgr_pass_count,
        "initial_audit": initial_audit,
        "final_audit": best_audit,
        "rounds_run": rounds_run,
        "accepted_rounds": accepted_rounds,
        "usage": agg_usage,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
