"""Persistent Playwright Browser Lab for interactive Web App & Game QA/Debugging.

Provides a warm headless Chromium session reused across multi-turn agent tool calls:
- Portable offline Three.js routing + optional WKWebView-parity strict CSP (`studio_strict`).
- Pre-load telemetry collectors: full-stack `pageerror`, `console` error/warn with locations,
  `requestfailed` / HTTP >=400, CSP `securitypolicyviolation`, `webglcontextlost`,
  `window.__SLOT_ERRORS__`, and live rAF FPS counter.
- True `<canvas>`-scoped blankness and pixel-diff analysis (works for both 2D & WebGL/Three.js).
- Programmatic DOM/layout audit (horizontal overflow, element clipping, overlap, broken images,
  zero-size canvases, HUD occlusion) and clickable `[ref=eN]` ARIA/control snapshots.
- Realistic input choreography (`click`, `hold_keys`, `press_key`, `type`, `drag_canvas`,
  `step_frames`, `set_debug_overlay`) returning compact per-action deltas.
- Profile-aware Smoke Matrix (`game_2d`, `3d_scene`, `shader_sdf`, `web_app`, `svg`) with
  2x2 Contact Sheet stitching for low-token Vision Critic inspection.
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
import io
from pathlib import Path
import re
import sys
import time
from typing import Any
import urllib.parse


_VIEWPORTS: dict[str, tuple[int, int]] = {
    "desktop": (1280, 800),
    "compact": (1024, 640),
    "tablet": (768, 1024),
    "mobile": (390, 844),
}

_STRICT_STUDIO_CSP = "; ".join(
    [
        "default-src 'none'",
        "connect-src https://unpkg.com https://cdn.jsdelivr.net https://cdnjs.cloudflare.com https://esm.sh data: blob:",
        "script-src 'unsafe-inline' 'unsafe-eval' blob: data: https://unpkg.com https://cdn.jsdelivr.net https://cdnjs.cloudflare.com https://esm.sh",
        "style-src 'unsafe-inline' https://fonts.googleapis.com https://unpkg.com https://cdn.jsdelivr.net https://cdnjs.cloudflare.com",
        "img-src data: blob:",
        "media-src data: blob:",
        "font-src data: https://fonts.gstatic.com https://unpkg.com https://cdn.jsdelivr.net https://cdnjs.cloudflare.com",
        "worker-src blob: data:",
        "frame-src 'none'",
        "object-src 'none'",
        "base-uri 'none'",
        "form-action 'none'",
    ]
)

_THREE_JS_CANDIDATES: tuple[Path, ...] = (
    Path(__file__).resolve().parents[1] / "assets" / "webgl" / "three-r160" / "three.min.js",
    Path(__file__).resolve().parents[2] / "assets" / "webgl" / "three-r160" / "three.min.js",
    Path.home() / "Documents" / "next-lm_v1.0" / "assets" / "webgl" / "three-r160" / "three.min.js",
    Path.home() / "next-lm_v1.0" / "assets" / "webgl" / "three-r160" / "three.min.js",
)
_CACHED_THREE_BYTES: bytes | None = None
_THREE_PROBED = False


def get_local_three_js_bytes() -> bytes | None:
    """Resolve and cache local Three.js r160 bundle bytes portably."""
    global _CACHED_THREE_BYTES, _THREE_PROBED
    if _THREE_PROBED:
        return _CACHED_THREE_BYTES
    _THREE_PROBED = True
    for cand in _THREE_JS_CANDIDATES:
        try:
            if cand.is_file():
                _CACHED_THREE_BYTES = cand.read_bytes()
                break
        except Exception:
            continue
    return _CACHED_THREE_BYTES


_THREE_R187_DIR_CANDIDATES: tuple[Path, ...] = (
    Path(__file__).resolve().parents[1] / "assets" / "webgl" / "three-r187",
    Path(__file__).resolve().parents[2] / "assets" / "webgl" / "three-r187",
    Path.home() / "Documents" / "next-lm_v1.0" / "ApexSwarm" / "assets" / "webgl" / "three-r187",
    Path.home() / "next-lm_v1.0" / "ApexSwarm" / "assets" / "webgl" / "three-r187",
)
_CACHED_THREE_R187_ASSETS: dict[str, bytes] = {}
_THREE_R187_DIR_RESOLVED: Path | None = None
_THREE_R187_PROBED = False

_JS_CONTENT_TYPE = "application/javascript; charset=utf-8"
_THREE_R187_REL_MAP: dict[str, str] = {
    "three.module.min.js": "three.module.min.js",
    "three.module.js": "three.module.min.js",
    "three.core.min.js": "three.core.min.js",
    "three.core.js": "three.core.min.js",
    "three.webgpu.min.js": "three.webgpu.min.js",
    "three.webgpu.js": "three.webgpu.min.js",
    "three.tsl.min.js": "three.tsl.min.js",
    "three.tsl.js": "three.tsl.min.js",
    "orbitcontrols.js": "addons/controls/OrbitControls.js",
    "orbitcontrols.min.js": "addons/controls/OrbitControls.js",
    "orbitcontrols": "addons/controls/OrbitControls.js",
    "roomenvironment.js": "addons/environments/RoomEnvironment.js",
    "roomenvironment.min.js": "addons/environments/RoomEnvironment.js",
    "roomenvironment": "addons/environments/RoomEnvironment.js",
}
_BARE_ESM_THREE_RE = re.compile(r"^/(?:npm/)?three(?:@[^/]+)?(?:/\+esm)?/?$", re.IGNORECASE)


def get_local_three_r187_asset(url: str) -> bytes | None:
    """Resolve local Three.js r187 ESM/WebGPU/addon assets offline across any CDN or version."""
    global _THREE_R187_DIR_RESOLVED, _THREE_R187_PROBED
    if not _THREE_R187_PROBED:
        _THREE_R187_PROBED = True
        for cand in _THREE_R187_DIR_CANDIDATES:
            if (cand / "three.module.min.js").is_file():
                _THREE_R187_DIR_RESOLVED = cand
                break
    if _THREE_R187_DIR_RESOLVED is None:
        return None
    try:
        parsed = urllib.parse.urlsplit(url or "")
        netloc_l = (parsed.netloc or "").lower()
        path_l = (parsed.path or "").lower()
    except Exception:
        netloc_l = ""
        path_l = (url or "").split("?", 1)[0].lower()
    if not path_l:
        return None
    # Never serve ES module exports to legacy classic non-module /examples/js/ script tags
    if "/examples/js/" in path_l:
        return None
    rel: str | None = None
    if ("esm.sh" in netloc_l or "+esm" in path_l) and _BARE_ESM_THREE_RE.match(path_l):
        rel = "three.module.min.js"
    else:
        if "three" not in path_l and "/addons/" not in path_l and "/jsm/" not in path_l:
            return None
        clean_path = re.sub(r"/\+esm/?$", "", path_l).rstrip("/")
        fname = clean_path.rsplit("/", 1)[-1]
        rel = _THREE_R187_REL_MAP.get(fname)
    if not rel:
        return None
    if rel not in _CACHED_THREE_R187_ASSETS:
        fp = _THREE_R187_DIR_RESOLVED / rel
        if not fp.is_file():
            return None
        _CACHED_THREE_R187_ASSETS[rel] = fp.read_bytes()
    return _CACHED_THREE_R187_ASSETS[rel]


def _is_classic_three_url(url: str) -> bool:
    try:
        path_l = (urllib.parse.urlsplit(url or "").path or "").lower()
    except Exception:
        path_l = (url or "").split("?", 1)[0].lower()
    if not path_l or any(seg in path_l for seg in ("/addons/", "/jsm/", "/examples/")):
        return False
    fname = path_l.rsplit("/", 1)[-1]
    return ("module" not in fname) and fname in ("three.min.js", "three.js")


def resolve_local_three_asset(url: str) -> tuple[bytes, str] | None:
    """Universal offline resolver for classic Three.js r160 and ESM Three.js r187 assets.

    Returns ``(js_bytes, "application/javascript; charset=utf-8")`` when ``url`` matches
    either a classic non-module ``three(.min).js`` bundle (served from local r160) or any
    Three.js ESM core/addon asset (``three.module(.min).js``, ``three.core(.min).js``,
    ``three.webgpu(.min).js``, ``three.tsl(.min).js``, ``OrbitControls.js``,
    ``RoomEnvironment.js`` across any CDN/version, served from local r187).
    """
    if not url:
        return None
    if _is_classic_three_url(url):
        classic_bytes = get_local_three_js_bytes()
        if classic_bytes:
            return classic_bytes, _JS_CONTENT_TYPE
        return None
    esm_bytes = get_local_three_r187_asset(url)
    if esm_bytes:
        return esm_bytes, _JS_CONTENT_TYPE
    return None


def _load_async_playwright() -> Any | None:
    try:
        from playwright.async_api import async_playwright

        return async_playwright
    except Exception:
        return None


def compute_image_stats(img_bytes: bytes) -> tuple[bool, float]:
    """Return `(is_blank, color_std)` from PNG/JPEG bytes."""
    if not img_bytes:
        return True, 0.0
    try:
        from PIL import Image, ImageStat

        with Image.open(io.BytesIO(img_bytes)) as im:
            rgb = im.convert("RGB")
            st = ImageStat.Stat(rgb)
            stds = list(st.stddev or [0.0, 0.0, 0.0])
            extrema = list(st.extrema or [(0, 0), (0, 0), (0, 0)])
            cstd = round(float(max(stds)) if stds else 0.0, 2)
            max_span = max((hi - lo) for lo, hi in extrema) if extrema else 0
            # A genuine blank/solid render has tiny stddev AND narrow dynamic range;
            # minimalist dark-space games (e.g. Pong/Asteroids/Dodge) can have cstd ~2.5-4.0
            # with crisp bright sprites (max_span >= 90).
            is_blank = (cstd < 1.8) or (cstd < 4.2 and max_span < 90)
            return is_blank, cstd
    except Exception:
        return len(img_bytes) < 3500, round(min(100.0, len(img_bytes) / 500.0), 2)


def compute_image_diff_ratio(bytes_a: bytes, bytes_b: bytes) -> float:
    """Return normalized mean RGB diff (0.0..1.0) between two screenshots."""
    if not bytes_a or not bytes_b:
        return 0.0
    try:
        from PIL import Image, ImageChops, ImageStat

        with Image.open(io.BytesIO(bytes_a)) as ia, Image.open(io.BytesIO(bytes_b)) as ib:
            a = ia.convert("RGB")
            b = ib.convert("RGB")
            if a.size != b.size:
                b = b.resize(a.size)
            diff = ImageChops.difference(a, b)
            means = list(ImageStat.Stat(diff).mean or [0.0, 0.0, 0.0])
            return round(float(sum(means) / (len(means) * 255.0)), 4) if means else 0.0
    except Exception:
        return 0.05 if bytes_a != bytes_b else 0.0


def stitch_contact_sheet(
    labeled_frames: list[tuple[str, bytes]],
    tile_size: tuple[int, int] = (512, 320),
) -> bytes:
    """Stitch up to 4 labeled screenshots into a compact 2x2 JPEG contact sheet with non-overlapping header strips."""
    valid = [(lbl, b) for lbl, b in labeled_frames if b][:4]
    if not valid:
        return b""
    try:
        from PIL import Image, ImageDraw

        tw, th = tile_size
        header_h = 24
        cell_h = header_h + th
        cols = 2 if len(valid) > 1 else 1
        rows = 2 if len(valid) > 2 else 1
        canvas = Image.new("RGB", (tw * cols, cell_h * rows), (14, 16, 22))
        draw = ImageDraw.Draw(canvas)
        for idx, (lbl, raw) in enumerate(valid):
            with Image.open(io.BytesIO(raw)) as tile_im:
                tile = tile_im.convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
            ox = (idx % cols) * tw
            oy = (idx // cols) * cell_h
            # Draw tile title in a dedicated header bar ABOVE the frame so top-left HUDs are never obscured
            draw.rectangle([ox, oy, ox + tw - 1, oy + header_h - 1], fill=(16, 20, 30))
            tag = f" {idx + 1}: {lbl[:36]} "
            draw.text((ox + 8, oy + 6), tag, fill=(245, 220, 110))
            canvas.paste(tile, (ox, oy + header_h))
        buf = io.BytesIO()
        canvas.save(buf, format="JPEG", quality=84)
        return buf.getvalue()
    except Exception:
        return valid[-1][1]


def _wrap_svg_if_needed(code: str, profile: str) -> str:
    low = (code or "").lstrip().lower()
    if (profile == "svg" or low.startswith("<svg")) and "<html" not in low and "<!doctype html" not in low:
        return (
            "<!doctype html><html><head><meta charset='utf-8'/><style>"
            "html,body{margin:0;padding:0;width:100vw;height:100vh;background:#0d1117;"
            "display:flex;align-items:center;justify-content:center;overflow:hidden;}"
            "svg{max-width:94vw;max-height:94vh;width:auto;height:auto;display:block;}"
            "</style></head><body>" + code + "</body></html>"
        )
    return code


def inject_local_three_inline(html: str) -> str:
    """Replace classic external three.min.js script tags with inline local bytes when available."""
    if not html or "three" not in html.lower():
        return html
    three_bytes = get_local_three_js_bytes()
    if not three_bytes:
        return html

    pat = re.compile(
        r"""<script\b[^>]*\bsrc\s*=\s*["']https?://[^"']*(?:three(?:\.min)?\.js)[^"']*["'][^>]*>\s*</script>""",
        re.IGNORECASE,
    )
    if not pat.search(html):
        return html
    three_txt = three_bytes.decode("utf-8", errors="ignore").replace("</script>", "<\\/script>")
    return pat.sub(lambda _m: f"<script>{three_txt}</script>", html, count=1)


_INIT_TELEMETRY_SCRIPT = """
(() => {
  if (window.__apexLabInit) return;
  window.__apexLabInit = true;
  window.__apexLabTelemetry = {
    cspViolations: [],
    webglLost: 0,
    rafCount: 0,
    rafStartMs: performance.now(),
    canvasTypes: {}
  };
  document.addEventListener('securitypolicyviolation', (ev) => {
    try {
      const t = window.__apexLabTelemetry;
      if (t.cspViolations.length < 20) {
        t.cspViolations.push(`${ev.violatedDirective}: ${ev.blockedURI || 'inline'}`.slice(0, 260));
      }
    } catch (_) {}
  });
  const origGetCtx = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function(type, attrs) {
    let nextAttrs = attrs;
    if (type === 'webgl' || type === 'webgl2' || type === 'experimental-webgl') {
      nextAttrs = Object.assign({}, attrs || {}, { preserveDrawingBuffer: true });
    }
    const ctx = origGetCtx.call(this, type, nextAttrs);
    try {
      if (ctx) {
        const key = this.id || ('canvas_' + Object.keys(window.__apexLabTelemetry.canvasTypes).length);
        window.__apexLabTelemetry.canvasTypes[key] = String(type);
      }
    } catch (_) {}
    return ctx;
  };
  window.addEventListener('webglcontextlost', () => {
    window.__apexLabTelemetry.webglLost += 1;
  }, true);
  function _labTick() {
    window.__apexLabTelemetry.rafCount += 1;
    requestAnimationFrame(_labTick);
  }
  requestAnimationFrame(_labTick);
})();
"""


_ARIA_REFS_JS = """
() => {
  const isVis = (el) => {
    if (!el || typeof el.getBoundingClientRect !== 'function') return false;
    const cs = getComputedStyle(el);
    if (!cs || cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity || '1') <= 0.05) return false;
    const r = el.getBoundingClientRect();
    return r.width >= 6 && r.height >= 6 && r.bottom > 0 && r.right > 0 && r.top < window.innerHeight && r.left < window.innerWidth;
  };
  for (const old of document.querySelectorAll('[data-apex-ref]')) old.removeAttribute('data-apex-ref');
  const sel = 'button, a[href], input, select, textarea, [role="button"], [role="tab"], [role="slider"], [role="checkbox"], [role="switch"]';
  const els = Array.from(document.querySelectorAll(sel)).filter(isVis).slice(0, 60);
  const refs = [];
  els.forEach((el, idx) => {
    const ref = 'e' + (idx + 1);
    el.setAttribute('data-apex-ref', ref);
    const r = el.getBoundingClientRect();
    const label = (el.innerText || el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.value || el.title || el.id || '').replace(/\\s+/g, ' ').trim().slice(0, 60);
    const inHud = Boolean(el.closest('.hud-root, .hud-zone-controls, .hud-actions, [data-ctrl-id]'));
    const inOverlay = Boolean(el.closest('.overlay, #overlay, [class*="overlay"]:not(#overlayCanvas):not(#fxOverlayCanvas), [id*="overlay"], [class*="modal"], [role="dialog"]'));
    refs.push({
      ref,
      tag: el.tagName.toLowerCase(),
      type: el.getAttribute('type') || el.getAttribute('role') || '',
      label,
      id: el.id || el.getAttribute('data-ctrl-id') || '',
      disabled: Boolean(el.disabled),
      checked: typeof el.checked === 'boolean' ? el.checked : undefined,
      value: (el.tagName === 'INPUT' || el.tagName === 'SELECT' || el.tagName === 'TEXTAREA') ? String(el.value || '').slice(0, 40) : undefined,
      zone: inOverlay ? 'overlay' : (inHud ? 'hud' : 'page'),
      rect: [Math.round(r.left), Math.round(r.top), Math.round(r.width), Math.round(r.height)]
    });
  });
  const canvases = Array.from(document.querySelectorAll('canvas')).map((c, i) => {
    const r = c.getBoundingClientRect();
    return {
      id: c.id || ('canvas_' + i),
      attrSize: [c.width, c.height],
      cssRect: [Math.round(r.left), Math.round(r.top), Math.round(r.width), Math.round(r.height)],
      visible: isVis(c)
    };
  });
  const text = ((document.body && document.body.innerText) || '').replace(/\\s+/g, ' ').trim().slice(0, 400);
  return {
    viewport: [window.innerWidth, window.innerHeight],
    title: document.title || '',
    canvases,
    interactive_count: refs.length,
    refs,
    visible_text: text
  };
}
"""


_LAYOUT_AUDIT_JS = """
() => {
  const vw = window.innerWidth || 1024;
  const vh = window.innerHeight || 640;
  const docEl = document.documentElement;
  const body = document.body;
  const scrollW = Math.max(docEl ? docEl.scrollWidth : 0, body ? body.scrollWidth : 0);
  const scrollH = Math.max(docEl ? docEl.scrollHeight : 0, body ? body.scrollHeight : 0);
  const horizOverflowPx = Math.max(0, Math.round(scrollW - vw));

  const isVis = (el) => {
    if (!el || typeof el.getBoundingClientRect !== 'function') return false;
    const cs = getComputedStyle(el);
    if (!cs || cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity || '1') <= 0.05) return false;
    const r = el.getBoundingClientRect();
    return r.width > 1 && r.height > 1;
  };

  // Check broken images
  const brokenImages = [];
  for (const img of Array.from(document.images || [])) {
    if (!img.complete || img.naturalWidth === 0) {
      brokenImages.push((img.alt || img.src || 'img').slice(0, 80));
    }
  }

  // Check zero-size / hidden canvases
  const canvasIssues = [];
  let primaryCanvas = null;
  let primaryArea = 0;
  for (const c of Array.from(document.querySelectorAll('canvas'))) {
    const r = c.getBoundingClientRect();
    const cs = getComputedStyle(c);
    if (cs.display === 'none' || cs.visibility === 'hidden') continue;
    const area = Math.max(0, r.width) * Math.max(0, r.height);
    if (c.width < 2 || c.height < 2 || r.width < 8 || r.height < 8) {
      canvasIssues.push(`Canvas #${c.id || 'unnamed'} collapsed (${c.width}x${c.height} attr, ${Math.round(r.width)}x${Math.round(r.height)} css)`);
    } else if (area > primaryArea) {
      primaryArea = area;
      primaryCanvas = c;
    }
  }

  // Check clipped / overflowing buttons & text controls
  const clippedControls = [];
  for (const el of Array.from(document.querySelectorAll('button, a, .hud-title, .hud-subtitle, .hud-btn, h1, h2')).filter(isVis).slice(0, 60)) {
    const r = el.getBoundingClientRect();
    if (r.right > vw + 4 || r.left < -4 || r.bottom > vh + 4 && getComputedStyle(el).position === 'fixed') {
      clippedControls.push(`${el.tagName.toLowerCase()}[${(el.innerText||'').trim().slice(0,24)}] outside viewport (${Math.round(r.left)},${Math.round(r.top)},${Math.round(r.right)},${Math.round(r.bottom)})`);
    } else if (el.scrollWidth > el.clientWidth + 6 && getComputedStyle(el).overflow !== 'visible') {
      clippedControls.push(`${el.tagName.toLowerCase()}[${(el.innerText||'').trim().slice(0,24)}] text truncated (${el.scrollWidth}px > ${el.clientWidth}px)`);
    }
  }

  // Check overlapping visible interactive controls (excluding ancestor-descendant)
  const visBtns = Array.from(document.querySelectorAll('button, input, select, a[href], [role="button"]')).filter(isVis).slice(0, 40);
  const overlappingControls = [];
  for (let i = 0; i < visBtns.length; i++) {
    const a = visBtns[i], ra = a.getBoundingClientRect();
    for (let j = i + 1; j < visBtns.length; j++) {
      const b = visBtns[j];
      if (a.contains(b) || b.contains(a)) continue;
      const rb = b.getBoundingClientRect();
      const ix = Math.max(0, Math.min(ra.right, rb.right) - Math.max(ra.left, rb.left));
      const iy = Math.max(0, Math.min(ra.bottom, rb.bottom) - Math.max(ra.top, rb.top));
      const inter = ix * iy;
      const minArea = Math.min(ra.width * ra.height, rb.width * rb.height);
      if (minArea > 0 && inter / minArea > 0.25) {
        overlappingControls.push(`"${(a.innerText||a.id||'ctrl').trim().slice(0,20)}" overlaps "${(b.innerText||b.id||'ctrl').trim().slice(0,20)}"`);
        if (overlappingControls.length >= 6) break;
      }
    }
    if (overlappingControls.length >= 6) break;
  }

  // Measure HUD occlusion over central 50% of primary canvas (if present)
  let hudOverlapRatio = 0.0;
  if (primaryCanvas) {
    const sRect = primaryCanvas.getBoundingClientRect();
    const scale = Math.SQRT1_2;
    const x0 = sRect.left + sRect.width * (1 - scale) * 0.5;
    const y0 = sRect.top + sRect.height * (1 - scale) * 0.5;
    const cw = sRect.width * scale;
    const ch = sRect.height * scale;
    let occ = 0, samp = 0;
    const parseAlpha = (bg) => {
      if (!bg || bg === 'transparent') return 0;
      const m = bg.match(/rgba\\(\\s*\\d+\\s*,\\s*\\d+\\s*,\\s*\\d+\\s*,\\s*([0-9.]+)/i);
      if (m) return parseFloat(m[1]) || 0;
      return /^rgb\\(/i.test(bg) ? 1 : 0;
    };
    for (let gy = 0; gy < 8; gy++) {
      const py = y0 + ((gy + 0.5) / 8) * ch;
      if (py < 0 || py >= vh) continue;
      for (let gx = 0; gx < 8; gx++) {
        const px = x0 + ((gx + 0.5) / 8) * cw;
        if (px < 0 || px >= vw) continue;
        samp++;
        const stack = document.elementsFromPoint(px, py);
        let hitOcc = false;
        for (const el of stack) {
          if (el === primaryCanvas || el === body || el === docEl) break;
          if (el.tagName === 'CANVAS') continue;
          const cs = getComputedStyle(el);
          if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity || '1') <= 0.12) continue;
          const alpha = parseAlpha(cs.backgroundColor) * parseFloat(cs.opacity || '1');
          if (alpha >= 0.25 || el.tagName === 'BUTTON' || el.tagName === 'INPUT') {
            hitOcc = true;
            break;
          }
        }
        if (hitOcc) occ++;
      }
    }
    if (samp > 0) hudOverlapRatio = Math.round((occ / samp) * 1000) / 1000;
  }

  // Detect real blocking modal/start overlays (NEVER permanent .hud-root / .hud-btn!)
  const blockingOverlays = [];
  for (const el of Array.from(document.querySelectorAll('.overlay, #overlay, [class*="overlay"], [id*="overlay"], [class*="modal"], [role="dialog"]')).filter(isVis)) {
    if (el.tagName === 'CANVAS') continue;
    if (el.closest('.hud-root') && !el.classList.contains('hud-overlay')) continue;
    const cs = getComputedStyle(el);
    if (cs.pointerEvents === 'none') continue;
    const r = el.getBoundingClientRect();
    const coverage = (r.width * r.height) / Math.max(1, vw * vh);
    if (coverage >= 0.25) {
      blockingOverlays.push({
        id: el.id || el.className.toString().slice(0, 40),
        coverage: Math.round(coverage * 100) / 100,
        text: (el.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 80)
      });
    }
  }

  return {
    viewport: [vw, vh],
    scroll_size: [Math.round(scrollW), Math.round(scrollH)],
    horizontal_overflow_px: horizOverflowPx,
    broken_images: brokenImages.slice(0, 8),
    canvas_issues: canvasIssues.slice(0, 6),
    clipped_controls: clippedControls.slice(0, 8),
    overlapping_controls: overlappingControls.slice(0, 6),
    hud_overlap_ratio: hudOverlapRatio,
    blocking_overlays: blockingOverlays.slice(0, 4)
  };
}
"""


_UI_SMELL_AUDIT_JS = """
() => {
  const t0 = performance.now();
  const smells = [];
  const byCategory = {};
  const addSmell = (category, selector, sample, fix_hint) => {
    byCategory[category] = (byCategory[category] || 0) + 1;
    if (smells.length < 24) {
      smells.push({
        category,
        severity: 'P3_POLISH',
        selector: String(selector || '').slice(0, 100),
        sample: String(sample || '').replace(/\\s+/g, ' ').trim().slice(0, 120),
        fix_hint,
      });
    }
  };
  const cssPath = (el) => {
    if (!el || !el.tagName) return '';
    const tag = el.tagName.toLowerCase();
    if (el.id) return tag + '#' + el.id;
    const cls = typeof el.className === 'string'
      ? el.className.trim().split(/\\s+/).filter(Boolean).slice(0, 2).join('.')
      : '';
    return cls ? (tag + '.' + cls) : tag;
  };
  const isVisible = (el) => {
    if (!el || el.nodeType !== 1) return false;
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity || '1') < 0.05) return false;
    const r = el.getBoundingClientRect();
    return r.width > 1 && r.height > 1;
  };
  const inCodeLike = (el) => !!el.closest('pre, code, kbd, samp, svg, canvas, script, style, table');

  const all = Array.from(document.querySelectorAll('body *')).slice(0, 1200);

  // 1. Monospace tactical eyebrows & decorative double slashes above headings
  const eyebrowTacticalRe = /^(?:\\/\\/\\s*\\d+|0[1-9]\\s*[—\\-\\/:]|\\/\\/\\s*[A-Z]{3,}|SYSTEM\\s+STATUS\\s*:|MODULE\\s*\\d+|ACTIVE\\s*\\|\\s*\\d+|\\d{2}\\s*\\/\\/\\s*[A-Z])/i;
  let eyebrowHits = 0;
  for (const el of all) {
    if (eyebrowHits >= 4 || inCodeLike(el) || !isVisible(el)) continue;
    const tag = el.tagName.toLowerCase();
    if (['h1','h2','h3','h4','button','input','select','textarea','th','td'].includes(tag)) continue;
    if (el.children.length > 2) continue;
    const txt = (el.innerText || '').trim();
    if (!txt || txt.length > 72) continue;
    const cs = getComputedStyle(el);
    const fs = parseFloat(cs.fontSize || '14');
    const ls = parseFloat(cs.letterSpacing || '0') || 0;
    const isMono = /mono|courier|consolas|fira|jetbrains|menlo|sf mono/i.test(cs.fontFamily || '');
    const isUpper = cs.textTransform === 'uppercase' || (txt.length >= 6 && txt === txt.toUpperCase() && /[A-Z]{4,}/.test(txt));
    const nextEl = el.nextElementSibling;
    const beforeHeading = nextEl && /^H[1-4]$/.test(nextEl.tagName);
    if (eyebrowTacticalRe.test(txt) || (beforeHeading && fs <= 13 && isUpper && isMono && ls >= 1.2)) {
      eyebrowHits++;
      addSmell(
        'monospace_eyebrow',
        cssPath(el),
        txt,
        'Remove decorative tactical/monospace eyebrow; let the section heading carry hierarchy.'
      );
    }
  }

  // 2. Context leakage in user-facing copy
  const leakRe = /\\b(?:100%\\s+client[- ]side|client[- ]side\\s+webassembly|real\\s+services,\\s*no\\s+mocks|processed\\s+locally\\s+in\\s+your\\s+browser\\s+for\\s+privacy|built\\s+with\\s+(?:hugo|modern\\s+react|tailwind|next\\.?js|three\\.?js)|written\\s+(?:from|in)\\s+neovim)\\b/i;
  let leakHits = 0;
  for (const el of all) {
    if (leakHits >= 3 || inCodeLike(el) || !isVisible(el)) continue;
    if (el.children.length > 3) continue;
    const txt = (el.innerText || '').trim();
    if (!txt || txt.length > 260) continue;
    const m = txt.match(leakRe);
    if (m) {
      leakHits++;
      addSmell(
        'context_leakage',
        cssPath(el),
        m[0] + ' -> ' + txt.slice(0, 80),
        'Rewrite copy for the end user task instead of exposing build tools or prompt instructions.'
      );
    }
  }

  // 3. Pulsing badges & fake telemetry on static states
  const staticBadgeRe = /^(?:active|online|verified|ready|optimal|synced|live|system\\s+ready|status\\s*:\\s*ok|operational)$/i;
  const activeProcRe = /(loading|running|generating|syncing|streaming|recording|thinking|working|executing|progress|fps)/i;
  let pulseHits = 0;
  for (const el of all) {
    if (pulseHits >= 3 || !isVisible(el)) continue;
    const cs = getComputedStyle(el);
    const anim = (cs.animationName || '') + ' ' + (cs.animation || '');
    const iter = cs.animationIterationCount || '';
    if (!/(pulse|ping|blink|radar|glow)/i.test(anim) || !/infinite/i.test(iter)) continue;
    const host = (el.innerText || '').trim().length > 0 ? el : el.parentElement;
    const txt = ((host && host.innerText) || '').replace(/\\s+/g, ' ').trim();
    if (txt && txt.length <= 36 && staticBadgeRe.test(txt) && !activeProcRe.test(txt)) {
      pulseHits++;
      addSmell(
        'fake_pulsing_telemetry',
        cssPath(host || el),
        txt,
        'Avoid animated pulsing dots/badges on perpetual static states; reserve animation for in-flight tasks or errors.'
      );
    }
  }

  // 4. Generic Tailwind purple/indigo aurora monoculture
  const purpleTokenRe = /(?:rgb\\(\\s*(?:99,\\s*102,\\s*241|139,\\s*92,\\s*246|168,\\s*85,\\s*247|79,\\s*70,\\s*229|124,\\s*58,\\s*237)\\s*\\)|#6366f1|#8b5cf6|#a855f7|#4f46e5|#7c3aed)/i;
  let purpleGradientCount = 0;
  let auroraBlobCount = 0;
  let purpleSampleSel = '';
  for (const el of all) {
    if (!isVisible(el)) continue;
    const cs = getComputedStyle(el);
    const bgImg = cs.backgroundImage || '';
    const bgCol = cs.backgroundColor || '';
    const flt = cs.filter || '';
    const r = el.getBoundingClientRect();
    if (/gradient\\(/i.test(bgImg) && purpleTokenRe.test(bgImg)) {
      purpleGradientCount++;
      if (!purpleSampleSel) purpleSampleSel = cssPath(el);
    }
    if ((r.width >= 200 || r.height >= 200) && /blur\\(\\s*(?:[2-9]\\d|\\d{3,})px\\)/i.test(flt) && (purpleTokenRe.test(bgImg) || purpleTokenRe.test(bgCol))) {
      auroraBlobCount++;
      if (!purpleSampleSel) purpleSampleSel = cssPath(el);
    }
  }
  if (auroraBlobCount > 0 || purpleGradientCount >= 2) {
    addSmell(
      'purple_aurora_monoculture',
      purpleSampleSel || 'body',
      `purple_gradients=${purpleGradientCount}, aurora_blurs=${auroraBlobCount}`,
      'Replace generic #6366f1/#8b5cf6 aurora gradients with domain-appropriate high-contrast neutrals and one deliberate flat accent.'
    );
  }

  // 5. Card inception (bordered rounded cards nested >= 3 levels deep)
  const isCardBox = (el) => {
    const tag = el.tagName.toLowerCase();
    if (!['div','section','article','aside','li'].includes(tag)) return false;
    const cs = getComputedStyle(el);
    const bw = parseFloat(cs.borderTopWidth || '0') + parseFloat(cs.borderLeftWidth || '0');
    const br = parseFloat(cs.borderTopLeftRadius || '0');
    if (bw < 1.5 || br < 8) return false;
    const r = el.getBoundingClientRect();
    return r.width >= 140 && r.height >= 56;
  };
  let inceptionHits = 0;
  for (const el of all) {
    if (inceptionHits >= 2 || !isVisible(el) || !isCardBox(el)) continue;
    let depth = 1;
    let cur = el.parentElement;
    while (cur && cur !== document.body && depth < 4) {
      if (isCardBox(cur)) depth++;
      cur = cur.parentElement;
    }
    if (depth >= 3) {
      inceptionHits++;
      addSmell(
        'card_inception',
        cssPath(el),
        `nested_card_depth=${depth}`,
        'Avoid nesting bordered rounded cards 3+ levels deep; use whitespace, typography scale, or hairline dividers.'
      );
    }
  }

  // 6. Emoji over-decoration in headings, nav, and primary buttons (>=2 instances)
  const decoEmojiRe = /^[\\s]*[\\u{1F680}\\u{2728}\\u{1F4A1}\\u{1F525}\\u{26A1}\\u{1F3AF}\\u{1F389}\\u{1F48E}\\u{1F31F}\\u{1F9E0}\\u{1F916}]/u;
  const emojiCtrls = [];
  for (const el of document.querySelectorAll('h1, h2, h3, h4, nav a, nav button, button')) {
    if (!isVisible(el) || el.closest('.chat-msg, .msg, .console-body')) continue;
    const txt = (el.innerText || '').trim();
    if (txt && txt.length <= 80 && decoEmojiRe.test(txt)) {
      emojiCtrls.push({ sel: cssPath(el), txt });
    }
  }
  if (emojiCtrls.length >= 2) {
    for (const item of emojiCtrls.slice(0, 3)) {
      addSmell(
        'emoji_control_decoration',
        item.sel,
        item.txt,
        'Remove decorative emojis from headings/buttons; use clean text or a consistent monochrome icon set.'
      );
    }
  }

  // 7. Performative marketing/RLHF slop copy
  const hypeRe = /\\b(?:supercharge|unleash|elevate\\s+your|seamlessly\\s+empower|unlock\\s+your\\s+potential|cutting[- ]edge\\s+intuitive|next[- ]generation\\s+(?:platform|solution|experience))\\b|it['’]s\\s+not\\s+just\\s+a\\b.{2,45}(?:—|--|-)\\s*it['’]s/i;
  let hypeHits = 0;
  for (const el of document.querySelectorAll('h1, h2, h3, p, span, .subtitle, .tagline, .hero-sub')) {
    if (hypeHits >= 3 || inCodeLike(el) || !isVisible(el)) continue;
    if (el.children.length > 3) continue;
    const txt = (el.innerText || '').trim();
    if (!txt || txt.length > 260) continue;
    const m = txt.match(hypeRe);
    if (m) {
      hypeHits++;
      addSmell(
        'performative_marketing_copy',
        cssPath(el),
        m[0] + ' -> ' + txt.slice(0, 80),
        'Replace vacuous marketing buzzwords with direct, literal, functional copy.'
      );
    }
  }

  const totalCount = Object.values(byCategory).reduce((a, b) => a + b, 0);
  const score = Math.max(0, Math.round((10 - totalCount * 1.25) * 10) / 10);
  return {
    smell_count: totalCount,
    score,
    by_category: byCategory,
    smells,
    elapsed_ms: Math.round((performance.now() - t0) * 100) / 100,
  };
}
"""

_GAME_STATE_JS = """
() => {
  const out = {
    has_apex_debug: typeof window.__APEX_DEBUG__ === 'object' && window.__APEX_DEBUG__ !== null,
    has_render_game_to_text: typeof window.render_game_to_text === 'function',
    has_advance_frames: typeof window.advance_frames === 'function',
    slot_errors: Array.isArray(window.__SLOT_ERRORS__) ? window.__SLOT_ERRORS__.slice(0, 12) : [],
    telemetry: window.__apexLabTelemetry || null,
    state: null
  };
  try {
    if (out.has_apex_debug && typeof window.__APEX_DEBUG__.getState === 'function') {
      out.state = window.__APEX_DEBUG__.getState();
    } else if (out.has_render_game_to_text) {
      const r = window.render_game_to_text();
      out.state = typeof r === 'string' ? JSON.parse(r) : r;
    } else if (window.GAME && window.GAME.state) {
      out.state = JSON.parse(JSON.stringify(window.GAME.state));
    }
  } catch (e) {
    out.state_error = String(e).slice(0, 200);
  }
  const hud = {};
  for (const el of Array.from(document.querySelectorAll('[data-hud-id]'))) {
    hud[el.getAttribute('data-hud-id')] = (el.textContent || '').trim().slice(0, 40);
  }
  if (Object.keys(hud).length) out.hud_dom = hud;
  return out;
}
"""


_TOGGLE_DEBUG_GRID_JS = """
(enabled) => {
  let hooked = false;
  try {
    if (window.__APEX_DEBUG__ && typeof window.__APEX_DEBUG__.setDebugOverlay === 'function') {
      window.__APEX_DEBUG__.setDebugOverlay(enabled ? { grid: true, hitboxes: true, labels: true } : { grid: false, hitboxes: false, labels: false });
      hooked = true;
    }
  } catch (_) {}
  const existing = document.getElementById('__apex_qa_grid_overlay');
  if (!enabled) {
    if (existing) existing.remove();
    return { enabled: false, hooked };
  }
  if (existing) existing.remove();
  const ov = document.createElement('canvas');
  ov.id = '__apex_qa_grid_overlay';
  ov.width = window.innerWidth || 1024;
  ov.height = window.innerHeight || 640;
  ov.style.cssText = 'position:fixed;inset:0;width:100vw;height:100vh;pointer-events:none;z-index:2147483647;';
  document.documentElement.appendChild(ov);
  const ctx = ov.getContext('2d');
  if (ctx) {
    const w = ov.width, h = ov.height;
    ctx.strokeStyle = 'rgba(0, 255, 180, 0.28)';
    ctx.lineWidth = 1;
    ctx.font = '10px monospace';
    ctx.fillStyle = 'rgba(255, 235, 90, 0.88)';
    for (let i = 1; i < 10; i++) {
      const x = Math.round((w * i) / 10);
      const y = Math.round((h * i) / 10);
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
      ctx.fillText((i / 10).toFixed(1), x + 2, 12);
      ctx.fillText((i / 10).toFixed(1), 3, y - 2);
    }
  }
  return { enabled: true, hooked };
}
"""


@dataclass
class ReloadReport:
    ok: bool
    viewport: tuple[int, int]
    csp_mode: str
    console_errors: list[str] = field(default_factory=list)
    console_warnings: list[str] = field(default_factory=list)
    page_errors: list[str] = field(default_factory=list)
    network_failures: list[str] = field(default_factory=list)
    csp_violations: list[str] = field(default_factory=list)
    slot_errors: list[str] = field(default_factory=list)
    webgl_lost: int = 0
    raf_fps: float = 0.0
    page_blank: bool = False
    page_color_std: float = 0.0
    canvas_present: bool = False
    canvas_blank: bool = False
    canvas_color_std: float = 0.0
    layout_summary: dict[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    error: str = ""

    def to_compact_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "viewport": list(self.viewport),
            "csp_mode": self.csp_mode,
            "console_errors": self.console_errors[:12],
            "console_warnings": self.console_warnings[:6],
            "page_errors": self.page_errors[:12],
            "network_failures": self.network_failures[:8],
            "csp_violations": self.csp_violations[:8],
            "slot_errors": self.slot_errors[:8],
            "webgl_lost": self.webgl_lost,
            "raf_fps": self.raf_fps,
            "page_blank": self.page_blank,
            "page_color_std": self.page_color_std,
            "canvas_present": self.canvas_present,
            "canvas_blank": self.canvas_blank,
            "canvas_color_std": self.canvas_color_std,
            "layout": self.layout_summary,
            "elapsed_ms": self.elapsed_ms,
            "error": self.error,
        }


class StudioBrowserLab:
    """Warm, persistent headless Chromium session for multi-turn agentic review & debugging."""

    def __init__(self, *, artifact_dir: Path | None = None, profile: str = "web_app"):
        self.profile = profile
        self.artifact_dir = artifact_dir
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None
        self._viewport: tuple[int, int] = _VIEWPORTS["desktop"]
        self._csp_mode: str = "studio_strict"
        self.console_errors: list[str] = []
        self.console_warnings: list[str] = []
        self.page_errors: list[str] = []
        self.network_failures: list[str] = []
        self.dialogs: list[str] = []
        self.screenshots: dict[str, bytes] = {}
        self.available: bool = _load_async_playwright() is not None

    async def __aenter__(self) -> "StudioBrowserLab":
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def start(self) -> None:
        if self._browser is not None:
            return
        apw = _load_async_playwright()
        if apw is None:
            self.available = False
            return
        self._pw = await apw().start()
        launch_args = (
            [
                "--use-gl=angle",
                "--use-angle=metal",
                "--enable-webgl",
                "--enable-unsafe-webgpu",
                "--ignore-gpu-blocklist",
                "--enable-gpu-rasterization",
            ]
            if sys.platform == "darwin"
            else ["--enable-webgl", "--ignore-gpu-blocklist"]
        )
        self._browser = await self._pw.chromium.launch(headless=True, args=launch_args)
        await self._recreate_page(self._viewport)

    async def close(self) -> None:
        for attr in ("_page", "_context", "_browser"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    await asyncio.wait_for(obj.close(), timeout=2.5)
                except Exception:
                    pass
                setattr(self, attr, None)
        if self._pw is not None:
            try:
                await asyncio.wait_for(self._pw.stop(), timeout=2.5)
            except Exception:
                pass
            self._pw = None

    def _clear_logs(self) -> None:
        self.console_errors.clear()
        self.console_warnings.clear()
        self.page_errors.clear()
        self.network_failures.clear()
        self.dialogs.clear()

    async def _recreate_page(self, viewport: tuple[int, int]) -> None:
        if self._page is not None:
            try:
                await self._page.close()
            except Exception:
                pass
        if self._context is not None:
            try:
                await self._context.close()
            except Exception:
                pass
        self._viewport = viewport
        self._context = await self._browser.new_context(
            viewport={"width": viewport[0], "height": viewport[1]},
            device_scale_factor=1,
        )
        await self._context.add_init_script(_INIT_TELEMETRY_SCRIPT)
        page = await self._context.new_page()
        self._page = page

        def _on_console(msg: Any) -> None:
            try:
                mtype = str(getattr(msg, "type", "") or "").lower()
                txt = str(getattr(msg, "text", "") or "").strip()
                loc = getattr(msg, "location", None)
                loc_str = ""
                if isinstance(loc, dict) and loc.get("lineNumber"):
                    loc_str = f" (line {loc.get('lineNumber')}:{loc.get('columnNumber', 0)})"
                full = f"{txt}{loc_str}"[:1200]
                if not full:
                    return
                if mtype == "error":
                    if full not in self.console_errors and len(self.console_errors) < 30:
                        self.console_errors.append(full)
                elif mtype == "warning":
                    if full not in self.console_warnings and len(self.console_warnings) < 20:
                        self.console_warnings.append(full)
            except Exception:
                pass

        def _on_pageerror(err: Any) -> None:
            try:
                stack = getattr(err, "stack", None) or str(err)
                txt = str(stack).strip()[:1800]
                if txt and txt not in self.page_errors and len(self.page_errors) < 30:
                    self.page_errors.append(txt)
            except Exception:
                pass

        def _on_reqfailed(req: Any) -> None:
            try:
                url = str(getattr(req, "url", "") or "")
                if url.startswith("data:") or url.startswith("blob:") or "favicon.ico" in url:
                    return
                fail = getattr(req, "failure", None) or "failed"
                entry = f"REQUEST_FAILED {url[:180]} ({fail})"
                if entry not in self.network_failures and len(self.network_failures) < 20:
                    self.network_failures.append(entry)
            except Exception:
                pass

        def _on_response(resp: Any) -> None:
            try:
                status = int(getattr(resp, "status", 200) or 200)
                url = str(getattr(resp, "url", "") or "")
                if status >= 400 and "favicon.ico" not in url:
                    entry = f"HTTP {status} {url[:180]}"
                    if entry not in self.network_failures and len(self.network_failures) < 20:
                        self.network_failures.append(entry)
            except Exception:
                pass

        def _on_dialog(dialog: Any) -> None:
            try:
                self.dialogs.append(f"{dialog.type}: {dialog.message[:140]}")
                asyncio.create_task(dialog.dismiss())
            except Exception:
                pass

        page.on("console", _on_console)
        page.on("pageerror", _on_pageerror)
        page.on("requestfailed", _on_reqfailed)
        page.on("response", _on_response)
        page.on("dialog", _on_dialog)

    async def reload(
        self,
        code: str,
        *,
        viewport: str = "desktop",
        csp_mode: str = "studio_strict",
        settle_ms: int = 550,
    ) -> ReloadReport:
        t0 = time.perf_counter()
        if not self.available:
            return ReloadReport(ok=False, viewport=self._viewport, csp_mode=csp_mode, error="playwright_unavailable")
        if self._browser is None:
            await self.start()

        vp = _VIEWPORTS.get(viewport, _VIEWPORTS["desktop"])
        await self._recreate_page(vp)
        self._csp_mode = csp_mode
        self._clear_logs()

        page = self._page
        assert page is not None
        html_doc = _wrap_svg_if_needed(code, self.profile)
        # Fulfill local Three.js r160 classic + r187 ESM offline and enforce WKWebView CSP parity via virtual origin
        preview_url = "https://apex-preview.local/index.html"

        async def _route_handler(route: Any) -> None:
            req_url = str(route.request.url or "")
            if req_url == preview_url:
                headers = {"Content-Type": "text/html; charset=utf-8"}
                if csp_mode == "studio_strict":
                    headers["Content-Security-Policy"] = _STRICT_STUDIO_CSP
                await route.fulfill(status=200, headers=headers, body=html_doc.encode("utf-8"))
                return
            resolved_three = resolve_local_three_asset(req_url)
            if resolved_three is not None:
                asset_bytes, asset_ct = resolved_three
                await route.fulfill(
                    status=200,
                    content_type=asset_ct,
                    headers={"Access-Control-Allow-Origin": "*"},
                    body=asset_bytes,
                )
                return
            if csp_mode == "studio_strict" and req_url.startswith(("http://", "https://")):
                _trusted_cdns = (
                    "https://unpkg.com/",
                    "https://cdn.jsdelivr.net/",
                    "https://cdnjs.cloudflare.com/",
                    "https://esm.sh/",
                    "https://fonts.googleapis.com/",
                    "https://fonts.gstatic.com/",
                )
                if any(req_url.lower().startswith(p) for p in _trusted_cdns):
                    try:
                        resp = await route.fetch(timeout=4500)
                        await route.fulfill(response=resp)
                        return
                    except Exception:
                        await route.abort("timedout")
                        return
                await route.abort("blockedbyclient")
                return
            try:
                resp = await route.fetch(timeout=4000)
                await route.fulfill(response=resp)
            except Exception:
                await route.abort("timedout")

        await page.route("**/*", _route_handler)

        try:
            await page.goto(preview_url, wait_until="domcontentloaded", timeout=5000)
        except Exception as exc:
            if "timeout" not in str(exc).lower():
                return ReloadReport(
                    ok=False,
                    viewport=vp,
                    csp_mode=csp_mode,
                    console_errors=list(self.console_errors),
                    page_errors=list(self.page_errors),
                    network_failures=list(self.network_failures),
                    elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
                    error=f"{type(exc).__name__}: {str(exc)[:240]}",
                )

        await page.wait_for_timeout(max(120, min(1500, int(settle_ms))))
        try:
            await page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
        except Exception:
            pass

        # Collect page & canvas-only screenshot metrics
        page_bytes = await page.screenshot(type="jpeg", quality=80, timeout=3000)
        page_blank, page_std = compute_image_stats(page_bytes)
        self.screenshots["latest_reload"] = page_bytes

        canvas_present = False
        canvas_blank = False
        canvas_std = 0.0
        try:
            c_box = await page.evaluate(
                """() => {
                  let best = null, bestA = 0;
                  for (const c of document.querySelectorAll('canvas')) {
                    const cs = getComputedStyle(c);
                    if (cs.display === 'none' || cs.visibility === 'hidden') continue;
                    const r = c.getBoundingClientRect();
                    const a = Math.max(0, r.width) * Math.max(0, r.height);
                    if (a > bestA) { bestA = a; best = {x: r.left, y: r.top, width: r.width, height: r.height}; }
                  }
                  return best;
                }"""
            )
            if isinstance(c_box, dict) and c_box.get("width", 0) >= 8 and c_box.get("height", 0) >= 8:
                canvas_present = True
                cx = max(0.0, float(c_box["x"]))
                cy = max(0.0, float(c_box["y"]))
                cw = min(float(vp[0]) - cx, float(c_box["width"]))
                ch = min(float(vp[1]) - cy, float(c_box["height"]))
                if cw >= 8 and ch >= 8:
                    c_bytes = await page.screenshot(
                        type="jpeg",
                        quality=80,
                        clip={"x": cx, "y": cy, "width": cw, "height": ch},
                        timeout=2500,
                    )
                    canvas_blank, canvas_std = compute_image_stats(c_bytes)
                    self.screenshots["latest_canvas"] = c_bytes
                else:
                    canvas_blank = True
        except Exception:
            pass

        # Telemetry, slot errors, rAF FPS & layout audit
        csp_violations: list[str] = []
        slot_errors: list[str] = []
        webgl_lost = 0
        raf_fps = 0.0
        layout_summary: dict[str, Any] = {}
        try:
            tel = await page.evaluate(
                """() => {
                  const t = window.__apexLabTelemetry || {};
                  const dt = Math.max(0.05, (performance.now() - (t.rafStartMs || 0)) / 1000);
                  return {
                    cspViolations: t.cspViolations || [],
                    webglLost: t.webglLost || 0,
                    fps: Math.round(((t.rafCount || 0) / dt) * 10) / 10,
                    slotErrors: Array.isArray(window.__SLOT_ERRORS__) ? window.__SLOT_ERRORS__.slice(0, 12) : []
                  };
                }"""
            )
            if isinstance(tel, dict):
                csp_violations = [str(x) for x in (tel.get("cspViolations") or [])]
                slot_errors = [str(x) for x in (tel.get("slotErrors") or [])]
                webgl_lost = int(tel.get("webglLost") or 0)
                raf_fps = float(tel.get("fps") or 0.0)
        except Exception:
            pass
        try:
            la = await page.evaluate(_LAYOUT_AUDIT_JS)
            if isinstance(la, dict):
                layout_summary = la
        except Exception:
            pass

        is_ok = (
            (not page_blank)
            and (not (canvas_present and canvas_blank))
            and len(self.page_errors) == 0
            and len(self.console_errors) == 0
            and len(slot_errors) == 0
            and webgl_lost == 0
        )

        return ReloadReport(
            ok=is_ok,
            viewport=vp,
            csp_mode=csp_mode,
            console_errors=list(self.console_errors),
            console_warnings=list(self.console_warnings),
            page_errors=list(self.page_errors),
            network_failures=list(self.network_failures),
            csp_violations=csp_violations,
            slot_errors=slot_errors,
            webgl_lost=webgl_lost,
            raf_fps=raf_fps,
            page_blank=page_blank,
            page_color_std=page_std,
            canvas_present=canvas_present,
            canvas_blank=canvas_blank,
            canvas_color_std=canvas_std,
            layout_summary=layout_summary,
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
        )

    async def inspect(self, mode: str = "aria_refs", expr: str = "") -> dict[str, Any]:
        if self._page is None:
            return {"error": "No page loaded; call browser_reload first."}
        m = (mode or "aria_refs").strip().lower()
        try:
            if m == "aria_refs":
                return await self._page.evaluate(_ARIA_REFS_JS)
            if m == "layout_audit":
                return await self._page.evaluate(_LAYOUT_AUDIT_JS)
            if m == "game_state":
                return await self._page.evaluate(_GAME_STATE_JS)
            if m == "ui_smell_audit":
                return await self._page.evaluate(_UI_SMELL_AUDIT_JS)
            if m == "eval_js":
                snippet = (expr or "").strip()
                if not snippet:
                    return {"error": "expr is required for mode='eval_js'"}
                res = await self._page.evaluate(
                    """(code) => {
                      try {
                        const fn = new Function('return (' + code + ')');
                        const val = fn();
                        return { ok: true, value: val === undefined ? null : JSON.parse(JSON.stringify(val)) };
                      } catch (e1) {
                        try {
                          const fn2 = new Function(code);
                          const val2 = fn2();
                          return { ok: true, value: val2 === undefined ? null : JSON.parse(JSON.stringify(val2)) };
                        } catch (e2) {
                          return { ok: false, error: String(e2).slice(0, 400) };
                        }
                      }
                    }""",
                    snippet,
                )
                return res if isinstance(res, dict) else {"ok": True, "value": res}
            return {"error": f"Unknown inspect mode: {mode}"}
        except Exception as exc:
            return {"error": f"inspect({m}) failed: {type(exc).__name__}: {str(exc)[:300]}"}

    async def act(self, actions: list[dict[str, Any]]) -> dict[str, Any]:
        """Execute a sequence of user/game actions and return ONLY compact runtime deltas."""
        if self._page is None:
            return {"error": "No page loaded; call browser_reload first."}
        page = self._page
        n_ce0 = len(self.console_errors)
        n_pe0 = len(self.page_errors)
        n_nf0 = len(self.network_failures)
        before_shot = await page.screenshot(type="jpeg", quality=75, timeout=2500)
        before_state = await self.inspect("game_state")
        before_text = ""
        try:
            before_text = str(await page.evaluate("() => ((document.body&&document.body.innerText)||'').replace(/\\s+/g,' ').trim().slice(0,300)"))
        except Exception:
            pass

        step_log: list[str] = []
        for raw_act in (actions or [])[:12]:
            if not isinstance(raw_act, dict):
                continue
            atype = str(raw_act.get("type") or raw_act.get("action") or "").strip().lower()
            try:
                if atype == "click":
                    ref = str(raw_act.get("ref") or "").strip()
                    sel = str(raw_act.get("selector") or "").strip()
                    if ref:
                        loc = page.locator(f'[data-apex-ref="{ref}"]').first
                        await loc.click(timeout=1800)
                        step_log.append(f"click({ref})")
                    elif sel:
                        loc = page.locator(sel).first
                        await loc.click(timeout=1800)
                        step_log.append(f"click({sel})")
                    elif "nx" in raw_act and "ny" in raw_act:
                        nx = max(0.01, min(0.99, float(raw_act["nx"])))
                        ny = max(0.01, min(0.99, float(raw_act["ny"])))
                        tx = self._viewport[0] * nx
                        ty = self._viewport[1] * ny
                        await page.mouse.click(tx, ty)
                        step_log.append(f"click_norm({nx:.2f},{ny:.2f})")
                    await page.wait_for_timeout(int(raw_act.get("wait_ms") or 140))

                elif atype == "click_canvas_norm":
                    nx = max(0.01, min(0.99, float(raw_act.get("nx", 0.5))))
                    ny = max(0.01, min(0.99, float(raw_act.get("ny", 0.5))))
                    rect = await page.evaluate(
                        "() => { const c = document.querySelector('canvas'); if (!c) return null; const r = c.getBoundingClientRect(); return {x:r.left,y:r.top,w:r.width,h:r.height}; }"
                    )
                    if rect and rect.get("w", 0) > 4:
                        await page.mouse.click(rect["x"] + rect["w"] * nx, rect["y"] + rect["h"] * ny)
                        step_log.append(f"click_canvas({nx:.2f},{ny:.2f})")
                    else:
                        step_log.append("click_canvas(no_canvas)")
                    await page.wait_for_timeout(140)

                elif atype == "hold_keys":
                    keys = raw_act.get("keys") or ([raw_act["key"]] if raw_act.get("key") else ["ArrowRight"])
                    if isinstance(keys, str):
                        keys = [keys]
                    ms = max(60, min(1500, int(raw_act.get("duration_ms") or raw_act.get("ms") or 260)))
                    for k in keys:
                        await page.keyboard.down(str(k))
                    await page.wait_for_timeout(ms)
                    for k in reversed(keys):
                        await page.keyboard.up(str(k))
                    await page.wait_for_timeout(80)
                    step_log.append(f"hold_keys({','.join(map(str, keys))},{ms}ms)")

                elif atype == "press_key":
                    key = str(raw_act.get("key") or "Space")
                    await page.keyboard.press(key)
                    await page.wait_for_timeout(int(raw_act.get("wait_ms") or 120))
                    step_log.append(f"press_key({key})")

                elif atype == "type":
                    ref = str(raw_act.get("ref") or "").strip()
                    sel = str(raw_act.get("selector") or "").strip()
                    text = str(raw_act.get("text") or raw_act.get("value") or "")
                    target = f'[data-apex-ref="{ref}"]' if ref else sel
                    if target:
                        await page.locator(target).first.fill(text, timeout=1800)
                        step_log.append(f"type({ref or sel},{text[:20]!r})")
                    await page.wait_for_timeout(120)

                elif atype == "drag_canvas":
                    fx = float(raw_act.get("from_nx", 0.35))
                    fy = float(raw_act.get("from_ny", 0.50))
                    tx = float(raw_act.get("to_nx", 0.68))
                    ty = float(raw_act.get("to_ny", 0.55))
                    steps = max(4, min(20, int(raw_act.get("steps") or 10)))
                    rect = await page.evaluate(
                        "() => { const c = document.querySelector('canvas'); const r = c ? c.getBoundingClientRect() : {left:0,top:0,width:window.innerWidth,height:window.innerHeight}; return {x:r.left,y:r.top,w:r.width,h:r.height}; }"
                    )
                    x0 = rect["x"] + rect["w"] * max(0.02, min(0.98, fx))
                    y0 = rect["y"] + rect["h"] * max(0.02, min(0.98, fy))
                    x1 = rect["x"] + rect["w"] * max(0.02, min(0.98, tx))
                    y1 = rect["y"] + rect["h"] * max(0.02, min(0.98, ty))
                    await page.mouse.move(x0, y0)
                    await page.mouse.down()
                    await page.mouse.move(x1, y1, steps=steps)
                    await page.mouse.up()
                    await page.wait_for_timeout(160)
                    step_log.append(f"drag({fx:.2f},{fy:.2f}->{tx:.2f},{ty:.2f})")

                elif atype == "step_frames":
                    cnt = max(1, min(240, int(raw_act.get("frames") or 30)))
                    inp = raw_act.get("input") or raw_act.get("input_patch")
                    if not isinstance(inp, dict):
                        inp = {}
                    used_hook = await page.evaluate(
                        """([n, inp]) => {
                          if (window.__APEX_DEBUG__ && typeof window.__APEX_DEBUG__.stepFrames === 'function') {
                            window.__APEX_DEBUG__.stepFrames(n, inp);
                            return true;
                          }
                          if (typeof window.advance_frames === 'function') {
                            window.advance_frames(inp, n);
                            return true;
                          }
                          return false;
                        }""",
                        [cnt, inp],
                    )
                    if not used_hook:
                        await page.wait_for_timeout(min(800, cnt * 16))
                    step_log.append(f"step_frames({cnt},hook={bool(used_hook)})")

                elif atype == "wait_ms":
                    ms = max(20, min(2000, int(raw_act.get("ms") or 300)))
                    await page.wait_for_timeout(ms)
                    step_log.append(f"wait({ms}ms)")

                else:
                    step_log.append(f"unknown_action({atype})")
            except Exception as exc:
                step_log.append(f"{atype}_error:{type(exc).__name__}:{str(exc)[:100]}")

        try:
            await page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
        except Exception:
            pass

        after_shot = await page.screenshot(type="jpeg", quality=75, timeout=2500)
        pixel_diff = compute_image_diff_ratio(before_shot, after_shot)
        after_state = await self.inspect("game_state")
        after_text = ""
        try:
            after_text = str(await page.evaluate("() => ((document.body&&document.body.innerText)||'').replace(/\\s+/g,' ').trim().slice(0,300)"))
        except Exception:
            pass

        return {
            "actions_executed": step_log,
            "pixel_diff_ratio": pixel_diff,
            "visual_changed": pixel_diff >= 0.002,
            "dom_text_changed": after_text != before_text,
            "new_console_errors": self.console_errors[n_ce0:],
            "new_page_errors": self.page_errors[n_pe0:],
            "new_network_failures": self.network_failures[n_nf0:],
            "state_before": before_state.get("state") or before_state.get("hud_dom"),
            "state_after": after_state.get("state") or after_state.get("hud_dom"),
        }

    async def capture_screenshot(
        self,
        label: str = "frame",
        *,
        clip: str = "viewport",
        debug_overlay: bool = False,
    ) -> tuple[bytes, dict[str, Any]]:
        if self._page is None:
            return b"", {"error": "No page loaded"}
        page = self._page
        if debug_overlay:
            try:
                await page.evaluate(_TOGGLE_DEBUG_GRID_JS, True)
                await page.evaluate("() => new Promise(r => requestAnimationFrame(r))")
            except Exception:
                pass
        try:
            shot_bytes: bytes
            if clip == "canvas":
                c_box = await page.evaluate(
                    "() => { const c = document.querySelector('canvas'); if (!c) return null; const r = c.getBoundingClientRect(); return {x:r.left,y:r.top,w:r.width,h:r.height}; }"
                )
                if c_box and c_box.get("w", 0) >= 8 and c_box.get("h", 0) >= 8:
                    cx = max(0.0, float(c_box["x"]))
                    cy = max(0.0, float(c_box["y"]))
                    cw = min(float(self._viewport[0]) - cx, float(c_box["w"]))
                    ch = min(float(self._viewport[1]) - cy, float(c_box["h"]))
                    shot_bytes = await page.screenshot(
                        type="jpeg", quality=82, clip={"x": cx, "y": cy, "width": cw, "height": ch}, timeout=2500
                    )
                else:
                    shot_bytes = await page.screenshot(type="jpeg", quality=82, timeout=2500)
            else:
                shot_bytes = await page.screenshot(type="jpeg", quality=82, timeout=2500)
        finally:
            if debug_overlay:
                try:
                    await page.evaluate(_TOGGLE_DEBUG_GRID_JS, False)
                except Exception:
                    pass

        self.screenshots[label] = shot_bytes
        saved_path = ""
        if self.artifact_dir is not None:
            try:
                self.artifact_dir.mkdir(parents=True, exist_ok=True)
                safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in label)[:40] or "shot"
                out_p = self.artifact_dir / f"{safe}.jpg"
                out_p.write_bytes(shot_bytes)
                saved_path = str(out_p)
            except Exception:
                pass
        is_blank, cstd = compute_image_stats(shot_bytes)
        return shot_bytes, {
            "label": label,
            "bytes": len(shot_bytes),
            "is_blank": is_blank,
            "color_std": cstd,
            "debug_overlay": debug_overlay,
            "path": saved_path,
        }

    async def run_smoke_matrix(
        self,
        code: str,
        *,
        profile: str = "auto",
        csp_mode: str = "studio_strict",
        foveated: bool | None = None,
    ) -> dict[str, Any]:
        """Run deterministic multi-stage QA matrix tailored to games vs 3D vs business web apps."""
        t0 = time.perf_counter()
        low = (code or "").lower()
        resolved_profile = profile
        if resolved_profile in ("", "auto"):
            if low.lstrip().startswith("<svg") and "<html" not in low:
                resolved_profile = "svg"
            elif "three.webglrenderer" in low or "three.min.js" in low or "three.module.js" in low:
                resolved_profile = "3d_scene"
            elif "getcontext('webgl2')" in low or 'getcontext("webgl2")' in low:
                resolved_profile = "shader_sdf"
            elif "<canvas" in low and any(k in low for k in ("slot_simulation", "keydown", "arrowright", "score", "gameover", "requestanimationframe")):
                resolved_profile = "game_2d"
            else:
                resolved_profile = "web_app"
        self.profile = resolved_profile

        reload_rep = await self.reload(code, viewport="desktop", csp_mode=csp_mode, settle_ms=550)
        if reload_rep.error:
            return {
                "ok": False,
                "profile": resolved_profile,
                "reload": reload_rep.to_compact_dict(),
                "defects": [{"severity": "P0_CRASH", "category": "boot_failed", "description": reload_rep.error}],
                "contact_sheet_b64": "",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        if foveated is None:
            from inkling_lab import foveated_qa as _fqa
            use_foveated = _fqa.is_foveated_qa_enabled()
        else:
            use_foveated = bool(foveated)
        fov_dom_boxes: dict[int, list[dict[str, Any]]] = {}
        fov_webgl_boxes: dict[int, list[dict[str, Any]]] = {}

        frames: list[tuple[str, bytes]] = []
        f0, _ = await self.capture_screenshot("1_boot")
        frames.append(("Boot", f0))
        if use_foveated and self._page is not None:
            try:
                from inkling_lab.foveated_qa import FOVEATED_DOM_DEFECT_BOXES_JS, FOVEATED_WEBGL_DEFECT_BOXES_JS
                dom0 = await self._page.evaluate(FOVEATED_DOM_DEFECT_BOXES_JS)
                fov_dom_boxes[0] = list(dom0.get("boxes") or []) if isinstance(dom0, dict) else []
                if resolved_profile == "3d_scene":
                    wb0 = await self._page.evaluate(FOVEATED_WEBGL_DEFECT_BOXES_JS, True)
                    if isinstance(wb0, dict) and wb0.get("boxes"):
                        fov_webgl_boxes[0] = list(wb0["boxes"])
            except Exception:
                pass

        defects: list[dict[str, str]] = []
        if reload_rep.page_errors:
            defects.append({
                "severity": "P0_CRASH",
                "category": "uncaught_exception",
                "description": f"{len(reload_rep.page_errors)} uncaught JS exception(s): {reload_rep.page_errors[0][:240]}",
            })
        if reload_rep.console_errors:
            defects.append({
                "severity": "P0_CRASH",
                "category": "console_error",
                "description": f"{len(reload_rep.console_errors)} console.error(s): {reload_rep.console_errors[0][:240]}",
            })
        if reload_rep.slot_errors:
            defects.append({
                "severity": "P0_CRASH",
                "category": "slot_error",
                "description": f"Slot runtime exception(s): {reload_rep.slot_errors[0][:240]}",
            })
        if reload_rep.csp_violations:
            defects.append({
                "severity": "P1_CSP",
                "category": "csp_violation",
                "description": f"Blocked by strict offline CSP: {reload_rep.csp_violations[0][:220]}",
            })
        if reload_rep.network_failures:
            defects.append({
                "severity": "P1_NETWORK",
                "category": "network_failure",
                "description": f"Failed asset/network request: {reload_rep.network_failures[0][:220]}",
            })
        if reload_rep.page_blank or (reload_rep.canvas_present and reload_rep.canvas_blank):
            defects.append({
                "severity": "P0_CRASH",
                "category": "blank_canvas",
                "description": f"Blank screen or blank <canvas> detected (page_std={reload_rep.page_color_std}, canvas_std={reload_rep.canvas_color_std}).",
            })

        interaction_summary: dict[str, Any] = {}
        mobile_layout: dict[str, Any] = {}

        if resolved_profile in ("game_2d", "3d_scene", "shader_sdf"):
            # 1. Only click Start if there is a genuine blocking start overlay (NEVER a permanent .hud-btn toggle!)
            aria = await self.inspect("aria_refs")
            overlay_start_ref = None
            for item in (aria.get("refs") or []):
                if item.get("zone") == "overlay":
                    lbl = str(item.get("label") or "").lower()
                    if any(k in lbl for k in ("start", "play", "jugar", "iniciar", "comenzar", "begin", "go")):
                        overlay_start_ref = item["ref"]
                        break
            if overlay_start_ref:
                start_res = await self.act([{"type": "click", "ref": overlay_start_ref, "wait_ms": 260}])
                interaction_summary["start_overlay_click"] = start_res
                post_layout = await self.inspect("layout_audit")
                if post_layout.get("blocking_overlays"):
                    defects.append({
                        "severity": "P1_GAMEPLAY",
                        "category": "stuck_start_overlay",
                        "description": f"Clicked start overlay button ({overlay_start_ref}) but blocking overlay remained visible.",
                    })
            f1, _ = await self.capture_screenshot("2_active")
            frames.append(("Active", f1))

            # 2. Sustained realistic gameplay / camera inputs (240ms holds + canvas drag)
            if resolved_profile == "game_2d":
                act_list = [
                    {"type": "click_canvas_norm", "nx": 0.5, "ny": 0.5},
                    {"type": "hold_keys", "keys": ["ArrowRight"], "duration_ms": 260},
                    {"type": "hold_keys", "keys": ["ArrowDown"], "duration_ms": 220},
                    {"type": "press_key", "key": "Space", "wait_ms": 140},
                    {"type": "hold_keys", "keys": ["ArrowLeft"], "duration_ms": 220},
                ]
            else:
                act_list = [
                    {"type": "drag_canvas", "from_nx": 0.32, "from_ny": 0.48, "to_nx": 0.72, "to_ny": 0.56, "steps": 10},
                    {"type": "wait_ms", "ms": 260},
                ]
            input_res = await self.act(act_list)
            interaction_summary["gameplay_input"] = input_res
            f2, _ = await self.capture_screenshot("3_after_input", debug_overlay=True)
            frames.append(("After Input (Grid)", f2))

            # 3. Late frame check for liveness / animation stability
            late_res = await self.act([{"type": "step_frames", "frames": 24}])
            interaction_summary["late_tick"] = late_res
            f3, _ = await self.capture_screenshot("4_late")
            frames.append(("Late Frame", f3))

            # Check responsiveness & liveness
            total_motion = max(
                float(input_res.get("pixel_diff_ratio") or 0.0),
                float(late_res.get("pixel_diff_ratio") or 0.0),
                compute_image_diff_ratio(f0, f3),
            )
            interaction_summary["total_motion_diff"] = round(total_motion, 4)
            state_progressed = bool(
                input_res.get("dom_text_changed")
                or late_res.get("dom_text_changed")
                or (
                    isinstance(late_res.get("state_before"), dict)
                    and isinstance(late_res.get("state_after"), dict)
                    and late_res.get("state_before") != late_res.get("state_after")
                )
            )
            if total_motion < 0.0004 and not state_progressed and reload_rep.canvas_present:
                defects.append({
                    "severity": "P1_GAMEPLAY",
                    "category": "frozen_canvas",
                    "description": f"Canvas showed near-zero motion across sustained input and animation ticks (diff={total_motion:.4f}).",
                })
            for new_err in (input_res.get("new_page_errors") or []) + (late_res.get("new_page_errors") or []):
                defects.append({
                    "severity": "P0_CRASH",
                    "category": "runtime_error_on_input",
                    "description": f"JS exception during interaction: {str(new_err)[:240]}",
                })
            for new_ce in (input_res.get("new_console_errors") or []) + (late_res.get("new_console_errors") or []):
                defects.append({
                    "severity": "P0_CRASH",
                    "category": "console_error_on_input",
                    "description": f"console.error during interaction: {str(new_ce)[:240]}",
                })

            hud_occ = float((reload_rep.layout_summary or {}).get("hud_overlap_ratio") or 0.0)
            if hud_occ > 0.35:
                defects.append({
                    "severity": "P2_VISUAL",
                    "category": "hud_overlap",
                    "description": f"HUD/fixed overlays occlude {int(hud_occ * 100)}% of central canvas area.",
                })

        elif resolved_profile == "web_app":
            aria = await self.inspect("aria_refs")
            refs = [r for r in (aria.get("refs") or []) if not r.get("disabled")]
            clicked_actions: list[dict[str, Any]] = []
            for r in refs[:3]:
                if r.get("tag") in ("button", "a") or r.get("type") in ("button", "tab"):
                    clicked_actions.append({"type": "click", "ref": r["ref"], "wait_ms": 180})
            if clicked_actions:
                web_act = await self.act(clicked_actions)
                interaction_summary["ui_clicks"] = web_act
                for new_err in (web_act.get("new_page_errors") or []) + (web_act.get("new_console_errors") or []):
                    defects.append({
                        "severity": "P0_CRASH",
                        "category": "ui_click_error",
                        "description": f"Error when clicking UI control: {str(new_err)[:240]}",
                    })
            f1, _ = await self.capture_screenshot("2_desktop_interacted")
            frames.append(("Desktop Interacted", f1))

            # Mobile viewport responsive check
            mob_rep = await self.reload(code, viewport="mobile", csp_mode=csp_mode, settle_ms=350)
            mobile_layout = mob_rep.layout_summary
            f2, _ = await self.capture_screenshot("3_mobile_390px")
            frames.append(("Mobile 390px", f2))
            if use_foveated and self._page is not None:
                try:
                    from inkling_lab.foveated_qa import FOVEATED_DOM_DEFECT_BOXES_JS
                    dom_m = await self._page.evaluate(FOVEATED_DOM_DEFECT_BOXES_JS)
                    fov_dom_boxes[len(frames) - 1] = list(dom_m.get("boxes") or []) if isinstance(dom_m, dict) else []
                except Exception:
                    pass
            if int(mobile_layout.get("horizontal_overflow_px") or 0) > 12:
                defects.append({
                    "severity": "P2_VISUAL",
                    "category": "mobile_overflow",
                    "description": f"Mobile (390px) has {mobile_layout['horizontal_overflow_px']}px horizontal overflow.",
                })
            # Restore desktop viewport so subsequent agent tools start on desktop
            await self.reload(code, viewport="desktop", csp_mode=csp_mode, settle_ms=300)

        # Common layout defects on desktop
        la = reload_rep.layout_summary or {}
        if int(la.get("horizontal_overflow_px") or 0) > 12:
            defects.append({
                "severity": "P2_VISUAL",
                "category": "desktop_overflow",
                "description": f"Desktop viewport has {la['horizontal_overflow_px']}px horizontal overflow.",
            })
        if la.get("broken_images"):
            defects.append({
                "severity": "P1_VISUAL",
                "category": "broken_images",
                "description": f"Broken images detected: {', '.join(la['broken_images'][:3])}",
            })
        if la.get("canvas_issues"):
            defects.append({
                "severity": "P0_CRASH",
                "category": "collapsed_canvas",
                "description": "; ".join(la["canvas_issues"][:2]),
            })
        if la.get("overlapping_controls"):
            defects.append({
                "severity": "P2_VISUAL",
                "category": "overlapping_controls",
                "description": f"Overlapping UI controls: {'; '.join(la['overlapping_controls'][:3])}",
            })

        # Deterministic Anti-LLM-UI-Smells audit (birep 2026-12-06/08, ~2-8ms, P3_POLISH only)
        ui_smell_audit = await self.inspect("ui_smell_audit")
        if isinstance(ui_smell_audit, dict) and not ui_smell_audit.get("error"):
            if resolved_profile in ("web_app", "svg") and int(ui_smell_audit.get("smell_count") or 0) > 0:
                for sm in (ui_smell_audit.get("smells") or [])[:4]:
                    defects.append({
                        "severity": "P3_POLISH",
                        "category": f"ui_smell:{sm.get('category', 'slop')}",
                        "description": f"[{sm.get('selector', '')}] {sm.get('sample', '')} — {sm.get('fix_hint', '')}"[:240],
                    })
        else:
            ui_smell_audit = {"smell_count": 0, "score": 10.0, "by_category": {}, "smells": [], "elapsed_ms": 0.0}

        foveated_meta: dict[str, Any] | None = None
        foveated_crops_b64: list[dict[str, Any]] | None = None
        if use_foveated:
            from inkling_lab.foveated_qa import build_foveated_qa_pyramid
            fov_res = build_foveated_qa_pyramid(
                frames,
                profile=resolved_profile,
                dom_defect_boxes=fov_dom_boxes if fov_dom_boxes else None,
                webgl_defect_boxes=fov_webgl_boxes if fov_webgl_boxes else None,
                layout_summary=la,
            )
            sheet_bytes = fov_res.coarse_sheet_bytes
            sheet_b64 = fov_res.coarse_sheet_b64
            foveated_meta = fov_res.to_compact_dict()
            foveated_crops_b64 = [{**c.to_meta_dict(), "image_b64": c.image_b64} for c in fov_res.crops]
            for c in fov_res.crops:
                self.screenshots[f"foveal_{c.crop_id}"] = c.image_bytes
        else:
            sheet_bytes = stitch_contact_sheet(frames)
            sheet_b64 = base64.b64encode(sheet_bytes).decode("ascii") if sheet_bytes else ""
        self.screenshots["contact_sheet"] = sheet_bytes

        p0_p1 = [d for d in defects if d["severity"].startswith(("P0", "P1"))]
        out: dict[str, Any] = {
            "ok": len(p0_p1) == 0,
            "profile": resolved_profile,
            "reload": reload_rep.to_compact_dict(),
            "interaction": interaction_summary,
            "mobile_layout": mobile_layout,
            "ui_smell_audit": ui_smell_audit,
            "defects": defects,
            "p0_p1_count": len(p0_p1),
            "contact_sheet_b64": sheet_b64,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
        if use_foveated and foveated_meta is not None:
            out["foveated_qa"] = foveated_meta
            out["foveated_crops_b64"] = foveated_crops_b64 or []
        return out
